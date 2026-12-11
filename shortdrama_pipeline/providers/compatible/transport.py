"""HTTP transport, streaming responses, retries, and response text extraction."""
from __future__ import annotations

import contextlib
import http.client
import json
import mimetypes
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

from pathlib import Path
from typing import Any
from shortdrama_pipeline.core.retry_policy import (
    retry_limit, attempt_limit, RetryExhaustedError, RequestAttemptBudget, active_request_budget, request_attempts,
)
from shortdrama_pipeline.core.workflow_errors import ProviderOutputBlockedError
from shortdrama_pipeline.providers.llm_protocols import llm_api_style, llm_request, llm_response


def _raise_if_output_blocked(data: dict[str, Any]) -> None:
    """Use structured provider metadata, never infer moderation from prose."""
    for decision in data.get('content_filters') or []:
        if isinstance(decision, dict) and decision.get('blocked') is True:
            raise ProviderOutputBlockedError(response_id=str(data.get('id') or ''),
                                             source=str(decision.get('source_type') or 'completion'))
    details = data.get('incomplete_details') or {}
    blocked = isinstance(details, dict) and details.get('reason') == 'content_filter'
    blocked = blocked or any(isinstance(choice, dict) and choice.get('finish_reason') == 'content_filter'
                             for choice in data.get('choices') or [])
    blocked = blocked or any(isinstance(part, dict) and part.get('type') == 'refusal'
        for item in data.get('output') or [] if isinstance(item, dict)
        for part in (item['content'] if isinstance(item.get('content'), list) else []))
    if blocked:
        raise ProviderOutputBlockedError(response_id=str(data.get('id') or ''))


def post_json_budgeted(client: Any, endpoint: str, payload: dict[str, Any], *,
                       budget: RequestAttemptBudget, **kwargs: Any) -> dict[str, Any]:
    """Keep client APIs unchanged; each actual HTTP request spends this budget."""
    if not budget.remaining:
        budget.consume()  # Raise without another network request.
    before = budget.used
    with budget.activate():
        try:
            result = client.post_json(endpoint, payload, **kwargs)
        except Exception as error:
            if budget.used == before:
                for _ in range(attempt_limit(getattr(error, 'attempts', 1), default=1)):
                    budget.consume()  # Legacy/test transports do not instrument HTTP.
            raise
    if budget.used == before:
        for _ in range(request_attempts(result)):
            budget.consume()
    return result


def _encode_multipart_form(
    fields: dict[str, Any],
    files: list[tuple[str, Path]],
) -> tuple[bytes, str]:
    boundary = f"shortdrama-{uuid.uuid4().hex}"
    chunks: list[bytes] = []

    def add_line(value: str = "") -> None:
        chunks.append(value.encode("utf-8") + b"\r\n")

    for name, value in fields.items():
        if value in (None, ""):
            continue
        add_line(f"--{boundary}")
        add_line(f'Content-Disposition: form-data; name="{name}"')
        add_line()
        add_line(str(value))
    for field_name, path in files:
        mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        add_line(f"--{boundary}")
        add_line(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{path.name}"'
        )
        add_line(f"Content-Type: {mime_type}")
        add_line()
        chunks.append(path.read_bytes())
        chunks.append(b"\r\n")
    add_line(f"--{boundary}--")
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _read_compatible_sse_response(
    response: Any,
    *,
    deadline_monotonic: float | None = None,
) -> dict[str, Any]:
    """Collect OpenAI Chat Completions or Responses SSE into a normal response."""
    chat_parts: dict[int, list[str]] = {}
    chat_roles: dict[int, str] = {}
    chat_finish: dict[int, Any] = {}
    response_parts: list[str] = []
    completed_response_text = ""
    result: dict[str, Any] = {}
    last_reported_chars = 0
    stream_error: Exception | None = None
    terminal_grace_armed = False
    response_socket = getattr(
        getattr(getattr(response, "fp", None), "raw", None),
        "_sock",
        None,
    )

    response_iterator = iter(response)
    while True:
        if deadline_monotonic is not None:
            remaining = deadline_monotonic - time.monotonic()
            if remaining <= 0:
                stream_error = TimeoutError(
                    "Compatible API streaming response exceeded total deadline"
                )
                break
            if response_socket is not None:
                # urllib's timeout is an inactivity timeout.  A gateway that
                # continuously dribbles tokens can otherwise run forever.
                # Never lengthen the 3-second terminal grace once armed.
                current_timeout = None
                getter = getattr(response_socket, "gettimeout", None)
                if callable(getter):
                    with contextlib.suppress(OSError):
                        current_timeout = getter()
                bounded_timeout = max(0.1, remaining)
                if current_timeout not in (None, 0):
                    bounded_timeout = min(bounded_timeout, float(current_timeout))
                with contextlib.suppress(OSError):
                    response_socket.settimeout(bounded_timeout)
        try:
            raw_line = next(response_iterator)
        except StopIteration:
            break
        except (
            http.client.IncompleteRead,
            http.client.RemoteDisconnected,
            ConnectionResetError,
            TimeoutError,
            OSError,
        ) as error:
            stream_error = error
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data_text = line[5:].strip()
        if not data_text:
            continue
        if data_text == "[DONE]":
            break
        event = json.loads(data_text)
        if not isinstance(event, dict):
            continue

        for key in ("id", "model", "created", "created_at", "object"):
            if event.get(key) not in (None, ""):
                result[key] = event.get(key)
        if isinstance(event.get("usage"), dict):
            result["usage"] = event["usage"]

        event_type = str(event.get("type") or "")
        delta = event.get("delta")
        if event_type == "response.output_text.delta" and isinstance(delta, str):
            response_parts.append(delta)
            # Once the append-only delta stream is already a strict complete
            # JSON object, the only useful remaining event is the terminal
            # usage envelope.  Compatible gateways occasionally omit it and
            # otherwise leave us blocked for the full 180-second read timeout.
            # Give that envelope a short grace period; if it never arrives,
            # the recovery block below accepts the proven-complete document.
            if not terminal_grace_armed and delta.rstrip().endswith("}"):
                candidate_text = "".join(response_parts).strip()
                candidate_json: Any = None
                with contextlib.suppress(json.JSONDecodeError):
                    candidate_json = json.loads(candidate_text)
                if isinstance(candidate_json, dict):
                    if response_socket is not None:
                        with contextlib.suppress(OSError):
                            response_socket.settimeout(3.0)
                            terminal_grace_armed = True
        completed_response = event.get("response")
        if event_type in {"response.completed", "response.incomplete"} and isinstance(completed_response, dict):
            _raise_if_output_blocked(completed_response)
            if isinstance(completed_response.get("usage"), dict):
                result["usage"] = completed_response["usage"]
            for key in ("id", "model", "created_at", "object", "status"):
                if completed_response.get(key) not in (None, ""):
                    result[key] = completed_response.get(key)
            if isinstance(completed_response.get("incomplete_details"), dict):
                result['incomplete_details'] = completed_response['incomplete_details']
            if isinstance(completed_response.get('content_filters'), list):
                result['content_filters'] = completed_response['content_filters']
            # The terminal response is authoritative.  Some compatible
            # gateways emit only a prefix through output_text.delta and place
            # the complete structured document in response.completed.  Always
            # retain that final representation; deltas are a fallback only
            # when the terminal event omits output content entirely.
            try:
                completed_response_text = _extract_text(completed_response).strip()
            except ValueError:
                completed_response_text = ""
            # response.completed is terminal by protocol.  Waiting for the
            # peer to close the HTTP connection can add minutes on compatible
            # gateways and cannot produce more authoritative output.
            break

        choices = event.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                index = int(choice.get("index") or 0)
                choice_delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                role = str(choice_delta.get("role") or "").strip()
                if role:
                    chat_roles[index] = role
                content = _extract_content_text(choice_delta.get("content"))
                if content:
                    chat_parts.setdefault(index, []).append(content)
                if choice.get("finish_reason") is not None:
                    chat_finish[index] = choice.get("finish_reason")

        received_chars = sum(len(part) for parts in chat_parts.values() for part in parts) + sum(
            len(part) for part in response_parts
        )
        if received_chars - last_reported_chars >= 4096:
            last_reported_chars = received_chars
            print(f"[stream] received {received_chars} characters", flush=True)

    if completed_response_text:
        result["object"] = result.get("object") or "response"
        result["output_text"] = completed_response_text
        return result
    if stream_error is not None:
        # Some compatible gateways finish emitting a complete JSON document
        # but omit response.completed / [DONE], leaving urllib blocked until
        # its read timeout.  A strict JSON parse proves the buffered Responses
        # delta is self-contained; downstream schema validation remains the
        # authority on its fields.  Never apply this recovery to arbitrary or
        # syntactically partial text.
        buffered_response_text = "".join(response_parts).strip()
        buffered_json: Any = None
        if buffered_response_text:
            with contextlib.suppress(json.JSONDecodeError):
                buffered_json = json.loads(buffered_response_text)
        if isinstance(buffered_json, dict):
            result["object"] = result.get("object") or "response"
            result["output_text"] = buffered_response_text
            result["_shortdrama_stream_recovered_after_error"] = type(
                stream_error
            ).__name__
            print(
                "[stream] terminal event missing after complete JSON; "
                f"accepted buffered response after {type(stream_error).__name__}",
                flush=True,
            )
            return result
        raise stream_error
    if chat_parts:
        result["object"] = result.get("object") or "chat.completion"
        result["choices"] = [
            {
                "index": index,
                "message": {
                    "role": chat_roles.get(index, "assistant"),
                    "content": "".join(parts),
                },
                "finish_reason": chat_finish.get(index),
            }
            for index, parts in sorted(chat_parts.items())
        ]
        return result
    if response_parts:
        result["object"] = result.get("object") or "response"
        result["output_text"] = "".join(response_parts)
        return result
    raise ValueError("Compatible API streaming response contained no output text")


def _read_json_response_with_deadline(
    response: Any,
    *,
    deadline_monotonic: float | None = None,
) -> dict[str, Any]:
    """Read a JSON body without letting a slowly-dribbling peer evade timeout.

    ``urllib`` applies its timeout to individual socket operations rather than
    the whole response.  Image endpoints return multi-megabyte base64 JSON and
    can therefore keep a request alive far past the configured timeout by
    sending occasional bytes.  Read bounded chunks and re-evaluate the same
    wall-clock deadline between chunks.
    """
    if deadline_monotonic is None:
        return json.loads(response.read().decode("utf-8"))
    response_socket = getattr(
        getattr(getattr(response, "fp", None), "raw", None),
        "_sock",
        None,
    )
    chunks: list[bytes] = []
    while True:
        remaining = deadline_monotonic - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Compatible API JSON response exceeded total deadline")
        if response_socket is not None:
            current_timeout = None
            getter = getattr(response_socket, "gettimeout", None)
            if callable(getter):
                with contextlib.suppress(OSError):
                    current_timeout = getter()
            bounded_timeout = max(0.1, remaining)
            if current_timeout not in (None, 0):
                bounded_timeout = min(bounded_timeout, float(current_timeout))
            with contextlib.suppress(OSError):
                response_socket.settimeout(bounded_timeout)
        chunk = response.read(64 * 1024)
        if not chunk:
            break
        chunks.append(chunk)
    return json.loads(b"".join(chunks).decode("utf-8"))


def _configured_endpoint(config: dict[str, Any], capability: str) -> str:
    endpoint = str(config.get("endpoint") or "").strip()
    if not endpoint:
        raise ValueError(f"{capability} requires an explicit compatible API endpoint")
    return endpoint


class CompatibleAPIClient:
    def __init__(self, config: dict[str, Any]) -> None:
        self.api_style = config.get("api_style") or config.get("request_format")
        self.api_key_env = str(config.get("api_key_env", "SHORTDRAMA_PROVIDER_API_KEY"))
        self.timeout_seconds = int(config.get("timeout_seconds", 300))
        self.max_retries = retry_limit(config.get("max_retries"))
        self.rate_limit_sleep_seconds = float(config.get("rate_limit_sleep_seconds", 75))
        self.request_interval_seconds = float(config.get("request_interval_seconds", 0))
        self._last_post_at = 0.0
        self._throttle_lock = threading.Lock()

    def post_json(
        self,
        endpoint: str,
        payload: dict[str, Any],
        *,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        api_key = os.environ.get(self.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"{self.api_key_env} is required")
        anthropic = llm_api_style(self.api_style, endpoint) == "anthropic"
        payload, headers = llm_request(payload, api_key=api_key, anthropic=anthropic)
        last_error: Exception | None = None
        started_at = time.monotonic()
        last_status: int | None = None
        request_timeout_seconds = float(
            self.timeout_seconds if timeout_seconds is None else timeout_seconds
        )
        budget = active_request_budget()
        if budget is not None and not budget.remaining:
            budget.consume()
        max_retries = (min(self.max_retries, budget.remaining - 1)
                       if budget is not None else self.max_retries)
        for attempt in range(max_retries + 1):
            self._wait_for_request_interval()
            if budget is not None:
                budget.consume()
            attempt_started_at = time.monotonic()
            request = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=request_timeout_seconds) as response:
                    data = (
                        _read_compatible_sse_response(
                            response,
                            deadline_monotonic=(
                                attempt_started_at + request_timeout_seconds
                            ),
                        )
                        if payload.get("stream")
                        else _read_json_response_with_deadline(
                            response,
                            deadline_monotonic=(
                                attempt_started_at + request_timeout_seconds
                            ),
                        )
                    )
                    data = llm_response(data, anthropic=anthropic)
                    _raise_if_output_blocked(data)
                    data["_shortdrama_request_metrics"] = {
                        "latency_ms": int((time.monotonic() - started_at) * 1000),
                        "attempts": attempt + 1,
                        "retry_count": attempt,
                        "timeout_seconds": request_timeout_seconds,
                        "endpoint": endpoint,
                        "last_status": getattr(response, "status", None),
                        "last_error_type": type(last_error).__name__ if last_error else "",
                    }
                    return data
            except urllib.error.HTTPError as error:
                body = _read_http_error_body(error)
                last_status = int(error.code)
                last_error = RuntimeError(
                    f"Compatible API HTTP {error.code}: {body[:1200] or error.reason}"
                )
                if error.code not in {429, 500, 502, 503, 504} or attempt >= max_retries:
                    if budget is not None or (attempt >= max_retries and max_retries):
                        raise RetryExhaustedError(last_error, attempts=budget.used if budget else attempt + 1) from error
                    raise last_error from error
                delay = self.rate_limit_sleep_seconds if error.code == 429 else float(2**attempt)
                _sleep_with_progress(
                    delay,
                    f"[retry] Compatible API HTTP {error.code}; attempt {attempt + 1}/{max_retries}; body={body[:300]}",
                )
            except urllib.error.URLError as error:
                last_error = error
                if attempt >= max_retries:
                    if budget is not None or max_retries:
                        raise RetryExhaustedError(error, attempts=budget.used if budget else attempt + 1) from error
                    raise
                _sleep_with_progress(
                    float(2**attempt),
                    f"[retry] Compatible API URL error; attempt {attempt + 1}/{max_retries}",
                )
            except (
                http.client.IncompleteRead,
                http.client.RemoteDisconnected,
                ConnectionResetError,
                TimeoutError,
                OSError,
            ) as error:
                last_error = error
                if attempt >= max_retries:
                    if budget is not None or max_retries:
                        raise RetryExhaustedError(error, attempts=budget.used if budget else attempt + 1) from error
                    raise
                _sleep_with_progress(
                    float(2**attempt),
                    f"[retry] Compatible API connection closed; attempt {attempt + 1}/{max_retries}: {error}",
                )
        raise RuntimeError(
            "Compatible API request failed after retries: "
            f"{last_error}; attempts={max_retries + 1}; last_status={last_status}; "
            f"latency_ms={int((time.monotonic() - started_at) * 1000)}"
        )

    def post_multipart(
        self,
        endpoint: str,
        fields: dict[str, Any],
        files: list[tuple[str, Path]],
    ) -> dict[str, Any]:
        api_key = os.environ.get(self.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"{self.api_key_env} is required")
        body, content_type = _encode_multipart_form(fields, files)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": content_type,
        }
        last_error: Exception | None = None
        started_at = time.monotonic()
        last_status: int | None = None
        for attempt in range(self.max_retries + 1):
            self._wait_for_request_interval()
            attempt_started_at = time.monotonic()
            request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    data = _read_json_response_with_deadline(
                        response,
                        deadline_monotonic=(
                            attempt_started_at + float(self.timeout_seconds)
                        ),
                    )
                    data["_shortdrama_request_metrics"] = {
                        "latency_ms": int((time.monotonic() - started_at) * 1000),
                        "attempts": attempt + 1,
                        "retry_count": attempt,
                        "timeout_seconds": self.timeout_seconds,
                        "endpoint": endpoint,
                        "last_status": getattr(response, "status", None),
                        "last_error_type": type(last_error).__name__ if last_error else "",
                    }
                    return data
            except urllib.error.HTTPError as error:
                response_body = _read_http_error_body(error)
                last_status = int(error.code)
                last_error = RuntimeError(
                    f"Compatible API HTTP {error.code}: {response_body[:1200] or error.reason}"
                )
                if error.code not in {429, 500, 502, 503, 504} or attempt >= self.max_retries:
                    if attempt >= self.max_retries and self.max_retries:
                        raise RetryExhaustedError(last_error, attempts=attempt + 1) from error
                    raise last_error from error
                delay = self.rate_limit_sleep_seconds if error.code == 429 else float(2**attempt)
                _sleep_with_progress(
                    delay,
                    f"[retry] Compatible API HTTP {error.code}; attempt {attempt + 1}/{self.max_retries}; body={response_body[:300]}",
                )
            except (
                urllib.error.URLError,
                http.client.IncompleteRead,
                http.client.RemoteDisconnected,
                ConnectionResetError,
                TimeoutError,
                OSError,
            ) as error:
                last_error = error
                if attempt >= self.max_retries:
                    if self.max_retries:
                        raise RetryExhaustedError(error, attempts=attempt + 1) from error
                    raise
                _sleep_with_progress(
                    float(2**attempt),
                    f"[retry] Compatible API multipart connection error; attempt {attempt + 1}/{self.max_retries}: {error}",
                )
        raise RuntimeError(
            "Compatible API multipart request failed after retries: "
            f"{last_error}; attempts={self.max_retries + 1}; last_status={last_status}"
        )

    def _wait_for_request_interval(self) -> None:
        if self.request_interval_seconds <= 0 or self._last_post_at <= 0:
            with self._throttle_lock:
                if self._last_post_at <= 0:
                    self._last_post_at = time.monotonic()
            return
        with self._throttle_lock:
            elapsed = time.monotonic() - self._last_post_at
            remaining = self.request_interval_seconds - elapsed
            if remaining > 0:
                _sleep_with_progress(
                    remaining,
                    f"[rate-limit] spacing Compatible API requests by {self.request_interval_seconds:.0f}s",
                )
            self._last_post_at = time.monotonic()

    def get_json(self, endpoint: str, *, timeout_seconds: float | None = None) -> dict[str, Any]:
        api_key = os.environ.get(self.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"{self.api_key_env} is required")
        request = urllib.request.Request(
            endpoint,
            headers={"Authorization": f"Bearer {api_key}"},
            method="GET",
        )
        timeout = float(timeout_seconds or self.timeout_seconds)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))


def _extract_text(data: dict[str, Any]) -> str:
    _raise_if_output_blocked(data)
    if data.get("output_text"):
        return str(data["output_text"])
    if isinstance(data.get("text"), str):
        return str(data["text"])
    if isinstance(data.get("choices"), list):
        refused: list[str] = []
        for choice in data["choices"]:
            if not isinstance(choice, dict):
                continue
            choice_text = _extract_content_text(choice.get("text"))
            if choice_text:
                return choice_text
            choice_content = _extract_content_text(choice.get("content"))
            if choice_content:
                return choice_content
            message = choice.get("message")
            if isinstance(message, dict):
                content_text = _extract_content_text(message.get("content"))
                if content_text:
                    return content_text
                refusal = _extract_content_text(message.get("refusal"))
                if refusal:
                    refused.append(refusal)
            delta = choice.get("delta")
            if isinstance(delta, dict):
                delta_text = _extract_content_text(delta.get("content"))
                if delta_text:
                    return delta_text
        if refused:
            raise ValueError(f"Compatible API planner response refused: {refused[0][:500]}")
    parts: list[str] = []
    for item in data.get("output", []):
        if isinstance(item, dict):
            item_text = _extract_content_text(item.get("content"))
            if item_text:
                parts.append(item_text)
            elif item.get("text"):
                parts.append(str(item["text"]))
    if parts:
        return "\n".join(parts)
    raise ValueError(f"could not extract text from Compatible API response: {_response_summary(data)}")


def _read_http_error_body(error: urllib.error.HTTPError) -> str:
    try:
        return error.read().decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def _extract_content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("text", "value", "output_text", "content", "json"):
            text = _extract_content_text(value.get(key))
            if text:
                return text
        return ""
    if isinstance(value, list):
        parts = [_extract_content_text(item) for item in value]
        return "\n".join(part for part in parts if part)
    return ""


def _response_summary(data: dict[str, Any]) -> str:
    summary: dict[str, Any] = {"keys": list(data.keys())}
    for key in ("id", "model", "object", "status", "finish_reason"):
        if key in data:
            summary[key] = data[key]
    if isinstance(data.get("usage"), dict):
        summary["usage"] = data["usage"]
    if isinstance(data.get("output"), list):
        summary["output_types"] = [
            item.get("type") if isinstance(item, dict) else type(item).__name__
            for item in data["output"][:5]
        ]
    if isinstance(data.get("choices"), list):
        summary["choices"] = len(data["choices"])
        choice_details = []
        for choice in data["choices"][:3]:
            if not isinstance(choice, dict):
                choice_details.append({"type": type(choice).__name__})
                continue
            detail: dict[str, Any] = {
                "keys": list(choice.keys()),
            }
            if "finish_reason" in choice:
                detail["finish_reason"] = choice.get("finish_reason")
            message = choice.get("message")
            if isinstance(message, dict):
                detail["message_keys"] = list(message.keys())
                content = message.get("content")
                detail["message_content_type"] = type(content).__name__
                if isinstance(content, str):
                    detail["message_content_length"] = len(content)
                if message.get("refusal"):
                    detail["refusal"] = str(message.get("refusal"))[:200]
            if isinstance(choice.get("text"), str):
                detail["text_length"] = len(str(choice.get("text")))
            choice_details.append(detail)
        summary["choice_details"] = choice_details
    if isinstance(data.get("error"), dict):
        error = data["error"]
        summary["error"] = {
            key: error.get(key)
            for key in ("type", "code", "message")
            if key in error
        }
    return json.dumps(summary, ensure_ascii=False)


def _sleep_with_progress(seconds: float, message: str) -> None:
    remaining = max(0.0, seconds)
    print(f"{message}; sleeping {remaining:.0f}s", flush=True)
    while remaining > 0:
        step = min(15.0, remaining)
        time.sleep(step)
        remaining -= step
        if remaining > 0:
            print(f"[retry] waiting {remaining:.0f}s more", flush=True)
