"""Compatible image, speech, and video API providers and media serialization."""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from pathlib import Path
from shortdrama_pipeline.core.io_utils import ensure_dir, write_base64, write_json, write_text
from shortdrama_pipeline.core.usage import api_usage_from_response
from shortdrama_pipeline.core.prompt_text import normalize_prompt_punctuation
from shortdrama_pipeline.core.retry_policy import retry_limit
from shortdrama_pipeline.planning.context import normalize_aspect_ratio
from shortdrama_pipeline.providers.base import AssetResult, I2VProvider, ImageProvider, TTSProvider
from typing import Any
from .transport import (
    CompatibleAPIClient,
    _configured_endpoint,
    _read_http_error_body,
    _response_summary,
    _sleep_with_progress,
)


class CompatibleSpeechTTSProvider(TTSProvider):
    provider_name = "compatible_speech_tts"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.endpoint = _configured_endpoint(config, "speech synthesis")
        self.api_key_env = str(config.get("api_key_env", "SHORTDRAMA_PROVIDER_API_KEY"))
        self.model = str(config.get("model", "openai/openai/gpt-4o-mini-tts"))
        self.default_voice = str(config.get("voice", "coral")).strip() or "coral"
        self.voice_map = {str(key): str(value) for key, value in dict(config.get("voice_map", {})).items()}
        self.instructions = str(config.get("instructions", "")).strip()
        self.response_format = str(config.get("response_format", "")).strip()
        self.speed = config.get("speed")
        self.timeout_seconds = int(config.get("timeout_seconds", 120))
        self.max_retries = retry_limit(config.get("max_retries"))
        self.retry_sleep_seconds = float(config.get("retry_sleep_seconds", 2))

    def synthesize(
        self,
        text: str,
        output_path: Path,
        *,
        speaker: str,
        voice: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        ensure_dir(output_path.parent)
        chosen_voice = self._choose_voice(speaker=speaker, voice_hint=voice)
        payload: dict[str, Any] = {
            "model": self.model,
            "input": text,
            "voice": chosen_voice,
        }
        if self.instructions:
            payload["instructions"] = self.instructions
        if self.response_format:
            payload["response_format"] = self.response_format
        if self.speed is not None:
            payload["speed"] = self.speed

        response_json, response_metadata = self._post_speech(payload, output_path)
        result_metadata: dict[str, Any] = {
            "speaker": speaker,
            "voice": chosen_voice,
            "text": text,
            "model": self.model,
            "endpoint": self.endpoint,
            **response_metadata,
            **(metadata or {}),
        }
        if response_json:
            result_metadata["response"] = response_json
            api_usage = api_usage_from_response(
                response_json,
                stage="tts",
                provider=self.provider_name,
                model=str(response_json.get("model") or self.model),
                metadata=metadata,
            )
            if api_usage:
                result_metadata["api_usage"] = api_usage
        return AssetResult(output_path, self.provider_name, "audio", result_metadata)

    def _post_speech(self, payload: dict[str, Any], output_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        api_key = os.environ.get(self.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"{self.api_key_env} is required")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        body = json.dumps(payload).encode("utf-8")
        started_at = time.monotonic()
        last_status: int | None = None
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    raw = response.read()
                    content_type = str(response.headers.get("Content-Type", "") or "")
                    status = getattr(response, "status", None)
                    metadata = {
                        "content_type": content_type,
                        "bytes": len(raw),
                        "status": status,
                        "latency_ms": int((time.monotonic() - started_at) * 1000),
                        "attempts": attempt + 1,
                        "retry_count": attempt,
                    }
                    if "json" in content_type.lower():
                        response_json = json.loads(raw.decode("utf-8"))
                        source = write_media_response(response_json, output_path, media_type="audio")
                        metadata["response_source"] = source
                        return response_json, metadata
                    output_path.write_bytes(raw)
                    metadata["response_source"] = "binary"
                    return {}, metadata
            except urllib.error.HTTPError as error:
                body_text = _read_http_error_body(error)
                last_status = int(error.code)
                last_error = RuntimeError(f"Compatible API speech HTTP {error.code}: {body_text[:1200] or error.reason}")
                if error.code not in {429, 500, 502, 503, 504} or attempt >= self.max_retries:
                    raise last_error from error
                _sleep_with_progress(
                    self.retry_sleep_seconds * (attempt + 1),
                    f"[retry] Compatible API speech HTTP {error.code}; attempt {attempt + 1}/{self.max_retries}",
                )
            except urllib.error.URLError as error:
                last_error = error
                if attempt >= self.max_retries:
                    raise
                _sleep_with_progress(
                    self.retry_sleep_seconds * (attempt + 1),
                    f"[retry] Compatible API speech URL error; attempt {attempt + 1}/{self.max_retries}",
                )
        raise RuntimeError(
            "Compatible API speech request failed after retries: "
            f"{last_error}; attempts={self.max_retries + 1}; last_status={last_status}; "
            f"latency_ms={int((time.monotonic() - started_at) * 1000)}"
        )

    def _choose_voice(self, *, speaker: str, voice_hint: str) -> str:
        voice_hint = str(voice_hint or "").strip()
        speaker = str(speaker or "").strip()
        mapped = self.voice_map.get(voice_hint) or self.voice_map.get(speaker)
        if mapped:
            return self._normalize_voice(mapped)
        if voice_hint and _is_openai_tts_voice(voice_hint):
            return voice_hint.lower()
        return self._normalize_voice(self.default_voice)

    def _normalize_voice(self, value: str) -> str:
        value = str(value or "").strip().lower()
        if _is_openai_tts_voice(value):
            return value
        return "coral"


class CompatibleImageProvider(ImageProvider):
    provider_name = "openai_compatible_image"

    def __init__(self, config: dict[str, Any]) -> None:
        self.endpoint = _configured_endpoint(config, "image generation")
        self.reference_endpoint = str(
            config.get("reference_endpoint") or _image_edits_endpoint(self.endpoint)
        )
        self.max_reference_images = max(1, min(8, int(config.get("max_reference_images", 5))))
        self.model = _normalize_compatible_image_model(config.get("model", "openai/openai/gpt-image-2"))
        self.size = str(config.get("size", "1024x1024"))
        self.n = int(config.get("n", 1))
        self.quality = str(config.get("quality") or "").strip()
        self.background = str(config.get("background") or "").strip()
        self.output_format = str(config.get("output_format") or "").strip()
        self.client = CompatibleAPIClient(config)

    def generate(
        self,
        prompt: str,
        output_path: Path,
        *,
        aspect_ratio: str,
        negative_prompt: str = "",
        reference_images: list[Path] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        is_storyboard = _is_storyboard_image(metadata)
        is_edit = bool((metadata or {}).get("local_edit_base_path"))
        if is_storyboard:
            contract = (metadata or {}).get("generation_contract") or {}
            required = contract.get("required_reference_ids") or []
            if len(required) > self.max_reference_images:
                raise ValueError(
                    f"Storyboard requires {len(required)} identity/scene references, but "
                    f"max_reference_images={self.max_reference_images}; increase the configured "
                    "limit or revise the framing, rather than silently dropping a character"
                )
        usable_references = [
            path
            for path in (reference_images or [])
            if _is_usable_reference_image_path(path)
        ][: self.max_reference_images]
        self.validate_edit_reference(usable_references, metadata)
        final_prompt = prompt
        authored = bool((metadata or {}).get('image_prompt_authored'))
        if not authored and not is_storyboard and not is_edit:
            final_prompt = "\n".join([final_prompt, _composition_requirement(aspect_ratio)])
        if not authored and usable_references and not is_storyboard and not is_edit:
            final_prompt += "\n" + _reference_handling_instruction(metadata)
        negative_text = "" if authored or is_storyboard else _chinese_prompt_fragment(negative_prompt)
        if negative_text:
            final_prompt += f"\n避免：{negative_text}"
        if not is_storyboard:
            final_prompt = normalize_prompt_punctuation(final_prompt)
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": final_prompt,
            "n": self.n,
            "size": self._size(aspect_ratio),
        }
        if self.quality:
            payload["quality"] = self.quality
        if self.background:
            payload["background"] = self.background
        if self.output_format:
            payload["output_format"] = self.output_format
        if usable_references:
            response = self.client.post_multipart(
                self.reference_endpoint,
                payload,
                [("image[]", path) for path in usable_references],
            )
            request_transport = "multipart_image_edits"
        else:
            response = self.client.post_json(self.endpoint, payload)
            request_transport = "json_image_generation"
        source = write_media_response(response, output_path, media_type="image")
        write_text(output_path.with_suffix(output_path.suffix + ".prompt.txt"), final_prompt)
        metadata = metadata or {}
        api_usage = api_usage_from_response(
            response,
            stage=_usage_stage(metadata, "image"),
            provider=self.provider_name,
            model=self.model,
            metadata=metadata,
        )
        result_metadata = {
            "model": self.model,
            "size": self._size(aspect_ratio),
            "source": source,
            "reference_images": [str(path) for path in usable_references],
            "reference_images_sent": len(usable_references),
            "request_transport": request_transport,
            "request_endpoint": self.reference_endpoint if usable_references else self.endpoint,
            **metadata,
        }
        if api_usage:
            result_metadata["api_usage"] = api_usage
        return AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="image",
            metadata=result_metadata,
        )

    def _size(self, aspect_ratio: str) -> str:
        aspect_ratio = normalize_aspect_ratio(aspect_ratio)
        if aspect_ratio == "16:9":
            return "1792x1024"
        if aspect_ratio == "9:16":
            return "1024x1792"
        if aspect_ratio == "4:3":
            return "1536x1024"
        if aspect_ratio == "3:4":
            return "1024x1536"
        if aspect_ratio == "1:1":
            return "1024x1024"
        return self.size


def _image_edits_endpoint(generation_endpoint: str) -> str:
    endpoint = str(generation_endpoint or "").rstrip("/")
    if endpoint.endswith("/images/generations"):
        return endpoint[: -len("/images/generations")] + "/images/edits"
    if endpoint.endswith("/generations"):
        return endpoint[: -len("/generations")] + "/edits"
    return endpoint + "/edits"


def _normalize_compatible_image_model(model: Any) -> str:
    value = str(model or "").strip()
    if not value:
        return "openai/openai/gpt-image-2"
    normalized = value.lower().replace("_", "-")
    aliases = {
        "gptimage2",
        "gpt-image2",
        "gpt-image-2",
        "openai/gpt-image-2",
        "azure/openai/gpt-image-2",
    }
    if normalized in aliases:
        return "openai/openai/gpt-image-2"
    return value


class CompatibleChatImageProvider(ImageProvider):
    provider_name = "compatible_chat_image"

    def __init__(self, config: dict[str, Any]) -> None:
        self.endpoint = _configured_endpoint(config, "chat image generation")
        self.model = str(config.get("model", "gcp/google/gemini-3-pro-image-preview"))
        self.temperature = float(config.get("temperature", 0.7))
        self.max_tokens = int(config.get("max_tokens", 1024))
        self.client = CompatibleAPIClient(config)

    def generate(
        self,
        prompt: str,
        output_path: Path,
        *,
        aspect_ratio: str,
        negative_prompt: str = "",
        reference_images: list[Path] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        usable_references = [
            path for path in (reference_images or []) if _is_usable_reference_image_path(path)
        ]
        self.validate_edit_reference(usable_references, metadata)
        final_prompt, content = _chat_image_prompt_and_content(
            prompt,
            aspect_ratio=aspect_ratio,
            negative_prompt=negative_prompt,
            reference_images=usable_references,
            metadata=metadata,
        )
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        try:
            response = self.client.post_json(self.endpoint, payload)
        except RuntimeError as error:
            if (usable_references and not (metadata or {}).get("local_edit_base_path")
                    and _is_invalid_image_reference_error(error)):
                print(
                    "[image] Compatible API rejected a reference image; retrying once without references",
                    flush=True,
                )
                usable_references = []
                final_prompt, content = _chat_image_prompt_and_content(
                    prompt,
                    aspect_ratio=aspect_ratio,
                    negative_prompt=negative_prompt,
                    reference_images=usable_references,
                    fallback_note=True,
                    metadata=metadata,
                )
                payload["messages"] = [{"role": "user", "content": content}]
                response = self.client.post_json(self.endpoint, payload)
            else:
                raise
        source = write_media_response(response, output_path, media_type="image")
        write_text(output_path.with_suffix(output_path.suffix + ".prompt.txt"), final_prompt)
        metadata = metadata or {}
        api_usage = api_usage_from_response(
            response,
            stage=_usage_stage(metadata, "image"),
            provider=self.provider_name,
            model=self.model,
            metadata=metadata,
        )
        result_metadata = {
            "model": self.model,
            "source": source,
            "reference_images": [str(path) for path in usable_references],
            **metadata,
        }
        if api_usage:
            result_metadata["api_usage"] = api_usage
        return AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="image",
            metadata=result_metadata,
        )


class CompatibleVideoProvider(I2VProvider):
    provider_name = "compatible_video"

    def __init__(self, config: dict[str, Any]) -> None:
        self.endpoint = _configured_endpoint(config, "video generation")
        self.model = str(config.get("model", "gcp/google/veo-3.1-generate-001"))
        self.default_seconds = int(config.get("seconds", 8))
        self.fixed_seconds = bool(config.get("fixed_seconds", False))
        self.size = str(config.get("size", "")).strip()
        self.input_reference_field = str(config.get("input_reference_field", "input_reference")).strip()
        self.input_reference_transport = str(
            config.get("input_reference_transport", "multipart")
        ).strip().lower()
        self.require_input_image = bool(config.get("require_input_image", True))
        self.subtitle_mode = str(config.get("subtitle_mode", "none")).strip().lower()
        self.subtitle_config = dict(config)
        self.prompt_suffix = str(config.get("prompt_suffix", "")).strip()
        self.poll_interval_seconds = float(config.get("poll_interval_seconds", 5))
        self.max_polls = int(config.get("max_polls", 120))
        self.submit_timeout_seconds = float(config.get("submit_timeout_seconds", 120))
        self.submit_max_retries = retry_limit(config.get("submit_max_retries"))
        self.poll_timeout_seconds = float(config.get("poll_timeout_seconds", 1200))
        self.status_request_timeout_seconds = float(config.get("status_request_timeout_seconds", 30))
        self.max_content_polls = int(config.get("max_content_polls", 24))
        self.status_endpoint_template = str(config.get("status_endpoint_template", ""))
        self.content_endpoint_template = str(config.get("content_endpoint_template", ""))
        self.client = CompatibleAPIClient(config)

    def generate(
        self,
        image_path: Path,
        output_path: Path,
        *,
        prompt: str,
        duration_seconds: float,
        audio_paths: list[Path] | None = None,
        reference_images: list[Path] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        if self.require_input_image and not image_path.is_file():
            raise FileNotFoundError(f"Veo input reference image does not exist: {image_path}")
        seconds = _veo_seconds(self.default_seconds if self.fixed_seconds else duration_seconds or self.default_seconds)
        final_prompt = prompt.strip()
        if self.prompt_suffix:
            final_prompt = f"{final_prompt}\n\n{self.prompt_suffix}".strip()
        payload = {
            "model": self.model,
            "prompt": final_prompt,
            "seconds": str(seconds),
        }
        if self.size:
            payload["size"] = self.size
        input_reference_sent = image_path.is_file() and bool(self.input_reference_field)
        if input_reference_sent and self.input_reference_transport == "multipart":
            response = self._post_multipart_video(payload, image_path)
        else:
            if input_reference_sent:
                payload[self.input_reference_field] = _image_data_url(image_path)
            response = self.client.post_json(self.endpoint, payload)
        job_path = output_path.with_suffix(output_path.suffix + ".job.json")
        write_json(job_path, _veo_job_record(response, state="submitted"))
        task_id = response.get("id") or response.get("task_id") or response.get("job_id")
        print(f"[veo] submitted job {task_id or 'without-id'} for {output_path.name}", flush=True)
        final_response = self._poll_if_needed(response)
        write_json(job_path, _veo_job_record(final_response, state="completed"))
        source = self._write_video_result(final_response, output_path)
        metadata = metadata or {}
        subtitle_cues = metadata.get("subtitle_cues")
        if self.subtitle_mode == "burn" and isinstance(subtitle_cues, list) and subtitle_cues:
            from shortdrama_pipeline.providers.local import burn_subtitle_cues

            burn_subtitle_cues(output_path, subtitle_cues, config=self.subtitle_config)
        api_usage = api_usage_from_response(
            final_response,
            stage="i2v",
            provider=self.provider_name,
            model=self.model,
            metadata=metadata,
        )
        result_metadata = {
            "model": self.model,
            "seconds": seconds,
            "source": source,
            "image_path": str(image_path),
            "input_reference_sent": input_reference_sent,
            "size": self.size,
            "audio_paths": [str(path) for path in audio_paths or []],
            "reference_images": [str(path) for path in reference_images or []],
            **metadata,
        }
        if api_usage:
            result_metadata["api_usage"] = api_usage
        return AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="video",
            metadata=result_metadata,
        )

    def _post_multipart_video(self, payload: dict[str, Any], image_path: Path) -> dict[str, Any]:
        try:
            from openai import OpenAI
        except ImportError as error:
            raise RuntimeError(
                "The OpenAI Python SDK is required for multipart Veo input_reference uploads"
            ) from error
        api_key = os.environ.get(self.client.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"{self.client.api_key_env} is required")
        base_url = f"{self.endpoint.rstrip('/').removesuffix('/videos').rstrip('/')}/"
        sdk = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=self.submit_timeout_seconds,
            max_retries=self.submit_max_retries,
        )
        mime_by_suffix = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
        }
        input_reference = (
            image_path.name,
            image_path.read_bytes(),
            mime_by_suffix.get(image_path.suffix.lower(), "application/octet-stream"),
        )
        try:
            video = sdk.videos.create(
                model=str(payload["model"]),
                prompt=str(payload["prompt"]),
                seconds=str(payload["seconds"]),
                size=str(payload["size"]) if payload.get("size") else None,
                input_reference=input_reference,
            )
        except Exception as error:
            raise RuntimeError(
                "Veo job submission failed before a job id was returned: "
                f"endpoint={self.endpoint}, timeout_seconds={self.submit_timeout_seconds:g}, "
                f"retries={self.submit_max_retries}, error={error}"
            ) from error
        if hasattr(video, "model_dump"):
            return video.model_dump(exclude_none=True)
        return dict(video)

    def _poll_if_needed(self, response: dict[str, Any]) -> dict[str, Any]:
        status_url = response.get("status_url") or response.get("statusUrl")
        task_id = response.get("id") or response.get("task_id") or response.get("job_id")
        if not status_url and task_id and self.status_endpoint_template:
            status_url = self.status_endpoint_template.format(id=task_id)
        elif not status_url and task_id:
            status_url = f"{self.endpoint.rstrip('/')}/{urllib.parse.quote(str(task_id), safe='')}"
        if not status_url:
            return response
        deadline = time.monotonic() + max(1.0, self.poll_timeout_seconds)
        previous_status = ""
        for poll_index in range(self.max_polls):
            if time.monotonic() >= deadline:
                break
            try:
                detail = self.client.get_json(
                    str(status_url),
                    timeout_seconds=self.status_request_timeout_seconds,
                )
            except (TimeoutError, urllib.error.URLError, OSError) as error:
                print(
                    f"[veo] status request {poll_index + 1}/{self.max_polls} failed: {error}",
                    flush=True,
                )
                time.sleep(self.poll_interval_seconds)
                continue
            status = str(detail.get("status", "")).lower()
            if status != previous_status:
                print(f"[veo] job {task_id or 'unknown'} status={status or 'unknown'}", flush=True)
                previous_status = status
            if status in {"succeeded", "completed", "done", "success"}:
                return detail
            if status in {"failed", "error", "cancelled", "canceled"}:
                raise RuntimeError(f"Veo video job failed: {detail}")
            time.sleep(self.poll_interval_seconds)
        raise TimeoutError(
            "Veo video job did not finish before its polling limit: "
            f"job_id={task_id or 'unknown'}, max_polls={self.max_polls}, "
            f"poll_timeout_seconds={self.poll_timeout_seconds:g}"
        )

    def _write_video_result(self, response: dict[str, Any], output_path: Path) -> str:
        task_id = response.get("id")
        if task_id:
            content_url = ""
            if self.content_endpoint_template:
                content_url = self.content_endpoint_template.format(id=urllib.parse.quote(str(task_id), safe=""))
            else:
                content_url = (
                    f"{self.endpoint.rstrip('/').removesuffix('/videos').rstrip('/')}"
                    f"/v1/videos/{urllib.parse.quote(str(task_id), safe='')}/content"
                )
            api_key = os.environ.get(self.client.api_key_env, "")
            for content_poll in range(max(1, self.max_content_polls)):
                try:
                    request = urllib.request.Request(
                        content_url,
                        headers={"Authorization": f"Bearer {api_key}"},
                        method="GET",
                    )
                    with urllib.request.urlopen(request, timeout=600) as remote:
                        body = remote.read()
                    if _looks_like_video_bytes(body):
                        ensure_dir(output_path.parent)
                        output_path.write_bytes(body)
                        return "content"
                    if content_poll + 1 < self.max_content_polls:
                        time.sleep(self.poll_interval_seconds)
                        continue
                    preview = body[:300].decode("utf-8", errors="replace")
                    raise RuntimeError(
                        "Veo content endpoint did not return video bytes after "
                        f"{self.max_content_polls} polls: {preview}"
                    )
                except urllib.error.HTTPError as error:
                    if content_poll + 1 >= self.max_content_polls:
                        raise RuntimeError(
                            "Veo content endpoint did not return downloadable video media "
                            f"after {self.max_content_polls} polls"
                        ) from error
                    time.sleep(self.poll_interval_seconds)
        raise RuntimeError(f"Veo response did not include a downloadable video id: {response}")


def _looks_like_video_bytes(body: bytes) -> bool:
    if len(body) < 1024:
        return False
    return b"ftyp" in body[:32] or body.startswith(b"\x1aE\xdf\xa3")


def _veo_job_record(response: dict[str, Any], *, state: str) -> dict[str, Any]:
    record: dict[str, Any] = {"state": state}
    for key in (
        "id",
        "task_id",
        "job_id",
        "status",
        "status_url",
        "statusUrl",
        "model",
        "created_at",
        "completed_at",
        "error",
    ):
        value = response.get(key)
        if value not in (None, "", [], {}):
            record[key] = value
    return record


def write_media_response(response: dict[str, Any], output_path: Path, *, media_type: str) -> str:
    ensure_dir(output_path.parent)
    candidates = _response_candidates(response)
    for item in candidates:
        if not isinstance(item, dict):
            continue
        image_url = item.get("image_url")
        if isinstance(image_url, dict):
            value = image_url.get("url")
            if isinstance(value, str) and value:
                source = _write_url_or_data_url(value, output_path)
                if source:
                    return f"image_url.{source}"
        for key in ("b64_json", f"{media_type}_b64", f"b64_{media_type}", "data"):
            value = item.get(key)
            if isinstance(value, str) and value:
                write_base64(output_path, value)
                return key
        for key in ("url", "file_url", "video_url", "uri", "download_url"):
            value = item.get(key)
            if isinstance(value, str) and value:
                source = _write_url_or_data_url(value, output_path)
                if source:
                    return key if source == "url" else f"{key}.{source}"
    if response.get("url") or response.get("file_url"):
        url = str(response.get("url") or response.get("file_url"))
        with urllib.request.urlopen(url, timeout=600) as remote:
            output_path.write_bytes(remote.read())
        return "url"
    write_json(output_path.with_suffix(output_path.suffix + ".response.json"), response)
    if media_type == "image":
        raise RuntimeError(f"Compatible API response did not contain image media: {_response_summary(response)}")
    output_path.write_text(json.dumps(response, ensure_ascii=False, indent=2), encoding="utf-8")
    return "json"


def _usage_stage(metadata: dict[str, Any], fallback: str) -> str:
    kind = str(metadata.get("kind") or "").strip()
    if kind:
        return kind
    if metadata.get("shot_id"):
        return "shot"
    return fallback


def _is_openai_tts_voice(value: str) -> bool:
    return str(value or "").strip().lower() in {
        "alloy",
        "ash",
        "ballad",
        "coral",
        "echo",
        "fable",
        "nova",
        "onyx",
        "sage",
        "shimmer",
        "verse",
        "marin",
        "cedar",
    }


def _reference_label_from_path(path: Path) -> str:
    parent = path.parent.name.lower()
    if parent == "subjects":
        kind = "subject"
    elif parent == "props":
        kind = "prop"
    elif parent == "scenes":
        kind = "scene"
    else:
        kind = parent or "reference"
    return f"kind={kind}; id={path.stem}; file={path.name}"


def _reference_handling_instruction(metadata: dict[str, Any] | None) -> str:
    if (metadata or {}).get('scene_single_view_repair'):
        return '附图只参考同一空间和画风；仅画指定机位的一张连续场景，不复制四格排版或其他视角。'
    if (metadata or {}).get('scene_view_reconstruction'):
        return '以附图已完成格确定空间和画风，补齐指定留白格；输出完整四格，不保留白格或重排视角。'
    if (metadata or {}).get("local_edit_base_path"):
        return "以提示词指定的待修改图为底图，只改本次错误；保留要求的设定图布局和其余正确内容。"
    if (metadata or {}).get('scene_anchor_reference'):
        return '最后一张附图只参考空间结构与陈设，不参考其画法；前面的图按原定用途参考。画法按原要求与画法样本，输出完整四格，不复制空间参考的机位、文字或排版。'
    if (metadata or {}).get("style_reference_only"):
        if (metadata or {}).get('reference_layout_example'):
            return '附图只作画法和六格视角排布示例，不复制其中物件；各格仍按本次物件的正前、正后、左右、上下方向绘制。'
        return "附图仅参考线条、着色和材质画法，不复制其中人物、物体或构图；只画本次要求的资产与设定图布局。"
    if _is_asset_reference_view(metadata):
        return (
            "参考图处理：附加的正面参考图只用于保持同一主体/物体的身份、轮廓、材质、颜色、比例和独特标记。"
            "输出应是干净的独立棚拍参考图，背景纯白或极浅灰；不要生成剧情场景、环境、拼贴、标签、字幕、边框或多格布局。"
        )
    if str((metadata or {}).get("kind") or "").strip().lower() in {"subject", "prop", "scene"}:
        return "参考图只用于指定的身份、外观或画风；输出布局按本次要求，可以是多视图设定图。"
    return (
        "参考图处理：附加图片只作为身份、地点或物体来源。"
        "请生成新的单张完成图；不要复制参考设定表的网格、白底、标签、字幕、边框或多视角布局。"
    )


def _is_storyboard_image(metadata: dict[str, Any] | None) -> bool:
    if not isinstance(metadata, dict):
        return False
    kind = str(metadata.get("kind") or "").strip().lower()
    return kind in {"storyboard", "storyboards", "shot"} or bool(metadata.get("shot_id"))


def _is_asset_reference_view(metadata: dict[str, Any] | None) -> bool:
    if not isinstance(metadata, dict):
        return False
    return (
        str(metadata.get("kind") or "").strip().lower() in {"reference_view", "subject_view", "prop_view"}
        and str(metadata.get("asset_kind") or "").strip().lower() in {"subject", "prop"}
    )


def _chat_image_prompt_and_content(
    prompt: str,
    *,
    aspect_ratio: str,
    negative_prompt: str,
    reference_images: list[Path],
    fallback_note: bool = False,
    metadata: dict[str, Any] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    is_storyboard = _is_storyboard_image(metadata)
    is_edit = bool((metadata or {}).get("local_edit_base_path"))
    final_prompt = prompt
    authored = bool((metadata or {}).get('image_prompt_authored'))
    if not authored and not is_storyboard and not is_edit:
        final_prompt = "\n".join([final_prompt, _composition_requirement(aspect_ratio)])
    if not authored and reference_images and not is_storyboard and not is_edit:
        final_prompt += "\n" + _reference_handling_instruction(metadata)
    elif fallback_note and not authored:
        final_prompt += (
            "\n参考图回退：上游图像服务拒绝了一张或多张参考图；请依靠文字中的 kind/id 描述，仍然生成单张完成图。"
        )
    negative_text = "" if authored or is_storyboard else _chinese_prompt_fragment(negative_prompt)
    if negative_text:
        final_prompt += f"\n避免：{negative_text}"
    if not is_storyboard:
        final_prompt = normalize_prompt_punctuation(final_prompt)

    content: list[dict[str, Any]] = []
    asset_or_edit = not is_storyboard and bool(
        (metadata or {}).get("asset_generation_contract") or (metadata or {}).get("local_edit_base_path"))
    if reference_images:
        if asset_or_edit:
            reference_intro = "以下图片按上传顺序编号，待修改图和其他参考图的用途以本次提示词为准。"
        elif _is_asset_reference_view(metadata):
            reference_intro = (
                "下面附加了一张正面参考图。只用它保持同一主体/物体身份，并生成要求的干净棚拍视角图。"
            )
        else:
            reference_intro = (
                "下面附加了参考图。每个标签都是绑定元数据；每张图只能用于最终 prompt 中对应的 kind/id。"
            )
        content.append(
            {
                "type": "text",
                "text": reference_intro,
            }
        )
    for index, path in enumerate(reference_images, start=1):
        content.extend(
            [
                {
                    "type": "text",
                    "text": (
                        f"参考图 {index}，用途按本次提示词。" if asset_or_edit else
                        f"参考图 {index}：{_reference_label_from_path(path)}。"
                        "这张图只能用于 prompt 绑定中对应的 kind/id。"
                    ),
                },
                {
                    "type": "image_url",
                    "image_url": {"url": _image_path_to_data_url(path)},
                },
            ]
        )
    content.append({"type": "text", "text": final_prompt})
    return final_prompt, content


def _is_usable_reference_image_path(path: Path) -> bool:
    if not path.exists() or not path.is_file():
        return False
    try:
        if path.stat().st_size < 1024:
            return False
        head = path.read_bytes()[:64].lstrip()
    except OSError:
        return False
    if head.startswith((b"{", b"[")):
        return False
    suffix = path.suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
        return False
    try:
        from PIL import Image

        with Image.open(path) as image:
            image.verify()
        return True
    except ImportError:
        return head.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"RIFF"))
    except Exception:
        return False


def _is_invalid_image_reference_error(error: Exception) -> bool:
    text = str(error).lower()
    return (
        "provided image is not valid" in text
        or "invalid_argument" in text
        or "invalid image" in text
    )


def _response_candidates(response: dict[str, Any]) -> list[Any]:
    candidates: list[Any] = [response]
    for key in ("data", "output", "images", "videos", "result", "results"):
        value = response.get(key)
        if isinstance(value, list):
            candidates.extend(value)
        elif isinstance(value, dict):
            candidates.append(value)
    for choice in response.get("choices", []):
        if isinstance(choice, dict):
            candidates.append(choice)
            message = choice.get("message")
            if isinstance(message, dict):
                candidates.append(message)
                images = message.get("images")
                if isinstance(images, list):
                    candidates.extend(images)
    return candidates


def _write_url_or_data_url(value: str, output_path: Path) -> str:
    if value.startswith("data:") and "," in value:
        write_base64(output_path, value.split(",", 1)[1])
        return "data_url"
    if value.startswith("http"):
        with urllib.request.urlopen(value, timeout=600) as remote:
            output_path.write_bytes(remote.read())
        return "url"
    return ""


def _image_path_to_data_url(path: Path, *, max_size: int = 768) -> str:
    try:
        from PIL import Image

        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail((max_size, max_size))
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=88)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        suffix = path.suffix.lower()
        mime = "image/png" if suffix == ".png" else "image/jpeg"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"


def _composition_requirement(aspect_ratio: str) -> str:
    value = (aspect_ratio or "").strip()
    normalized = value.replace(" ", "").lower()
    width, height = _parse_ratio_or_size(normalized)
    if width and height and width < height:
        orientation = "竖向构图"
    elif width and height and width == height:
        orientation = "方形构图"
    elif width and height and width > height:
        orientation = "横向构图"
    elif normalized:
        orientation = "构图"
    else:
        orientation = "构图"
    if value:
        return f"输出要求：生成单张完成图，画面比例 {value}，采用{orientation}。"
    return f"输出要求：生成单张完成图，使用请求中的画面比例和{orientation}。"


def _chinese_prompt_fragment(value: str) -> str:
    text = " ".join(str(value or "").split()).strip()
    if not text:
        return ""
    ascii_count = sum(1 for char in text if ord(char) < 128)
    if ascii_count / max(1, len(text)) >= 0.85:
        return ""
    return text


def _parse_ratio_or_size(value: str) -> tuple[float | None, float | None]:
    separator = ":" if ":" in value else "x" if "x" in value else ""
    if not separator:
        return None, None
    left, right = value.split(separator, 1)
    try:
        width = float(left)
        height = float(right)
    except ValueError:
        return None, None
    if width <= 0 or height <= 0:
        return None, None
    return width, height


def _veo_seconds(value: float) -> int:
    requested = int(round(value))
    return min((4, 6, 8), key=lambda item: abs(item - requested))


def _image_data_url(path: Path) -> str:
    mime_by_suffix = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }
    mime = mime_by_suffix.get(path.suffix.lower(), "application/octet-stream")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _voice_profile_prompt(profile: Any) -> str:
    if not isinstance(profile, dict):
        return ""
    compact_labels = (
        ("casting", "casting_en"),
        ("sound", "sound_en"),
        ("delivery", "delivery_en"),
        ("range", "range_en"),
    )
    labels = compact_labels if any(profile.get(key) for _, key in compact_labels) else (
        ("archetype", "archetype_en"),
        ("pitch", "pitch_en"),
        ("texture", "texture_en"),
        ("rhythm", "rhythm_en"),
        ("articulation", "articulation_en"),
        ("dynamic range", "dynamic_range_en"),
        ("signature trait", "signature_trait_en"),
    )
    parts = []
    for label, key in labels:
        value = " ".join(str(profile.get(key) or "").split())
        if value:
            parts.append(f"{label}: {value}")
    return "; ".join(parts)


def _normalized_dialogue_identity(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).casefold()
