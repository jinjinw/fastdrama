from __future__ import annotations

import hashlib
import json
import re
import time
import traceback
from pathlib import Path
from typing import Any
from shortdrama_pipeline.core.workflow_errors import RecoverableWorkflowError, UserInputError
from shortdrama_pipeline.core.retry_policy import retries_exhausted


def error_envelope(
    error: BaseException | str,
    *,
    where: str = "",
    tool: str = "",
    run_id: str = "",
    job_id: str = "",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    raw = _raw_error(error)
    code, category, message, retryable = _classify(raw, where=where)
    if isinstance(error, UserInputError):
        code, category, message, retryable = 'request.invalid_input', 'validation', str(error), False
    current = error if isinstance(error, BaseException) else None
    seen: set[int] = set()
    origin_debug_id = ''
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, RecoverableWorkflowError):
            code, category, message = current.code, getattr(current, 'origin_category', 'validation'), getattr(current, 'public_message', str(current))
            origin_debug_id = str(getattr(current, 'origin_debug_id', '') or '')
            retryable = bool(getattr(current, 'retryable', True)) and not retries_exhausted(error)
            extra = {**(extra or {}), 'recovery': current.recovery_details}
            break
        current = current.__cause__
    debug_id = origin_debug_id or _debug_id(raw, where, tool, run_id, job_id)
    envelope = {
        "code": code,
        "category": category,
        "message": message,
        "retryable": retryable,
        "debug_id": debug_id,
        "where": where,
        "tool": tool,
        "run_id": run_id,
        "job_id": job_id,
        "debug": {
            "raw": raw,
            "type": type(error).__name__ if isinstance(error, BaseException) else "Error",
        },
    }
    if isinstance(error, BaseException):
        envelope["debug"]["traceback"] = "".join(traceback.format_exception(type(error), error, error.__traceback__))[-8000:]
    if extra:
        envelope["extra"] = extra
    return envelope


_ENGLISH_ERRORS = {
    "audio.intro_api_key_missing": "Introduction narration needs an ElevenLabs API key in api.env.",
    "audio.intro_voice_missing": "Set ELEVENLABS_DEFAULT_VOICE_ID in api.env or set a narrator voice in tts.voice_ids.",
    "audio.minor_voice_reference_required": "Provide an authorized voice reference or an explicit tts.voice_ids assignment for the child character before generating.",
    "agent.missing_api_key": "The Agent model API key is missing.",
    "auth.token_required": "Open the Studio link that includes an access token.",
    "http.not_found": "The requested resource could not be found.",
    "job.timeout": "The background job reached its time limit.",
    "job.run_lock_stale": "The previous worker stopped while updating the project.",
    "generation.image_quality_failed": "The image did not pass review after the available attempts.",
    "agent.session_expired": "The Agent session expired. Reopen the project and try again.",
    "configuration.missing_pdf_dependency": "PDF support requires the pypdf package.",
    "evaluation.image_requirements_conflict": "The image requirements conflict.",
    "file.not_found": "A required file is missing.",
    "generation.dialogue_quality_failed": "The shot dialogue did not pass review.",
    "internal.unexpected": "An internal error occurred.",
    "job.session_expired": "The job session expired.",
    "planning.dialogue_acceptance_failed": "The script dialogue did not pass review.",
    "planning.output_limit": "The planning response reached its output limit.",
    "planning.production_binding_failed": "The production plan could not be validated.",
    "planning.request_fidelity_failed": "The script did not match the requested story.",
    "planning.stage_failed": "A planning step did not pass review.",
    "provider.bad_response": "The model service returned an invalid response.",
    "provider.dialogue_review_failed": "The dialogue review service failed.",
    "provider.forbidden": "The API key lacks permission for this model or endpoint.",
    "provider.missing_api_key": "The model API key is missing.",
    "provider.output_blocked": "The model service blocked the response.",
    "provider.quota_exceeded": "The service quota has been reached.",
    "provider.rate_limited": "The service rate limit has been reached.",
    "provider.request_failed": "The model service request failed.",
    "provider.timeout": "The model service request timed out.",
    "provider.unauthorized": "The model service rejected the API credentials.",
    "request.invalid_input": "The request contains invalid input.",
    "run.missing_context": "Open a project before running this action.",
    "run.missing_plan": "Generate a story plan first.",
    "tool.invalid_arguments": "The tool received invalid arguments.",
}


def english_error_summary(envelope: dict[str, Any]) -> str:
    code = str(envelope.get("code") or "")
    return _ENGLISH_ERRORS.get(code, f"The operation failed ({code})." if code else "The operation failed.")


def public_error_message(envelope: dict[str, Any], *, language: str = "zh") -> str:
    debug_id = str(envelope.get("debug_id") or "").strip()
    if language == "en":
        message = english_error_summary(envelope)
        retry = "You can try again later." if envelope.get("retryable") else ""
        suffix = f"(Debug ID: {debug_id})" if debug_id else ""
    else:
        message = str(envelope.get("message") or "处理失败。")
        retry = "可以稍后重试。" if envelope.get("retryable") else ""
        suffix = f"（debug_id: {debug_id}）" if debug_id else ""
    return " ".join(part for part in (message, retry, suffix) if part)


def append_error_log(envelope: dict[str, Any], *, log_dir: str | Path | None = None) -> None:
    path = Path(log_dir or "outputs/agent_logs")
    path.mkdir(parents=True, exist_ok=True)
    payload = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), **envelope}
    with (path / "errors.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def _raw_error(error: BaseException | str) -> str:
    if isinstance(error, BaseException):
        return f"{type(error).__name__}: {error}"
    return str(error or "").strip()


def _has_http_status(raw: str, status: int) -> bool:
    """Match an HTTP status without mistaking JSON offsets such as column 1403."""
    patterns = (
        rf"\bhttp(?:\s+error)?\s*[:=]?\s*{status}\b",
        rf"\bstatus(?:\s+code)?\s*[:=]?\s*{status}\b",
        rf'["\'](?:status|status_code|code)["\']\s*:\s*["\']?{status}\b',
    )
    return any(re.search(pattern, raw, flags=re.IGNORECASE) for pattern in patterns)


def _classify(raw: str, *, where: str = "") -> tuple[str, str, str, bool]:
    lowered = raw.lower()
    if "blind dialogue acceptance reviewer failed:" in lowered:
        return (
            "provider.dialogue_review_failed", "provider",
            "台词检查服务未能返回有效结果，当前剧本已保留。", True,
        )
    if "dialogue acceptance failed:" in lowered or "dialogue acceptance failed after" in lowered or "dialogue-only acceptance failed:" in lowered:
        return (
            "planning.dialogue_acceptance_failed", "validation",
            "台词未通过基础检查，已保留剧本和检查报告。请调整未通过的场景后继续生成。", False,
        )
    if "pdf support requires the pypdf package" in lowered or (
        "no module named" in lowered and "pypdf" in lowered
    ):
        return (
            "configuration.missing_pdf_dependency",
            "configuration",
            "当前服务缺少 PDF 解析依赖 pypdf。请安装项目依赖并重启服务后再上传 PDF。",
            False,
        )
    if "quota_exceeded" in lowered or "exceeds your quota" in lowered:
        remaining_match = re.search(r"you have\s+(\d+)\s+credits?\s+remaining", raw, re.IGNORECASE)
        required_match = re.search(r"while\s+(\d+)\s+credits?\s+are\s+required", raw, re.IGNORECASE)
        details = ""
        if remaining_match and required_match:
            details = f"当前剩余 {remaining_match.group(1)} credits，本次需要 {required_match.group(1)} credits。"
        return (
            "provider.quota_exceeded",
            "provider",
            f"上游 API 额度不足。{details}".strip(),
            False,
        )
    missing_api_key = (
        "is required for standard agent llm" in lowered
        or "api_key is required" in lowered
        or ("api key" in lowered and "required" in lowered)
    )
    if missing_api_key:
        if where.startswith("agent"):
            return (
                "agent.missing_api_key",
                "configuration",
                "当前没有可用的 agent API key。请在 api.env 配置 SHORTDRAMA_PROVIDER_API_KEY，重启服务后再试。",
                False,
            )
        return (
            "provider.missing_api_key",
            "configuration",
            "当前没有可用的模型 API key。请在 api.env 配置 SHORTDRAMA_PROVIDER_API_KEY，重启服务后再生成。",
            False,
        )
    if "jsondecodeerror" in lowered or "unterminated string" in lowered:
        return (
            "provider.bad_response",
            "provider",
            "上游模型返回的 JSON 不完整或格式错误，需要重新请求结构化结果。",
            True,
        )
    if _has_http_status(raw, 401) or "unauthorized" in lowered or "invalid api key" in lowered:
        return (
            "provider.unauthorized",
            "provider",
            "上游 API 拒绝了请求，通常是 key 无效、权限不足或模型没有开通。",
            False,
        )
    if (
        _has_http_status(raw, 403)
        or "forbidden" in lowered
        or "permission denied" in lowered
        or "permissionerror" in lowered
    ):
        return (
            "provider.forbidden",
            "provider",
            "上游 API 权限不足。请确认这个 key 对当前模型和 endpoint 有访问权限。",
            False,
        )
    if _has_http_status(raw, 429) or "rate limit" in lowered or "too many requests" in lowered:
        return (
            "provider.rate_limited",
            "provider",
            "上游 API 当前限流了，请稍后重试，或降低并发。",
            True,
        )
    if "timed out" in lowered or "timeout" in lowered:
        return (
            "provider.timeout",
            "provider",
            "上游请求超时了，任务没有拿到可靠结果。",
            True,
        )
    if (
        "remote end closed connection without response" in lowered
        or "remotedisconnected" in lowered
        or "connection reset" in lowered
        or "connection aborted" in lowered
    ):
        return (
            "provider.request_failed",
            "provider",
            "上游模型连接中断了，任务没有拿到可靠结果。",
            True,
        )
    if "missing plan.json" in lowered:
        return (
            "run.missing_plan",
            "state",
            "当前项目缺少 plan.json，需要先生成策划或选择一个已有策划的 run。",
            False,
        )
    if "请选择已有 run" in raw or "先生成策划" in raw or "run_id is required" in lowered:
        return (
            "run.missing_context",
            "state",
            "当前没有可用项目上下文。请先选择一个 run，或者先生成策划。",
            False,
        )
    if "unknown agent session" in lowered:
        return (
            "agent.session_expired",
            "state",
            "agent 会话已失效，通常是服务重启导致的。请刷新页面，或重新发送这条消息。",
            True,
        )
    if "unknown job" in lowered:
        return (
            "job.session_expired",
            "state",
            "任务状态已失效，通常是服务重启导致的。请刷新页面，或重新提交任务。",
            False,
        )
    if "missing required argument" in lowered or "must be one of" in lowered or "invalid json" in lowered:
        return (
            "tool.invalid_arguments",
            "validation",
            "工具参数不完整或格式不对，我需要补齐必要参数后才能继续。",
            False,
        )
    if "file not found" in lowered or "filenotfounderror" in lowered:
        return (
            "file.not_found",
            "state",
            "需要的文件不存在，可能是上一步还没生成，或者当前 run 选择错了。",
            False,
        )
    if "could not extract text" in lowered or "response contained no choices" in lowered:
        return (
            "provider.bad_response",
            "provider",
            "上游模型返回格式不符合预期，我没有拿到可解析的文本结果。",
            True,
        )
    if "standard agent http" in lowered or "http" in lowered and "agent" in where:
        return (
            "provider.request_failed",
            "provider",
            "agent 调用上游模型失败了。",
            True,
        )
    return (
        "internal.unexpected",
        "internal",
        "系统内部处理失败了，需要看 debug_id 对应的日志定位。",
        False,
    )


def _debug_id(raw: str, where: str, tool: str, run_id: str, job_id: str) -> str:
    material = "|".join([where, tool, run_id, job_id, raw, str(time.time())])
    return hashlib.sha1(material.encode("utf-8", errors="replace")).hexdigest()[:12]
