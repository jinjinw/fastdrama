from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from shortdrama_pipeline.core.io_utils import read_json, write_json, write_text
from shortdrama_pipeline.inference.shot_brief import parse_shot_brief
from shortdrama_pipeline.providers.compatible.transport import (
    CompatibleAPIClient,
    _extract_text,
)
from shortdrama_pipeline.providers.compatible.media import _image_path_to_data_url
from shortdrama_pipeline.providers.llm_protocols import llm_api_style


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY_SKILL_PATH = (
    Path(__file__).resolve().parents[1]
    / "skills"
    / "h3-context-ir-compiler"
    / "runtime.md"
)
DEFAULT_OFFICIAL_SKILL_DIR = Path(
    os.environ.get(
        "MINIMAX_H3_PROMPT_SKILL_DIR",
        str(ROOT / "third_party" / "MiniMax-H3" / "skills" / "h3-prompt-writing"),
    )
).expanduser()
DEFAULT_OFFICIAL_SKILL_PATH = DEFAULT_OFFICIAL_SKILL_DIR / "SKILL.md"
DEFAULT_OFFICIAL_REF_PATH = (
    DEFAULT_OFFICIAL_SKILL_DIR / "references" / "ref-en.txt"
)
DEFAULT_DATASET_PATH = ROOT / "datasets" / "h3_context_ir_ground_truth"
REQUIRED_SECTIONS = (
    "subject_definitions:",
    "summary:",
    "retention_analysis:",
    "detailed_description:",
    "overall_soundscape:",
    "non_diegetic_music:",
)
DIALOGUE_BLOCK_PATTERN = r"<d>\s*\[[^\]\r\n]+\].*?</d>"
PROMPT_CACHE_VERSION = 33
_STATIC_INPUT_CACHE_LOCK = threading.Lock()
_SKILL_BUNDLE_CACHE: dict[tuple[str, str, str], str] = {}
_EXAMPLE_RECORD_CACHE: dict[str, tuple[dict[str, Any], ...]] = {}


def compile_h3_prompt_with_gpt(
    *,
    draft_prompt: str,
    images: list[Path],
    audio: list[Path],
    duration: float,
    output_path: Path,
    config: dict[str, Any],
    include_image_payloads: bool = True,
) -> tuple[str, dict[str, Any]]:
    policy_skill_path = Path(
        str(
            config.get("policy_skill_path")
            or config.get("skill_path")
            or DEFAULT_POLICY_SKILL_PATH
        )
    ).expanduser()
    official_skill_path = Path(
        str(config.get("official_skill_path") or DEFAULT_OFFICIAL_SKILL_PATH)
    ).expanduser()
    official_ref_path = Path(
        str(config.get("official_reference_path") or DEFAULT_OFFICIAL_REF_PATH)
    ).expanduser()
    skill_text = _skill_bundle(
        official_skill_path=official_skill_path,
        official_ref_path=official_ref_path,
        policy_skill_path=policy_skill_path,
    )
    dataset_path = Path(
        str(config.get("examples_path") or DEFAULT_DATASET_PATH)
    ).expanduser()
    examples = _select_examples(
        dataset_path,
        draft_prompt,
        limit=max(0, int(config.get("max_examples", 0))),
        scan_timeout_seconds=max(
            0.5,
            float(config.get("example_scan_timeout_seconds", 3.0)),
        ),
    )
    client_config = {
        "api_style": config.get("api_style"),
        "api_key_env": str(config.get("api_key_env") or "SHORTDRAMA_PROVIDER_API_KEY"),
        "timeout_seconds": int(config.get("request_timeout_seconds", 300)),
        "max_retries": int(config.get("max_retries", 2)),
        "rate_limit_sleep_seconds": float(config.get("rate_limit_sleep_seconds", 45)),
        "request_interval_seconds": float(config.get("request_interval_seconds", 0)),
    }
    client = CompatibleAPIClient(client_config)
    endpoint = str(config.get("endpoint") or "").strip()
    if not endpoint:
        raise ValueError("prompt compiler requires an explicit compatible API endpoint")
    model = str(config.get("model") or "openai/openai/gpt-6.1-sol")
    max_tokens = int(config.get("max_tokens", 12000))
    fallback_model = str(config.get("fallback_model") or "").strip()
    fallback_endpoint = str(config.get("fallback_endpoint") or endpoint).strip()
    fallback_client: CompatibleAPIClient | None = None
    if fallback_model and (fallback_model != model or fallback_endpoint != endpoint):
        fallback_client = CompatibleAPIClient(
            {
                "api_style": config.get("fallback_api_style") or (
                    config.get("api_style") if fallback_endpoint == endpoint else None
                ),
                "api_key_env": str(
                    config.get("fallback_api_key_env")
                    or config.get("api_key_env")
                    or "SHORTDRAMA_PROVIDER_API_KEY"
                ),
                "timeout_seconds": int(
                    config.get("fallback_request_timeout_seconds", 120)
                ),
                "max_retries": int(config.get("fallback_max_retries", 1)),
                "rate_limit_sleep_seconds": float(
                    config.get("rate_limit_sleep_seconds", 45)
                ),
                "request_interval_seconds": float(
                    config.get("request_interval_seconds", 0)
                ),
            }
        )
    from shortdrama_pipeline.core.retry_policy import attempt_limit
    attempts = attempt_limit(config.get("validation_attempts"))
    validation_errors: list[str] = []
    usage: list[dict[str, Any]] = []
    failovers: list[dict[str, Any]] = []
    active_client = client
    active_endpoint = endpoint
    active_model = model
    request_path = output_path.with_suffix(output_path.suffix + ".gpt-context-ir.request.json")
    response_path = output_path.with_suffix(output_path.suffix + ".gpt-context-ir.response.json")
    prompt_path = output_path.with_suffix(output_path.suffix + ".gpt-context-ir.prompt.txt")
    cache_path = output_path.with_suffix(output_path.suffix + ".gpt-context-ir.cache.json")
    cache_signature = _gpt_prompt_cache_signature(
        draft_prompt=draft_prompt,
        images=images,
        audio=audio,
        duration=duration,
        skill_text=skill_text,
        examples=examples,
        config=config,
        endpoint=endpoint,
        model=model,
        max_tokens=max_tokens,
        include_image_payloads=include_image_payloads,
    )
    if bool(config.get("cache_enabled", True)) and cache_path.is_file() and prompt_path.is_file():
        try:
            cached = read_json(cache_path)
            cached_prompt = prompt_path.read_text(encoding="utf-8")
        except (OSError, ValueError, json.JSONDecodeError):
            cached = {}
            cached_prompt = ""
        if (
            isinstance(cached, dict)
            and cached.get("version") == PROMPT_CACHE_VERSION
            and cached.get("signature") == cache_signature
            and cached_prompt
            and not validate_compiled_h3_prompt(draft_prompt, cached_prompt)
        ):
            cached_model = str(cached.get("model") or model)
            return cached_prompt, {
                "enabled": True,
                "status": "cached",
                "model": cached_model,
                "primary_model": model,
                "skill_path": str(policy_skill_path),
                "official_skill_path": str(official_skill_path),
                "official_reference_path": str(official_ref_path),
                "image_payloads_included": include_image_payloads,
                "dataset_path": str(dataset_path),
                "example_ids": [str(item.get("sample_id") or "") for item in examples],
                "attempts": 0,
                "validation": "pass",
                "cache_hit": True,
                "cache_signature": cache_signature,
                "usage": [],
            }

    for attempt in range(1, attempts + 1):
        messages = _compiler_messages(
            skill_text=skill_text,
            examples=examples,
            draft_prompt=draft_prompt,
            images=images,
            audio=audio,
            duration=duration,
            validation_errors=validation_errors,
            include_image_payloads=include_image_payloads,
        )
        request_endpoint = active_endpoint
        request_model = active_model
        request_style = llm_api_style(active_client.api_style, request_endpoint)
        if request_style == "responses":
            payload: dict[str, Any] = {
                "model": request_model,
                "input": _responses_input_messages(messages),
                "max_output_tokens": max_tokens,
            }
        else:
            payload = {
                "model": request_model,
                "messages": messages,
                "max_tokens": max_tokens,
            }
        reasoning_effort = str(config.get("reasoning_effort") or "low").strip()
        if reasoning_effort and request_style != "anthropic":
            if request_style == "responses":
                payload["reasoning"] = {"effort": reasoning_effort}
            else:
                payload["reasoning_effort"] = reasoning_effort
        write_json(
            request_path,
            {
                "model": request_model,
                "endpoint": request_endpoint,
                "attempt": attempt,
                "duration": duration,
                "image_paths": [str(path) for path in images],
                "image_payloads_included": include_image_payloads,
                "audio_paths": [str(path) for path in audio],
                "example_ids": [str(item.get("sample_id") or "") for item in examples],
                "messages": _redact_image_payloads(messages),
            },
        )
        try:
            response = active_client.post_json(request_endpoint, payload)
        except Exception as error:
            if fallback_client is None or active_client is fallback_client:
                raise
            failover = {
                "attempt": attempt,
                "from_model": request_model,
                "to_model": fallback_model,
                "error_type": type(error).__name__,
                "error": str(error)[:600],
            }
            failovers.append(failover)
            active_client = fallback_client
            active_endpoint = fallback_endpoint
            active_model = fallback_model
            request_endpoint = active_endpoint
            request_model = active_model
            request_style = llm_api_style(active_client.api_style, request_endpoint)
            if request_style == "responses":
                payload = {
                    "model": request_model,
                    "input": _responses_input_messages(messages),
                    "max_output_tokens": max_tokens,
                }
            else:
                payload = {
                    "model": request_model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                }
            if reasoning_effort and request_style != "anthropic":
                if request_style == "responses":
                    payload["reasoning"] = {"effort": reasoning_effort}
                else:
                    payload["reasoning_effort"] = reasoning_effort
            write_json(
                request_path,
                {
                    "model": request_model,
                    "endpoint": request_endpoint,
                    "attempt": attempt,
                    "duration": duration,
                    "image_paths": [str(path) for path in images],
                    "image_payloads_included": include_image_payloads,
                    "audio_paths": [str(path) for path in audio],
                    "example_ids": [str(item.get("sample_id") or "") for item in examples],
                    "messages": _redact_image_payloads(messages),
                    "failover": failover,
                },
            )
            print(
                "[h3-prompt-compiler] primary request failed; "
                f"using {fallback_model}: {type(error).__name__}",
                flush=True,
            )
            response = active_client.post_json(request_endpoint, payload)
        write_json(response_path, response)
        candidate = _strip_fence(_extract_text(response).strip())
        validation_errors = validate_compiled_h3_prompt(draft_prompt, candidate)
        usage.append(
            {
                "attempt": attempt,
                "usage": response.get("usage") if isinstance(response.get("usage"), dict) else {},
                "request_metrics": response.get("_shortdrama_request_metrics")
                if isinstance(response.get("_shortdrama_request_metrics"), dict)
                else {},
                "validation_errors": list(validation_errors),
            }
        )
        if not validation_errors:
            write_text(prompt_path, candidate)
            if bool(config.get("cache_enabled", True)):
                write_json(
                    cache_path,
                    {
                        "version": PROMPT_CACHE_VERSION,
                        "signature": cache_signature,
                        "model": active_model,
                        "primary_model": model,
                        "failovers": failovers,
                        "created_at": time.time(),
                    },
                )
            return candidate, {
                "enabled": True,
                "status": "compiled",
                "model": active_model,
                "primary_model": model,
                "failovers": failovers,
                "skill_path": str(policy_skill_path),
                "official_skill_path": str(official_skill_path),
                "official_reference_path": str(official_ref_path),
                "image_payloads_included": include_image_payloads,
                "dataset_path": str(dataset_path),
                "example_ids": [str(item.get("sample_id") or "") for item in examples],
                "attempts": attempt,
                "validation": "pass",
                "cache_hit": False,
                "cache_signature": cache_signature,
                "usage": usage,
            }
    # A compact brief is compiler INPUT, never a valid prompt for H3 itself.
    # Only an already structured local IR may serve as the legacy fallback.
    if bool(config.get("fallback_to_draft_on_validation_failure", True)) and all(
        section in draft_prompt.lower() for section in REQUIRED_SECTIONS
    ):
        write_text(prompt_path, draft_prompt)
        return draft_prompt, {
            "enabled": True,
            "status": "validation_fallback",
            "model": active_model,
            "primary_model": model,
            "failovers": failovers,
            "skill_path": str(policy_skill_path),
            "official_skill_path": str(official_skill_path),
            "official_reference_path": str(official_ref_path),
            "image_payloads_included": include_image_payloads,
            "dataset_path": str(dataset_path),
            "example_ids": [str(item.get("sample_id") or "") for item in examples],
            "attempts": attempts,
            "validation": "fallback_to_draft",
            "validation_errors": list(validation_errors),
            "usage": usage,
        }
    raise RuntimeError(
        "GPT H3 prompt compiler failed validation after "
        f"{attempts} attempts: {validation_errors}"
    )


def _responses_input_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate Chat Completions multimodal blocks to Responses input blocks."""

    converted: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            converted.append(dict(message))
            continue
        blocks: list[dict[str, Any]] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type") or "")
            if item_type == "text":
                blocks.append({"type": "input_text", "text": str(item.get("text") or "")})
                continue
            if item_type == "image_url":
                image_url = item.get("image_url")
                if isinstance(image_url, dict):
                    image_url = image_url.get("url")
                blocks.append({"type": "input_image", "image_url": str(image_url or "")})
                continue
            blocks.append(dict(item))
        converted.append({**message, "content": blocks})
    return converted


def _gpt_prompt_cache_signature(
    *,
    draft_prompt: str,
    images: list[Path],
    audio: list[Path],
    duration: float,
    skill_text: str,
    examples: list[dict[str, Any]],
    config: dict[str, Any],
    endpoint: str,
    model: str,
    max_tokens: int,
    include_image_payloads: bool = True,
) -> str:
    media: list[dict[str, Any]] = []
    if include_image_payloads:
        for path in [*images, *audio]:
            candidate = Path(path).expanduser().resolve()
            try:
                stat = candidate.stat()
                digest = hashlib.sha256()
                with candidate.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                media.append(
                    {
                        "size": stat.st_size,
                        # Candidate snapshots and the finally committed storyboard
                        # live at different paths but contain identical pixels.
                        # A content key lets the accepted speculative compile be
                        # promoted safely without treating the path change as a
                        # cache miss.
                        "sha256": digest.hexdigest(),
                    }
                )
            except OSError:
                media.append({"missing": True})
    else:
        # Text-only performance compile sees only numbered manifests, never
        # media bytes. Hashing every 1K/2K storyboard, portrait and voice
        # reference here made four prompt workers fight Lustre before any API
        # request was sent. Counts are the complete media input visible to the
        # model in this mode and keep speculative/final cache keys identical.
        media = [{"image_count": len(images), "audio_count": len(audio)}]
    payload = {
        "version": PROMPT_CACHE_VERSION,
        "draft_prompt": draft_prompt,
        "duration": float(duration),
        "media": media,
        "skill_sha256": hashlib.sha256(skill_text.encode("utf-8")).hexdigest(),
        "examples": examples,
        "endpoint": endpoint,
        "model": model,
        "max_tokens": int(max_tokens),
        "reasoning_effort": str(config.get("reasoning_effort") or "low"),
        "validation_attempts": int(config.get("validation_attempts", 2)),
        "include_image_payloads": bool(include_image_payloads),
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def validate_compiled_h3_prompt(draft: str, candidate: str) -> list[str]:
    errors: list[str] = []
    lowered = candidate.lower()
    for section in REQUIRED_SECTIONS:
        if section not in lowered:
            errors.append(f"missing_section:{section[:-1]}")
    source_dialogue = _dialogue_blocks(draft)
    target_dialogue = _dialogue_blocks(candidate)
    if source_dialogue != target_dialogue:
        errors.append("dialogue_blocks_changed_or_reordered")
    for block in source_dialogue:
        if candidate.count(block) != 1:
            errors.append("dialogue_block_not_exactly_once")
            break
    source_owners = _dialogue_owners(draft)
    target_owners = _dialogue_owners(candidate)
    if source_owners and all(source_owners) and source_owners != target_owners:
        errors.append("dialogue_speaker_ownership_changed")
    source_bindings = _dialogue_speaker_bindings(draft)
    target_bindings = _dialogue_speaker_bindings(candidate)
    if source_bindings and all(source_bindings) and source_bindings != target_bindings:
        errors.append("dialogue_subject_speaker_binding_changed_or_missing")
    source_audio_bindings = _voice_timbre_bindings(draft)
    target_audio_bindings = _voice_timbre_bindings(candidate)
    for audio_index, expected in sorted(source_audio_bindings.items(), key=lambda item: int(item[0])):
        actual = target_audio_bindings.get(audio_index)
        if actual != expected:
            errors.append(
                "voice_timbre_binding_changed_or_missing:"
                f"Audio{audio_index}=Subject{expected[0]}-{expected[1]}"
            )
    for label in ("Picture", "Audio"):
        source_indices = set(re.findall(rf"<{label}\s+(\d+)>", draft))
        target_indices = set(re.findall(rf"<{label}\s+(\d+)>", candidate))
        missing = sorted(source_indices - target_indices, key=int)
        if missing:
            errors.append(f"missing_{label.lower()}_indices:{','.join(missing)}")
        unexpected = sorted(target_indices - source_indices, key=int)
        if unexpected:
            errors.append(f"unknown_{label.lower()}_indices:{','.join(unexpected)}")
        definitions = _section_body(candidate, "subject_definitions")
        undefined = sorted(
            (
                index
                for index in source_indices
                if not re.search(rf"<{label}\s+{re.escape(index)}>", definitions)
            ),
            key=int,
        )
        if undefined:
            errors.append(
                f"undefined_{label.lower()}_indices_in_subject_definitions:"
                f"{','.join(undefined)}"
            )
    source_shots = set(re.findall(r"\[Shot\s+(\d+)\]", draft, flags=re.IGNORECASE))
    target_shots = set(re.findall(r"\[Shot\s+(\d+)\]", candidate, flags=re.IGNORECASE))
    if any(int(index) != 1 for index in re.findall(r"\[Shot\s+(\d+)(?:\s*,|\s*\])", candidate, flags=re.IGNORECASE)):
        errors.append("multiple_camera_shots_not_allowed")
    missing_shots = sorted(source_shots - target_shots, key=int)
    if missing_shots:
        errors.append("missing_shot_indices:" + ",".join(missing_shots))
    if re.search(r"```", candidate):
        errors.append("markdown_fence_present")
    # Bound verbosity without truncating generated actions or exact dialogue.
    literal_chars = sum(map(len, source_dialogue))
    maximum_chars = max(6500, literal_chars + 3500)
    if len(candidate) > maximum_chars:
        errors.append(
            f"output_too_verbose:{len(candidate)}>{maximum_chars}"
        )
    return errors


def _section_body(prompt: str, section: str) -> str:
    match = re.search(
        rf"(?ims)^\s*{re.escape(section)}\s*:\s*(.*?)"
        rf"(?=^\s*(?:{'|'.join(re.escape(name[:-1]) for name in REQUIRED_SECTIONS)})\s*:|\Z)",
        prompt,
    )
    return match.group(1) if match else ""


def _compiler_messages(
    *,
    skill_text: str,
    examples: list[dict[str, Any]],
    draft_prompt: str,
    images: list[Path],
    audio: list[Path],
    duration: float,
    validation_errors: list[str],
    include_image_payloads: bool,
) -> list[dict[str, Any]]:
    # One source of writing instructions: the reviewed H3 skill. The user
    # message supplies facts, never prose templates to copy into the output.
    system = skill_text
    if examples:
        system += "\n\nOFFICIAL CONTEXT-IR EXAMPLES:\n" + "\n\n".join(
            f"Example {index} input:\n{item['draft_prompt']}\n\n"
            f"Example {index} official output:\n{item['target_prompt']}"
            for index, item in enumerate(examples, start=1)
        )
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Compile this request for a {duration:.3f}-second target. "
                f"There are {len(images)} pictures and {len(audio)} audio references. "
                "Picture and Audio numbering follows the order below."
            ),
        }
    ]
    for index, path in enumerate(images, start=1):
        content.append(
            {
                "type": "text",
                "text": (
                    f"<Picture {index}> source image: {path.name}"
                    + ("" if include_image_payloads else " (manifest only)")
                ),
            }
        )
        if include_image_payloads:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": _image_path_to_data_url(path)},
                }
            )
    audio_manifest = "\n".join(
        f"<Audio {index}>: reference file {path.name}"
        for index, path in enumerate(audio, start=1)
    )
    if audio_manifest:
        content.append({"type": "text", "text": "Audio manifest:\n" + audio_manifest})
    if validation_errors:
        content.append(
            {
                "type": "text",
                "text": (
                    "The previous output failed deterministic validation. Correct all of these "
                    "errors without changing any facts or dialogue: "
                    + ", ".join(validation_errors)
                ),
            }
        )
    content.append(
        {
            "type": "text",
            "text": "SOURCE REQUEST TO COMPILE:\n" + draft_prompt,
        }
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": content},
    ]


def _select_examples(
    dataset_path: Path,
    draft_prompt: str,
    *,
    limit: int,
    scan_timeout_seconds: float = 3.0,
) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    records = _example_records(
        dataset_path,
        scan_timeout_seconds=scan_timeout_seconds,
    )
    if not records:
        return []
    target_features = _prompt_features(draft_prompt)
    scored: list[tuple[int, str, dict[str, Any]]] = []
    for item in records:
        source = str(item.get("draft_prompt") or "")
        target = str(item.get("target_prompt") or "")
        if not source or not target:
            continue
        if source.strip() == draft_prompt.strip():
            continue
        if not _example_preserves_runtime_contract(source, target):
            continue
        features = _prompt_features(source)
        score = sum(
            weight
            for key, weight in (
                ("dialogue_count", 5),
                ("picture_count", 3),
                ("audio_count", 4),
                ("language", 4),
                ("embedded", 7),
                ("offscreen", 7),
                ("shot_count", 8),
                ("reaction_coverage", 9),
                ("multi_subject", 6),
            )
            if features[key] == target_features[key]
        )
        if (
            str(item.get("video_evidence") or "") == "rendered_same_inputs_and_seed"
            and str(item.get("quality_verdict") or "") == "teacher_preferred"
        ):
            score += 20
        scored.append((score, str(item.get("sample_id") or "sample"), item))
    scored.sort(key=lambda value: (-value[0], value[1]))
    return [item for _, _, item in scored[:limit]]


def _example_records(
    dataset_path: Path,
    *,
    scan_timeout_seconds: float = 3.0,
) -> tuple[dict[str, Any], ...]:
    """Load immutable samples once, without letting a bad Lustre dir hang."""
    key = str(Path(dataset_path).expanduser().resolve())
    with _STATIC_INPUT_CACHE_LOCK:
        cached = _EXAMPLE_RECORD_CACHE.get(key)
        if cached is not None:
            return cached
        compact_index = Path(key) / "retrieval_index.json"
        if compact_index.is_file():
            try:
                index_payload = json.loads(compact_index.read_text(encoding="utf-8"))
                raw_records = index_payload.get("records", [])
            except (OSError, json.JSONDecodeError, AttributeError):
                raw_records = []
            indexed = tuple(
                item
                for item in raw_records
                if isinstance(item, dict)
                and item.get("status") == "completed"
                and str(item.get("draft_prompt") or "").strip()
                and str(item.get("target_prompt") or "").strip()
            )
            if indexed:
                _EXAMPLE_RECORD_CACHE[key] = indexed
                return indexed
        samples_dir = Path(key) / "samples"
        records: list[dict[str, Any]] = []
        # Directory iteration itself can enter an uninterruptible Lustre wait.
        # Isolate it in a short-lived child so a corrupt or overloaded metadata
        # target cannot consume every prompt worker in the frontend process.
        scanner = r"""
import json
import sys
from pathlib import Path

rows = []
samples = Path(sys.argv[1])
if samples.is_dir():
    for path in samples.glob('*/sample.json'):
        try:
            item = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(item, dict) and item.get('status') == 'completed':
            rows.append(item)
print(json.dumps(rows, ensure_ascii=False, separators=(',', ':')))
"""
        try:
            completed = subprocess.run(
                [sys.executable, "-c", scanner, str(samples_dir)],
                check=True,
                capture_output=True,
                text=True,
                timeout=max(0.5, float(scan_timeout_seconds)),
            )
            payload = json.loads(completed.stdout or "[]")
            if isinstance(payload, list):
                records = [item for item in payload if isinstance(item, dict)]
        except (subprocess.TimeoutExpired, subprocess.SubprocessError, json.JSONDecodeError, OSError) as error:
            print(
                "[h3-prompt-compiler] example dataset unavailable within "
                f"{scan_timeout_seconds:g}s; continuing with official skills only "
                f"({type(error).__name__})",
                flush=True,
            )
        cached = tuple(records)
        _EXAMPLE_RECORD_CACHE[key] = cached
        return cached


def _example_preserves_runtime_contract(source: str, target: str) -> bool:
    if _dialogue_blocks(source) != _dialogue_blocks(target):
        return False
    source_owners = _dialogue_owners(source)
    if source_owners and all(source_owners) and source_owners != _dialogue_owners(target):
        return False
    for label in ("Picture", "Audio"):
        source_indices = set(re.findall(rf"<{label}\s+(\d+)>", source))
        target_indices = set(re.findall(rf"<{label}\s+(\d+)>", target))
        if not source_indices.issubset(target_indices):
            return False
    return True


def _prompt_features(prompt: str) -> dict[str, Any]:
    dialogue = _dialogue_blocks(prompt)
    languages = {
        "zh" if "[Chinese]" in value else "en" if "[English]" in value else "auto"
        for value in dialogue
    }
    subject_indices = set(re.findall(r"<Subject\s+(\d+)>", prompt))
    shot_indices = set(re.findall(r"\[Shot\s+(\d+)\]", prompt, flags=re.IGNORECASE))
    folded = prompt.casefold()
    return {
        "dialogue_count": len(dialogue),
        "picture_count": max(
            [int(value) for value in re.findall(r"<Picture\s+(\d+)>", prompt)] or [0]
        ),
        "audio_count": max(
            [int(value) for value in re.findall(r"<Audio\s+(\d+)>", prompt)] or [0]
        ),
        "language": next(iter(languages)) if len(languages) == 1 else "mixed" if languages else "auto",
        "embedded": "embedded" in folded,
        "offscreen": "off-screen" in folded or "offscreen" in folded,
        "shot_count": len(shot_indices),
        "reaction_coverage": len(shot_indices) > 1 and "reaction" in folded,
        "multi_subject": len(subject_indices) > 1,
    }


def _dialogue_blocks(value: str) -> list[str]:
    facts = parse_shot_brief(value)
    if facts is not None:
        return [item["block"] for item in facts["dialogue"]]
    return re.findall(DIALOGUE_BLOCK_PATTERN, value, flags=re.DOTALL)


def _dialogue_owners(value: str) -> list[str]:
    if parse_shot_brief(value) is not None:
        return [binding[0] if binding else "" for binding in _dialogue_speaker_bindings(value)]
    subject_names = {
        match.group(2).strip().casefold(): match.group(1)
        for match in re.finditer(
            r"<Subject\s+(\d+)>\s*(?::|\bis\b)\s*([^,;\n.]+)",
            value,
            flags=re.IGNORECASE,
        )
        if match.group(2).strip()
    }
    owners: list[str] = []
    for match in re.finditer(DIALOGUE_BLOCK_PATTERN, value, flags=re.DOTALL):
        window = value[max(0, match.start() - 700):match.start()]
        explicit_mentions: list[tuple[int, str]] = [
            (mention.start(), mention.group(1) or mention.group(2))
            for mention in re.finditer(
                r"<Subject\s+(\d+)>|\bS(\d+)\b",
                window,
                flags=re.IGNORECASE,
            )
        ]
        if explicit_mentions:
            # An explicit speaker marker is authoritative. A later mention of
            # the listener in delivery prose (for example, "S1 pauses before
            # addressing Zhou Shu") must not steal the following dialogue.
            owners.append(max(explicit_mentions)[1])
            continue
        name_mentions: list[tuple[int, str]] = []
        folded_window = window.casefold()
        for name, subject_id in subject_names.items():
            position = folded_window.rfind(name)
            if position >= 0:
                name_mentions.append((position, subject_id))
        owners.append(max(name_mentions, default=(-1, ""))[1])
    return owners


def _dialogue_speaker_bindings(value: str) -> list[tuple[str, str] | None]:
    """Return the exact <Subject N> (Sx) owner preceding each dialogue block."""
    facts = parse_shot_brief(value)
    if facts is not None:
        matches = [re.fullmatch(r"<Subject (\d+)> \(S(\d+)\)", item["speaker"])
                   for item in facts["dialogue"]]
        return [match.groups() if match else None for match in matches]
    body = _section_body(value, "detailed_description") or value
    bindings: list[tuple[str, str] | None] = []
    previous_end = 0
    for dialogue in re.finditer(DIALOGUE_BLOCK_PATTERN, body, flags=re.DOTALL):
        event = body[previous_end:dialogue.start()]
        matches = list(
            re.finditer(
                r"<Subject\s+(\d+)>\s*\(S(\d+)\)",
                event,
                flags=re.IGNORECASE,
            )
        )
        bindings.append(matches[-1].groups() if matches else None)
        previous_end = dialogue.end()
    return bindings


def _voice_timbre_bindings(value: str) -> dict[str, tuple[str, str]]:
    """Map Audio N to its exact Subject M / Sx voice-timbre owner."""
    facts = parse_shot_brief(value)
    if facts is not None:
        bindings = {}
        for item in facts["audio"]:
            audio = re.fullmatch(r"<Audio (\d+)>", item["reference"])
            owner = re.fullmatch(r"<Subject (\d+)> \(S(\d+)\)", item["speaker"])
            if audio and owner:
                bindings[audio.group(1)] = owner.groups()
        return bindings
    definitions = _section_body(value, "subject_definitions") or value
    # Official Context-IR commonly declares ``<Audio 1> ... for <Subject 1>``
    # without repeating ``(S1)`` on that same line.  Resolve the speaker alias
    # from the rest of the prompt instead of treating this harmless wording
    # difference as a missing binding.
    subject_aliases: dict[str, str] = {}
    conflicting_aliases: set[str] = set()
    for owner in re.finditer(
        r"<Subject\s+(\d+)>\s*\(S(\d+)\)",
        value,
        flags=re.IGNORECASE,
    ):
        subject_id, speaker_id = owner.groups()
        previous = subject_aliases.get(subject_id)
        if previous is not None and previous != speaker_id:
            conflicting_aliases.add(subject_id)
        else:
            subject_aliases[subject_id] = speaker_id
    bindings: dict[str, tuple[str, str]] = {}
    for line in definitions.splitlines():
        audio = re.search(r"<Audio\s+(\d+)>", line, flags=re.IGNORECASE)
        if not audio or not re.search(r"voice[- ]timbre|voice\s+(?:identity|reference)", line, flags=re.IGNORECASE):
            continue
        owner = re.search(
            r"<Subject\s+(\d+)>(?:\s*\(S(\d+)\))?",
            line,
            flags=re.IGNORECASE,
        )
        if owner:
            subject_id, local_speaker_id = owner.groups()
            speaker_id = local_speaker_id or subject_aliases.get(subject_id)
            if speaker_id and subject_id not in conflicting_aliases:
                bindings[audio.group(1)] = (subject_id, speaker_id)
    return bindings


def _voice_identity_clauses(value: str) -> dict[str, str]:
    """Extract immutable per-speaker voice identity text from H3 definitions."""

    definitions = _section_body(value, "subject_definitions") or value
    identities: dict[str, str] = {}
    for line in definitions.splitlines():
        owner = re.search(
            r"(?:<Subject\s+(\d+)>|\bS(\d+)\b)",
            line,
            flags=re.IGNORECASE,
        )
        identity = re.search(
            r"(?:voice\s+identity|voice\s+cue)\s*:\s*(.+?)(?=;\s*keep\s+face|\.\s*$)",
            line,
            flags=re.IGNORECASE,
        )
        if not owner or not identity:
            continue
        owner_id = owner.group(1) or owner.group(2)
        normalized = " ".join(identity.group(1).casefold().split()).strip(" ;.")
        if normalized:
            identities[f"S{owner_id}"] = normalized
    return identities


def _skill_body(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(
            f"Required MiniMax-H3 prompt skill is missing: {path}. "
            "After reviewing and accepting the upstream MiniMax-H3 license, run "
            "`MINIMAX_H3_AUTHORIZED=1 scripts/setup/setup_third_party.sh h3`, "
            "or set MINIMAX_H3_PROMPT_SKILL_DIR to an existing official "
            "h3-prompt-writing skill directory."
        )
    value = path.read_text(encoding="utf-8").strip()
    if value.startswith("---"):
        parts = value.split("---", 2)
        if len(parts) == 3:
            return parts[2].strip()
    return value


def _skill_bundle(
    *,
    official_skill_path: Path,
    official_ref_path: Path,
    policy_skill_path: Path,
) -> str:
    """Load the reviewed runtime digest, not three overlapping full manuals.

    Official paths remain provenance for the digest and published metadata.
    An explicitly configured policy file still replaces the default policy.
    """
    key = tuple(
        str(Path(path).expanduser().resolve())
        for path in (official_skill_path, official_ref_path, policy_skill_path)
    )
    with _STATIC_INPUT_CACHE_LOCK:
        cached = _SKILL_BUNDLE_CACHE.get(key)
        if cached is not None:
            return cached
        policy_skill = _skill_body(Path(key[2]))
        cached = policy_skill
        _SKILL_BUNDLE_CACHE[key] = cached
        return cached


def _strip_fence(value: str) -> str:
    match = re.fullmatch(r"```(?:text)?\s*(.*?)\s*```", value, flags=re.DOTALL)
    return match.group(1).strip() if match else value


def _redact_image_payloads(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    safe = json.loads(json.dumps(messages))
    for message in safe:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "image_url":
                continue
            image_url = item.get("image_url")
            if isinstance(image_url, dict) and str(image_url.get("url") or "").startswith("data:"):
                image_url["url"] = "<embedded-image-data>"
    return safe
