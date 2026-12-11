"""Shared production paths, media records, durations, and transition specifications."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from shortdrama_pipeline.core.io_utils import relative_path_for_media
from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.providers.base import AssetResult
from shortdrama_pipeline.providers.local import _probe_duration


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_final_transition_specs(plan: StoryPlan) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for index, shot in enumerate(plan.shots[:-1]):
        next_shot = plan.shots[index + 1]
        spec = {
            "from_shot_id": shot.id,
            "to_shot_id": next_shot.id,
        }
        if isinstance(shot.transition_to_next, dict):
            spec.update(shot.transition_to_next)
        specs.append(spec)
    return specs


def _safe_filename(value: str) -> str:
    cleaned = re.sub(r"[\\/:*?\"<>|\s]+", "_", value.strip())
    cleaned = cleaned.strip("._")
    return cleaned or "asset"


def _path_relative_for_media(path: Path) -> str:
    return relative_path_for_media(path, root=PROJECT_ROOT)


def _media_url_for_path(path: Path) -> str:
    rel = _path_relative_for_media(path)
    if rel.startswith("/"):
        return ""
    return f"/media/{Path(rel).as_posix()}"


def _provider_reference_images(result: AssetResult | None) -> list[str]:
    if result is None or not isinstance(result.metadata, dict):
        return []
    values = result.metadata.get("reference_images")
    if not isinstance(values, list):
        return []
    return [str(item) for item in values if str(item)]


def _looks_like_video_file(path: Path) -> bool:
    try:
        if path.stat().st_size < 1024:
            return False
        with path.open("rb") as stream:
            header = stream.read(32)
    except OSError:
        return False
    return b"ftyp" in header or header.startswith(b"\x1aE\xdf\xa3")


def minimum_native_output_duration(
    resolved_duration: float,
    dialogue_cues: list[dict[str, Any]],
    i2v_config: dict[str, Any],
) -> float:
    """Preserve the planned duration and every configured dialogue-tail guard."""
    required = max(0.05, float(resolved_duration))
    valid_cues = [cue for cue in dialogue_cues if isinstance(cue, dict)]
    if not valid_cues:
        return required
    last_dialogue_end = max(
        float(cue.get("end_seconds") or 0.0) for cue in valid_cues
    )
    tail = max(
        0.0,
        float(i2v_config.get("dialogue_tail_silence_seconds", 0.75)),
    )
    return max(required, last_dialogue_end + tail)


def _media_duration_status(
    path: Path,
    expected_seconds: Any,
    *,
    tolerance_seconds: float = 0.25,
) -> tuple[bool, float, float]:
    try:
        expected = float(expected_seconds or 0.0)
    except (TypeError, ValueError):
        return True, 0.0, 0.0
    if expected <= 0:
        return True, 0.0, expected
    actual = _probe_duration(path)
    tolerance = max(float(tolerance_seconds), expected * 0.02)
    return actual > 0 and abs(actual - expected) <= tolerance, actual, expected


def _safe_filename_token(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", str(value or "").strip())
    token = token.strip("_-")
    return token[:32] or "speaker"


def _positive_float(value: Any, *, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if number > 0 else default


def _positive_int(value: Any, *, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return number if number > 0 else default


def _tts_voice_for_config(config: dict[str, Any], voice: str) -> str:
    """Pass the LLM-authored voice brief to the provider without recasting it."""
    return str(voice or "").strip()


def _existing_asset(path: Path, kind: str, metadata: dict[str, Any]) -> AssetResult:
    return AssetResult(path=path, provider="existing", kind=kind, metadata=metadata)
