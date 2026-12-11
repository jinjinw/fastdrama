"""Narration text, alignment, timing, and audio processing helpers."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from shortdrama_pipeline.core.io_utils import ensure_dir, read_json
from shortdrama_pipeline.media.intro import intro_enabled, intro_narration_text
from shortdrama_pipeline.core.models import Shot, StoryPlan, dialogue_chinese_caption
from shortdrama_pipeline.planning.prompts import build_shot_subtitle
from shortdrama_pipeline.providers.local import (
    _ffmpeg_env,
    _ffmpeg_executable,
    _probe_duration,
    _run_command,
)
from .dialogue import _localized_dialogue_text, _speech_audio_enabled
from .media_utils import _positive_float, _positive_int, _tts_voice_for_config


VOICEOVER_SELECTION_CACHE_VERSION = "voice_design_v4_age_locked"


def _full_video_voiceover_enabled(config: dict[str, Any]) -> bool:
    if not _speech_audio_enabled(config):
        return False
    tts_cfg = config.get("tts") if isinstance(config.get("tts"), dict) else {}
    return bool(tts_cfg.get("full_video_voiceover") or tts_cfg.get("continuous_voiceover"))


def _narrated_montage_enabled(config: dict[str, Any]) -> bool:
    i2v_cfg = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
    return bool(
        i2v_cfg.get("narrated_montage")
        or str(i2v_cfg.get("delivery_mode") or i2v_cfg.get("mode") or "").strip().lower()
        == "narrated_montage"
        or str(i2v_cfg.get("provider") or "").strip().lower()
        in {"narrated-montage", "montage-slideshow"}
    )


def _select_montage_beat_reference_records(
    reference_records: list[dict[str, Any]],
    required_ids: set[str],
    shot_anchor_record: dict[str, Any],
    *,
    max_entity_references: int = 4,
) -> list[dict[str, Any]]:
    """Keep one useful image per visible entity plus the shot continuity anchor."""
    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for record in reference_records:
        if not isinstance(record, dict):
            continue
        kind = str(record.get("kind") or "").strip()
        reference_id = str(record.get("id") or "").strip()
        full_id = f"{kind}:{reference_id}" if kind and reference_id else reference_id
        if full_id not in required_ids or full_id in seen_ids:
            continue
        item = dict(record)
        item["required"] = True
        item["context"] = False
        item["requirement"] = "required_visible"
        selected.append(item)
        seen_ids.add(full_id)
        if len(selected) >= max(1, max_entity_references):
            break
    selected.append(dict(shot_anchor_record))
    return selected


def _montage_beat_metadata(
    storyboard_metadata: dict[str, Any],
    beat: Any,
    required_ids: set[str],
) -> dict[str, Any]:
    """Project a shot-level judge contract down to one editorial beat."""
    metadata = dict(storyboard_metadata)
    ordered_required = [
        item
        for item in storyboard_metadata.get("required_reference_ids", [])
        if str(item) in required_ids
    ]
    original_required = [
        str(item) for item in storyboard_metadata.get("required_reference_ids", [])
    ]
    context_ids = [item for item in original_required if item not in required_ids]
    embedded_ids = [
        item
        for item in (storyboard_metadata.get("generation_contract", {}) or {}).get(
            "embedded_reference_ids", []
        )
        if str(item) in required_ids
    ]
    embedded_set = {str(item) for item in embedded_ids}
    contract = dict(storyboard_metadata.get("generation_contract", {}) or {})
    anchors = dict(contract.get("identity_anchors", {}) or {})
    contract.update(
        {
            "required_reference_ids": ordered_required,
            "physical_reference_ids": [
                item
                for item in ordered_required
                if not item.startswith("scene:") and item not in embedded_set
            ],
            "embedded_reference_ids": embedded_ids,
            "context_reference_ids": context_ids,
            "identity_anchors": {
                key: value for key, value in anchors.items() if key in required_ids
            },
        }
    )
    metadata.update(
        {
            "subjects": [
                item.split(":", 1)[1]
                for item in ordered_required
                if item.startswith("subject:")
            ],
            "props": [
                item.split(":", 1)[1]
                for item in ordered_required
                if item.startswith("prop:")
            ],
            "required_reference_ids": ordered_required,
            "context_reference_ids": context_ids,
            "generation_contract": contract,
            "visual_directive": {
                "shot_size_and_angle": str(getattr(beat, "composition", "") or ""),
                "focus": str(getattr(beat, "emphasis", "") or ""),
                "action_moment": str(getattr(beat, "description", "") or ""),
                "visible_subject_ids": [
                    item.split(":", 1)[1]
                    for item in ordered_required
                    if item.startswith("subject:")
                ],
                "visible_prop_ids": [
                    item.split(":", 1)[1]
                    for item in ordered_required
                    if item.startswith("prop:")
                ],
            },
        }
    )
    return metadata


def _full_video_dialogue_voiceover_enabled(config: dict[str, Any]) -> bool:
    tts_cfg = config.get("tts") if isinstance(config.get("tts"), dict) else {}
    if "full_video_dialogue_voiceover" in tts_cfg:
        return bool(tts_cfg.get("full_video_dialogue_voiceover"))
    if "include_dialogues_in_full_voiceover" in tts_cfg:
        return bool(tts_cfg.get("include_dialogues_in_full_voiceover"))
    return False


def _full_video_multivoice_enabled(segments: list[dict[str, Any]], config: dict[str, Any]) -> bool:
    if not _full_video_dialogue_voiceover_enabled(config):
        return False
    return any(str(segment.get("kind") or "") == "dialogue" for segment in segments)


def _full_video_script_lines(segments: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for segment in segments:
        text = str(segment.get("caption_text") or segment.get("text") or "").strip()
        if not text:
            continue
        kind = str(segment.get("kind") or "").strip()
        if kind == "intro":
            lines.append(f"[开场旁白] {text}")
        elif kind == "dialogue":
            lines.append(text)
        else:
            lines.append(f"[旁白] {text}")
    return lines


def _full_video_segment_voice_fingerprint(segments: list[dict[str, Any]]) -> str:
    relevant = [
        {
            "segment_id": str(segment.get("segment_id") or ""),
            "kind": str(segment.get("kind") or ""),
            "speaker": str(segment.get("speaker") or ""),
            "voice": str(segment.get("voice") or ""),
            "text": str(segment.get("text") or ""),
            "narration_delivery": list(segment.get("narration_delivery") or []),
        }
        for segment in segments
    ]
    return json.dumps(relevant, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _voiceover_selection_signature(config: dict[str, Any]) -> str:
    tts = config.get("tts") if isinstance(config.get("tts"), dict) else {}
    payload = {
        "version": VOICEOVER_SELECTION_CACHE_VERSION,
        "provider": tts.get("provider"),
        "model_id": tts.get("model_id"),
        "language_code": tts.get("language_code"),
        "output_format": tts.get("output_format"),
        "voice_id": tts.get("voice_id"),
        "voice_ids": tts.get("voice_ids"),
        "seed": tts.get("seed"),
        "voice_settings": tts.get("voice_settings"),
        "use_narration_delivery_tags": tts.get("use_narration_delivery_tags"),
        "character_voice_ids": tts.get("character_voice_ids"),
        "character_voice_groups": tts.get("character_voice_groups"),
        "auto_assign_character_voices": tts.get("auto_assign_character_voices"),
        "auto_design_character_voices": tts.get("auto_design_character_voices"),
        "auto_fetch_character_voices": tts.get("auto_fetch_character_voices"),
        "character_voice_ids_env": tts.get("character_voice_ids_env"),
        "voice_design_model_id": tts.get("voice_design_model_id"),
        "voice_design_auto_generate_text": tts.get("voice_design_auto_generate_text"),
        "voice_design_should_enhance": tts.get("voice_design_should_enhance"),
        "voice_design_guidance_scale": tts.get("voice_design_guidance_scale"),
        "voice_design_quality": tts.get("voice_design_quality"),
        "voice_design_loudness": tts.get("voice_design_loudness"),
        "voice_design_seed": tts.get("voice_design_seed"),
        "voice_design_reuse_saved_voices": tts.get("voice_design_reuse_saved_voices"),
        "full_video_segment_pause_seconds": tts.get("full_video_segment_pause_seconds"),
        "full_video_dialogue_pause_seconds": tts.get("full_video_dialogue_pause_seconds"),
        "full_video_shot_pause_seconds": tts.get("full_video_shot_pause_seconds"),
        "full_video_intro_pause_seconds": tts.get("full_video_intro_pause_seconds"),
        "full_video_tts_chunked": tts.get("full_video_tts_chunked"),
        "full_video_tts_force_chunked": tts.get("full_video_tts_force_chunked", False),
        "full_video_tts_prefer_single_request": tts.get(
            "full_video_tts_prefer_single_request",
            True,
        ),
        "full_video_tts_single_request_max_chars": tts.get(
            "full_video_tts_single_request_max_chars",
            3000,
        ),
        "full_video_tts_chunk_threshold_chars": tts.get("full_video_tts_chunk_threshold_chars"),
        "full_video_tts_chunk_chars": tts.get("full_video_tts_chunk_chars"),
        "full_video_tts_chunk_crossfade_seconds": tts.get(
            "full_video_tts_chunk_crossfade_seconds"
        ),
        "full_video_tts_consistent_chunk_delivery": tts.get(
            "full_video_tts_consistent_chunk_delivery",
            True,
        ),
        "full_video_tts_chunking_algorithm": "single_request_preferred_v1",
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _voiceover_speed_meta_payload(
    config: dict[str, Any],
    speed: float,
    segments: list[dict[str, Any]],
    source_audio: Path,
    output_audio: Path,
) -> dict[str, Any]:
    return {
        "postprocess_speed": speed,
        "segment_voice_fingerprint": _full_video_segment_voice_fingerprint(segments),
        "voice_selection_signature": _voiceover_selection_signature(config),
        "source_audio": str(source_audio),
        "output_audio": str(output_audio),
    }


def _prepare_full_voiceover_intro_duration(plan: StoryPlan, config: dict[str, Any]) -> None:
    intro_cfg = config.setdefault("intro", {})
    if not isinstance(intro_cfg, dict):
        return
    text = intro_narration_text(plan, config)
    readable_chars = max(1, len([char for char in text if not char.isspace()]))
    i2v_cfg = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
    chars_per_second = _positive_float(i2v_cfg.get("chars_per_second"), default=6.8)
    target_duration = readable_chars / chars_per_second + _positive_float(intro_cfg.get("padding_seconds"), default=0.35)
    keyframes = _positive_int(intro_cfg.get("max_keyframes"), default=4)
    keyframe_seconds = _positive_float(intro_cfg.get("keyframe_seconds"), default=0.42)
    flash_duration = keyframes * keyframe_seconds
    intro_cfg["cover_min_seconds"] = max(
        _positive_float(intro_cfg.get("cover_min_seconds"), default=1.4),
        target_duration - flash_duration,
    )


def _apply_full_video_sync_durations(plan: StoryPlan, config: dict[str, Any], timing: dict[str, Any]) -> None:
    segments = timing.get("segments") if isinstance(timing, dict) else []
    if not isinstance(segments, list):
        return
    display_durations = _full_video_segment_display_durations(timing)
    shot_display_durations: dict[int, float] = {}
    shot_by_index = {index: shot for index, shot in enumerate(plan.shots, start=1)}
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        try:
            duration = float(segment.get("end") or 0.0) - float(segment.get("start") or 0.0)
        except (TypeError, ValueError):
            continue
        if duration <= 0:
            continue
        raw_index = segment.get("index")
        segment_index = int(raw_index) if raw_index is not None else -1
        display_duration = display_durations.get(segment_index, duration)
        kind = str(segment.get("kind") or "").strip()
        if kind == "intro":
            intro_cfg = config.setdefault("intro", {})
            if isinstance(intro_cfg, dict):
                intro_cfg["sync_duration_seconds"] = max(0.05, display_duration)
            continue
        try:
            shot_index = int(segment.get("shot_index") or 0)
        except (TypeError, ValueError):
            shot_index = 0
        if shot_index:
            shot_display_durations[shot_index] = shot_display_durations.get(shot_index, 0.0) + max(0.0, display_duration)
    for shot_index, display_duration in shot_display_durations.items():
        shot = shot_by_index.get(shot_index)
        if shot is not None:
            shot.duration_seconds = max(0.05, display_duration)


def _full_video_narration_segments(plan: StoryPlan, config: dict[str, Any]) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    language = _voiceover_language(plan, config)
    narrator_speaker, narrator_voice = _narration_speaker_and_voice_for_plan(config, plan)
    if intro_enabled(config):
        intro_text = _complete_spoken_segment(
            _localized_intro_narration(plan, config, language),
            language=language,
        )
        if intro_text:
            segments.append(
                {
                    "segment_id": "intro",
                    "kind": "intro",
                    "speaker": narrator_speaker,
                    "voice": narrator_voice,
                    "language": language,
                    "text": intro_text,
                    "caption_text": str(getattr(plan.intro, "narration", "") or intro_text).strip(),
                    "caption_text_en": str(getattr(plan.intro, "narration_en", "") or "").strip(),
                    "narration_delivery": ["storyteller", "suspenseful"],
                }
            )
    include_dialogue = _full_video_dialogue_voiceover_enabled(config)
    for index, shot in enumerate(plan.shots, start=1):
        text = _complete_spoken_segment(
            _localized_shot_narration(shot, language),
            language=language,
        )
        if not text:
            text = _complete_spoken_segment(shot.description, language=language)
        if text:
            segments.append(
                {
                    "segment_id": f"{shot.id}_narration",
                    "kind": "shot_narration",
                    "shot_id": shot.id,
                    "shot_index": index,
                    "speaker": narrator_speaker,
                    "voice": narrator_voice,
                    "language": language,
                    "text": text,
                    "caption_text": str(getattr(shot, "narration", "") or text).strip(),
                    "caption_text_en": str(getattr(shot, "narration_en", "") or "").strip(),
                    "narration_delivery": list(shot.narration_delivery or []),
                }
            )
        if include_dialogue:
            for line_index, line in enumerate(shot.dialogues, start=1):
                dialogue_text = _localized_dialogue_text(line, language).strip()
                if not dialogue_text:
                    continue
                speaker = str(line.speaker or "").strip() or "角色"
                dialogue_text = _strip_dialogue_speaker_prefix(speaker, dialogue_text, language=language)
                segments.append(
                    {
                        "segment_id": f"{shot.id}_dialogue_{line_index:02d}",
                        "kind": "dialogue",
                        "shot_id": shot.id,
                        "shot_index": index,
                        "speaker": speaker,
                        "voice": str(line.voice or "").strip(),
                        "language": language,
                        "text": dialogue_text,
                        "caption_text": _dialogue_caption_text(
                            speaker,
                            dialogue_chinese_caption(line) or dialogue_text,
                            language="zh",
                        ),
                        "caption_text_en": _dialogue_caption_text(
                            speaker,
                            str(getattr(line, "text_en", "") or "").strip(),
                            language="en",
                        ),
                        "dialogue_index": line_index,
                    }
                )
    return segments


def _narration_speaker_and_voice_for_plan(config: dict[str, Any], plan: StoryPlan) -> tuple[str, str]:
    base_voice = str(plan.narration_voice or "").strip()
    if not _plan_uses_first_person(plan):
        return "旁白", _tts_voice_for_config(config, base_voice)
    subject = _pov_subject_for_plan(plan)
    perspective = plan.perspective_plan if isinstance(plan.perspective_plan, dict) else {}
    speaker = (
        str(getattr(subject, "name", "") or "").strip()
        or str(perspective.get("pov_subject_hint") or "").strip()
        or "第一视角主角"
    )
    voice_parts = [
        base_voice,
        "first-person character narrator",
        "natural conversational Chinese inner monologue",
        "not an announcer, not a detached narrator",
    ]
    if subject is not None:
        voice_parts.extend(
            [
                str(subject.role or "").strip(),
                str(subject.description or "").strip(),
                _compact_visual_spec(subject.visual_spec),
            ]
        )
    voice = "；".join(part for part in voice_parts if part)
    return speaker, _tts_voice_for_config(config, voice)


def _complete_spoken_segment(text: str, *, language: str) -> str:
    value = str(text or "").strip()
    if not value:
        return ""
    terminal_pattern = r"[。！？!?]" if language == "zh" else r"[.!?]"
    if re.search(f"{terminal_pattern}[”’\"']?$", value):
        return value
    matches = list(re.finditer(terminal_pattern, value))
    if matches:
        complete = value[: matches[-1].end()].strip()
        if len(complete) >= max(8, int(len(value) * 0.35)):
            return complete
    punctuation = "。" if language == "zh" else "."
    return f"{value.rstrip('，,；;：: ')}{punctuation}"


def _plan_uses_first_person(plan: StoryPlan) -> bool:
    perspective = plan.perspective_plan if isinstance(plan.perspective_plan, dict) else {}
    mode = str(perspective.get("mode") or "").strip().lower()
    narration_person = str(perspective.get("narration_person") or "").strip().lower()
    return any(
        value in {"first_person", "first-person", "first person", "pov", "point of view", "第一人称", "第一视角", "主观视角"}
        for value in (mode, narration_person)
    )


def _pov_subject_for_plan(plan: StoryPlan) -> Any | None:
    subjects = list(plan.subjects or [])
    if not subjects:
        return None
    by_id = {str(subject.id or "").strip(): subject for subject in subjects if str(subject.id or "").strip()}
    by_name = {str(subject.name or "").strip(): subject for subject in subjects if str(subject.name or "").strip()}
    perspective = plan.perspective_plan if isinstance(plan.perspective_plan, dict) else {}
    candidates: list[str] = [
        str(perspective.get("pov_subject_id") or "").strip(),
        str(perspective.get("pov_subject_hint") or "").strip(),
    ]
    for shot in plan.shots:
        directive = shot.visual_directive if isinstance(shot.visual_directive, dict) else {}
        candidates.append(str(directive.get("pov_subject_id") or "").strip())
    for candidate in candidates:
        if not candidate:
            continue
        if candidate in by_id:
            return by_id[candidate]
        if candidate in by_name:
            return by_name[candidate]
    return None


def _compact_visual_spec(value: Any) -> str:
    if not isinstance(value, dict) or not value:
        return ""
    parts: list[str] = []
    for key in ("type", "appearance", "clothing_or_material", "colors", "temperament", "unique_marks"):
        text = str(value.get(key) or "").strip()
        if text:
            parts.append(text)
    return "，".join(parts)


def _voiceover_language(plan: StoryPlan, config: dict[str, Any]) -> str:
    planned = _normalize_voiceover_language(
        getattr(plan, "voiceover_language", "") or getattr(plan, "subtitle_language", "")
    )
    if planned in {"zh", "en"}:
        return planned
    configured = _configured_subtitle_language(config)
    if configured in {"zh", "en"}:
        return configured
    return "zh"


def _configured_subtitle_language(config: dict[str, Any]) -> str:
    candidates: list[Any] = []
    i2v = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
    tts = config.get("tts") if isinstance(config.get("tts"), dict) else {}
    for key in ("subtitle_language", "caption_language", "burn_subtitle_language"):
        candidates.append(i2v.get(key))
    for key in ("voiceover_language", "tts_language", "subtitle_language"):
        candidates.append(tts.get(key))
    candidates.append(config.get("subtitle_language"))
    candidates.append(config.get("voiceover_language"))
    for value in candidates:
        normalized = str(value or "").strip().lower()
        if normalized in {"zh", "cn", "chinese", "mandarin", "中文", "汉语", "普通话"}:
            return "zh"
        if normalized in {"en", "eng", "english", "英文", "英语"}:
            return "en"
        if normalized in {"auto", "default", ""}:
            continue
    return "auto"


def _normalize_voiceover_language(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    if normalized in {"zh", "cn", "chinese", "mandarin", "中文", "汉语", "普通话"}:
        return "zh"
    if normalized in {"en", "eng", "english", "英文", "英语"}:
        return "en"
    return ""


def _localized_intro_narration(plan: StoryPlan, config: dict[str, Any], language: str) -> str:
    return intro_narration_text(plan, config, language=language).strip()


def _localized_shot_narration(shot: Shot, language: str) -> str:
    if language == "en":
        return str(getattr(shot, "narration_en", "") or "").strip() or build_shot_subtitle(shot).strip()
    return build_shot_subtitle(shot).strip()


def dialogue_tts_metadata(
    config: dict[str, Any],
    shot: Any,
    line: Any,
) -> dict[str, Any]:
    tts_cfg = config.get("tts") if isinstance(config.get("tts"), dict) else {}
    performance = (
        tts_cfg.get("dialogue_performance")
        if isinstance(tts_cfg.get("dialogue_performance"), dict)
        else {}
    )
    tags = [
        str(tag).strip()
        for tag in (
            getattr(line, "performance_tags", None)
            or getattr(shot, "narration_delivery", None)
            or []
        )
        if str(tag).strip()
    ][:2]
    metadata: dict[str, Any] = {
        "intent": str(getattr(line, "intent", "") or "").strip(),
        "narration_delivery": tags,
        "skip_text_prefix": True,
        "skip_audio_tags": not bool(tags),
        "speech_only": True,
    }
    if performance:
        metadata["narration_style"] = {
            key: performance[key]
            for key in (
                "stability",
                "similarity_boost",
                "style",
                "speed",
                "use_speaker_boost",
            )
            if key in performance
        }
    return metadata


def _dialogue_caption_text(speaker: str, text: str, *, language: str = "zh") -> str:
    speaker = str(speaker or "").strip()
    text = str(text or "").strip()
    if not text:
        return ""
    if not speaker:
        return text
    return f"{speaker}: {text}" if language == "en" else f"{speaker}：{text}"


def _strip_dialogue_speaker_prefix(speaker: str, text: str, *, language: str = "zh") -> str:
    speaker = str(speaker or "").strip()
    text = str(text or "").strip()
    if not speaker or not text:
        return text
    if language == "en":
        lower = text.casefold()
        prefixes = (
            f"{speaker}:",
            f"{speaker}：",
            f"{speaker} says:",
            f"{speaker} says,",
            f"{speaker} says",
        )
        for prefix in prefixes:
            if lower.startswith(prefix.casefold()):
                return text[len(prefix) :].lstrip(" \t:：,，")
        return text
    prefixes = (
        f"{speaker}：",
        f"{speaker}:",
        f"{speaker}说：",
        f"{speaker}说:",
        f"{speaker}说",
    )
    for prefix in prefixes:
        if text.startswith(prefix):
            return text[len(prefix) :].lstrip(" \t:：,，")
    return text


def _full_video_segment_display_durations(timing: dict[str, Any]) -> dict[int, float]:
    segments = timing.get("segments") if isinstance(timing, dict) else []
    if not isinstance(segments, list):
        return {}
    try:
        audio_duration = float(timing.get("audio_duration_seconds") or 0.0)
    except (TypeError, ValueError):
        audio_duration = 0.0
    result: dict[int, float] = {}
    for position, segment in enumerate(segments):
        if not isinstance(segment, dict):
            continue
        try:
            index = int(segment.get("index") or position)
            start = float(segment.get("start") or 0.0)
            speech_end = float(segment.get("end") or start)
        except (TypeError, ValueError):
            continue
        next_start = None
        for next_segment in segments[position + 1 :]:
            if not isinstance(next_segment, dict):
                continue
            try:
                next_start = float(next_segment.get("start") or 0.0)
            except (TypeError, ValueError):
                continue
            break
        if next_start is None:
            display_end = max(audio_duration, speech_end)
        else:
            display_end = max(speech_end, next_start)
        display_start = 0.0 if position == 0 else start
        result[index] = max(0.05, display_end - display_start)
    return result


def _full_video_timing(
    *,
    segment_texts: list[str],
    alignment_payload: dict[str, Any],
    audio_duration: float,
    video_duration: float,
) -> dict[str, Any]:
    spans = _segment_text_spans(segment_texts)
    alignment = _alignment_times("\n".join(segment_texts), alignment_payload)
    if alignment:
        starts = alignment["starts"]
        ends = alignment["ends"]
        segments = []
        for span in spans:
            start_char = int(span["start_char"])
            end_char = int(span["end_char"])
            indices = [
                index
                for index in range(start_char, min(end_char, len(starts)))
                if starts[index] is not None and ends[index] is not None
            ]
            if indices:
                start = float(starts[indices[0]])
                end = float(ends[indices[-1]])
            else:
                start = audio_duration * start_char / max(1, len("\n".join(segment_texts)))
                end = audio_duration * end_char / max(1, len("\n".join(segment_texts)))
            if end <= start:
                end = min(audio_duration, start + 0.01)
            segments.append(
                {
                    "index": int(span["index"]),
                    "start": max(0.0, start),
                    "end": min(audio_duration, end),
                    "text": span["text"],
                }
            )
        return {
            "source": "elevenlabs_character_alignment",
            "audio_duration_seconds": audio_duration,
            "video_duration_seconds": video_duration,
            "segments": _monotonic_segments(segments, audio_duration),
        }
    return _proportional_full_video_timing(segment_texts, audio_duration, video_duration)


def _segment_text_spans(texts: list[str]) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    cursor = 0
    for index, text in enumerate(texts):
        start = cursor
        end = start + len(text)
        spans.append({"index": index, "start_char": start, "end_char": end, "text": text})
        cursor = end + 1
    return spans


def _alignment_times(full_text: str, payload: dict[str, Any]) -> dict[str, list[float | None]] | None:
    if not isinstance(payload, dict):
        return None
    alignment = payload.get("normalized_alignment") if isinstance(payload.get("normalized_alignment"), dict) else payload.get("alignment")
    if not isinstance(alignment, dict):
        return None
    chars = alignment.get("characters") if isinstance(alignment.get("characters"), list) else []
    starts = _alignment_time_values(alignment, "character_start_times_seconds", "character_start_times_ms")
    ends = _alignment_time_values(alignment, "character_end_times_seconds", "character_end_times_ms")
    if not starts or not ends:
        return None
    if chars:
        chars, starts, ends = _strip_audio_tags_from_alignment(chars, starts, ends)
    length = min(len(full_text), len(starts), len(ends))
    if length <= 0:
        return None
    if chars:
        joined = "".join(str(char) for char in chars[:length])
        if joined and full_text[: min(len(joined), len(full_text))] != joined[: min(len(joined), len(full_text))]:
            return None
    return {"starts": starts[:length], "ends": ends[:length]}


def _strip_audio_tags_from_alignment(
    chars: list[Any],
    starts: list[float | None],
    ends: list[float | None],
) -> tuple[list[str], list[float | None], list[float | None]]:
    kept_chars: list[str] = []
    kept_starts: list[float | None] = []
    kept_ends: list[float | None] = []
    inside_tag = False
    saw_tag = False
    for char, start, end in zip(chars, starts, ends):
        value = str(char)
        if value == "[":
            inside_tag = True
            saw_tag = True
            continue
        if inside_tag:
            if value == "]":
                inside_tag = False
            continue
        kept_chars.append(value)
        kept_starts.append(start)
        kept_ends.append(end)
    if saw_tag:
        while kept_chars and kept_chars[0].isspace():
            kept_chars.pop(0)
            kept_starts.pop(0)
            kept_ends.pop(0)
    return kept_chars, kept_starts, kept_ends


def _alignment_time_values(alignment: dict[str, Any], seconds_key: str, ms_key: str) -> list[float | None]:
    raw = alignment.get(seconds_key)
    divisor = 1.0
    if not isinstance(raw, list):
        raw = alignment.get(ms_key)
        divisor = 1000.0
    if not isinstance(raw, list):
        return []
    values: list[float | None] = []
    for item in raw:
        try:
            values.append(float(item) / divisor)
        except (TypeError, ValueError):
            values.append(None)
    return values


def _monotonic_segments(segments: list[dict[str, Any]], duration: float) -> list[dict[str, Any]]:
    previous_end = 0.0
    for index, segment in enumerate(segments):
        start = max(previous_end, float(segment.get("start") or 0.0))
        end = max(start + 0.01, float(segment.get("end") or start + 0.01))
        if index == len(segments) - 1:
            end = max(end, duration)
        segment["start"] = min(duration, start)
        segment["end"] = min(duration, end)
        previous_end = float(segment["end"])
    return segments


def _proportional_full_video_timing(
    segment_texts: list[str],
    audio_duration: float,
    video_duration: float,
) -> dict[str, Any]:
    weights = [max(1, len([char for char in text if not char.isspace()])) for text in segment_texts]
    total = max(1, sum(weights))
    cursor = 0.0
    segments = []
    for index, (text, weight) in enumerate(zip(segment_texts, weights)):
        if index == len(segment_texts) - 1:
            end = audio_duration
        else:
            end = min(audio_duration, cursor + audio_duration * weight / total)
        if end <= cursor:
            end = min(audio_duration, cursor + 0.01)
        segments.append({"index": index, "start": cursor, "end": end, "text": text})
        cursor = end
    return {
        "source": "proportional_text_length",
        "audio_duration_seconds": audio_duration,
        "video_duration_seconds": video_duration,
        "segments": segments,
    }


def _full_video_voiceover_speed(config: dict[str, Any]) -> float:
    tts = config.get("tts") if isinstance(config.get("tts"), dict) else {}
    for key in (
        "full_video_audio_speed",
        "full_video_playback_speed",
        "full_video_speed",
        "voiceover_speed",
        "postprocess_speed",
    ):
        if key in tts:
            return max(0.25, min(4.0, _positive_float(tts.get(key), default=1.0)))
    return 1.0


def _full_video_tts_chunks(segment_texts: list[str], max_chars: int) -> list[list[str]]:
    return [[segment_texts[index] for index in indexes] for indexes in _full_video_tts_index_chunks(segment_texts, max_chars)]


def _full_video_tts_chunking_enabled(tts_cfg: dict[str, Any], readable_chars: int) -> bool:
    if bool(tts_cfg.get("full_video_tts_force_chunked", False)):
        return True
    prefer_single_request = bool(
        tts_cfg.get("full_video_tts_prefer_single_request", True)
    )
    single_request_max_chars = _positive_int(
        tts_cfg.get("full_video_tts_single_request_max_chars"),
        default=3000,
    )
    if prefer_single_request and readable_chars <= single_request_max_chars:
        return False
    chunk_threshold = _positive_int(
        tts_cfg.get("full_video_tts_chunk_threshold_chars"),
        default=1800,
    )
    if "full_video_tts_chunked" in tts_cfg:
        return bool(tts_cfg.get("full_video_tts_chunked"))
    return readable_chars >= chunk_threshold


def _full_video_tts_index_chunks(segment_texts: list[str], max_chars: int) -> list[list[int]]:
    max_chars = max(200, int(max_chars or 900))
    chunks: list[list[int]] = []
    current: list[int] = []
    current_chars = 0
    for index, text in enumerate(segment_texts):
        text = str(text or "")
        text_chars = len([char for char in text if not char.isspace()])
        extra = text_chars + (1 if current else 0)
        if current and current_chars + extra > max_chars:
            chunks.append(current)
            current = [index]
            current_chars = text_chars
        else:
            current.append(index)
            current_chars += extra
    if current:
        chunks.append(current)
    # Greedy packing can leave only one or two short segments in the final
    # request. Separate TTS calls with a very small tail are prone to a
    # noticeable prosody/timbre reset, so rebalance adjacent chunks while
    # preserving segment boundaries and the configured request limit.
    for chunk_index in range(len(chunks) - 1, 0, -1):
        left = chunks[chunk_index - 1]
        right = chunks[chunk_index]
        while len(left) > 1:
            current_difference = abs(
                _full_video_chunk_readable_chars(segment_texts, left)
                - _full_video_chunk_readable_chars(segment_texts, right)
            )
            candidate = left[-1]
            next_left = left[:-1]
            next_right = [candidate, *right]
            next_right_chars = _full_video_chunk_readable_chars(segment_texts, next_right)
            next_difference = abs(
                _full_video_chunk_readable_chars(segment_texts, next_left)
                - next_right_chars
            )
            if next_right_chars > max_chars or next_difference >= current_difference:
                break
            left[:] = next_left
            right[:] = next_right
    return chunks


def _full_video_chunk_readable_chars(segment_texts: list[str], indexes: list[int]) -> int:
    return sum(
        len([char for char in str(segment_texts[index] or "") if not char.isspace()])
        for index in indexes
        if 0 <= index < len(segment_texts)
    ) + max(0, len(indexes) - 1)


def _chunk_narration_delivery(deliveries: list[list[str]], indexes: list[int]) -> list[str]:
    counts: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    for position, index in enumerate(indexes):
        values = deliveries[index] if 0 <= index < len(deliveries) else []
        for value in values:
            tag = str(value or "").strip()
            if not tag:
                continue
            key = tag.casefold()
            counts[key] = counts.get(key, 0) + 1
            first_seen.setdefault(key, position)
    ranked = sorted(counts, key=lambda key: (-counts[key], first_seen[key]))
    return ranked[:2] or ["conversational", "storyteller"]


def _full_video_timing_has_compressed_tail(
    segment_texts: list[str],
    timing: dict[str, Any],
    config: dict[str, Any],
) -> bool:
    segments = timing.get("segments") if isinstance(timing, dict) else []
    if not isinstance(segments, list) or not segments:
        return False
    tts_cfg = config.get("tts") if isinstance(config.get("tts"), dict) else {}
    max_chars_per_second = _positive_float(
        tts_cfg.get("full_video_max_aligned_chars_per_second"),
        default=24.0,
    )
    min_readable_chars = _positive_int(
        tts_cfg.get("full_video_min_alignment_check_chars"),
        default=16,
    )
    # Validate the entire track. Checking only the tail misses provider failures
    # where an intro or a middle paragraph is assigned a few milliseconds.
    for text, segment in zip(segment_texts, segments):
        readable_chars = len([char for char in str(text or "") if not char.isspace()])
        if readable_chars < min_readable_chars:
            continue
        try:
            duration = float(segment.get("end") or 0.0) - float(segment.get("start") or 0.0)
        except (TypeError, ValueError):
            continue
        if duration <= 0:
            return True
        if readable_chars / duration > max_chars_per_second:
            return True
    max_gap_seconds = _positive_float(
        tts_cfg.get("full_video_max_alignment_gap_seconds"),
        default=2.0,
    )
    for previous, current in zip(segments, segments[1:]):
        try:
            gap = float(current.get("start") or 0.0) - float(previous.get("end") or 0.0)
        except (TypeError, ValueError):
            continue
        if gap > max_gap_seconds:
            return True
    return False


def _voiceover_speed_meta_matches(path: Path, speed: float) -> bool:
    if abs(speed - 1.0) <= 0.001 and not path.exists():
        return True
    if not path.exists():
        return False
    try:
        data = read_json(path)
    except Exception:
        return False
    return abs(float(data.get("postprocess_speed") or 1.0) - speed) <= 0.001


def _voiceover_meta_matches(
    path: Path,
    speed: float,
    segments: list[dict[str, Any]],
    config: dict[str, Any],
) -> bool:
    if not _voiceover_speed_meta_matches(path, speed):
        return False
    try:
        data = read_json(path)
    except Exception:
        return False
    return (
        str(data.get("segment_voice_fingerprint") or "") == _full_video_segment_voice_fingerprint(segments)
        and str(data.get("voice_selection_signature") or "") == _voiceover_selection_signature(config)
    )


def _voiceover_alignment_text_matches(path: Path, expected_text: str) -> bool:
    if not path.exists():
        return False
    try:
        payload = read_json(path)
    except Exception:
        return False
    expected = _voiceover_text_fingerprint(expected_text)
    if not expected:
        return False
    request_text = str(payload.get("request_text") or "")
    if request_text:
        return _voiceover_text_fingerprint(request_text) == expected
    alignment = payload.get("normalized_alignment") if isinstance(payload.get("normalized_alignment"), dict) else payload.get("alignment")
    if not isinstance(alignment, dict):
        return False
    chars = alignment.get("characters") if isinstance(alignment.get("characters"), list) else []
    if not chars:
        return False
    return _voiceover_text_fingerprint("".join(str(char) for char in chars)) == expected


def _voiceover_text_fingerprint(text: str) -> str:
    without_audio_tags = re.sub(r"\[[^\]\n]{1,80}\]", "", str(text or ""))
    return re.sub(r"\s+", "", without_audio_tags.strip())


def _speed_adjust_audio(input_path: Path, output_path: Path, speed: float, config: dict[str, Any]) -> None:
    if input_path.resolve() == output_path.resolve() or abs(speed - 1.0) <= 0.001:
        return
    ffmpeg = _ffmpeg_executable()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is not available")
    joiner = config.get("joiner") if isinstance(config.get("joiner"), dict) else {}
    ensure_dir(output_path.parent)
    _run_command(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            "-filter:a",
            _atempo_filter(speed),
            "-vn",
            "-c:a",
            "libmp3lame" if output_path.suffix.lower() == ".mp3" else "aac",
            "-b:a",
            "128k",
            str(output_path),
        ],
        env=_ffmpeg_env(),
        srun=joiner.get("srun") if isinstance(joiner.get("srun"), dict) else {},
        job_name="full_voiceover_speed",
    )


def _full_video_segment_pause_seconds(
    previous_segment: dict[str, Any] | None,
    current_segment: dict[str, Any],
    config: dict[str, Any],
) -> float:
    if previous_segment is None:
        return 0.0
    tts_cfg = config.get("tts") if isinstance(config.get("tts"), dict) else {}
    default_pause = _positive_float(tts_cfg.get("full_video_segment_pause_seconds"), default=0.16)
    dialogue_pause = _positive_float(tts_cfg.get("full_video_dialogue_pause_seconds"), default=0.12)
    shot_pause = _positive_float(tts_cfg.get("full_video_shot_pause_seconds"), default=0.22)
    intro_pause = _positive_float(tts_cfg.get("full_video_intro_pause_seconds"), default=0.3)
    previous_kind = str(previous_segment.get("kind") or "").strip()
    current_kind = str(current_segment.get("kind") or "").strip()
    previous_shot = str(previous_segment.get("shot_id") or "").strip()
    current_shot = str(current_segment.get("shot_id") or "").strip()
    if previous_kind == "intro" or current_kind == "intro":
        pause = intro_pause
    elif previous_shot and current_shot and previous_shot != current_shot:
        pause = shot_pause
    elif previous_kind == "dialogue" or current_kind == "dialogue":
        pause = dialogue_pause
    else:
        pause = default_pause
    return max(0.0, min(1.0, float(pause)))


def _ensure_silence_audio(output_path: Path, duration_seconds: float, config: dict[str, Any]) -> Path:
    duration = max(0.01, min(2.0, float(duration_seconds or 0.0)))
    if output_path.exists() and _probe_duration(output_path) > 0:
        return output_path
    ffmpeg = _ffmpeg_executable()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is not available")
    ensure_dir(output_path.parent)
    joiner = config.get("joiner") if isinstance(config.get("joiner"), dict) else {}
    _run_command(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono",
            "-t",
            f"{duration:.3f}",
            "-c:a",
            "libmp3lame" if output_path.suffix.lower() == ".mp3" else "aac",
            "-b:a",
            "128k",
            str(output_path),
        ],
        env=_ffmpeg_env(),
        srun=joiner.get("srun") if isinstance(joiner.get("srun"), dict) else {},
        job_name="full_voiceover_silence",
    )
    return output_path


def _atempo_filter(speed: float) -> str:
    remaining = max(0.25, min(4.0, float(speed or 1.0)))
    filters: list[str] = []
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    filters.append(f"atempo={remaining:.6f}")
    return ",".join(filters)


def _scale_alignment_payload(payload: dict[str, Any], factor: float) -> dict[str, Any]:
    if not isinstance(payload, dict) or not payload:
        return {}
    scaled = json.loads(json.dumps(payload))
    for key in ("alignment", "normalized_alignment"):
        alignment = scaled.get(key)
        if not isinstance(alignment, dict):
            continue
        for time_key in (
            "character_start_times_seconds",
            "character_end_times_seconds",
            "character_start_times_ms",
            "character_end_times_ms",
        ):
            values = alignment.get(time_key)
            if not isinstance(values, list):
                continue
            next_values = []
            for value in values:
                try:
                    next_values.append(float(value) * factor)
                except (TypeError, ValueError):
                    next_values.append(value)
            alignment[time_key] = next_values
    scaled["postprocess_time_scale"] = factor
    return scaled


def _combine_chunk_alignment_payloads(
    chunk_texts: list[str],
    chunk_payloads: list[dict[str, Any]],
    chunk_durations: list[float],
    *,
    crossfade_seconds: float = 0.0,
) -> dict[str, Any]:
    combined_chars: list[str] = []
    combined_starts: list[float] = []
    combined_ends: list[float] = []
    offset = 0.0
    for chunk_index, (text, payload, duration) in enumerate(zip(chunk_texts, chunk_payloads, chunk_durations)):
        if chunk_index:
            offset = max(0.0, offset - max(0.0, crossfade_seconds))
            combined_chars.append("\n")
            combined_starts.append(offset)
            combined_ends.append(offset)
        chars, starts, ends = _alignment_char_times(text, payload)
        combined_chars.extend(chars)
        combined_starts.extend([offset + float(value) for value in starts])
        combined_ends.extend([offset + float(value) for value in ends])
        offset += max(0.0, float(duration or 0.0))
    alignment = {
        "characters": combined_chars,
        "character_start_times_seconds": combined_starts,
        "character_end_times_seconds": combined_ends,
    }
    return {
        "alignment": alignment,
        "normalized_alignment": alignment,
        "chunked_tts": True,
        "chunk_count": len(chunk_texts),
        "chunk_crossfade_seconds": max(0.0, crossfade_seconds),
        "audio_duration_seconds": offset,
    }


def _combine_spoken_segment_alignment_payloads(
    segment_texts: list[str],
    segment_payloads: list[dict[str, Any]],
    segment_durations: list[float],
    segment_pauses_before: list[float] | None = None,
) -> dict[str, Any]:
    combined_chars: list[str] = []
    combined_starts: list[float] = []
    combined_ends: list[float] = []
    offset = 0.0
    pauses = segment_pauses_before or []
    for segment_index, (text, payload, duration) in enumerate(
        zip(segment_texts, segment_payloads, segment_durations)
    ):
        if segment_index:
            pause = max(0.0, float(pauses[segment_index] if segment_index < len(pauses) else 0.0))
            combined_chars.append("\n")
            combined_starts.append(offset)
            combined_ends.append(offset)
            offset += pause
        chars, starts, ends = _alignment_char_times_with_duration(text, payload, duration)
        combined_chars.extend(chars)
        combined_starts.extend([offset + float(value) for value in starts])
        combined_ends.extend([offset + float(value) for value in ends])
        offset += max(0.0, float(duration or 0.0))
    alignment = {
        "characters": combined_chars,
        "character_start_times_seconds": combined_starts,
        "character_end_times_seconds": combined_ends,
    }
    return {
        "alignment": alignment,
        "normalized_alignment": alignment,
        "multivoice_tts": True,
        "segment_count": len(segment_texts),
        "segment_pauses_before_seconds": pauses,
        "audio_duration_seconds": offset,
    }


def _alignment_char_times_with_duration(
    text: str,
    payload: dict[str, Any],
    duration: float,
) -> tuple[list[str], list[float], list[float]]:
    chars, starts, ends = _alignment_char_times(text, payload)
    if not chars:
        return _proportional_char_times(text, 0.0, duration)
    aligned_start = min((float(value or 0.0) for value in starts), default=0.0)
    aligned_end = max((float(value or 0.0) for value in ends), default=0.0)
    aligned_duration = max(0.0, aligned_end - aligned_start)
    readable_chars = len([char for char in str(text or "") if not char.isspace()])
    coverage = aligned_end / max(0.001, float(duration or 0.0))
    chars_per_second = readable_chars / max(0.001, aligned_duration)
    if (
        aligned_end <= 0.001
        or coverage < 0.7
        or chars_per_second > 24.0
    ):
        return _proportional_char_times(text, 0.0, duration)
    return chars, starts, ends


def _alignment_char_times(text: str, payload: dict[str, Any]) -> tuple[list[str], list[float], list[float]]:
    alignment = None
    if isinstance(payload, dict):
        alignment = payload.get("normalized_alignment") if isinstance(payload.get("normalized_alignment"), dict) else payload.get("alignment")
    if not isinstance(alignment, dict):
        return _proportional_char_times(text, 0.0, 0.0)
    starts = _alignment_time_values(alignment, "character_start_times_seconds", "character_start_times_ms")
    ends = _alignment_time_values(alignment, "character_end_times_seconds", "character_end_times_ms")
    raw_chars = alignment.get("characters") if isinstance(alignment.get("characters"), list) else list(text)
    chars = [str(char) for char in raw_chars]
    if chars:
        chars, starts, ends = _strip_audio_tags_from_alignment(chars, starts, ends)
    length = min(len(text), len(chars), len(starts), len(ends))
    if length <= 0:
        return _proportional_char_times(text, 0.0, 0.0)
    chars = chars[:length]
    starts = [float(value or 0.0) for value in starts[:length]]
    ends = [float(value or starts[index]) for index, value in enumerate(ends[:length])]
    expected = text[:length]
    if "".join(chars) != expected:
        chars = list(expected)
    return chars, starts, ends


def _proportional_char_times(text: str, start: float, end: float) -> tuple[list[str], list[float], list[float]]:
    chars = list(str(text or ""))
    if not chars:
        return [], [], []
    duration = max(0.0, float(end or 0.0) - float(start or 0.0))
    if duration <= 0:
        return chars, [0.0 for _ in chars], [0.0 for _ in chars]
    starts = [start + duration * index / len(chars) for index in range(len(chars))]
    ends = [start + duration * (index + 1) / len(chars) for index in range(len(chars))]
    return chars, starts, ends
