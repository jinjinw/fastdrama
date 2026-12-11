from __future__ import annotations

import math
import re
from typing import Any

from shortdrama_pipeline.core.models import StoryPlan, is_nonverbal_insert_shot
from shortdrama_pipeline.planning.reference_budget import storyboard_reference_limit, video_reference_limit


def planning_context_from_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Derive planner-facing constraints from the active production config."""
    config = config or {}
    planner = config.get("planner") if isinstance(config.get("planner"), dict) else {}
    i2v = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
    intro = config.get("intro") if isinstance(config.get("intro"), dict) else {}

    explicit_ratio = _first_text(planner.get("target_aspect_ratio"), planner.get("aspect_ratio"))
    width = _positive_int(i2v.get("width"))
    height = _positive_int(i2v.get("height"))
    ratio = normalize_aspect_ratio(explicit_ratio) or _ratio_from_size(width, height) or "16:9"

    context: dict[str, Any] = {"target_aspect_ratio": ratio,
                              "storyboard_reference_image_budget": storyboard_reference_limit(config),
                              "video_reference_image_budget": video_reference_limit(config)}
    intro_mode = _first_text(intro.get("mode")).strip().lower()
    if intro_mode:
        context["intro_mode"] = intro_mode
        context["intro_min_beats"] = max(1, _positive_int(intro.get("min_beats")) or 3)
        context["intro_max_beats"] = max(
            context["intro_min_beats"],
            _positive_int(intro.get("max_keyframes")) or 5,
        )
        context["intro_title_card_seconds"] = max(
            0.0, _positive_float(intro.get("title_card_seconds")) or 0.0
        )
        context["intro_narration_min_coverage"] = min(
            0.95,
            max(
                0.5,
                _positive_float(intro.get("narration_min_visual_coverage")) or 0.78,
            ),
        )
        context["intro_narration_max_overrun_seconds"] = max(
            0.0,
            _positive_float(intro.get("narration_max_overrun_seconds")) or 1.25,
        )
    delivery_mode = _first_text(
        planner.get("delivery_mode"),
        i2v.get("delivery_mode"),
        i2v.get("mode"),
    ).strip().lower()
    if delivery_mode:
        context["delivery_mode"] = delivery_mode
    if delivery_mode == "narrated_montage" or bool(i2v.get("narrated_montage", False)):
        context["narrated_montage"] = True
        context["montage_min_beats_per_shot"] = max(
            2, _positive_int(i2v.get("min_beats_per_shot")) or 2
        )
        context["montage_max_beats_per_shot"] = max(
            context["montage_min_beats_per_shot"],
            _positive_int(i2v.get("max_beats_per_shot")) or 4,
        )
    default_language = _first_text(
        planner.get("default_output_language"),
        planner.get("default_language"),
    ).lower()
    if default_language in {"zh", "en"}:
        context["default_output_language"] = default_language
    if width and height:
        context.update({"output_width": width, "output_height": height})
    if bool(i2v.get("native_dialogue", False)):
        context["i2v_native_dialogue"] = True
        context["i2v_native_audio"] = bool(i2v.get("native_audio", True))
        context["i2v_model_min_duration_seconds"] = (
            _positive_float(i2v.get("min_duration_seconds")) or 2.0
        )
        context["i2v_require_spoken_line_every_shot"] = bool(
            i2v.get("require_spoken_line_every_shot", False)
        )
        context["i2v_max_spoken_lines_per_shot"] = (
            _positive_int(i2v.get("max_spoken_lines_per_shot")) or 0
        )
        max_lines = context["i2v_max_spoken_lines_per_shot"]
        context["i2v_preferred_spoken_lines_per_shot"] = min(
            max_lines,
            _positive_int(i2v.get("preferred_spoken_lines_per_shot")) or 1,
        )
        duration_policy = (
            i2v.get("dialogue_duration_policy")
            if isinstance(i2v.get("dialogue_duration_policy"), dict)
            else {}
        )
        max_seconds = _positive_float(
            duration_policy.get("max_seconds") or i2v.get("max_duration_seconds")
        ) or 15.0
        min_seconds = min(
            max_seconds,
            _positive_float(duration_policy.get("min_seconds")) or 3.0,
        )
        context["i2v_min_duration_seconds"] = min_seconds
        context["i2v_max_duration_seconds"] = max_seconds
        context["i2v_dialogue_timing"] = {
            "dialogue_duration_policy": dict(duration_policy),
            **{key: i2v[key] for key in ("dialogue_lead_in_seconds",
                "dialogue_tail_silence_seconds", "dialogue_line_gap_seconds") if key in i2v},
        }
        context["i2v_max_audio_references"] = _positive_int(i2v.get("max_audio_references")) or 1
        duration_shape_palette = duration_policy.get("shape_palette_seconds")
        if isinstance(duration_shape_palette, list):
            palette = sorted({
                float(value)
                for value in duration_shape_palette
                if _positive_float(value) is not None
            })
            if palette:
                context["i2v_duration_shape_palette_seconds"] = palette
        lead = max(0.0, _float_or_default(i2v.get("dialogue_lead_in_seconds"), 0.65))
        tail = max(
            0.0,
            _float_or_default(i2v.get("dialogue_tail_silence_seconds"), 0.75),
        )
        gap = max(0.0, _float_or_default(i2v.get("dialogue_line_gap_seconds"), 0.25))
        context["i2v_dialogue_padding_seconds"] = lead + tail + 0.1
        expressive_factor = max(
            1.0,
            _float_or_default(duration_policy.get("expressive_safety_factor"), 1.08),
        )
        speech_seconds = max(1.0, max_seconds - lead - tail - gap * max(0, max_lines - 1))
        context["i2v_max_english_words_per_shot"] = max(
            1,
            int(
                speech_seconds
                * max(
                    0.5,
                    _float_or_default(
                        duration_policy.get("english_words_per_second"), 2.4
                    ),
                )
                / expressive_factor
            ),
        )
        context["i2v_max_chinese_chars_per_shot"] = max(
            1,
            int(
                speech_seconds
                * max(
                    0.5,
                    _float_or_default(
                        duration_policy.get("chinese_chars_per_second"), 4.0
                    ),
                )
                / expressive_factor
            ),
        )
        override = (
            i2v.get("dialogue_audio_override")
            if isinstance(i2v.get("dialogue_audio_override"), dict)
            else {}
        )
        reference = (
            i2v.get("dialogue_audio_reference")
            if isinstance(i2v.get("dialogue_audio_reference"), dict)
            else {}
        )
        context["i2v_dialogue_audio_override"] = bool(override.get("enabled", False))
        context["i2v_dialogue_audio_reference"] = bool(reference.get("enabled", False))
        context["i2v_dialogue_audio_reference_mode"] = str(
            reference.get("mode") or "exact_dialogue"
        ).strip().lower()
    return context


def planner_options_from_config(
    config: dict[str, Any],
    *,
    run_dir: str,
    append_usage: bool = False,
) -> dict[str, Any]:
    planner = config.get("planner") if isinstance(config.get("planner"), dict) else {}
    context = planning_context_from_config(config)
    options: dict[str, Any] = {
        **planner,
        "target_aspect_ratio": context["target_aspect_ratio"],
        "planning_context": context,
        "_run_dir": run_dir,
        "_usage_config": config,
        "_cancel_check": config.get("_cancel_check"),
    }
    if append_usage:
        options["_append_usage"] = True
    return options


def apply_planning_context_to_plan(
    plan: StoryPlan,
    context_or_config: dict[str, Any] | None,
) -> StoryPlan:
    context = _coerce_context(context_or_config)
    ratio = normalize_aspect_ratio(context.get("target_aspect_ratio")) or "16:9"
    plan.art_style.aspect_ratio = ratio
    normalize_planned_shot_durations(plan, context)
    return plan


def recalculate_planned_shot_durations(
    plan: StoryPlan,
    context_or_config: dict[str, Any] | None,
) -> StoryPlan:
    """Recalculate only shot durations after dialogue text changes."""
    normalize_planned_shot_durations(plan, _coerce_context(context_or_config))
    return plan


def normalize_planned_shot_durations(plan: StoryPlan, context: dict[str, Any] | None = None) -> None:
    """Derive editorial duration from spoken content instead of model guesswork."""
    context = context or {}
    try:
        speed = max(0.75, min(1.5, float(plan.narration_style.get("speed") or 1.0)))
    except (TypeError, ValueError):
        speed = 1.0
    dialogue_driven = str(plan.dialogue_strategy.get("mode") or "").strip() == "dialogue_driven"
    native_dialogue = bool(context.get("i2v_native_dialogue")) or dialogue_driven
    max_native = max(3.0, float(context.get("i2v_max_duration_seconds") or 15.0))
    min_native = min(
        max_native,
        max(1.0, float(context.get("i2v_min_duration_seconds") or 3.0)),
    )

    for shot in plan.shots:
        action_seconds = float(shot.action_duration_seconds or 0.0)
        if not math.isfinite(action_seconds) or not 0 <= action_seconds <= max_native:
            raise ValueError(f"{shot.id}: action exceeds video capacity; split the authored action")
        if native_dialogue and is_nonverbal_insert_shot(shot):
            # Dialogue lead/tail padding is irrelevant to a deliberate visual
            # cutaway. Keep these beats short so reaction/evidence coverage can
            # improve editorial pace without increasing generated frame count.
            model_min = max(
                1.0,
                float(context.get("i2v_model_min_duration_seconds") or 2.0),
            )
            requested = float(shot.duration_seconds or 2.5)
            shot.duration_seconds = math.ceil(
                max(model_min, action_seconds, min(3.0, requested)) * 2.0
            ) / 2.0
            continue
        if native_dialogue:
            zh = "".join(line.text for line in shot.dialogues if line.text)
            en = " ".join(line.text_en for line in shot.dialogues if line.text_en)
            gaps = max(0, len([line for line in shot.dialogues if line.text or line.text_en]) - 1) * 0.3
            padding = max(
                0.8,
                float(context.get("i2v_dialogue_padding_seconds") or 1.4),
            ) + gaps
        else:
            zh = shot.narration
            en = shot.narration_en
            padding = 1.0

        if plan.voiceover_language == "en":
            units = len(re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", en))
            speech_seconds = units / (2.7 * speed) if units else 0.0
        else:
            units = len(re.findall(r"[\u3400-\u9fff]", zh))
            speech_seconds = units / (5.0 * speed) if units else 0.0

        if speech_seconds <= 0:
            resolved = 4.0 if not native_dialogue else 3.0
        else:
            resolved = max(3.0, speech_seconds + padding)
        resolved = max(resolved, action_seconds)
        if native_dialogue:
            resolved = min(max_native, max(min_native, resolved))
            palette = context.get("i2v_duration_shape_palette_seconds")
            if isinstance(palette, list) and palette:
                valid_shapes = sorted(
                    float(value)
                    for value in palette
                    if min_native <= float(value) <= max_native
                )
                if valid_shapes:
                    resolved = next(
                        (value for value in valid_shapes if value >= resolved),
                        valid_shapes[-1],
                    )
        shot.duration_seconds = math.ceil(resolved * 2.0) / 2.0


def normalize_aspect_ratio(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    match = re.fullmatch(r"(\d{1,5})\s*[:xX/]\s*(\d{1,5})", text)
    if match:
        return _ratio_from_size(int(match.group(1)), int(match.group(2))) or text
    return text


def _coerce_context(value: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {"target_aspect_ratio": "16:9"}
    if isinstance(value.get("planning_context"), dict):
        context = dict(value["planning_context"])
        if not context.get("target_aspect_ratio") and value.get("target_aspect_ratio"):
            context["target_aspect_ratio"] = value.get("target_aspect_ratio")
        return context
    if value.get("target_aspect_ratio") or value.get("aspect_ratio"):
        context = dict(value)
        context["target_aspect_ratio"] = value.get("target_aspect_ratio") or value.get("aspect_ratio")
        return context
    return planning_context_from_config(value)


def _ratio_from_size(width: int | None, height: int | None) -> str:
    if not width or not height:
        return ""
    divisor = math.gcd(width, height)
    if divisor <= 0:
        return ""
    return f"{width // divisor}:{height // divisor}"


def _positive_int(value: Any) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _positive_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _float_or_default(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _first_text(*values: Any) -> str:
    for value in values:
        text = str(value or "").strip()
        if text:
            return text
    return ""
