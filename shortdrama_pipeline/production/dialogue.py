"""Native dialogue references, character voice samples, and dialogue QA helpers."""
from __future__ import annotations

import hashlib
import json
import re
import threading
import uuid
from pathlib import Path
from typing import Any, NoReturn
from shortdrama_pipeline.media.dialogue_qa import analyze_audio_dynamics
from shortdrama_pipeline.core.models import Shot, StoryPlan, spoken_dialogue_text
from shortdrama_pipeline.providers.base import AssetResult, TTSProvider
from .media_utils import _safe_filename
from .references import _speaking_subject_bindings
from .voice_profiles import _canonical_character_voice_profile


_VOICE_REFERENCE_LOCKS_GUARD = threading.Lock()


_VOICE_REFERENCE_LOCKS: dict[str, threading.Lock] = {}


def _voice_reference_lock(path: Path) -> threading.Lock:
    """Serialize creation of one shared per-character reference waveform."""

    key = str(path.resolve())
    with _VOICE_REFERENCE_LOCKS_GUARD:
        return _VOICE_REFERENCE_LOCKS.setdefault(key, threading.Lock())


def _i2v_dialogue_qa_retry_prompt(
    base_prompt: str,
    issues: list[str],
) -> str:
    """Add issue-specific performance constraints without changing dialogue."""
    normalized = {str(issue).strip() for issue in issues if str(issue).strip()}
    if not normalized:
        return base_prompt

    corrections: list[str] = []
    if "sudden_camera_reframe" in normalized:
        corrections.append(
            "Use one uninterrupted, spatially continuous camera path. Let every framing "
            "change evolve gradually at a steady rate through the complete spoken line and "
            "reaction, with continuous background geometry and screen direction."
        )
    if "flat_audio_dynamics" in normalized:
        corrections.append(
            "Make the requested emotional turn unmistakably audible through stronger "
            "contrast in pitch, intensity, emphasis, and pace; build toward the marked "
            "landing instead of reading at one level."
        )
    if normalized.intersection(
        {"repeated_speech", "duplicate_speech", "extra_or_repeated_speech"}
    ):
        corrections.append(
            "Speak each scripted line exactly once; do not restart, echo, paraphrase, "
            "or repeat any word after its final phoneme."
        )
    if normalized.intersection(
        {
            "extra_speech",
            "unexpected_speech",
            "gibberish_speech",
            "inserted_speech",
            "extra_or_repeated_speech",
        }
    ):
        corrections.append(
            "Produce no vocal lead-in, filler, muttering, breaths shaped like words, "
            "or human vocalization outside the exact <d> text."
        )
    if normalized.intersection(
        {"missing_speech", "dialogue_mismatch", "high_wer", "high_word_error_rate"}
    ):
        corrections.append(
            "Articulate every word in the exact <d> text clearly and completely, in "
            "the listed speaker order, without substitutions or omissions."
        )
    if normalized.intersection({"overlapping_speech", "speaker_overlap"}):
        corrections.append(
            "Do not overlap voices: the current speaker must finish and close their "
            "mouth before the next speaker begins."
        )
    if normalized.intersection(
        {
            "voice_identity_mismatch",
            "voice_identity_low_similarity",
            "voice_identity_matches_wrong_character",
            "voice_register_mismatch",
        }
    ):
        corrections.append(
            "Treat the assigned Audio reference as an immutable voiceprint for the "
            "current speaker. Match its gender presentation, apparent age, vocal "
            "register, timbre, resonance, and habitual pitch range exactly. Do not "
            "borrow another character's voice, raise the pitch for emotion, use "
            "falsetto, or change vocal identity at any point in the shot."
        )
    if not corrections:
        corrections.append(
            "Correct the listed dialogue QA failures while preserving the exact <d> "
            "words, assigned speakers, and voice identities."
        )
    issue_list = ", ".join(sorted(normalized))
    return (
        f"{base_prompt.rstrip()}\n\n"
        "retry_correction:\n"
        f"The previous render failed dialogue QA ({issue_list}). "
        + " ".join(corrections)
    )


def _dialogue_qa_soft_failure_only(issues: list[str]) -> bool:
    """Keep subjective prosody misses advisory after their retry budget."""
    normalized = {str(issue).strip() for issue in issues if str(issue).strip()}
    return bool(normalized) and normalized <= {"flat_audio_dynamics"}


def _dialogue_qa_fail_on_exhausted_retries(config: dict[str, Any]) -> bool:
    """Default to the best assessed native candidate; strict mode is opt-in."""
    return bool(config.get("fail_on_exhausted_retries", False))


def reject_native_clip(
    clip_path: Path, qa_path: Path, qa_result: dict[str, Any], *,
    run_dir: Path, shot_id: str, attempts: int, stage: str = 'dialogue',
) -> NoReturn:
    """Keep failed video evidence outside the accepted clip namespace, then stop."""
    from shortdrama_pipeline.core.io_utils import ensure_dir, write_json
    from shortdrama_pipeline.core.workflow_errors import ClipQualityError

    if stage not in {'dialogue', 'camera'}:
        raise ValueError('Unknown native clip QA stage')

    rejected = None
    if clip_path.is_file():
        folder = ensure_dir(run_dir / 'artifacts' / 'rejected_clips')
        rejected = folder / f'{clip_path.stem}-attempt-{attempts:02d}-{uuid.uuid4().hex[:12]}{clip_path.suffix}'
        clip_path.replace(rejected)
    report = {**qa_result, 'accepted_with_warning': False, 'terminal_failure': True,
              'retry_exhausted': True, 'attempt': attempts,
              'rejected_video_path': str(rejected) if rejected else None}
    write_json(qa_path, report)
    raise ClipQualityError(shot_id, attempts, report, report_path=str(qa_path), stage=stage)


def _dialogue_qa_retry_limit(
    issues: list[str],
    config: dict[str, Any],
) -> int:
    """Give transcript-integrity failures a small, mandatory retry budget.

    ``max_retries`` remains the normal QA budget.  Content failures are more
    serious than subjective dynamics warnings, so they get up to
    ``max_content_retries`` attempts even when a speed-oriented config elects
    to preserve other warnings.  An empty issue list asks for the largest loop
    budget needed before the first render has been evaluated.
    """
    from shortdrama_pipeline.core.retry_policy import retry_limit
    normal_limit = retry_limit(config.get("max_retries"))
    if issues and _dialogue_qa_soft_failure_only(issues):
        return retry_limit(config.get("max_soft_retries"), default=normal_limit)
    return max(
        normal_limit,
        retry_limit(config.get("max_content_retries")),
    )


def _dialogue_qa_candidate_rank(qa_result: dict[str, Any]) -> tuple[int, float, float, float]:
    """Prefer passed QA, then completeness and word accuracy before dynamics."""
    issues = qa_result.get("issues") if isinstance(qa_result.get("issues"), list) else []
    correctness = 2 if str(qa_result.get("status") or "") == "pass" else (
        1 if _dialogue_qa_soft_failure_only(issues) else 0
    )
    import math

    def number(value: Any, default: float) -> float:
        try:
            result = float(value)
        except (TypeError, ValueError):
            return default
        return result if math.isfinite(result) else default

    count = max(1.0, number(qa_result.get('expected_word_count'), 1.0))
    missing_extra = (number(qa_result.get('deletions'), count)
                     + number(qa_result.get('insertions'), count)) / count
    wer = number(qa_result.get('wer'), 1.0)
    dynamics = qa_result.get("audio_dynamics") if isinstance(qa_result.get("audio_dynamics"), dict) else {}
    try:
        lra = float(dynamics.get("lra_lu"))
    except (TypeError, ValueError):
        lra = -1.0
    return correctness, -missing_extra, -wer, lra if math.isfinite(lra) else -1.0


def _should_retry_severely_flat_dialogue(
    qa_result: dict[str, Any],
    *,
    minimum_lra_lu: float,
    config: dict[str, Any],
) -> bool:
    """Optionally spend one extra H3 render on objectively flat speech.

    Flatness remains a QA signal, but rerendering is opt-in because changing the
    seed has not proved reliable enough to justify extra GPU latency.
    """
    if not bool(config.get("retry_severely_flat_audio", False)):
        return False
    issues = qa_result.get("issues") if isinstance(qa_result.get("issues"), list) else []
    if not _dialogue_qa_soft_failure_only(issues):
        return False
    dynamics = qa_result.get("audio_dynamics") if isinstance(qa_result.get("audio_dynamics"), dict) else {}
    try:
        measured_lra = float(dynamics.get("lra_lu"))
    except (TypeError, ValueError):
        return False
    deficit = max(0.0, float(minimum_lra_lu) - measured_lra)
    try:
        threshold = max(0.0, float(config.get("severe_flat_lra_deficit_lu", 0.25)))
    except (TypeError, ValueError):
        threshold = 0.25
    return deficit >= threshold


def _speech_audio_enabled(config: dict[str, Any]) -> bool:
    tts_cfg = config.get("tts") if isinstance(config.get("tts"), dict) else {}
    return bool(tts_cfg.get("enabled", True))


def _i2v_dialogue_audio_modes(
    i2v_config: dict[str, Any] | None,
) -> tuple[bool, bool, dict[str, Any]]:
    """Return (prepare_reference_audio, replace_native_audio, replacement_config)."""
    i2v_config = i2v_config if isinstance(i2v_config, dict) else {}
    reference_config = (
        i2v_config.get("dialogue_audio_reference")
        if isinstance(i2v_config.get("dialogue_audio_reference"), dict)
        else {}
    )
    override_config = (
        i2v_config.get("dialogue_audio_override")
        if isinstance(i2v_config.get("dialogue_audio_override"), dict)
        else {}
    )
    reference_enabled = bool(reference_config.get("enabled", False))
    override_requested = bool(override_config.get("enabled", False))
    replace_native_audio = override_requested and bool(
        override_config.get("replace_native_audio", True)
    )
    return reference_enabled or override_requested, replace_native_audio, override_config


def _i2v_external_offscreen_dialogue_enabled(
    i2v_config: dict[str, Any] | None,
    plan: StoryPlan,
    shot: Shot,
) -> bool:
    """Use deterministic external speech when an I2V speaker has no visual anchor."""
    i2v_config = i2v_config if isinstance(i2v_config, dict) else {}
    override_config = (
        i2v_config.get("dialogue_audio_override")
        if isinstance(i2v_config.get("dialogue_audio_override"), dict)
        else {}
    )
    if not bool(override_config.get('enabled', False)):
        return False
    strategy = str(
        override_config.get("offscreen_strategy") or "native"
    ).strip().lower()
    if strategy not in {"external_tts", "external_tts_mix"}:
        return False
    bindings = _speaking_subject_bindings(plan, shot)
    return bool(bindings) and any(
        not bool(binding.get("is_visible", True)) for binding in bindings
    )


def _external_offscreen_dialogue_override_config(
    override_config: dict[str, Any] | None,
) -> dict[str, Any]:
    """Remove H3's entire native track when exact off-screen speech is added."""
    return {
        **(override_config if isinstance(override_config, dict) else {}),
        "replace_native_audio": True,
        "preserve_native_ambience": False,
        "native_audio_gain": 0.0,
    }


def _i2v_dialogue_reference_mode(i2v_config: dict[str, Any] | None) -> str:
    i2v_config = i2v_config if isinstance(i2v_config, dict) else {}
    reference_config = (
        i2v_config.get("dialogue_audio_reference")
        if isinstance(i2v_config.get("dialogue_audio_reference"), dict)
        else {}
    )
    mode = str(reference_config.get("mode") or "exact_dialogue").strip().lower()
    aliases = {
        "voice": "character_voice",
        "voice_sample": "character_voice",
        "speaker_voice": "character_voice",
        "dialogue": "exact_dialogue",
    }
    mode = aliases.get(mode, mode)
    if mode not in {"character_voice", "exact_dialogue"}:
        raise ValueError(f"unsupported I2V dialogue audio reference mode: {mode}")
    return mode


def _i2v_audio_reference_specs(
    spoken_lines: list[Any],
    *,
    audio_dir: Path,
    audio_ext: str,
    language: str,
    i2v_config: dict[str, Any],
    shot_name: str,
    dialogue_override_enabled: bool,
    voice_ids: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Build exact-dialogue refs or one cached canonical voice sample per speaker."""
    owners = {str(getattr(line, "speaker", "") or "").strip() for line in spoken_lines}
    if int(i2v_config.get("max_audio_references", 3)) == 1 and len(owners) > 1:
        raise ValueError(
            "Single-speaker shot requires splitting before audio preparation; "
            "never discard a speaker's voice reference"
        )
    mode = _i2v_dialogue_reference_mode(i2v_config)
    if dialogue_override_enabled or mode == "exact_dialogue":
        return [
            {
                "line": line,
                "speaker": str(getattr(line, "speaker", "") or "").strip(),
                "text": _localized_dialogue_text(line, language).strip(),
                "path": audio_dir / f"{shot_name}_dialogue_{index:02d}{audio_ext}",
                "kind": (
                    "i2v_dialogue_override"
                    if dialogue_override_enabled
                    else "i2v_dialogue_reference"
                ),
                "delivery": str(getattr(line, "delivery", "dialogue") or "dialogue"),
            }
            for index, line in enumerate(spoken_lines, start=1)
        ]

    reference_config = i2v_config.get("dialogue_audio_reference", {})
    max_references = max(1, min(3, int(i2v_config.get("max_audio_references", 3))))
    sample_text = _character_voice_sample_text(reference_config, language)
    sample_contract = json.dumps(
        {
            "sample_text": sample_text,
            "allow_inline_speech_tags": bool(
                reference_config.get("allow_inline_speech_tags", False)
            ),
            "voice_settings": reference_config.get("voice_settings", {}),
            "dynamic_sample_gate": bool(
                reference_config.get("dynamic_sample_gate", True)
            ),
            "minimum_sample_lra_lu": reference_config.get(
                "minimum_sample_lra_lu", 2.2
            ),
            "sample_generation_attempts": reference_config.get(
                "sample_generation_attempts", 2
            ),
            "retry_sample_text": reference_config.get("retry_sample_text", {}),
            "retry_voice_settings": reference_config.get(
                "retry_voice_settings", {}
            ),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    specs: list[dict[str, Any]] = []
    seen: set[str] = set()
    voice_ids = voice_ids if isinstance(voice_ids, dict) else {}
    for line in spoken_lines:
        speaker = str(getattr(line, "speaker", "") or "").strip()
        voice = _dialogue_voice_description(line)
        identity = re.sub(r"\s+", " ", speaker).casefold() or re.sub(
            r"\s+", " ", voice
        ).casefold()
        if not identity or identity in seen:
            continue
        seen.add(identity)
        # An episode pins an actual saved waveform, not an expired provider ID.
        shared = (i2v_config.get("series_voice_references") or {}).get(speaker)
        if shared and shared.get("language") == language:
            path = Path(shared["path"])
            if not path.is_file():
                raise FileNotFoundError(f"Missing pinned series voice reference for {speaker}")
            specs.append({"line": line, "speaker": speaker, "text": sample_text,
                          "path": path, "kind": "i2v_character_voice_reference",
                          "delivery": "voice_reference"})
            continue
        # Keep one canonical reference waveform per character and language.
        # Including the prose voice description here made harmless wording
        # changes create a second recording for the same character.
        cache_identity = "\n".join(
            (
                "character-voice-reference-v9",
                identity,
                language,
                str(voice_ids.get(speaker) or ""),
                sample_contract,
            )
        )
        digest = hashlib.sha1(cache_identity.encode("utf-8")).hexdigest()[:10]
        filename = f"{_safe_filename(speaker or 'character')[:64]}_{digest}{audio_ext}"
        audio_path = audio_dir / "voice_references" / filename
        specs.append(
            {
                "line": line,
                "speaker": speaker,
                "text": sample_text,
                "path": audio_path,
                "kind": "i2v_character_voice_reference",
                "delivery": "voice_reference",
            }
        )
    multi_speaker_policy = str(
        reference_config.get("multi_speaker_policy") or "allow"
    ).strip().lower()
    if len(specs) > 1 and multi_speaker_policy == "disable_references":
        return []
    if multi_speaker_policy not in {"disable_references", "allow"}:
        raise ValueError(
            "unsupported I2V multi-speaker audio reference policy: "
            f"{multi_speaker_policy}"
        )
    if len(specs) > max_references:
        raise ValueError(
            f"shot requires {len(specs)} character voice references, but I2V allows "
            f"at most {max_references}"
        )
    return specs


def _character_voice_sample_text(reference_config: dict[str, Any], language: str) -> str:
    configured = reference_config.get("sample_text")
    if isinstance(configured, dict):
        value = configured.get("en" if language == "en" else "zh")
    else:
        value = configured
    value = str(value or "").strip()
    if value:
        return value
    if language == "en":
        return "This is my natural speaking voice. I speak clearly, calmly, and with genuine feeling."
    return "这是我平常说话的声音，我会自然、清楚、有感情地表达。"


def _character_voice_retry_sample_text(
    reference_config: dict[str, Any], language: str
) -> str:
    configured = reference_config.get("retry_sample_text")
    if isinstance(configured, dict):
        value = configured.get("en" if language == "en" else "zh")
    else:
        value = configured
    value = str(value or "").strip()
    if value:
        return value
    if language == "en":
        return (
            "[hushed] Wait. Something is wrong. "
            "[surprised] What? The file really was replaced! "
            "[urgent] Don't leave. We settle this now!"
        )
    return (
        "[hushed] 等一下，这件事不对。"
        "[surprised] 什么？文件真的被换了！"
        "[urgent] 先别走，现在就把话说清楚！"
    )


def _character_voice_reference_tts_metadata(
    i2v_config: dict[str, Any],
) -> dict[str, Any]:
    """Return one consistent, safe metadata contract for identity samples."""
    reference_config = (
        i2v_config.get("dialogue_audio_reference")
        if isinstance(i2v_config.get("dialogue_audio_reference"), dict)
        else {}
    )
    metadata: dict[str, Any] = {
        "skip_text_prefix": True,
        "skip_audio_tags": True,
        "speech_only": True,
        "allow_inline_speech_tags": bool(
            reference_config.get("allow_inline_speech_tags", False)
        ),
    }
    voice_settings = reference_config.get("voice_settings")
    if isinstance(voice_settings, dict):
        metadata["narration_style"] = dict(voice_settings)
    return metadata


def _synthesize_character_voice_reference(
    provider: TTSProvider,
    text: str,
    output_path: Path,
    *,
    speaker: str,
    voice: str,
    metadata: dict[str, Any],
    config: dict[str, Any],
    i2v_config: dict[str, Any],
) -> tuple[AssetResult, list[AssetResult]]:
    """Create one expressive identity sample without doing per-Shot rerolls.

    H3 follows more than the nominal timbre of an audio reference.  A flat
    canonical sample therefore flattens every later Shot for that character,
    even when the adjacent acting direction is strong.  Measure the one shared
    sample and, only when it is unusually level, synthesize one contrasting
    candidate.  The better waveform is retained at the canonical path.  This
    runs in the existing voice-reference prefetch window and never adds an H3
    inference or a per-Shot quality draw.
    """

    reference_config = (
        i2v_config.get("dialogue_audio_reference")
        if isinstance(i2v_config.get("dialogue_audio_reference"), dict)
        else {}
    )
    quality_enabled = bool(reference_config.get("dynamic_sample_gate", True))
    try:
        minimum_lra = max(
            0.0,
            float(reference_config.get("minimum_sample_lra_lu", 2.2)),
        )
    except (TypeError, ValueError):
        minimum_lra = 2.2
    try:
        max_attempts = max(
            1,
            min(2, int(reference_config.get("sample_generation_attempts", 2))),
        )
    except (TypeError, ValueError):
        max_attempts = 2

    attempts: list[AssetResult] = []
    primary = provider.synthesize(
        text,
        output_path,
        speaker=speaker,
        voice=voice,
        metadata=metadata,
    )
    attempts.append(primary)
    try:
        primary_dynamics = analyze_audio_dynamics(output_path, config=config)
    except Exception as error:
        primary_dynamics = {
            "status": "unavailable",
            "reason": f"{type(error).__name__}: {error}",
        }
    primary_lra = primary_dynamics.get("lra_lu")
    primary.metadata["voice_reference_dynamics"] = primary_dynamics
    primary.metadata["voice_reference_attempt"] = 1
    if (
        not quality_enabled
        or max_attempts < 2
        or minimum_lra <= 0
        or primary_lra is None
        or float(primary_lra) >= minimum_lra
    ):
        return primary, attempts

    language = str(metadata.get("language") or "zh").strip().lower()
    retry_text = _character_voice_retry_sample_text(reference_config, language)
    retry_metadata = dict(metadata)
    retry_settings = reference_config.get("retry_voice_settings")
    if not isinstance(retry_settings, dict):
        retry_settings = {
            "stability": 0.08,
            "similarity_boost": 0.9,
            "style": 1.0,
            "speed": 1.04,
            "use_speaker_boost": True,
        }
    retry_metadata["narration_style"] = dict(retry_settings)
    retry_metadata["voice_reference_attempt"] = 2
    retry_path = output_path.with_name(
        f".{output_path.stem}.dynamic-{uuid.uuid4().hex[:10]}{output_path.suffix}"
    )
    try:
        try:
            candidate = provider.synthesize(
                retry_text,
                retry_path,
                speaker=speaker,
                voice=voice,
                metadata=retry_metadata,
            )
        except Exception as error:
            # The quality candidate is speculative.  A healthy primary sample
            # must remain usable when ElevenLabs is transiently unavailable.
            primary.metadata["voice_reference_retry_error"] = (
                f"{type(error).__name__}: {error}"
            )
            return primary, attempts
        attempts.append(candidate)
        try:
            candidate_dynamics = analyze_audio_dynamics(retry_path, config=config)
        except Exception as error:
            candidate_dynamics = {
                "status": "unavailable",
                "reason": f"{type(error).__name__}: {error}",
            }
        candidate_lra = candidate_dynamics.get("lra_lu")
        candidate.metadata["voice_reference_dynamics"] = candidate_dynamics
        candidate.metadata["voice_reference_attempt"] = 2
        if candidate_lra is not None and float(candidate_lra) > float(primary_lra):
            retry_path.replace(output_path)
            candidate.path = output_path
            candidate.metadata["voice_reference_selected"] = True
            candidate.metadata["voice_reference_primary_lra_lu"] = float(primary_lra)
            return candidate, attempts
        primary.metadata["voice_reference_selected"] = True
        primary.metadata["voice_reference_retry_lra_lu"] = candidate_lra
        return primary, attempts
    finally:
        retry_path.unlink(missing_ok=True)


def _dialogue_voice_description(line: Any, plan: Any = None) -> str:
    """Build the stable Voice Design brief from the speaking character's casting."""
    fallback = str(
        getattr(line, "voice", "") or getattr(line, "voice_en", "") or ""
    ).strip()
    if plan is None:
        return fallback
    speaker_key = " ".join(str(getattr(line, "speaker", "") or "").split()).casefold()
    subject = next(
        (
            item
            for item in getattr(plan, "subjects", []) or []
            if speaker_key
            and speaker_key
            in {
                " ".join(str(getattr(item, "id", "") or "").split()).casefold(),
                " ".join(str(getattr(item, "name", "") or "").split()).casefold(),
            }
        ),
        None,
    )
    if subject is None:
        return fallback
    profile = _canonical_character_voice_profile(subject, fallback=fallback)
    return profile["voice_zh"]


def _localized_dialogue_text(line: Any, language: str) -> str:
    return spoken_dialogue_text(line, language)
