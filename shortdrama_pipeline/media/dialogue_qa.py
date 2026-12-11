from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any


_VOICE_SIGNATURE_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_VOICE_SIGNATURE_CACHE_LOCK = threading.Lock()


def is_transient_dialogue_qa_error(error: Exception) -> bool:
    """Return True when speech-to-text is temporarily unavailable.

    Native dialogue and planned subtitle timing remain usable when the
    optional QA service is busy.  Configuration errors and malformed local
    data are deliberately not classified as transient.
    """

    message = str(error or "").lower()
    transient_markers = (
        "dialogue qa http 408",
        "dialogue qa http 425",
        "dialogue qa http 429",
        "dialogue qa http 500",
        "dialogue qa http 502",
        "dialogue qa http 503",
        "dialogue qa http 504",
        "rate_limit_error",
        "system_busy",
        "too many requests",
        "timed out",
        "timeout",
        "temporarily unavailable",
    )
    return any(marker in message for marker in transient_markers)


def transcribe_dialogue_clip(
    path: Path,
    *,
    api_key_env: str = "ELEVENLABS_API_KEY",
    model_id: str = "scribe_v1",
    timeout_seconds: float = 240,
    language_code: str | None = None,
) -> dict[str, Any]:
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"dialogue QA requires {api_key_env}")
    language = str(language_code or '').strip().lower().replace('_', '-').split('-')[0]
    if language and (len(language) not in {2, 3} or not language.isascii() or not language.isalpha()):
        raise ValueError('ASR language_code must be an ISO-639 language code')
    boundary = f"----shortdrama-{uuid.uuid4().hex}"
    fields = {'model_id': model_id, 'timestamps_granularity': 'word'}
    if language:
        fields['language_code'] = language
    chunks = []
    for name, value in fields.items():
        chunks.extend([f"--{boundary}\r\n".encode(),
                       f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                       value.encode(), b"\r\n"])
    chunks.extend([
        f"--{boundary}\r\n".encode(),
        (
            f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        ).encode(),
        b"Content-Type: video/mp4\r\n\r\n",
        path.read_bytes(),
        b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ])
    request = urllib.request.Request(
        "https://api.elevenlabs.io/v1/speech-to-text",
        data=b"".join(chunks),
        method="POST",
        headers={
            "xi-api-key": api_key,
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"dialogue QA HTTP {error.code}: {detail[:1000]}") from error
    if not isinstance(result, dict):
        raise RuntimeError("dialogue QA returned non-object output")
    result['requested_language_code'] = language or None
    return result


def _transcript_speech_text(transcript: dict[str, Any]) -> tuple[str, list[dict[str, Any]], str]:
    """Separate typed ASR sound events from speech, without guessing from text."""
    entries = transcript.get('words')
    events = [dict(item) for item in entries
              if isinstance(item, dict) and item.get('type') == 'audio_event'] if isinstance(entries, list) else []
    raw_text = str(transcript.get('text') or '').strip()
    if not events and raw_text:
        return raw_text, [], 'transcript_text'
    if (not isinstance(entries, list) or not entries or any(
        not isinstance(item, dict) or not isinstance(item.get('type'), str)
        or item['type'] not in {'word', 'spacing', 'audio_event'}
        or not isinstance(item.get('text'), str) for item in entries
    )):
        # Incomplete/untyped output must not silently hide actual extra speech.
        return raw_text, events, 'transcript_text_fallback'
    spoken = [item['text'] for item in entries if item['type'] in {'word', 'spacing'}]
    separator = '' if any(item['type'] == 'spacing' for item in entries) else ' '
    if raw_text and _words(raw_text) != _words(separator.join(item['text'] for item in entries)):
        return raw_text, events, 'transcript_text_fallback'
    return separator.join(spoken).strip(), events, 'typed_words'


def evaluate_dialogue_transcript(
    expected_lines: list[str],
    transcript: dict[str, Any],
    *,
    audio_dynamics: dict[str, Any] | None = None,
    minimum_lra_lu: float = 0.0,
) -> dict[str, Any]:
    expected = _words(" ".join(expected_lines))
    actual_text, audio_events, text_source = _transcript_speech_text(transcript)
    actual = _words(actual_text)
    expected, actual = _normalize_compound_boundaries(expected, actual)
    edits = _edit_counts(expected, actual)
    denominator = max(1, len(expected))
    length_ratio = len(actual) / denominator
    timed_words = [
        word
        for word in transcript.get("words") or []
        if isinstance(word, dict) and word.get("type") == "word"
    ]
    low_confidence = [
        word
        for word in timed_words
        if isinstance(word.get("logprob"), (int, float))
        and float(word["logprob"]) < -1.5
    ]
    issues: list[str] = []
    if _has_repeated_phrase(actual):
        issues.append("repeated_phrase")
    if length_ratio > 1.18 and edits["insertions"] >= 2:
        issues.append("extra_or_repeated_speech")
    if edits["insertions"] / denominator > 0.12 and edits["insertions"] >= 2:
        issues.append("inserted_speech")
    if edits["deletions"] / denominator > 0.16:
        issues.append("missing_speech")
    if edits["distance"] / denominator > 0.28:
        issues.append("high_word_error_rate")
    if len(low_confidence) >= 2:
        issues.append("possible_gibberish_or_odd_vocalization")
    lra = (audio_dynamics or {}).get("lra_lu")
    if (
        minimum_lra_lu > 0
        and isinstance(lra, (int, float))
        and float(lra) < minimum_lra_lu
    ):
        issues.append("flat_audio_dynamics")
    return {
        "status": "fail" if issues else "pass",
        "issues": issues,
        "expected_text": " ".join(expected_lines),
        "actual_text": actual_text,
        "transcript_text": str(transcript.get('text') or '').strip(),
        "speech_text_source": text_source,
        "audio_events": audio_events,
        "expected_word_count": len(expected),
        "actual_word_count": len(actual),
        "length_ratio": round(length_ratio, 4),
        "wer": round(edits["distance"] / denominator, 4),
        **edits,
        "audio_dynamics": dict(audio_dynamics or {}),
        "transcript": transcript,
    }


def evaluate_voice_identity(
    path: Path,
    *,
    expected_speaker: str,
    expected_reference: Path,
    candidate_references: dict[str, Path],
    transcript: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare native H3 speech with the canonical per-character voice sample.

    The comparison is intentionally acoustic and local: it uses only ASR word
    timestamps to isolate speech, then compares a compact cepstral/timbre
    signature and median pitch with every character reference in the project.
    It never replaces H3 audio.  A failed result is meant to trigger another
    native H3 render with a stricter Audio-reference contract.
    """
    cfg = config if isinstance(config, dict) else {}
    if not expected_reference.is_file():
        return {"status": "unavailable", "reason": "expected_reference_missing"}
    try:
        expected = _voice_signature(expected_reference, config=cfg)
        observed = _voice_signature(
            path,
            speech_span=_transcript_speech_span(transcript or {}),
            config=cfg,
            cache=False,
        )
        candidates = {
            str(speaker): _voice_signature(reference, config=cfg)
            for speaker, reference in candidate_references.items()
            if reference.is_file()
        }
    except Exception as error:
        return {
            "status": "unavailable",
            "reason": f"{type(error).__name__}: {error}",
        }
    candidates.setdefault(expected_speaker, expected)
    scores = {
        speaker: _cosine_similarity(observed["vector"], signature["vector"])
        for speaker, signature in candidates.items()
    }
    expected_score = float(scores.get(expected_speaker, _cosine_similarity(
        observed["vector"], expected["vector"]
    )))
    impostors = [(score, speaker) for speaker, score in scores.items() if speaker != expected_speaker]
    best_other_score, best_other_speaker = max(impostors, default=(-1.0, ""))
    pitch_ratio = None
    if float(expected.get("median_pitch_hz") or 0) > 0 and float(observed.get("median_pitch_hz") or 0) > 0:
        pitch_ratio = float(observed["median_pitch_hz"]) / float(expected["median_pitch_hz"])

    minimum_similarity = float(cfg.get("minimum_expected_similarity", 0.82))
    maximum_impostor_advantage = float(cfg.get("maximum_impostor_advantage", 0.018))
    minimum_pitch_ratio = float(cfg.get("minimum_pitch_ratio", 0.55))
    maximum_pitch_ratio = float(cfg.get("maximum_pitch_ratio", 1.80))
    issues: list[str] = []
    if expected_score < minimum_similarity:
        issues.append("voice_identity_low_similarity")
    if best_other_speaker and best_other_score - expected_score > maximum_impostor_advantage:
        issues.append("voice_identity_matches_wrong_character")
    if pitch_ratio is not None and not minimum_pitch_ratio <= pitch_ratio <= maximum_pitch_ratio:
        issues.append("voice_register_mismatch")
    return {
        "status": "fail" if issues else "pass",
        "issues": issues,
        "expected_speaker": expected_speaker,
        "expected_similarity": round(expected_score, 4),
        "best_other_speaker": best_other_speaker,
        "best_other_similarity": round(float(best_other_score), 4) if best_other_speaker else None,
        "impostor_advantage": round(float(best_other_score - expected_score), 4)
        if best_other_speaker else None,
        "observed_pitch_hz": round(float(observed.get("median_pitch_hz") or 0), 1) or None,
        "reference_pitch_hz": round(float(expected.get("median_pitch_hz") or 0), 1) or None,
        "pitch_ratio": round(pitch_ratio, 3) if pitch_ratio is not None else None,
        "scores": {speaker: round(float(score), 4) for speaker, score in sorted(scores.items())},
    }


def _transcript_speech_span(transcript: dict[str, Any]) -> tuple[float, float] | None:
    words = [
        item for item in (transcript.get("words") or [])
        if isinstance(item, dict)
        and item.get("type") == "word"
        and isinstance(item.get("start"), (int, float))
        and isinstance(item.get("end"), (int, float))
        and float(item["end"]) > float(item["start"])
    ]
    if not words:
        return None
    return (
        max(0.0, min(float(item["start"]) for item in words) - 0.08),
        max(float(item["end"]) for item in words) + 0.08,
    )


def _voice_signature(
    path: Path,
    *,
    speech_span: tuple[float, float] | None = None,
    config: dict[str, Any] | None = None,
    cache: bool = True,
) -> dict[str, Any]:
    import numpy as np
    from shortdrama_pipeline.providers.local import _ffmpeg_executable

    path = Path(path).resolve()
    stat = path.stat()
    key = (str(path), int(stat.st_size), int(stat.st_mtime_ns))
    if cache:
        with _VOICE_SIGNATURE_CACHE_LOCK:
            cached = _VOICE_SIGNATURE_CACHE.get(key)
        if cached is not None:
            return cached
    ffmpeg = _ffmpeg_executable(config or {})
    if not ffmpeg:
        raise RuntimeError("ffmpeg_not_found")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    if speech_span is not None:
        command.extend(["-ss", f"{speech_span[0]:.3f}", "-to", f"{speech_span[1]:.3f}"])
    command.extend(["-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"])
    process = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=max(10.0, float((config or {}).get("decode_timeout_seconds", 60))),
    )
    if process.returncode != 0 or len(process.stdout) < 3200:
        raise RuntimeError("unable_to_decode_speech_audio")
    samples = np.frombuffer(process.stdout, dtype="<i2").astype(np.float64) / 32768.0
    signature = _voice_signature_from_samples(samples, sample_rate=16000)
    if cache:
        with _VOICE_SIGNATURE_CACHE_LOCK:
            _VOICE_SIGNATURE_CACHE[key] = signature
    return signature


def _voice_signature_from_samples(samples: Any, *, sample_rate: int) -> dict[str, Any]:
    import numpy as np

    values = np.asarray(samples, dtype=np.float64)
    values = values - float(values.mean())
    values = np.concatenate((values[:1], values[1:] - 0.97 * values[:-1]))
    frame_size = int(round(sample_rate * 0.025))
    hop = int(round(sample_rate * 0.010))
    if len(values) < frame_size:
        raise ValueError("speech_audio_too_short")
    frames = np.lib.stride_tricks.sliding_window_view(values, frame_size)[::hop].copy()
    energy = np.mean(frames * frames, axis=1)
    floor = max(1e-7, float(np.percentile(energy, 45)))
    frames = frames[energy >= floor]
    if len(frames) < 4:
        raise ValueError("insufficient_voiced_frames")
    frames *= np.hanning(frame_size)
    spectrum = np.abs(np.fft.rfft(frames, 512)) ** 2 + 1e-10
    frequency = np.fft.rfftfreq(512, 1.0 / sample_rate)
    selected = (frequency >= 80.0) & (frequency <= 4000.0)
    log_spectrum = np.log(spectrum[:, selected])
    bands = np.stack(
        [log_spectrum[:, indices].mean(axis=1) for indices in np.array_split(np.arange(log_spectrum.shape[1]), 48)],
        axis=1,
    )
    bands -= bands.mean(axis=1, keepdims=True)
    dct = np.cos(
        np.pi / 48.0
        * (np.arange(48, dtype=np.float64) + 0.5)[:, None]
        * np.arange(1, 17, dtype=np.float64)[None, :]
    )
    cepstra = bands @ dct
    vector = np.concatenate((cepstra.mean(axis=0), cepstra.std(axis=0)))
    vector /= max(1e-9, float(np.linalg.norm(vector)))
    pitches: list[float] = []
    pitch_frame_size = min(len(values), int(round(sample_rate * 0.040)))
    for frame in np.lib.stride_tricks.sliding_window_view(values, pitch_frame_size)[::hop]:
        if float(np.sqrt(np.mean(frame * frame))) < 0.006:
            continue
        windowed = (frame - frame.mean()) * np.hanning(len(frame))
        correlation = np.correlate(windowed, windowed, mode="full")[len(windowed) - 1 :]
        correlation /= max(1e-9, float(correlation[0]))
        low_lag = max(1, int(sample_rate / 350.0))
        high_lag = min(len(correlation) - 1, int(sample_rate / 65.0))
        lag = low_lag + int(np.argmax(correlation[low_lag : high_lag + 1]))
        if float(correlation[lag]) >= 0.32:
            pitches.append(sample_rate / lag)
    return {
        "vector": vector.tolist(),
        "median_pitch_hz": float(np.median(pitches)) if pitches else 0.0,
        "voiced_frames": len(pitches),
    }


def _cosine_similarity(left: Any, right: Any) -> float:
    import numpy as np

    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denominator) if denominator > 0 else 0.0


def exact_expected_dialogue_span(
    expected_lines: list[str],
    transcript: dict[str, Any],
) -> dict[str, Any] | None:
    """Locate an exact scripted word sequence inside a timestamped transcript.

    Native video models occasionally emit a short vocal lead-in before reciting the
    requested dialogue exactly.  Returning a span only for an exact contiguous match
    keeps any automatic cleanup conservative: substitutions, omissions, and repeated
    scripted lines still go through normal retry/failure handling.
    """
    expected = _words(" ".join(expected_lines))
    if not expected:
        return None
    actual: list[str] = []
    timings: list[tuple[float, float]] = []
    for item in transcript.get("words") or []:
        if not isinstance(item, dict) or item.get("type") != "word":
            continue
        start = item.get("start")
        end = item.get("end")
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            continue
        tokens = _words(str(item.get("text") or ""))
        for token in tokens:
            actual.append(token)
            timings.append((float(start), float(end)))
    if len(actual) < len(expected):
        return None
    for index in range(len(actual) - len(expected) + 1):
        if actual[index : index + len(expected)] != expected:
            continue
        return {
            "start_seconds": timings[index][0],
            "end_seconds": timings[index + len(expected) - 1][1],
            "leading_word_count": index,
            "trailing_word_count": len(actual) - index - len(expected),
        }
    return None


def leading_inserted_speech_start_seconds(
    expected_lines: list[str],
    transcript: dict[str, Any],
    *,
    minimum_lead_seconds: float = 0.15,
) -> float | None:
    """Return the scripted start when only removable speech precedes an exact line."""
    span = exact_expected_dialogue_span(expected_lines, transcript)
    if not span:
        return None
    start = float(span["start_seconds"])
    if (
        int(span["leading_word_count"]) < 1
        or int(span["trailing_word_count"]) != 0
        or start < max(0.0, float(minimum_lead_seconds))
    ):
        return None
    return start


def minimum_lra_for_dialogue_cues(
    cues: list[dict[str, Any]], configured_minimum_lra_lu: float
) -> float:
    """Scale the dynamics floor to the strongest planned energy in the shot."""
    configured = max(0.0, float(configured_minimum_lra_lu))
    if configured <= 0 or not cues:
        return configured
    energy_levels: list[float] = []
    tags: list[str] = []
    for cue in cues:
        if not isinstance(cue, dict):
            continue
        performance = cue.get("performance")
        performance = performance if isinstance(performance, dict) else {}
        energy_text = str(performance.get("energy") or "")
        energy_levels.extend(
            float(value)
            for value in re.findall(r"\b([1-5](?:\.\d+)?)\s*/\s*5\b", energy_text)
        )
        tags.extend(str(value).strip().lower() for value in cue.get("performance_tags") or [])
    if energy_levels:
        peak = max(energy_levels)
        if peak <= 3.0:
            return min(configured, 1.2)
        if peak < 4.0:
            return min(configured, 1.5)
        return configured
    if set(tags).intersection({"calm", "quiet", "restrained", "tender", "subdued"}):
        return min(configured, 1.2)
    return configured


def resolve_native_output_cues(
    planned_cues: list[dict[str, Any]], output_metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    """Use actual segment offsets without allowing a provider to rewrite lines."""
    if int(output_metadata.get("h3_speech_segment_count") or 0) < 2:
        return [dict(cue) for cue in planned_cues]
    resolved = output_metadata.get("subtitle_cues")
    if not isinstance(resolved, list) or not resolved:
        raise ValueError("Segmented native dialogue returned no subtitle timeline")
    keys = ("speaker", "text", "text_zh", "text_en")
    expected = [tuple(str(cue.get(key) or "") for key in keys) for cue in planned_cues]
    actual = [tuple(str(cue.get(key) or "") for key in keys) for cue in resolved]
    if actual != expected:
        raise ValueError("Segmented native dialogue changed subtitle text, speaker or order")
    import math

    for cue in resolved:
        start, end = float(cue["start_seconds"]), float(cue["end_seconds"])
        if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
            raise ValueError("Segmented native dialogue returned an invalid subtitle interval")
    return [dict(cue) for cue in resolved]


def align_dialogue_cues_to_transcript(
    cues: list[dict[str, Any]],
    transcript: dict[str, Any],
    *,
    lead_padding_seconds: float = 0.04,
    tail_padding_seconds: float = 0.10,
) -> list[dict[str, Any]]:
    """Align planned subtitle lines to the words actually spoken in the clip."""
    if not cues:
        return []
    timed_words = [
        item
        for item in transcript.get("words") or []
        if isinstance(item, dict)
        and item.get("type") == "word"
        and isinstance(item.get("start"), (int, float))
        and isinstance(item.get("end"), (int, float))
    ]
    if not timed_words:
        return [dict(cue) for cue in cues]

    weights = [max(1, len(_words(str(cue.get("text") or "")))) for cue in cues]
    total_weight = max(1, sum(weights))
    boundaries = [0]
    cumulative = 0
    for weight in weights[:-1]:
        cumulative += weight
        proposed = round(len(timed_words) * cumulative / total_weight)
        minimum = boundaries[-1] + 1
        maximum = len(timed_words) - (len(weights) - len(boundaries))
        boundaries.append(max(minimum, min(maximum, proposed)))
    boundaries.append(len(timed_words))

    aligned: list[dict[str, Any]] = []
    for index, cue in enumerate(cues):
        start_index = boundaries[index]
        end_index = max(start_index + 1, boundaries[index + 1])
        first = timed_words[start_index]
        last = timed_words[end_index - 1]
        start = max(0.0, float(first["start"]) - max(0.0, lead_padding_seconds))
        end = float(last["end"]) + max(0.0, tail_padding_seconds)
        if aligned:
            previous_end = float(aligned[-1]["end_seconds"])
            start = max(start, previous_end + 0.02)
        item = dict(cue)
        item["start_seconds"] = round(start, 3)
        item["end_seconds"] = round(max(start + 0.25, end), 3)
        item["timing_source"] = "asr_word_alignment"
        aligned.append(item)
    return aligned


def analyze_audio_dynamics(
    path: Path,
    *,
    config: dict[str, Any] | None = None,
    dialogue_cues: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Measure dialogue/mix dynamics without changing the generated audio."""
    # Reuse the media pipeline's resolver so QA sees the same ffmpeg binary as
    # subtitle, tail-padding, and join operations in venv and Slurm contexts.
    from shortdrama_pipeline.providers.local import (
        _dialogue_mix_volume_filter,
        _ffmpeg_executable,
        _srun_config,
        _wrap_with_srun,
    )

    config = config or {}
    ffmpeg = _ffmpeg_executable(config)
    if not ffmpeg:
        return {"status": "unavailable", "reason": "ffmpeg_not_found"}
    candidate_filter = _dialogue_mix_volume_filter(
        list(dialogue_cues or []),
        config,
        bypass_preview_gate=True,
    )
    command = [ffmpeg, "-hide_banner", "-i", str(path)]
    if candidate_filter:
        command.extend(
            [
                "-filter_complex",
                (
                    "[0:a]asplit=2[source_in][candidate_in];"
                    "[source_in]ebur128@source=peak=true[source_out];"
                    f"[candidate_in]{candidate_filter},"
                    "ebur128@candidate=peak=true[candidate_out]"
                ),
                "-map",
                "[source_out]",
                "-map",
                "[candidate_out]",
            ]
        )
    else:
        command.extend(["-af", "ebur128=peak=true"])
    command.extend(["-vn", "-f", "null", "-"])
    srun = _srun_config(config)
    wrapped_command = _wrap_with_srun(
        command,
        srun=srun,
        job_name="shortdrama_dialogue_dynamics",
    )
    process = None
    if wrapped_command != command and bool(srun.get("persistent_pool", False)):
        # Use the same allocation as subtitle/encoding work. A separate srun
        # per analysis can deadlock behind the pool's own per-user node limit.
        from shortdrama_pipeline.media.cpu_command_pool import run_persistent_cpu_command

        try:
            process = run_persistent_cpu_command(command, config=srun)
        except (RuntimeError, OSError, subprocess.TimeoutExpired):
            pass  # Match the media runner's existing one-shot fallback.
    if process is None:
        process = subprocess.run(
            wrapped_command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    output = process.stderr or ""
    def summary(instance: str = "") -> dict[str, float | None]:
        scoped = output
        if instance:
            marker = re.search(
                rf"\[ebur128@{re.escape(instance)}[^\n]*\]\s+Summary:\s*",
                output,
            )
            if marker:
                next_marker = re.search(
                    r"\n\[ebur128@[^\n]*\]\s+Summary:\s*",
                    output[marker.end() :],
                )
                scoped = output[
                    marker.end() :
                    marker.end() + next_marker.start()
                    if next_marker
                    else len(output)
                ]
        integrated = re.findall(r"I:\s*(-?[0-9.]+) LUFS", scoped)
        lra = re.findall(r"LRA:\s*([0-9.]+) LU", scoped)
        peak = re.findall(r"Peak:\s*(-?[0-9.]+) dBFS", scoped)
        return {
            "integrated_lufs": float(integrated[-1]) if integrated else None,
            "lra_lu": float(lra[-1]) if lra else None,
            "true_peak_dbfs": float(peak[-1]) if peak else None,
        }

    source = summary("source") if candidate_filter else summary()
    result: dict[str, Any] = {
        "status": "ok" if process.returncode == 0 else "error",
        **source,
    }
    if candidate_filter:
        candidate = summary("candidate")
        candidate_ok = process.returncode == 0 and candidate.get("lra_lu") is not None
        result["dialogue_mix_preview"] = {
            "status": "ok" if candidate_ok else "error",
            **candidate,
            "predicted_lra_gain_lu": (
                round(float(candidate["lra_lu"]) - float(source["lra_lu"]), 3)
                if candidate.get("lra_lu") is not None
                and source.get("lra_lu") is not None
                else None
            ),
        }
    return result


def _words(text: str) -> list[str]:
    # ASR commonly renders product names and numbers differently from scripts:
    # AtlasMind -> Atlas Mind, seventeen-day -> 17-day, forty -> 40. These are
    # orthographic differences, not dialogue errors, so normalize them before
    # computing WER while preserving real insertions, omissions, and repeats.
    expanded = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(text or ""))
    # Chinese ASR freely alternates between spoken numeral characters and
    # Arabic digits (八百 -> 800, 一千二 -> 1200).  Treat that spelling choice as
    # equivalent before Han characters are split into individual WER tokens.
    expanded = re.sub(
        r"[零〇一二两三四五六七八九十百千万亿]+",
        lambda match: str(_chinese_numeral_value(match.group(0))),
        expanded,
    )
    # ASR usually removes editorial hyphens (customer-is-right -> customer is
    # right). Treat both forms as the same word sequence; apostrophes remain
    # lexical because contractions and possessives are spoken as one token.
    expanded = re.sub(r"[-‐‑‒–—]", " ", expanded)
    tokens = re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*|[\u3400-\u9fff]", expanded)
    return [_canonical_dialogue_token(token) for token in tokens]


_ENGLISH_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90",
}


def _canonical_dialogue_token(token: str) -> str:
    normalized = str(token or "").lower().replace("’", "'")
    return _ENGLISH_NUMBER_WORDS.get(normalized, normalized)


_CHINESE_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3,
    "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CHINESE_SMALL_UNITS = {"十": 10, "百": 100, "千": 1000}
_CHINESE_SECTION_UNITS = {"万": 10_000, "亿": 100_000_000}


def _chinese_numeral_value(text: str) -> int:
    """Convert a contiguous spoken Chinese numeral to its integer value."""
    value = str(text or "")
    if not any(char in _CHINESE_SMALL_UNITS or char in _CHINESE_SECTION_UNITS for char in value):
        return int("".join(str(_CHINESE_DIGITS[char]) for char in value))

    total = 0
    section = 0
    number = 0
    last_unit = 1
    for char in value:
        if char in _CHINESE_DIGITS:
            number = _CHINESE_DIGITS[char]
            continue
        if char in _CHINESE_SMALL_UNITS:
            unit = _CHINESE_SMALL_UNITS[char]
            section += (number or 1) * unit
            number = 0
            last_unit = unit
            continue
        unit = _CHINESE_SECTION_UNITS[char]
        section += number
        total += (section or 1) * unit
        section = 0
        number = 0
        last_unit = unit

    # Colloquial prices commonly omit the final lower unit: 一千二 means 1200,
    # while 一千零二 explicitly means 1002.  Preserve that spoken convention.
    if number and last_unit >= 100 and "零" not in value and "〇" not in value:
        number *= last_unit // 10
    return total + section + number


def _normalize_compound_boundaries(
    expected: list[str], actual: list[str]
) -> tuple[list[str], list[str]]:
    """Treat ASR joins/splits such as City Bank/Citibank as orthographic."""
    expected = list(expected)
    actual = list(actual)
    changed = True
    while changed:
        changed = False
        for joined_side, split_side in ((actual, expected), (expected, actual)):
            joined_values = set(joined_side)
            for width in (3, 2):
                for index in range(0, len(split_side) - width + 1):
                    combined = "".join(split_side[index : index + width])
                    if len(combined) < 4 or combined not in joined_values:
                        continue
                    split_side[index : index + width] = [combined]
                    changed = True
                    break
                if changed:
                    break
            if changed:
                break
    return expected, actual


def _has_repeated_phrase(words: list[str], minimum_words: int = 3) -> bool:
    for width in range(min(16, len(words) // 2), minimum_words - 1, -1):
        for start in range(0, len(words) - (2 * width) + 1):
            if words[start : start + width] == words[start + width : start + 2 * width]:
                return True
    return False


def _edit_counts(expected: list[str], actual: list[str]) -> dict[str, int]:
    rows = [[(index, 0, index, 0) for index in range(len(actual) + 1)]]
    for expected_index in range(1, len(expected) + 1):
        row = [(expected_index, 0, 0, expected_index)]
        for actual_index in range(1, len(actual) + 1):
            if expected[expected_index - 1] == actual[actual_index - 1]:
                row.append(rows[expected_index - 1][actual_index - 1])
                continue
            substitution = rows[expected_index - 1][actual_index - 1]
            insertion = row[actual_index - 1]
            deletion = rows[expected_index - 1][actual_index]
            row.append(
                min(
                    [
                        (substitution[0] + 1, substitution[1] + 1, substitution[2], substitution[3]),
                        (insertion[0] + 1, insertion[1], insertion[2] + 1, insertion[3]),
                        (deletion[0] + 1, deletion[1], deletion[2], deletion[3] + 1),
                    ],
                    key=lambda item: item[0],
                )
            )
        rows.append(row)
    distance, substitutions, insertions, deletions = rows[-1][-1]
    return {
        "distance": distance,
        "substitutions": substitutions,
        "insertions": insertions,
        "deletions": deletions,
    }
