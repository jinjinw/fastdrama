"""One logical shot, multiple native-H3 single-speaker generation requests."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any
import uuid

from shortdrama_pipeline.core.io_utils import write_json
from shortdrama_pipeline.providers.base import AssetResult
from .shot_brief import speech_segment_direction

SCHEME = "h3_single_speaker_segments_v1"


def should_segment(config: dict, metadata: dict) -> bool:
    policy = config.get("single_speaker_segments") or {}
    if not isinstance(policy, dict) or not policy.get("enabled"):
        return False
    if (not metadata.get("native_dialogue") or metadata.get("h3_speech_segment")
            or metadata.get("external_offscreen_dialogue") or metadata.get("montage_keyframes")):
        return False
    return len({str(c.get("speaker") or "").strip() for c in metadata.get("subtitle_cues", [])
                if isinstance(c, dict) and str(c.get("text") or "").strip()}) > 1


def _file_identity(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _budget_run_durations(runs: list[dict], duration: float, config: dict) -> None:
    """Budget complete speech using the same bilingual estimator as planning."""
    from shortdrama_pipeline.planning.prompts import _estimated_spoken_line_seconds
    from shortdrama_pipeline.providers.minimax_h3_local import _h3_duration

    policy = config.get("dialogue_duration_policy") or {}
    parameters = {
        "english_words_per_second": max(0.5, float(policy.get("english_words_per_second", 2.4))),
        "chinese_chars_per_second": max(0.5, float(policy.get("chinese_chars_per_second", 4.0))),
        "punctuation_pause_seconds": max(0.0, float(policy.get("punctuation_pause_seconds", 0.12))),
        "minimum_line_seconds": max(0.25, float(policy.get("minimum_line_seconds", 0.65))),
    }
    safety = max(1.0, float(policy.get("expressive_safety_factor", 1.08)))
    lead = max(0.0, float(config.get("dialogue_lead_in_seconds", 0.65)))
    tail = max(0.0, float(config.get("dialogue_tail_silence_seconds", 0.75)))
    gap = max(0.0, float(config.get("dialogue_line_gap_seconds", 0.25)))
    minimum = _h3_duration(float(policy.get("min_seconds", 4.0)))
    maximum = _h3_duration(max(minimum, float(policy.get("max_seconds", config.get("max_duration_seconds", 15.0)))))
    step = max(0.1, float(policy.get("round_up_seconds", 0.5)))
    palette = sorted({float(value) for value in policy.get("shape_palette_seconds", [])
                      if math.isfinite(float(value)) and minimum <= float(value) <= maximum})
    for run in runs:
        run["cue_weights"] = [_estimated_spoken_line_seconds(
            str(cue["text"]), language=str(cue.get("language") or "zh"), **parameters,
        ) for cue in run["cues"]]
        run["spoken_seconds"] = sum(run["cue_weights"])
    total = sum(run["spoken_seconds"] for run in runs)
    for run in runs:
        required = lead + run["spoken_seconds"] * safety + gap * (len(run["cues"]) - 1) + tail
        target = max(minimum, required, float(duration) * run["spoken_seconds"] / total)
        candidates = [value for value in palette if value + 1e-8 >= target]
        seconds = min(candidates) if candidates else math.ceil((target - 1e-8) / step) * step
        if not math.isfinite(seconds) or seconds > maximum + 1e-8:
            raise ValueError(f"H3 speech run for {run['speaker']!r} requires {required:.2f}s "
                             f"but the configured per-request limit is {maximum:g}s; "
                             "split the logical shot instead of truncating or rushing its dialogue")
        run["duration_seconds"] = seconds
        run["required_duration_seconds"] = required


def prepare_segments(metadata: dict, audio_paths: list[Path], duration: float, config: dict) -> list[dict]:
    """Partition adjacent speaker runs, never reorder or rewrite dialogue."""
    policy = config.get("single_speaker_segments") or {}
    if policy.get("continuation", "last_frame") != "last_frame":
        raise ValueError("H3 speech segments require continuation='last_frame'")
    visual = metadata.get("visual_directive") or {}
    if str(visual.get("blocking_change") or "").strip():
        raise ValueError("H3 speech segments cannot locate this shot's blocking_change within dialogue turns; "
                         "replan this shot with an explicit per-turn movement or separate shots")
    if str(metadata.get("audio_reference_mode") or "") != "character_voice":
        raise ValueError("H3 speech segments require character_voice references, not exact-dialogue audio")
    owners = [str(s).strip() for s in metadata.get("audio_reference_speakers", [])]
    if len(owners) != len(audio_paths) or len(set(owners)) != len(owners) or not all(owners):
        raise ValueError("H3 speech segments require one uniquely named owner per audio reference")
    audio_by_speaker = dict(zip(owners, audio_paths))
    if any(not Path(p).is_file() for p in audio_paths):
        raise FileNotFoundError("H3 speech segment voice reference does not exist")
    cues = [copy.deepcopy(c) for c in metadata.get("subtitle_cues", [])
            if isinstance(c, dict) and str(c.get("text") or "").strip()]
    runs: list[dict] = []
    for cue in cues:
        speaker = str(cue.get("speaker") or "").strip()
        if not speaker or speaker not in audio_by_speaker:
            raise ValueError(f"H3 speech segment has no unique voice reference for speaker {speaker!r}")
        if not runs or runs[-1]["speaker"] != speaker:
            runs.append({"speaker": speaker, "cues": []})
        runs[-1]["cues"].append(cue)
    if len(runs) < 2:
        raise ValueError("H3 speech segmentation requires at least two valid speaker runs")
    _budget_run_durations(runs, duration, config)
    raw_dialogues = [line for line in metadata.get("dialogues", [])
                     if isinstance(line, dict) and any(str(line.get(k) or "").strip() for k in ("text", "text_en"))]
    if raw_dialogues and len(raw_dialogues) != len(cues):
        raise ValueError("H3 speech segment dialogue/cue counts differ; replan instead of dropping dialogue")
    cursor = 0
    for index, run in enumerate(runs):
        seconds, weight = run["duration_seconds"], run["spoken_seconds"]
        child = copy.deepcopy(metadata)
        child.pop("_prompt_prefetch_only", None)
        segment = {"index": index, "count": len(runs), "parent_shot_id": str(metadata.get("shot_id") or "")}
        child["h3_speech_segment"] = segment
        child["audio_reference_speakers"] = [run["speaker"]]
        child["speaking_subject_bindings"] = [b for b in child.get("speaking_subject_bindings", [])
                                              if str(b.get("speaker") or "").strip() == run["speaker"]]
        if len(child["speaking_subject_bindings"]) != 1:
            raise ValueError(f"H3 speech segment lacks a unique visible subject binding for {run['speaker']!r}")
        binding = child["speaking_subject_bindings"][0]
        if (not binding.get("is_visible", True) or binding.get("is_embedded")
                or str(binding.get("subject_id") or "") not in child.get("subject_ids", [])):
            raise ValueError(f"H3 speech segment speaker {run['speaker']!r} must be visible in the shared storyboard")
        selected_dialogues = []
        for cue in run["cues"]:
            if raw_dialogues:
                line = raw_dialogues[cursor]
                cursor += 1
                texts = {str(line.get(k) or "").strip() for k in ("text", "text_en")}
                if (str(line.get("speaker") or "").strip() != run["speaker"]
                        or str(cue["text"]).strip() not in texts):
                    raise ValueError("H3 speech segment dialogue/cue order does not match; replan instead of rewriting it")
                selected_dialogues.append(copy.deepcopy(line))
        child["dialogues"] = selected_dialogues
        lead = min(max(0.0, float(config.get("dialogue_lead_in_seconds", 0.65))), seconds * 0.2)
        tail = min(max(0.0, float(config.get("dialogue_tail_silence_seconds", 0.75))), seconds * 0.25)
        gap = max(0.0, float(config.get("dialogue_line_gap_seconds", 0.25)))
        budget = max(0.25, seconds - lead - tail - gap * (len(run["cues"]) - 1))
        position = lead
        for cue, cue_weight in zip(run["cues"], run["cue_weights"]):
            cue["start_seconds"] = position
            cue["end_seconds"] = position + budget * cue_weight / weight
            position = cue["end_seconds"] + gap
        child["subtitle_cues"] = run["cues"]  # Also authors H3 <d>; never clear these.
        child["defer_subtitle_burn"] = True
        child["_skip_native_tail_padding"] = True
        child["resolved_duration_seconds"] = seconds
        child["minimum_output_duration_seconds"] = seconds
        child["seed_offset"] = int(metadata.get("seed_offset", 0)) + index * 1009
        child["i2v_direction_en"] = speech_segment_direction(child.get("i2v_direction_en") or {}, segment)
        child["camera"] = child["i2v_direction_en"]["camera"]
        if index:
            # The continuation flag is data for the prompt-writing skill, not
            # a second code-authored action paragraph or the opening event.
            child["description"] = ""
        child["video_prompt"] = ""
        run.update(duration_seconds=seconds, metadata=child, audio_path=audio_by_speaker[run["speaker"]])
    return runs


def extract_last_frame(source: Path, target: Path, config: dict) -> None:
    from shortdrama_pipeline.providers.local import _ffmpeg_executable, _run_command
    executable = _ffmpeg_executable(config)
    if not executable:
        raise RuntimeError("ffmpeg is required for H3 segment continuation frames")
    _run_command([executable, "-y", "-hide_banner", "-loglevel", "error", "-sseof", "-1",
                  "-i", str(source), "-map", "0:v:0", "-an", "-vf", "reverse", "-frames:v", "1", str(target)],
                 srun=config.get("srun"), job_name="shortdrama_speech_last_frame")
    if not target.is_file():
        raise RuntimeError("H3 segment continuation frame was not written")


def join_segments(paths: list[Path], target: Path, config: dict) -> AssetResult:
    from shortdrama_pipeline.providers.local import FFmpegVideoJoiner
    joiner = FFmpegVideoJoiner({
        "mode": "hard_cut", "fps": config.get("fps", 24), "srun": config.get("srun") or {},
        "audio_normalization": {"enabled": False, "final_limiter": False, "non_dialogue_gain": 1.0,
                                "sample_rate": 32000, "channel_layout": "stereo"},
        "audio_transition": {"edge_fade_seconds": 0},
    })
    return joiner.concat(paths, target)


def generate_segments(provider: Any, image_path: Path, output_path: Path, *, prompt: str,
                      duration: float, audio_paths: list[Path], reference_images: list[Path], metadata: dict) -> AssetResult:
    """Use the ordinary provider for each child; publish only a complete parent."""
    from shortdrama_pipeline.providers.local import _probe_video_duration
    from shortdrama_pipeline.providers.minimax_h3_local import _archive_previous_job_record
    if getattr(provider, "reference_safety_policy", "") == "first_frame_only_no_audio":
        raise ValueError("H3 speech segments require native character voice references; this reference policy disables audio")
    output_path = Path(output_path)
    directory = output_path.parent / (output_path.stem + ".speech_segments")
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = output_path.with_suffix(output_path.suffix + ".segments.json")
    job_path = output_path.with_suffix(output_path.suffix + ".job.json")
    prefetch = bool(metadata.get("_prompt_prefetch_only"))
    started = time.time()
    manifest = {"version": 1, "scheme": SCHEME, "parent_shot_id": metadata.get("shot_id"),
                "status": "preparing", "segments": [], "output_path": str(output_path), "started_at": started}
    aggregate = {"record_kind": "shot_aggregate", "mode": "single_speaker_segments",
                 "speech_segments_manifest": str(manifest_path), "output_path": str(output_path),
                 "started_at": started, "state": "preparing"}
    temporary = output_path.with_name(f".{output_path.stem}.speech-{uuid.uuid4().hex}.mp4")
    # A speculative compile can overlap the real request after a hand-off
    # timeout. Never let it overwrite the real generation's progress manifest.
    prefetch_manifest_path = manifest_path.with_suffix(manifest_path.suffix + ".prefetch.json")
    if not prefetch:
        write_json(manifest_path, manifest)
    try:
        runs = prepare_segments(metadata, audio_paths, duration, provider.config)
        signature = {"scheme": SCHEME, "metadata": metadata, "duration": duration,
                     "segment_durations": [run["duration_seconds"] for run in runs],
                     "image": _file_identity(image_path), "audio": [_file_identity(Path(p)) for p in audio_paths],
                     "references": [_file_identity(Path(p)) for p in reference_images]}
        manifest["input_signature"] = hashlib.sha256(json.dumps(signature, sort_keys=True, default=str).encode()).hexdigest()
        manifest["parent_dialogue_texts"] = [c["text"] for run in runs for c in run["cues"]]
        if prefetch:
            first = runs[0]
            child_meta = {**first["metadata"], "_prompt_prefetch_only": True}
            result = provider.generate(image_path, directory / "segment_001.mp4", prompt="",
                                       duration_seconds=first["duration_seconds"], audio_paths=[first["audio_path"]],
                                       reference_images=reference_images, metadata=child_meta)
            manifest.update(status="prompt_prefetch_only", prepared_segment_count=1,
                            deferred_until_continuation_frame=len(runs) - 1)
            write_json(prefetch_manifest_path, manifest)
            return AssetResult(output_path, provider.provider_name, "video_prompt_prefetch",
                               {**result.metadata, "prefetch_scope": "first_segment_only",
                                "speech_segments_prefetch_manifest": str(prefetch_manifest_path)})
        _archive_previous_job_record(job_path)
        aggregate["state"] = manifest["status"] = "generating"
        write_json(job_path, aggregate)
        paths, joined_cues, child_results, offset = [], [], [], 0.0
        current_frame = image_path
        for index, run in enumerate(runs):
            provider._raise_if_cancelled()
            path = directory / f"segment_{index + 1:03d}.mp4"
            row = {"index": index, "parent_shot_id": metadata.get("shot_id"), "speaker": run["speaker"],
                   "path": str(path), "job_path": str(path.with_suffix(path.suffix + ".job.json")),
                   "first_frame_path": str(current_frame), "offset_seconds": offset,
                   "requested_duration_seconds": run["duration_seconds"], "status": "generating",
                   "estimated_spoken_seconds": run["spoken_seconds"],
                   "required_duration_seconds": run["required_duration_seconds"]}
            manifest["segments"].append(row)
            write_json(manifest_path, manifest)
            child = provider.generate(current_frame, path, prompt="", duration_seconds=run["duration_seconds"],
                                      audio_paths=[run["audio_path"]], reference_images=reference_images,
                                      metadata=run["metadata"])
            provider._raise_if_cancelled()
            seconds = _probe_video_duration(child.path)
            if seconds <= 0:
                raise RuntimeError("H3 speech segment has no valid video duration")
            for cue in run["metadata"]["subtitle_cues"]:
                adjusted = copy.deepcopy(cue)
                adjusted["start_seconds"] = offset + min(seconds, float(cue["start_seconds"]))
                adjusted["end_seconds"] = offset + min(seconds, float(cue["end_seconds"]))
                joined_cues.append(adjusted)
            row.update(status="complete", actual_duration_seconds=seconds,
                       request_id=child.metadata.get("request_id"), seed_offset=run["metadata"]["seed_offset"])
            child_results.append({"path": str(child.path), "metadata": child.metadata})
            paths.append(child.path)
            offset += seconds
            manifest["status"] = "partial"
            write_json(manifest_path, manifest)
            if index < len(runs) - 1:
                current_frame = directory / f"segment_{index + 1:03d}_last.png"
                extract_last_frame(child.path, current_frame, provider.config)
                provider._raise_if_cancelled()
        provider._raise_if_cancelled()
        aggregate["assembly_started_at"] = time.time()
        write_json(job_path, aggregate)
        join_segments(paths, temporary, provider.config)
        provider._raise_if_cancelled()
        parent_metadata = copy.deepcopy(metadata)
        parent_metadata.pop("_prompt_prefetch_only", None)
        parent_metadata.update(subtitle_cues=joined_cues, native_audio=True,
                               speech_segments_manifest=str(manifest_path), h3_speech_segment_count=len(runs),
                               speech_segment_scheme=SCHEME, duration=offset,
                               speech_segment_results=child_results,
                               record_kind="shot_aggregate", generation_wall_s=time.time() - started,
                               video_stream_copy=True, audio_reencoded_once_for_sync=True,
                               audio_normalization=False, audio_edge_fades=False, audio_final_limiter=False)
        for metric in ("inference_time_s", "queue_wait_s"):
            values = [child["metadata"].get(metric) for child in child_results]
            if values and all(isinstance(value, (int, float)) for value in values):
                parent_metadata[metric] = sum(values)
        result = provider._finalize_native_output(temporary, parent_metadata, offset,
                                                  {"record_kind": "shot_aggregate", "segments": manifest["segments"]})
        provider._raise_if_cancelled()
        final_duration = _probe_video_duration(temporary)
        if final_duration <= 0:
            raise RuntimeError("H3 joined parent has no valid video duration")
        result.metadata["duration"] = final_duration
        staged_ass = temporary.with_suffix(".ass")
        if staged_ass.is_file():
            os.replace(staged_ass, output_path.with_suffix(".ass"))
        os.replace(temporary, output_path)
        result.path = output_path
        ended = time.time()
        result.metadata["generation_wall_s"] = ended - started
        manifest.update(status="complete", completed_at=ended, actual_duration_seconds=final_duration,
                        subtitle_cues=joined_cues, video_stream_copy=True, audio_reencoded_once_for_sync=True)
        aggregate.update(state="completed", completed_at=ended, assembly_completed_at=ended,
                         generation_wall_s=ended - started)
        write_json(manifest_path, manifest)
        write_json(job_path, aggregate)
        return result
    except BaseException as error:
        status = "cancelled" if "cancel" in type(error).__name__.lower() or "cancel" in str(error).lower() else "failed"
        if manifest["segments"] and manifest["segments"][-1]["status"] == "generating":
            manifest["segments"][-1]["status"] = status
        manifest.update(status=status, error=f"{type(error).__name__}: {error}"[:2000], completed_at=time.time())
        aggregate.update(state=status, error=manifest["error"], completed_at=time.time())
        write_json(prefetch_manifest_path if prefetch else manifest_path, manifest)
        if not prefetch:
            write_json(job_path, aggregate)
        raise
    finally:
        temporary.unlink(missing_ok=True)
