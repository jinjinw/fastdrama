#!/usr/bin/env python3
"""Build an overlap-aware profile and SVG Gantt chart from persisted run data.

The profiler supports interrupted runs completed by a stage-recovery job.
Durations on different rows may overlap and must not be added for wall time.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path

from shortdrama_pipeline.media.activity_timing import load_intro_activities
from shortdrama_pipeline.media.intro_profiling import (
    intro_dependency_waits, load_intro_request_timing, prompt_compilation_intervals, prompt_storyboard_waits,
)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def is_shot_aggregate(job: dict) -> bool:
    """A stitched logical Shot is CPU work, not another H3 request."""
    return bool(
        job.get("record_kind") == "shot_aggregate"
        or job.get("mode") == "single_speaker_segments"
        or job.get("speech_segments_manifest")
    )


def load_clip_request_jobs(run_dir: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """Read real clip requests, including only the dedicated segment directory.

    Never recurse through arbitrary reports, backups or prompt-prefetch files.
    Internal segments remain children of their logical Shot in the report.
    """
    clips_dir = run_dir / "clips"
    primary: list[dict] = []
    attempts: list[dict] = []
    aggregates: list[dict] = []
    roots = [clips_dir, *sorted(
        path for path in clips_dir.glob("*.speech_segments") if path.is_dir()
    )]
    seen_requests: set[tuple] = set()
    for root in roots:
        parent_shot_id = ""
        entries: dict[str, dict] = {}
        manifest_started = None
        is_segment = root != clips_dir
        if is_segment:
            parent_stem = root.name.removesuffix(".speech_segments")
            parent_shot_id = parent_stem.split("_", 1)[-1]
            manifest_path = clips_dir / f"{parent_stem}.mp4.segments.json"
            if not manifest_path.is_file():
                continue
            manifest = load(manifest_path)
            parent_shot_id = str(manifest.get("parent_shot_id") or parent_shot_id)
            manifest_started = manifest.get("started_at")
            entries = {
                Path(str(item.get("job_path") or item.get("path") or "")).name.split(".job.", 1)[0]: item
                for item in manifest.get("segments", []) if isinstance(item, dict)
            }
        paths = [
            (path, primary) for path in sorted(root.glob("*.mp4.job.json"))
        ] + [
            (path, attempts) for path in sorted(root.glob("*.mp4.job.attempt-*.json"))
        ]
        for path, target in paths:
            job = load(path)
            job["_profile_sidecar_path"] = str(path)
            if is_shot_aggregate(job):
                job["_profile_parent_shot_id"] = str(
                    job.get("parent_shot_id") or path.name.split(".mp4", 1)[0].split("_", 1)[-1]
                )
                aggregates.append(job)
                continue
            output_name = path.name.split(".job.", 1)[0]
            entry = entries.get(output_name, {})
            if is_segment:
                # A new parent render can reuse the same child paths. Keep
                # old files recoverable but do not charge them to this run.
                if not entry:
                    continue
                same_request = bool(entry.get("request_id")) and str(entry["request_id"]) == str(job.get("request_id"))
                current_attempt = (
                    manifest_started is not None and job.get("started_at") is not None
                    and float(job["started_at"]) >= float(manifest_started)
                )
                if not same_request and not current_attempt:
                    continue
                job["_profile_parent_shot_id"] = str(
                    entry.get("parent_shot_id") or parent_shot_id
                )
                job["_profile_speech_segment"] = True
                if "index" in entry:
                    job["_profile_segment_index"] = entry["index"]
            # An attempt snapshot can also be the current accepted sidecar.
            # Count that one actual request once, without collapsing retries
            # that used the same output file at different start times.
            request_id = job.get("request_id") or job.get("id")
            key = (("request_id", str(request_id)) if request_id else (
                "request", str(root / output_name), job.get("started_at"),
                job.get("completed_at"), job.get("inference_time_s"),
            ))
            if key in seen_requests:
                continue
            seen_requests.add(key)
            target.append(job)
    return primary, attempts, aggregates


def logical_clip_shot_count(run_dir: Path, primary: list[dict], aggregates: list[dict]) -> int:
    """Internal H3 segments never change the authored number of Shots."""
    plan_path = run_dir / "plan.json"
    if plan_path.is_file():
        shots = load(plan_path).get("shots")
        if isinstance(shots, list):
            return len(shots)
    identities = {
        str(job.get("_profile_parent_shot_id") or job.get("parent_shot_id")
            or job.get("output_path") or job.get("generated_output_file")
            or job.get("_profile_sidecar_path") or "")
        for job in [*primary, *aggregates]
    }
    return len(identities - {""})


def load_intro_request_jobs(run_dir: Path) -> list[dict]:
    """Count each real request once, even if it also has an attempt snapshot."""
    jobs, seen = [], set()
    beats = run_dir / "intro" / "beats"
    paths = sorted(beats.glob("*raw.mp4.job*.json")) + sorted(
        (beats / 'caption_checks').glob('*/*/attempt_*.mp4.job*.json'))
    for path in paths:
        job = load(path)
        identity = job.get("request_id") or job.get("id") or (
            job.get("output_path"), job.get("started_at"), job.get("completed_at"))
        if identity not in seen:
            seen.add(identity)
            artifact_path = path.with_name(path.name.split('.job.', 1)[0])
            jobs.append({**job, "_profile_sidecar_path": str(path),
                         "_profile_artifact_path": str(artifact_path)})
    return jobs


def load_config_chain(path: Path, *, _seen: set[Path] | None = None) -> dict:
    """Load a JSON config with the same recursive ``extends`` semantics as the pipeline.

    Profile labels must describe the effective runtime topology, not only keys
    repeated in the leaf preset.  Keeping this small loader local also lets the
    report script run without importing provider dependencies.
    """
    resolved = path.resolve()
    seen = set(_seen or ())
    if resolved in seen:
        raise ValueError(f"config extends cycle at {resolved}")
    seen.add(resolved)
    payload = load(resolved)
    parent_value = str(payload.get("extends") or "").strip()
    if not parent_value:
        return payload
    parent_path = Path(parent_value)
    if not parent_path.is_absolute():
        parent_path = resolved.parent / parent_path
    merged = load_config_chain(parent_path, _seen=seen)

    def merge(base: dict, override: dict) -> dict:
        result = dict(base)
        for key, value in override.items():
            if key == "extends":
                continue
            if isinstance(value, dict) and isinstance(result.get(key), dict):
                result[key] = merge(result[key], value)
            else:
                result[key] = value
        return result

    return merge(merged, payload)


def matches(event: dict, *, kind: str = "", stage: str = "", contains: str = "") -> bool:
    return (
        (not kind or str(event.get("type") or "") == kind)
        and (not stage or str(event.get("stage") or "") == stage)
        and (not contains or contains in str(event.get("message") or ""))
    )


def event_times(events: list[dict], **filters: str) -> list[float]:
    return [float(event["created_at"]) for event in events if matches(event, **filters)]


def first_event(events: list[dict], **filters: str) -> float | None:
    values = event_times(events, **filters)
    return min(values) if values else None


def last_event(events: list[dict], **filters: str) -> float | None:
    values = event_times(events, **filters)
    return max(values) if values else None


def phase_segment(events: list[dict], *, stage: str,
                  start_phase: str, end_phase: str) -> tuple[float, float] | None:
    """Pair typed phase milestones, not unrelated parent-stage completions."""
    starts, ends = [], []
    for event in events:
        if event.get("type") != "phase_progress" or event.get("stage") != stage:
            continue
        phase = (event.get("metadata") or {}).get("phase")
        if phase == start_phase:
            starts.append(float(event["created_at"]))
        elif phase == end_phase:
            ends.append(float(event["created_at"]))
    for start in sorted(starts):
        following = [end for end in ends if end >= start]
        if following:
            return start, min(following)
    return None


def file_times(paths: list[Path]) -> list[float]:
    return [path.stat().st_mtime for path in paths if path.exists()]


def merge_segments(segments: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return the wall-clock union without double-counting parallel workers."""
    merged: list[list[float]] = []
    for start, end in sorted((float(start), float(end)) for start, end in segments if end >= start):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def subtract_segments(
    bases: list[tuple[float, float]],
    exclusions: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Remove nested intervals so compact phase rows remain additive."""
    remaining = merge_segments(bases)
    for cut_start, cut_end in merge_segments(exclusions):
        next_remaining: list[tuple[float, float]] = []
        for start, end in remaining:
            if cut_end <= start or cut_start >= end:
                next_remaining.append((start, end))
                continue
            if start < cut_start:
                next_remaining.append((start, min(end, cut_start)))
            if cut_end < end:
                next_remaining.append((max(start, cut_end), end))
        remaining = next_remaining
    return remaining


INTRO_WORK_TYPES = frozenset({
    "cover_image", "keyframe_image", "title_composition", "clip_trim",
    "composition", "narration", "prompt_preparation", "request_work",
    "video_quality", "service_readiness",
})


def intro_composition_display_groups(activity_records, auxiliary_segments) -> list[dict]:
    """Group CPU composition visually without joining gaps in its measurements.

    Each actual intro build has its own group. Its exact working intervals
    remain separate subpaths, so grouping cannot paint waits or other work.
    """
    performed = [row for row in activity_records
                 if row.get("work_performed") is not False and row.get("reused") is not True]
    groups = []
    for pipeline in sorted((row for row in performed if row.get("activity") == "intro_pipeline"),
                           key=lambda row: row["started_at"]):
        operations = [row for row in performed
                      if row.get("activity") in {"clip_trim", "composition"}
                      and pipeline["started_at"] <= row["started_at"]
                      and row["finished_at"] <= pipeline["finished_at"]]
        segments = merge_segments([
            (max(row["started_at"], start), min(row["finished_at"], end))
            for row in operations for start, end in auxiliary_segments
            if min(row["finished_at"], end) > max(row["started_at"], start)
        ])
        if segments:
            groups.append({
                "label": "片头合成",
                "segments": segments,
                "operation_count": len(operations),
                "source": "intro_activity_operations",
                "display_only": True,
                "gaps_preserved": True,
            })
    return groups


def intro_timeline_components(*, scope_segments, gpu_segments,
                              request_segments, other_segments,
                              activity_records=None, wait_records=None) -> dict:
    """Separate observed work from a lifecycle whose gaps are unmeasured.

    A phase envelope is a boundary, not evidence of continuous activity.
    Likewise, missing observations do not establish idle/waiting time.
    """
    reused_records, post_completion_records = [], []
    scope_source = "legacy_stage_bounds"
    completed_at = None
    if activity_records:
        # A final-assembly phase may only read an already completed intro.
        # Dedicated production records are authoritative; broad stage bounds
        # must not stretch that intro to the time of a later cache lookup.
        pipelines = [row for row in activity_records
                     if row.get("activity") == "intro_pipeline"
                     and row.get("work_performed") is not False
                     and row.get("reused") is not True]
        if pipelines:
            scope_segments = [(row["started_at"], row["finished_at"])
                              for row in pipelines]
            scope_source = "intro_pipeline_records"
            completed_at = max((row["finished_at"] for row in pipelines
                                if row.get("status") == "complete"), default=None)
        pipeline_end = max((row["finished_at"] for row in pipelines), default=None)
        other_segments = []
        for row in activity_records:
            if row.get("work_performed") is False or row.get("reused") is True:
                reused_records.append(row)
                continue
            if row.get("activity") not in INTRO_WORK_TYPES:
                continue
            if (pipeline_end is not None and row["started_at"] >= pipeline_end
                    and "work_performed" not in row):
                # Old records did not distinguish cache hits from work. A call
                # after the last actual build is not evidence of a new build.
                # Preserve it for inspection, rather than silently labeling it
                # as either productive work or a confirmed cache hit. A later
                # real rebuild (or a new explicit work record) is still counted.
                post_completion_records.append(row)
                continue
            other_segments.append((row["started_at"], row["finished_at"]))
        if not pipelines and not other_segments and not gpu_segments and not request_segments:
            scope_segments = []
            scope_source = "cache_only"
    gpu = merge_segments(gpu_segments)
    other = subtract_segments(merge_segments(request_segments + other_segments), gpu)
    observed = merge_segments(gpu + other)
    wait_bounds = [(row['start'], row['end']) for row in (wait_records or [])]
    bounds = merge_segments(scope_segments + observed + wait_bounds)
    scope = [(min(a for a, _ in bounds), max(b for _, b in bounds))] if bounds else []
    waits = subtract_segments(wait_bounds, observed)
    return {"gpu_segments": gpu, "other_segments": other,
            "observed_segments": observed, "scope_segments": scope,
            "wait_segments": waits, "wait_records": list(wait_records or []),
            "unattributed_segments": subtract_segments(scope, observed + waits),
            "scope_source": scope_source, "completed_at": completed_at,
            "reused_records": reused_records,
            "legacy_post_completion_records": post_completion_records}


def idle_segments(segments: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return gaps inside a stage's first-to-last activity envelope."""
    active = merge_segments(segments)
    if len(active) < 2:
        return []
    return [
        (active[index - 1][1], active[index][0])
        for index in range(1, len(active))
        if active[index][0] > active[index - 1][1]
    ]


def model_request_segment(job: dict) -> tuple[float, float] | None:
    """Return worker request wall time, including asynchronous MP4 encoding."""
    completed = job.get("completed_at")
    if completed is None:
        return None
    end = float(completed)
    worker_wall = job.get("worker_total_wall_s")
    if worker_wall is not None:
        return (end - max(0.0, float(worker_wall)), end)
    started = job.get("started_at")
    return (float(started), end) if started is not None else None


def model_active_segment(job: dict) -> tuple[float, float] | None:
    """Return the real H3 forward interval, excluding async MP4 encoding.

    The 8-GPU worker releases the model for the next request as soon as the
    forward pass has staged its frames.  MP4 encoding then continues on CPU and
    can overlap the following Shot or an intro beat.  Painting the full worker
    request wall time as GPU activity therefore makes one worker appear to run
    two H3 requests simultaneously.
    """
    if is_shot_aggregate(job):
        return None
    started = job.get("started_at")
    stage_seconds = job.get("worker_stage_seconds")
    forward_seconds = (
        stage_seconds.get("execute_forward_including_save")
        if isinstance(stage_seconds, dict)
        else None
    )
    if started is not None and forward_seconds is not None:
        start = float(started)
        return (start, start + max(0.0, float(forward_seconds)))
    return model_request_segment(job)


def model_inference_segment(job: dict) -> tuple[float, float] | None:
    """Return the model-reported pure inference interval.

    ``execute_forward_including_save`` also includes output staging and is
    therefore slightly wider than ``inference_time_s``. User-facing GPU bars
    use the latter so their visible work sum exactly matches the reported H3
    pure-inference total.
    """
    if is_shot_aggregate(job):
        return None
    started = job.get("started_at")
    inference_seconds = job.get("inference_time_s")
    if started is None or inference_seconds is None:
        return model_active_segment(job)
    start = float(started)
    return (start, start + max(0.0, float(inference_seconds)))


def fmt_duration(seconds: float) -> str:
    minutes, remainder = divmod(max(0.0, seconds), 60)
    return f"{int(minutes)}m{remainder:04.1f}s" if minutes >= 1 else f"{remainder:.1f}s"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--png-output", type=Path)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--also-english", action="store_true", help="Save English SVG and PNG alongside the report")
    args = parser.parse_args()

    jobs = sorted(
        (load(path) for path in (args.run_dir / "jobs").glob("*.json")),
        key=lambda job: float(job.get("started_at") or float("inf")),
    )
    if not jobs:
        raise SystemExit(f"no jobs found under {args.run_dir / 'jobs'}")
    timings_path = args.run_dir / "timings.json"
    timing_records = []
    if timings_path.is_file():
        timing_payload = load(timings_path)
        timing_records = [
            item
            for item in timing_payload.get("events", [])
            if isinstance(item, dict)
        ]
    plan_jobs = [job for job in jobs if job.get("kind") == "plan"]
    generate_jobs = [job for job in jobs if job.get("kind") == "generate"]
    stage_jobs = [job for job in jobs if str(job.get("kind") or "").startswith("stage:")]
    staged_generate_jobs = [
        job
        for job in stage_jobs
        if str(job.get("kind") or "") in {"stage:storyboards", "stage:clips"}
    ]
    production_jobs = generate_jobs or staged_generate_jobs
    # Stage jobs are recoveries only when a monolithic generate attempt also
    # exists.  Agent-driven DAG runs use stage jobs as their normal path.
    recovery_jobs = stage_jobs if generate_jobs else []
    final_jobs = [job for job in jobs if job.get("kind") in {"stage:final", "final"}]
    rebuild_only = not production_jobs and bool(final_jobs)
    if rebuild_only:
        # A copied project deliberately has no original production job history.
        # Profile its real edits/reassembly, never invent a full-run timeline.
        production_jobs = final_jobs
    if not production_jobs:
        raise SystemExit(
            "profile requires a generate job or staged storyboard/clip job"
        )

    origin = min(float(job["started_at"]) for job in jobs if job.get("started_at"))
    finish = max(float(job["finished_at"]) for job in jobs if job.get("finished_at"))
    # Copied/reused media can retain old timing sidecars. Those are valid
    # provenance, but are not work performed by this project's local jobs.
    def local_request(job: dict) -> bool:
        return job.get("started_at") is not None and origin <= float(job["started_at"]) <= finish

    timing_records = [item for item in timing_records if
        float(item.get("finished_at") or item.get("created_at") or 0) >= origin
        and float(item.get("started_at") or item.get("created_at") or 0) <= finish]
    # Prefer the successful full generation attempt when a run contains a
    # failed attempt followed by an in-place retry.  Falling back to the most
    # recent attempt keeps profiling useful while a run is still in progress.
    main_generate = next(
        (job for job in reversed(production_jobs) if job.get("status") == "complete"),
        production_jobs[-1],
    )
    main_events = list(main_generate.get("events") or [])
    all_events = [event for job in jobs for event in (job.get("events") or [])]
    rows: list[dict] = []

    runtime_label = "H3 Worker"
    runtime_config_record = args.run_dir / "artifacts" / "runtime_config.json"
    if runtime_config_record.is_file():
        try:
            config_path = Path(str(load(runtime_config_record).get("config") or ""))
            runtime_config = (
                load_config_chain(config_path).get("runtime", {})
                if config_path.is_file()
                else {}
            )
            workers = max(1, int(runtime_config.get("workers") or 1))
            gpus_per_worker = max(1, int(runtime_config.get("gpus_per_worker") or 1))
            runtime_label = (
                f"H3 {gpus_per_worker}卡单 Worker"
                if workers == 1
                else f"H3 {workers}×{gpus_per_worker}卡 Worker"
            )
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass

    def completed_stage_segments(stage: str) -> list[tuple[float, float]]:
        return [
            (float(item["started_at"]), float(item["finished_at"]))
            for item in timing_records
            if item.get("kind") == "event:stage_complete"
            and item.get("stage") == stage
            and item.get("started_at") is not None
            and item.get("finished_at") is not None
        ]
    successful_final_jobs = [job for job in final_jobs if job.get("status") == "complete"]
    successful_final_job = successful_final_jobs[-1] if successful_final_jobs else None
    main_final_start = first_event(main_events, kind="stage_started", stage="final")
    successful_path_seconds = None
    if not generate_jobs and successful_final_job is not None:
        successful_path_seconds = float(successful_final_job["finished_at"]) - origin
    elif main_final_start is not None and successful_final_job is not None:
        plan_active_seconds = sum(
            float(job["finished_at"]) - float(job["started_at"])
            for job in plan_jobs
            if job.get("started_at") is not None and job.get("finished_at") is not None
        )
        successful_path_seconds = (
            plan_active_seconds
            + main_final_start
            - float(main_generate["started_at"])
            + float(successful_final_job["finished_at"])
            - float(successful_final_job["started_at"])
        )
    elif successful_final_job is not None and successful_final_job.get("finished_at") is not None:
        # A generation attempt can fail before entering final production (for
        # example, a single storyboard exhausts its QA retries), then complete
        # through stage recovery plus a dedicated final job.  In that case the
        # actual delivered path is the wall-clock interval through that final.
        successful_path_seconds = float(successful_final_job["finished_at"]) - origin
    elif main_generate.get("status") == "complete" and main_generate.get("finished_at") is not None:
        successful_path_seconds = sum(
            float(job["finished_at"]) - float(job["started_at"])
            for job in plan_jobs
            if job.get("started_at") is not None and job.get("finished_at") is not None
        ) + float(main_generate["finished_at"]) - float(main_generate["started_at"])

    def add_row(label: str, segments: list[tuple[float, float]], color: str, note: str = "") -> None:
        clean = [(max(origin, start), min(finish, end)) for start, end in segments
                 if end >= start and end >= origin and start <= finish]
        if clean:
            rows.append({"label": label, "segments": clean, "color": color, "note": note})

    add_row(
        "故事策划",
        [(float(job["started_at"]), float(job["finished_at"])) for job in plan_jobs if job.get("finished_at")],
        "#5B8FF9",
    )
    # Imported, frozen, or shared plans need not have a local planning job.
    # Do not invent a planning interval for production-only histories.
    plan_finish = max(
        (float(job["finished_at"]) for job in plan_jobs if job.get("finished_at")),
        default=origin,
    )
    generate_start = min(
        float(job["started_at"])
        for job in (generate_jobs or stage_jobs or final_jobs)
        if job.get("started_at") is not None
    )
    if plan_jobs and generate_start - plan_finish >= 1:
        add_row("任务提交间隙", [(plan_finish, generate_start)], "#64748B", "本次操作间隙")

    # Prewarming can now begin in the plan job, before the generate job exists.
    # Use all persisted job events so the chart shows that true overlap.
    runtime_expected_workers = 1
    runtime_record_path = args.run_dir / "artifacts" / "runtime_config.json"
    if runtime_record_path.is_file():
        try:
            runtime_path = Path(str(load(runtime_record_path).get("config") or ""))
            if runtime_path.is_file():
                runtime_expected_workers = max(
                    1,
                    int(
                        load_config_chain(runtime_path)
                        .get("runtime", {})
                        .get("workers")
                        or 1
                    ),
                )
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass
    warm_start = first_event(all_events, kind="runtime_prewarm_started", stage="runtime")
    warm_end = first_event(
        all_events,
        kind="runtime_status",
        stage="runtime",
        contains=f"{runtime_expected_workers}/{runtime_expected_workers}",
    )
    # Synchronous startup emits runtime_status in the clip stage, without a
    # prewarm event. Use this run's real observations, never unrelated service
    # directories or the whole production interval as a guessed startup span.
    if warm_end is None:
        warm_end = first_event(
            all_events, kind="runtime_status",
            contains=f"{runtime_expected_workers}/{runtime_expected_workers}",
        )
    if warm_start is None and warm_end is not None:
        warm_start = first_event(all_events, kind="runtime_status")
    worker_runtime_label = f"{runtime_label} 启动"
    if warm_start is not None and warm_end is not None:
        retry_times = event_times(main_events, kind="runtime_status", stage="runtime", contains="已提交")
        warm_seconds = warm_end - warm_start
        reused = warm_seconds < 5.0
        worker_runtime_label = (
            f"{runtime_label} 就绪检查" if reused else f"{runtime_label} 冷启动"
        )
        note_parts = ["复用热服务"] if reused else []
        if len(retry_times) > 1:
            note_parts.append(f"提交 {len(retry_times)} 次")
        add_row(worker_runtime_label, [(warm_start, warm_end)], "#9270CA", " · ".join(note_parts))

    for label, stage, color in (
        ("人物图 + QA", "subjects", "#61DDAA"),
        ("道具图 + QA", "props", "#F6BD16"),
        ("场景图 + QA", "scenes", "#E8684A"),
        ("生产参数准备", "production_prep", "#6DC8EC"),
    ):
        segments = completed_stage_segments(stage)
        if segments:
            add_row(label, segments, color)
            continue
        start = first_event(main_events, kind="stage_started", stage=stage)
        end = last_event(main_events, kind="stage_complete", stage=stage)
        if start is not None and end is not None:
            add_row(label, [(start, end)], color)

    voice_start = first_event(main_events, kind="parallel_started", stage="voice")
    voice_end = last_event(main_events, kind="parallel_complete", stage="voice")
    if voice_start is not None and voice_end is not None:
        add_row("音色预选", [(voice_start, voice_end)], "#FF9D4D")

    # The broad ``storyboards`` stage remains open while completed images feed
    # downstream clip work, so its stage-complete timestamp can include video
    # generation.  Bound this row by the durable per-image completion records
    # instead.  These records also survive the API event-window limit and
    # include an automatically recovered storyboard item.
    storyboard_items = [
        item
        for item in timing_records
        if item.get("kind") == "event:item_complete"
        and item.get("stage") == "storyboard"
        and item.get("finished_at") is not None
    ]
    storyboard_segments: list[tuple[float, float]] = []
    if storyboard_items:
        main_story_start = first_event(main_events, kind="stage_started", stage="storyboards")
        item_starts = [
            float(item["started_at"])
            for item in storyboard_items
            if item.get("started_at") is not None
        ]
        start = main_story_start if main_story_start is not None else min(item_starts)
        storyboard_segments.append(
            (start, max(float(item["finished_at"]) for item in storyboard_items))
        )
    else:
        main_story_start = first_event(main_events, kind="stage_started", stage="storyboards")
        main_story_end = last_event(main_events, kind="item_complete", stage="storyboard")
        if main_story_start is not None and main_story_end is not None:
            storyboard_segments.append((main_story_start, main_story_end))
        for job in recovery_jobs:
            events = list(job.get("events") or [])
            start = first_event(events, kind="item_started", stage="storyboard")
            end = last_event(events, kind="item_complete", stage="storyboard")
            if start is not None and end is not None:
                storyboard_segments.append((start, end))
    add_row("分镜图 + QA", storyboard_segments, "#5AD8A6")

    clip_primary_jobs, clip_attempt_jobs, clip_aggregate_jobs = load_clip_request_jobs(args.run_dir)
    clip_primary_jobs = [job for job in clip_primary_jobs if local_request(job)]
    clip_attempt_jobs = [job for job in clip_attempt_jobs if local_request(job)]
    clip_aggregate_jobs = [job for job in clip_aggregate_jobs if local_request(job)]
    clip_jobs = clip_primary_jobs + clip_attempt_jobs
    hosted_providers = sorted({
        str(job.get("provider") or "video API")
        for job in clip_jobs if job.get("record_kind") == "cloud_video_request"
    })
    hosted_video = bool(hosted_providers)
    video_backend_label = "视频 API" if hosted_video else "H3"
    english_video_backend_label = "video API" if hosted_video else "H3"
    clip_by_worker: dict[int, list[dict]] = defaultdict(list)
    for job in clip_jobs:
        if job.get("started_at") is not None and job.get("completed_at") is not None:
            clip_by_worker[int(job.get("worker_index") or 0)].append(job)
    for worker, worker_jobs in sorted(clip_by_worker.items()):
        segments = [segment for job in worker_jobs if (segment := model_active_segment(job))]
        add_row(
            "正片视频 API 请求" if hosted_video else f"Worker {worker} · 正片模型推理",
            segments,
            "#5D7092",
            f"{len(worker_jobs)} 次请求" if hosted_video else f"{len(worker_jobs)} 次推理",
        )

    qa_paths = (
        list((args.run_dir / "qa" / "clips").glob("*.visual-qa.json"))
        + list((args.run_dir / "clips").glob("*.dialogue-qa-*.json"))
        + list((args.run_dir / "clips").glob("*.ass"))
    )
    qa_times = [value for value in file_times(qa_paths) if origin <= value <= finish]
    if qa_times:
        add_row("视频 QA / 对白 / 字幕（流式）", [(min(qa_times), max(qa_times))], "#73D13D", "活动包络")

    intro_jobs = [job for job in load_intro_request_jobs(args.run_dir) if local_request(job)]
    intro_by_worker: dict[int, list[dict]] = defaultdict(list)
    for job in intro_jobs:
        if job.get("started_at") is not None and job.get("completed_at") is not None:
            intro_by_worker[int(job.get("worker_index") or 0)].append(job)
    for worker, worker_jobs in sorted(intro_by_worker.items()):
        segments = [segment for job in worker_jobs if (segment := model_active_segment(job))]
        add_row(f"Worker {worker} · 片头模型推理", segments, "#F08BB4", f"{len(worker_jobs)} beats")

    intro_starts = event_times(all_events, kind="parallel_started", stage="intro", contains="片头所需分镜锚点")
    intro_outputs = file_times(list((args.run_dir / "intro").glob("000_intro.mp4")))
    if intro_starts and intro_outputs:
        add_row("片头关键帧 / 合成", [(min(intro_starts), max(intro_outputs))], "#D97BBA", "含模型推理")

    transition_start = first_event(all_events, kind="parallel_started", stage="final", contains="流式预合并转场")
    transition_end = last_event(all_events, kind="parallel_complete", stage="final", contains="转场")
    if transition_start is not None and transition_end is not None:
        add_row("正文转场预合并（流式）", [(transition_start, transition_end)], "#65789B", "活动包络")

    failed_finish = float(main_generate["finished_at"]) if main_generate.get("status") == "failed" else None
    recovery_candidates = [*recovery_jobs, *final_jobs]
    first_recovery_start = min(
        (
            float(job["started_at"])
            for job in recovery_candidates
            if job.get("started_at") is not None
        ),
        default=None,
    )
    if failed_finish is not None and first_recovery_start is not None and first_recovery_start > failed_finish:
        add_row("失败诊断 / 恢复提交", [(failed_finish, first_recovery_start)], "#EF4444", "本次人工恢复")

    # A clean full run performs final production inside the generate job;
    # recovery runs may instead have a dedicated final job.  Profile both.
    usable_final_jobs = [job for job in final_jobs if job.get("started_at") is not None]
    final_job = usable_final_jobs[-1] if usable_final_jobs else (main_generate if main_final_start is not None else None)
    if final_job is not None:
        final_events = list(final_job.get("events") or [])
        final_start = float(final_job["started_at"])
        if final_job is not main_generate:
            previous_finish = max(
                (float(job["finished_at"]) for job in jobs if job is not final_job and job.get("finished_at") and float(job["finished_at"]) <= final_start),
                default=None,
            )
            if previous_finish is not None and final_start - previous_finish >= 1:
                add_row("最终制作提交间隙", [(previous_finish, final_start)], "#64748B", "本次操作间隙")
        prepare_segment = phase_segment(final_events, stage="final",
                                        start_phase="intro", end_phase="intro_ready")
        if prepare_segment is not None:
            add_row("片头 / 时间线准备", [prepare_segment], "#B37FEB")
        bgm_start = first_event(final_events, kind="item_started", stage="bgm")
        bgm_end = last_event(final_events, kind="item_complete", stage="bgm")
        if bgm_start is not None and bgm_end is not None:
            add_row("BGM 生成 + 混音", [(bgm_start, bgm_end)], "#FA8C16")
        merge_start = first_event(final_events, kind="phase_progress", stage="final", contains="开始合并")
        merge_end = first_event(final_events, kind="phase_progress", stage="final", contains="视频时间线已合并")
        if merge_start is not None and merge_end is not None:
            add_row("最终视频时间线拼接", [(merge_start, merge_end)], "#36CFC9")
        mux_end = last_event(final_events, kind="stage_complete", stage="final")
        if merge_end is not None and mux_end is not None:
            add_row("最终音轨 / 封装写盘", [(merge_end, mux_end)], "#D3ADF7")
        failed_final_segments = [
            (float(job["started_at"]), float(job["finished_at"]))
            for job in (usable_final_jobs[:-1] if usable_final_jobs else [])
            if job.get("status") == "failed"
            and job.get("started_at") is not None
            and job.get("finished_at") is not None
        ]
        if main_generate.get("status") == "failed" and main_final_start is not None:
            failed_final_segments.insert(
                0,
                (main_final_start, float(main_generate["finished_at"])),
            )
        add_row(
            "失败的最终封装尝试",
            failed_final_segments,
            "#EF4444",
            "不计入成功 final 耗时",
        )

    # Keep the persisted profile fully detailed, but render a compact chart
    # for the project page.  The detailed per-worker/per-phase rows are useful
    # for diagnosis and remain available in profile.json.
    detailed_rows = list(rows)

    # Submission gaps are useful in the machine-readable profile, but they are
    # not production work.  Fold them out of the visual time axis so hiding the
    # diagnostic row cannot leave an unexplained blank band in the Gantt chart.
    raw_collapsed_intervals = sorted(
        segment
        for row in detailed_rows
        if row["label"] in {"任务提交间隙", "最终制作提交间隙"}
        for segment in row["segments"]
    )
    collapsed_intervals: list[tuple[float, float]] = []
    for start, end in raw_collapsed_intervals:
        start, end = max(origin, start), min(finish, end)
        if end <= start:
            continue
        if collapsed_intervals and start <= collapsed_intervals[-1][1]:
            previous_start, previous_end = collapsed_intervals[-1]
            collapsed_intervals[-1] = (previous_start, max(previous_end, end))
        else:
            collapsed_intervals.append((start, end))
    dispatch_idle_seconds = sum(end - start for start, end in collapsed_intervals)
    chart_rows: list[dict] = []
    english_rows: list[dict] = []

    def add_chart_row(
        label: str,
        segments: list[tuple[float, float]],
        color: str,
        note: str = "",
        *,
        english_label: str,
        english_note: str = "",
        english_annotation_lines: list[str] | None = None,
        wait_envelope: list[tuple[float, float]] | None = None,
        request_segments: list[tuple[float, float]] | None = None,
        connector_segments: list[tuple[float, float]] | None = None,
        auxiliary_segments: list[tuple[float, float]] | None = None,
        auxiliary_groups: list[dict] | None = None,
        explicit_wait_segments: list[tuple[float, float]] | None = None,
        wait_details: list[dict] | None = None,
        estimated: bool = False,
        marker_times: list[float] | None = None,
        highlight_segments: list[tuple[float, float]] | None = None,
        highlight_color: str = "",
        show_internal_waits: bool = True,
        show_work_duration: bool = True,
        min_wait_seconds: float = 2.0,
        annotation_lines: list[str] | None = None,
    ) -> None:
        # Use the same exact intervals for bars, annotations and JSON totals.
        # Short gaps are not evidence of work and must never be filled merely
        # to make a chart look continuous.
        clean = merge_segments(segments)
        waits: list[tuple[float, float]] = []
        if explicit_wait_segments is not None:
            waits = subtract_segments(explicit_wait_segments, clean + list(auxiliary_segments or []))
        elif wait_envelope and clean:
            waits = subtract_segments(merge_segments(wait_envelope), clean)
        elif show_internal_waits and len(clean) > 1:
            waits = idle_segments(clean)
        waits = [
            (start, end)
            for start, end in waits
            if end - start >= max(0.0, float(min_wait_seconds))
        ]
        if clean or auxiliary_segments or connector_segments:
            row = {
                "label": label,
                "segments": clean,
                "wait_segments": waits,
                "wait_details": list(wait_details or []),
                "estimated": estimated,
                "request_segments": sorted(request_segments or []),
                # Retain stage bounds for timing/provenance, not as drawn lines.
                "connector_segments": merge_segments(connector_segments or []),
                "auxiliary_segments": merge_segments(auxiliary_segments or []),
                "auxiliary_groups": list(auxiliary_groups or []),
                "marker_times": sorted(float(value) for value in (marker_times or [])),
                "highlight_segments": merge_segments(highlight_segments or []),
                "highlight_color": highlight_color,
                "show_work_duration": bool(show_work_duration),
                "annotation_lines": list(annotation_lines or []),
                "color": color,
                "note": note + (" *" if estimated and not annotation_lines else ""),
            }
            chart_rows.append(row)
            if args.also_english:
                english_rows.append({
                    **row,
                    "label": english_label,
                    "note": english_note + (" *" if estimated and not english_annotation_lines else ""),
                    "annotation_lines": list(english_annotation_lines or []),
                })

    def row_segments(*labels: str) -> list[tuple[float, float]]:
        wanted = set(labels)
        return [
            segment
            for row in detailed_rows
            if row["label"] in wanted
            for segment in row["segments"]
        ]

    def activity_segments(stage: str) -> list[tuple[float, float]]:
        return [
            (float(item["started_at"]), float(item["finished_at"]))
            for item in timing_records
            if item.get("stage") == stage
            and item.get("activity") in {"provider", "quality"}
            and item.get("started_at") is not None
            and item.get("finished_at") is not None
        ]

    add_chart_row(
        "1. 故事与分镜规划",
        row_segments("故事策划"),
        "#5B8FF9",
        "人物、剧情、台词和 shot 顺序",
        english_label="1. Story and shot planning",
        english_note="Characters, story, dialogue, and shot order",
    )
    add_chart_row(
        "2. 模型服务启动",
        row_segments(worker_runtime_label),
        "#9270CA",
        next((row["note"] for row in detailed_rows if row["label"] == worker_runtime_label
              and row["note"]), "服务加载与就绪检查"),
        english_label="2. Model service startup",
        english_note="Service loading and readiness checks",
    )
    for label, english_label, detail_label, stage, stage_group, color, description in (
        ("3. 人物参考图", "3. Character references", "人物图 + QA", "subject", "subjects", "#61DDAA", "人物"),
        ("4. 道具参考图", "4. Prop references", "道具图 + QA", "prop", "props", "#5CC8A1", "道具"),
        ("5. 场景参考图", "5. Scene references", "场景图 + QA", "scene", "scenes", "#54B99A", "场景"),
    ):
        asset_envelope = row_segments(detail_label)
        asset_activity = activity_segments(stage)
        skipped_ids = {
            str(event["metadata"]["id"])
            for event in all_events
            if event.get("type") == "item_skipped" and event.get("stage") == stage
            and (event.get("metadata") or {}).get("id") is not None
        }
        stage_completions = [event for event in all_events
                             if event.get("type") == "stage_complete"
                             and event.get("stage") == stage_group]
        reuse_only = (bool(skipped_ids) and not asset_activity and bool(stage_completions)
                      and all((event.get("metadata") or {}).get("generated") == 0
                              for event in stage_completions))
        add_chart_row(
            label,
            [] if reuse_only else (asset_activity or asset_envelope),
            color,
            (f"复用已有图 {len(skipped_ids)} 张" if reuse_only else
             f"生成并检查{description}" + (" · 含复用已有图" if skipped_ids else "")),
            english_label=english_label,
            english_note=(f"Reused images: {len(skipped_ids)}" if reuse_only else
                          "Image generation and checks" + (" · includes reused images" if skipped_ids else "")),
            wait_envelope=None if reuse_only else asset_envelope,
            connector_segments=asset_envelope if reuse_only else None,
            show_work_duration=not reuse_only,
        )
    clip_prompt_intervals = prompt_compilation_intervals(
        clip_jobs, origin=origin, finish=finish, prefetch_dir=args.run_dir / "clips" / ".prompt_prefetch",
    )
    prompt_waits = prompt_storyboard_waits(
        timing_records, clip_prompt_intervals, jobs, origin=origin, finish=finish,
    )
    add_chart_row(
        "6. 镜头参数与提示词准备",
        row_segments("生产参数准备") + [(row['start'], row['end']) for row in clip_prompt_intervals],
        "#6DC8EC",
        "对白翻译、音色、表演参数和 H3 提示词",
        english_label="6. Shot settings and prompts",
        english_note="Dialogue translation, voice, performance, and H3 prompts",
        explicit_wait_segments=[(row["start"], row["end"]) for row in prompt_waits],
        wait_details=prompt_waits,
        estimated=bool(clip_prompt_intervals),
        show_internal_waits=False,
    )
    storyboard_rows = [
        (float(item["started_at"]), float(item["finished_at"]))
        for item in timing_records
        if item.get("kind") == "event:item_complete"
        and item.get("stage") == "storyboard"
        and item.get("started_at") is not None
        and item.get("finished_at") is not None
    ]
    if not storyboard_rows:
        storyboard_rows = [
            segment
            for row in detailed_rows
            if "分镜图 + QA" in row["label"]
            for segment in row["segments"]
        ]
    storyboard_provider_calls = len(
        event_times(main_events, kind="provider_started", stage="storyboard")
    )
    storyboard_retries = len(
        event_times(main_events, kind="quality_retry", stage="storyboard")
    )
    # Verbose job events are bounded for the web UI.  Attempt records are the
    # durable source of truth when early provider/retry events have been
    # trimmed from a long 20-shot run.
    storyboard_attempt_records = list(
        (args.run_dir / "image_attempts" / "storyboard").glob("*/attempt_*.json")
    )
    if len(storyboard_attempt_records) > storyboard_provider_calls:
        storyboard_provider_calls = len(storyboard_attempt_records)
        storyboard_retries = max(0, storyboard_provider_calls - len(storyboard_rows))
    storyboard_note_parts = [f"{len(storyboard_rows)} 张"]
    if storyboard_retries:
        storyboard_note_parts.append(f"重绘 {storyboard_retries} 次")
    storyboard_activity = activity_segments("storyboard")
    add_chart_row(
        "7. 分镜图生成与画面检查",
        storyboard_activity or storyboard_rows,
        "#5AD8A6",
        " · ".join(storyboard_note_parts),
        english_label="7. Storyboards and image checks",
        english_note=f"{len(storyboard_rows)} images" + (
            f" · redraws: {storyboard_retries}" if storyboard_retries else ""
        ),
        wait_envelope=storyboard_rows,
    )
    clip_segments = [
        segment
        for job in clip_jobs
        if (segment := model_inference_segment(job)) is not None
    ]
    clip_active_segments = merge_segments(clip_segments)
    intro_model_segments = [
        segment
        for job in intro_jobs
        if (segment := model_inference_segment(job)) is not None
    ]
    # Render the shared GPU as ownership batches, not as a barcode of requests.
    # Consecutive requests belonging to the same owner form one solid block;
    # thin request markers still expose the individual Shot boundaries. A row
    # breaks only when ownership switches between the main Shot stream and the
    # intro stream.
    gpu_events = sorted(
        [(start, end, "shot") for start, end in clip_segments]
        + [(start, end, "intro") for start, end in intro_model_segments],
        key=lambda item: (item[0], item[1]),
    )
    ownership_groups: list[dict[str, Any]] = []
    for start, end, owner in gpu_events:
        if not ownership_groups or ownership_groups[-1]["owner"] != owner:
            ownership_groups.append(
                {"owner": owner, "start": start, "last_end": end}
            )
        else:
            ownership_groups[-1]["last_end"] = max(
                float(ownership_groups[-1]["last_end"]), end
            )
    ownership_batches: list[tuple[str, tuple[float, float]]] = []
    for index, group in enumerate(ownership_groups):
        start = float(group["start"])
        end = (
            float(ownership_groups[index + 1]["start"])
            if index + 1 < len(ownership_groups)
            else float(group["last_end"])
        )
        ownership_batches.append((str(group["owner"]), (start, max(start, end))))
    clip_display_segments = [
        segment for owner, segment in ownership_batches if owner == "shot"
    ]
    intro_display_segments = [
        segment for owner, segment in ownership_batches if owner == "intro"
    ]
    clip_output_count = logical_clip_shot_count(args.run_dir, clip_primary_jobs, clip_aggregate_jobs)
    actual_clip_jobs = [job for job in clip_jobs if job.get("started_at") is not None]
    clip_speech_segment_count = sum(bool(job.get("_profile_speech_segment")) for job in actual_clip_jobs)
    clip_inference_values = [
        float(job["inference_time_s"])
        for job in clip_primary_jobs
        if job.get("inference_time_s") is not None
    ]
    clip_all_inference_values = [
        float(job["inference_time_s"])
        for job in clip_jobs
        if job.get("inference_time_s") is not None
    ]
    clip_h3_seconds = sum(clip_all_inference_values)
    # Keep the row continuous from the first to the last Shot request, but use
    # the striped wait style for every interval where Shot H3 is not actually
    # running (input readiness, dispatch/handoff, or intro GPU ownership).
    clip_timeline_envelope = (
        [(min(start for start, _ in clip_segments), max(end for _, end in clip_segments))]
        if clip_segments
        else []
    )
    clip_wait_seconds = max(
        0.0,
        sum(end - start for start, end in clip_timeline_envelope)
        - sum(end - start for start, end in merge_segments(clip_segments)),
    )
    runtime_recheck_seconds = 0.0
    runtime_recheck_starts = [
        float(event["created_at"])
        for event in main_events
        if event.get("type") == "runtime_status"
        and event.get("stage") == "clip"
        and "继续等待模型就绪" in str(event.get("message") or "")
    ]
    for recheck_start in runtime_recheck_starts:
        ready_times = [
            float(event["created_at"])
            for event in main_events
            if event.get("type") == "runtime_status"
            and event.get("stage") == "clip"
            and float(event.get("created_at") or 0.0) > recheck_start
            and "就绪：" in str(event.get("message") or "")
            and not str(event.get("message") or "").rstrip().endswith("0/1")
        ]
        if ready_times:
            runtime_recheck_seconds += min(ready_times) - recheck_start
    # The user-facing speed number is stable backend end-to-end latency: exclude
    # the first cold request on each worker, but include the complete worker
    # request wall time.  Pure inference and pipeline-throughput metrics remain
    # in profile.json for diagnostics.
    stable_clip_wall_values: list[float] = []
    stable_clip_inference_values: list[float] = []
    async_throughput_span = 0.0
    async_throughput_count = 0
    for worker_jobs in clip_by_worker.values():
        ordered_jobs = sorted(
            worker_jobs,
            key=lambda job: float(job.get("started_at") or float("inf")),
        )
        for job in (ordered_jobs if hosted_video else ordered_jobs[1:]):
            segment = model_request_segment(job)
            if segment is not None:
                stable_clip_wall_values.append(segment[1] - segment[0])
            inference_seconds = job.get("inference_time_s")
            if inference_seconds is not None:
                stable_clip_inference_values.append(float(inference_seconds))
        async_jobs = [
            job
            for job in ordered_jobs
            if job.get("async_video_save")
            and job.get("started_at") is not None
            and job.get("completed_at") is not None
        ]
        if async_jobs:
            async_throughput_span += max(
                float(job["completed_at"]) for job in async_jobs
            ) - min(float(job["started_at"]) for job in async_jobs)
            async_throughput_count += len(async_jobs)
    async_throughput_per_shot = (
        async_throughput_span / async_throughput_count
        if async_throughput_count
        else None
    )
    clip_average_label = "请求到交付均值" if hosted_video else "稳定后端到端均值"
    clip_stable_note = (
        f"{clip_average_label} {statistics.fmean(stable_clip_wall_values):.1f}s/"
        + ("段" if clip_speech_segment_count else "shot")
        if stable_clip_wall_values
        else ""
    )
    clip_attempt_note = (
        f" · {len(actual_clip_jobs)} 次" + ("请求" if hosted_video else "推理")
        if clip_speech_segment_count or len(actual_clip_jobs) > clip_output_count else ""
    )
    english_clip_summary = f"{clip_output_count} shots"
    if clip_attempt_note:
        english_clip_summary += f" · {len(actual_clip_jobs)} requests"
    if stable_clip_wall_values:
        request_unit = "segment" if clip_speech_segment_count else "shot"
        timing_label = "Mean request to delivery" if hosted_video else "Steady-state backend mean"
        english_clip_summary += f" · {timing_label} {statistics.fmean(stable_clip_wall_values):.1f}s/{request_unit}"
    clip_work_note = (
        f"API 请求 {fmt_duration(sum(end - start for start, end in clip_active_segments))}"
        if hosted_video else f"H3 {fmt_duration(clip_h3_seconds)} / 未推理 {fmt_duration(clip_wait_seconds)}"
    )
    english_clip_work_note = (
        f"API requests {fmt_duration(sum(end - start for start, end in clip_active_segments))}"
        if hosted_video else f"H3 {fmt_duration(clip_h3_seconds)} / without inference {fmt_duration(clip_wait_seconds)}"
    )
    add_chart_row(
        "8. Shot 视频 API 请求" if hosted_video else "8. Shot H3 视频推理",
        clip_segments,
        "#5D7092",
        (
            f"{video_backend_label} · {clip_output_count} shots{clip_attempt_note} · "
            f"{clip_stable_note}"
        ).rstrip(" ·"),
        english_label="8. Shot video API requests" if hosted_video else "8. Shot H3 inference",
        english_annotation_lines=[
            english_clip_work_note
            + (f" / readiness checks {fmt_duration(runtime_recheck_seconds)}"
               if runtime_recheck_seconds >= 0.1 else ""),
            english_clip_summary,
        ],
        wait_envelope=clip_timeline_envelope,
        request_segments=clip_segments,
        show_internal_waits=True,
        show_work_duration=False,
        min_wait_seconds=0.0,
        annotation_lines=[
            (
                clip_work_note
                + (
                    f" / 复检 {fmt_duration(runtime_recheck_seconds)}"
                    if runtime_recheck_seconds >= 0.1
                    else ""
                )
            ),
            (
                f"{clip_output_count} shots{clip_attempt_note} · {clip_stable_note}"
            ).rstrip(" ·"),
        ],
    )
    # Build the post-process row from each completed Shot rather than from one
    # first-file-to-last-file envelope.  The latter falsely painted queue gaps
    # and CPU-pool teardown as useful work, which was especially misleading
    # when an allocation took minutes to exit after the final QA artifact had
    # already been written.
    shot_post_segments: list[tuple[float, float]] = []
    postprocess_artifact_estimates: list[dict] = []
    for job in [*clip_primary_jobs, *clip_aggregate_jobs]:
        request_segment = model_request_segment(job)
        raw_output = str(
            job.get("output_path") or job.get("generated_output_file") or ""
        ).strip()
        if request_segment is None or not raw_output:
            continue
        output_path = Path(raw_output)
        output_name = output_path.name
        output_stem = output_path.stem
        shot_id = str(job.get("_profile_parent_shot_id") or (
            output_stem.split("_", 1)[1] if "_" in output_stem else output_stem
        ))
        artifact_paths = [
            output_path,
            *output_path.parent.glob(f"{output_name}.dialogue-qa-*.json"),
            *output_path.parent.glob(f"{output_name}*.ass"),
        ]
        if not job.get("_profile_speech_segment"):
            artifact_paths.extend([
                args.run_dir / "qa" / "clips" / f"{shot_id}.visual-qa.json",
                args.run_dir / "qa" / "clips" / f"{shot_id}.contact-sheet.jpg",
            ])
        artifact_times = file_times(artifact_paths)
        post_start = request_segment[1]
        post_end = max((value for value in artifact_times if value >= post_start), default=post_start)
        if post_end > post_start:
            shot_post_segments.append((post_start, post_end))
            postprocess_artifact_estimates.append({
                'start': post_start, 'end': post_end, 'output_path': raw_output,
                'source': 'worker_delivery_and_postprocessing_artifact_timestamps',
            })
    for job in clip_aggregate_jobs:
        assembly_start = job.get("assembly_started_at")
        assembly_end = job.get("assembly_completed_at")
        if assembly_start is not None and assembly_end is not None:
            if float(assembly_end) > float(assembly_start):
                shot_post_segments.append((float(assembly_start), float(assembly_end)))
    # Async MP4 encoding starts after a forward has staged its frames and ends
    # when the worker request completes. It runs on CPU and can overlap the
    # next Shot/intro GPU request, so classify that tail as Shot post-process.
    clip_encode_segments: list[tuple[float, float]] = []
    for job in clip_jobs:
        active_segment = model_inference_segment(job)
        completed_at = job.get("completed_at")
        if active_segment is None or completed_at is None:
            continue
        encode_start = active_segment[1]
        encode_end = float(completed_at)
        if encode_end > encode_start:
            clip_encode_segments.append((encode_start, encode_end))
    shot_post_segments.extend(clip_encode_segments)
    postprocess_active_seconds = sum(end - start for start, end in merge_segments(shot_post_segments))
    add_chart_row(
        "9. Shot 检查与字幕制作",
        shot_post_segments,
        "#73D13D",
        (
            f"活动并集 {fmt_duration(postprocess_active_seconds)}"
            " · MP4 编码 + 画面/对白 QA + 字幕"
        ),
        english_label="9. Shot checks and subtitles",
        english_note=f"Active {fmt_duration(postprocess_active_seconds)} · MP4, video/dialogue checks, subtitles",
        show_internal_waits=False,
        show_work_duration=False,
        estimated=bool(postprocess_artifact_estimates),
    )
    # Keep lifecycle bounds in the report, but draw only observed activity.
    # Stage bounds must not inflate activity or turn unknown gaps into waits.
    intro_request_wall_segments = [
        segment
        for job in intro_jobs
        if (segment := model_request_segment(job)) is not None
    ]
    intro_activity_records, intro_activity_errors = load_intro_activities(args.run_dir)
    intro_activity_records = [row for row in intro_activity_records
                              if row["started_at"] >= origin and row["finished_at"] <= finish]
    intro_request_timing = load_intro_request_timing(
        args.run_dir, intro_jobs, intro_activity_records, origin=origin, finish=finish)
    intro_all_activities = intro_activity_records + intro_request_timing['activities']
    intro_scope_segments = row_segments("片头 / 时间线准备", "片头关键帧 / 合成")
    intro_timing_inputs = dict(
        scope_segments=intro_scope_segments,
        gpu_segments=intro_model_segments,
        request_segments=intro_request_wall_segments,
        other_segments=[(row["started_at"], row["finished_at"])
                        for row in intro_all_activities if row.get("activity") in INTRO_WORK_TYPES],
        activity_records=intro_all_activities,
    )
    intro_timing = intro_timeline_components(**intro_timing_inputs)
    intro_wait_records = list(intro_request_timing['waits'])
    if intro_timing['scope_segments']:
        intro_wait_records.extend(intro_dependency_waits(
            all_events, timing_records, start=intro_timing['scope_segments'][0][0],
            end=intro_timing['scope_segments'][-1][1]))
    intro_timing = intro_timeline_components(**intro_timing_inputs, wait_records=intro_wait_records)
    intro_estimated = any(row.get('estimated') for row in intro_request_timing['activities'])
    intro_inference_values = [
        float(job["inference_time_s"])
        for job in intro_jobs
        if job.get("inference_time_s") is not None
    ]
    intro_segment_count = len({str(job.get('output_path') or job.get('generated_output_file'))
                               for job in intro_jobs
                               if job.get('output_path') or job.get('generated_output_file')})
    intro_count_note = (f"{intro_segment_count} 段 {video_backend_label}" if intro_segment_count else
                        f"{len(intro_jobs)} 次请求")
    if intro_segment_count and len(intro_jobs) > intro_segment_count:
        intro_count_note += f" · {len(intro_jobs)} 次推理"
    intro_mean_note = (
        f" · 平均 {statistics.fmean(intro_inference_values):.1f}s/次"
        if intro_inference_values
        else ""
    )
    if intro_timing["scope_segments"]:
        intro_start, intro_end = intro_timing["scope_segments"][0]
        intro_observed_seconds = sum(b - a for a, b in intro_timing['observed_segments'])
        intro_wait_seconds = sum(b - a for a, b in intro_timing['wait_segments'])
        english_intro_count = (
            f"{intro_segment_count} {english_video_backend_label} clips"
            if intro_segment_count else f"{len(intro_jobs)} requests"
        )
        if intro_segment_count and len(intro_jobs) > intro_segment_count:
            english_intro_count += f" · {len(intro_jobs)} requests"
        if intro_inference_values:
            english_intro_count += f" · Mean {statistics.fmean(intro_inference_values):.1f}s/request"
        add_chart_row(
            f"10. 片头制作（关键帧 / {video_backend_label} / 合成）",
            intro_timing["gpu_segments"],
            "#D97BBA",
            (
                f"总历时 {fmt_duration(intro_end - intro_start)}"
                f" · {intro_count_note}{intro_mean_note}"
            ),
            english_label=f"10. Intro (keyframes / {english_video_backend_label} / editing)",
            english_annotation_lines=[
                f"Active {fmt_duration(intro_observed_seconds)} / Waiting {fmt_duration(intro_wait_seconds)}",
                f"Elapsed {fmt_duration(intro_end-intro_start)} · {english_intro_count}"
                + (" *" if intro_estimated else ""),
            ],
            connector_segments=intro_timing["scope_segments"],
            auxiliary_segments=intro_timing["other_segments"],
            auxiliary_groups=intro_composition_display_groups(
                intro_all_activities, intro_timing["other_segments"],
            ),
            explicit_wait_segments=intro_timing['wait_segments'],
            wait_details=intro_wait_records,
            estimated=intro_estimated,
            request_segments=intro_model_segments,
            marker_times=(
                [max(end for _, end in intro_model_segments)]
                if intro_model_segments
                else []
            ),
            show_internal_waits=False,
            show_work_duration=False,
            min_wait_seconds=0.0,
            annotation_lines=[
                f"活动 {fmt_duration(intro_observed_seconds)} / 等待 {fmt_duration(intro_wait_seconds)}",
                f"总历时 {fmt_duration(intro_end-intro_start)} · {intro_count_note}{intro_mean_note}"
                + (' *' if intro_estimated else ''),
            ],
        )
    elif intro_timing["reused_records"]:
        add_chart_row(
            f"10. 片头制作（关键帧 / {video_backend_label} / 合成）", [], "#D97BBA", "复用已有片头素材",
            english_label=f"10. Intro (keyframes / {english_video_backend_label} / editing)",
            english_note="Reused intro media",
            connector_segments=[(row["started_at"], row["finished_at"])
                                for row in intro_timing["reused_records"]],
            show_internal_waits=False, show_work_duration=False,
        )
    if final_job is not None:
        final_events_for_chart = list(final_job.get("events") or [])
        final_chart_start = first_event(final_events_for_chart, kind="stage_started", stage="final")
        final_chart_end = last_event(final_events_for_chart, kind="stage_complete", stage="final")
        final_work_segments = merge_segments(row_segments(
            "BGM 生成 + 混音", "最终视频时间线拼接", "最终音轨 / 封装写盘"))
        if final_chart_start is not None and final_chart_end is not None:
            add_chart_row(
                "11. 最终合成",
                final_work_segments,
                "#36CFC9",
                "BGM / 拼接 / 封装",
                english_label="11. Final assembly",
                english_note="Music, clip assembly, and export",
                connector_segments=[] if final_work_segments else [(final_chart_start, final_chart_end)],
                show_internal_waits=False,
            )

    clip_inference = [float(job["inference_time_s"]) for job in clip_jobs if job.get("inference_time_s") is not None]
    intro_inference = [float(job["inference_time_s"]) for job in intro_jobs if job.get("inference_time_s") is not None]
    clip_request_segments = [
        segment for job in clip_jobs if (segment := model_request_segment(job))
    ]
    intro_request_segments = [
        segment for job in intro_jobs if (segment := model_request_segment(job))
    ]
    all_h3_active_segments = merge_segments(clip_request_segments + intro_request_segments)
    chart_active_segments = subtract_segments(
        merge_segments([
            segment
            for row in chart_rows
            for segment in row["segments"] + row.get("auxiliary_segments", [])
        ]),
        collapsed_intervals,
    )
    chart_active_seconds = sum(end - start for start, end in chart_active_segments)
    active_job_seconds = sum(
        float(job["finished_at"]) - float(job["started_at"])
        for job in jobs
        if job.get("started_at") is not None and job.get("finished_at") is not None
    )
    profile = {
        "profiler_version": "intro_work_wait_provenance_v197",
        "profiler_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "run_id": args.run_dir.name,
        "planning_included": bool(plan_jobs),
        "profile_scope": "rebuild_only" if rebuild_only else ("planning_and_production" if plan_jobs else "production_only"),
        "wall_seconds": finish - origin,
        "chart_seconds": finish - origin - dispatch_idle_seconds,
        "chart_active_seconds": chart_active_seconds,
        "chart_idle_seconds": max(0.0, finish - origin - dispatch_idle_seconds - chart_active_seconds),
        "chart_idle_seconds_definition": "Legacy alias for unobserved chart time, not proof of idle resources.",
        "intro_timing": {
            "intervals": intro_timing,
            "activity_records": intro_activity_records,
            "activity_record_errors": intro_activity_errors,
            "request_phase_records": intro_request_timing['activities'],
            "request_phase_errors": intro_request_timing['errors'],
            "scope_seconds": sum(b-a for a,b in intro_timing["scope_segments"]),
            "observed_seconds": sum(b-a for a,b in intro_timing["observed_segments"]),
            "wait_seconds": sum(b-a for a,b in intro_timing['wait_segments']),
            "unattributed_seconds": sum(b-a for a,b in intro_timing["unattributed_segments"]),
            "unattributed_is_not_idle": True,
        },
        "dispatch_idle_seconds": dispatch_idle_seconds,
        "prompt_preparation_timing": clip_prompt_intervals,
        "postprocess_timing": {'artifact_estimates': postprocess_artifact_estimates},
        "collapsed_time_ranges": [
            {"start": start, "end": end, "duration_seconds": end - start}
            for start, end in collapsed_intervals
        ],
        "active_job_seconds": active_job_seconds,
        "successful_path_seconds": successful_path_seconds,
        "jobs": [
            {
                "kind": job.get("kind"),
                "status": job.get("status"),
                "error": job.get("error"),
                "error_code": (job.get("error_detail") or {}).get("code"),
                "started_at": job.get("started_at"),
                "finished_at": job.get("finished_at"),
                "duration_seconds": float(job["finished_at"]) - float(job["started_at"])
                if job.get("started_at") is not None and job.get("finished_at") is not None
                else None,
            }
            for job in jobs
        ],
        "clip_inference": {
            "logical_shot_count": clip_output_count,
            "request_count": len(actual_clip_jobs),
            "speech_segment_request_count": clip_speech_segment_count,
            "aggregate_count": len(clip_aggregate_jobs),
            "request_unit": "h3_segment" if clip_speech_segment_count else "shot",
            "count": len(clip_inference),
            "mean_seconds": statistics.fmean(clip_inference) if clip_inference else None,
            "median_seconds": statistics.median(clip_inference) if clip_inference else None,
            "min_seconds": min(clip_inference) if clip_inference else None,
            "max_seconds": max(clip_inference) if clip_inference else None,
            "sum_gpu_worker_seconds": sum(clip_inference),
            "stable_backend_e2e_mean_seconds": (
                statistics.fmean(stable_clip_wall_values)
                if stable_clip_wall_values
                else None
            ),
            "stable_backend_e2e_count": len(stable_clip_wall_values),
            "stable_backend_e2e_definition": (
                "mean hosted request wall time through local video delivery, including provider queue and download"
                if hosted_video else
                "mean worker request wall time after excluding the first request "
                "on each worker; excludes queue and service startup; internal "
                "speech segments count as requests, not additional logical Shots"
            ),
            "stable_inference_mean_seconds": (
                statistics.fmean(stable_clip_inference_values)
                if stable_clip_inference_values
                else None
            ),
            "stable_inference_count": len(stable_clip_inference_values),
            "stable_inference_definition": (
                "The hosted provider does not expose isolated model inference time."
                if hosted_video else
                "mean H3 inference time after excluding the first request on each "
                "worker; excludes queue, service startup, and overlapped MP4 encoding"
            ),
            "stable_pipeline_throughput_seconds_per_shot": async_throughput_per_shot,
            "stable_pipeline_throughput_seconds_per_request": async_throughput_per_shot,
            "stable_pipeline_throughput_count": async_throughput_count,
            "stable_pipeline_throughput_definition": (
                "sum of each async worker's first-start to last-completion span "
                "divided by completed requests; includes MP4 delivery overlap"
            ),
            "requests": [
                {
                    "sidecar_path": job.get("_profile_sidecar_path"),
                    "parent_shot_id": job.get("_profile_parent_shot_id"),
                    "speech_segment": bool(job.get("_profile_speech_segment")),
                    "segment_index": job.get("_profile_segment_index"),
                    "request_id": job.get("request_id"),
                    "output_path": job.get("output_path") or job.get("generated_output_file"),
                    "started_at": job.get("started_at"),
                    "completed_at": job.get("completed_at"),
                    "inference_time_s": job.get("inference_time_s"),
                }
                for job in actual_clip_jobs
            ],
        },
        "intro_inference": {
            "logical_segment_count": intro_segment_count,
            "request_count": len(intro_jobs),
            "count": len(intro_inference),
            "mean_seconds": statistics.fmean(intro_inference) if intro_inference else None,
            "min_seconds": min(intro_inference) if intro_inference else None,
            "max_seconds": max(intro_inference) if intro_inference else None,
            "sum_gpu_worker_seconds": sum(intro_inference),
        },
        ("hosted_video_service" if hosted_video else "h3_service"): {
            "accounting": "exact request sidecars; parallel intervals are unioned for wall time",
            "shot_request_worker_seconds": sum(end - start for start, end in clip_request_segments),
            "shot_active_wall_seconds": sum(end - start for start, end in merge_segments(clip_request_segments)),
            "intro_request_worker_seconds": sum(end - start for start, end in intro_request_segments),
            "intro_active_wall_seconds": sum(end - start for start, end in merge_segments(intro_request_segments)),
            "combined_request_worker_seconds": sum(
                end - start for start, end in clip_request_segments + intro_request_segments
            ),
            "combined_active_wall_seconds": sum(end - start for start, end in all_h3_active_segments),
        },
        "rows": [
            {**row, "segments": [{"start": start, "end": end, "duration_seconds": end - start} for start, end in row["segments"]]}
            for row in detailed_rows
        ],
        "chart_rows": [
            {
                **row,
                "segments": [
                    {"start": start, "end": end, "duration_seconds": end - start}
                    for start, end in row["segments"]
                ],
                "wait_segments": [
                    {"start": start, "end": end, "duration_seconds": end - start}
                    for start, end in row.get("wait_segments", [])
                ],
                "request_segments": [
                    {"start": start, "end": end, "duration_seconds": end - start}
                    for start, end in row.get("request_segments", [])
                ],
                "connector_segments": [
                    {"start": start, "end": end, "duration_seconds": end - start}
                    for start, end in row.get("connector_segments", [])
                ],
                "auxiliary_segments": [
                    {"start": start, "end": end, "duration_seconds": end - start}
                    for start, end in row.get("auxiliary_segments", [])
                ],
                "auxiliary_groups": [
                    {**group, "segments": [
                        {"start": start, "end": end, "duration_seconds": end - start}
                        for start, end in group["segments"]
                    ]}
                    for group in row.get("auxiliary_groups", [])
                ],
                "marker_times": list(row.get("marker_times", [])),
                "active_seconds": sum(end - start for start, end in row["segments"]),
                "auxiliary_active_seconds": sum(
                    end - start for start, end in row.get("auxiliary_segments", [])
                ),
                "wait_seconds": sum(end - start for start, end in row.get("wait_segments", [])),
            }
            for row in chart_rows
        ],
        "note": "Rows overlap. Do not sum row durations to calculate end-to-end wall time.",
    }

    # The web payload exposes ``reports/profile_gantt.svg`` as the project
    # profile artifact, so keep the profiler's defaults aligned with it.
    output = args.output or args.run_dir / "reports" / "profile_gantt.svg"
    png_output = args.png_output or args.run_dir / "reports" / "profile_gantt.png"
    json_output = args.json_output or args.run_dir / "reports" / "profile.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    png_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Keep annotations in a dedicated gutter, not over late-running bars or
    # beyond the SVG/PNG edge. The timeline retains its original pixel width.
    width, left, right, row_h, top = 1800, 270, 445, 35, 108
    plot_w = width - left - right
    raw_total = finish - origin
    total = max(0.001, raw_total - dispatch_idle_seconds)
    height = top + len(chart_rows) * row_h + 62

    def chart_elapsed(timestamp: float) -> float:
        elapsed = timestamp - origin
        for gap_start, gap_end in collapsed_intervals:
            if timestamp <= gap_start:
                break
            elapsed -= min(timestamp, gap_end) - gap_start
            if timestamp < gap_end:
                break
        return max(0.0, elapsed)

    x = lambda timestamp: left + chart_elapsed(timestamp) / total * plot_w
    worker_count = len(clip_by_worker)
    execution_summary = (
        f"{clip_output_count} shots / {', '.join(hosted_providers)}"
        if hosted_video else f"{clip_output_count} shots / {worker_count} workers"
    )
    binding_path = args.run_dir / "artifacts" / "runtime_config.json"
    if binding_path.is_file():
        try:
            bound_config_path = Path(str(load(binding_path).get("config") or ""))
            bound_config = load(bound_config_path) if bound_config_path.is_file() else {}
            cards_per_worker = int((bound_config.get("runtime") or {}).get("gpus_per_worker") or 0)
            if cards_per_worker > 0 and worker_count > 0:
                execution_summary = (
                    f"{clip_output_count} shots / {worker_count}×{cards_per_worker} GPUs"
                )
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass
    def render_svg(chart_rows: list[dict], *, english: bool) -> str:
        def label(chinese: str, translated: str) -> str:
            return translated if english else chinese

        worker_summary = execution_summary
        if any(job.get("status") == "failed" for job in jobs):
            worker_summary += label(" · 含失败 / 续跑记录", " · Includes failures or resumed jobs")
        if rebuild_only:
            scope_label = label("本次重建（不含原始生成）耗时甘特图", "Rebuild timeline")
        elif plan_jobs:
            scope_label = label("流水线耗时甘特图", "Production timeline")
        else:
            scope_label = label("制作阶段（不含已提供的策划）耗时甘特图", "Production timeline (excludes planning)")
        elapsed_label = label("端到端", "End to end") if plan_jobs else label("制作耗时", "Production")
        recorded_activity = label("已记录活动", "Recorded activity")
        waiting = label("等待", "Waiting") if hosted_video else label("等待 / 未推理", "Waiting / no inference")
        overlap_note = label("重叠表示并行，各行不能直接相加。", "Overlapping rows run in parallel.")
        wait_x, note_x, estimate_x = (160, 325, 570) if english else (124, 270, 585)
        pieces = [
            f'<svg xmlns="http://www.w3.org/2000/svg" xml:lang="{label("zh", "en")}" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="#0f172a"/>',
            '<defs><pattern id="waitHatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="7" height="7" fill="#334155" opacity=".42"/><line x1="0" y1="0" x2="0" y2="7" stroke="#94a3b8" stroke-width="2" opacity=".65"/></pattern></defs>',
            '<style>text{font-family:"Noto Sans CJK SC","Noto Sans SC",sans-serif;fill:#e5e7eb}.muted{fill:#94a3b8}.label{font-size:14px}.small{font-size:12px}.title{font-size:21px;font-weight:700}.metric{font-size:15px;font-weight:600}</style>',
            f'<text x="24" y="30" class="title">{html.escape(args.run_dir.name)} · {scope_label}</text>',
            f'<text x="24" y="57" class="metric">{elapsed_label} {fmt_duration(finish-origin)} · {recorded_activity} {fmt_duration(chart_active_seconds)}</text>',
            f'<text x="405" y="57" class="metric">{html.escape(worker_summary)}</text>',
            f'<rect x="24" y="72" width="18" height="9" rx="2" fill="#5AD8A6"/><text x="48" y="81" class="muted small">{recorded_activity}</text>',
            f'<rect x="{wait_x}" y="72" width="18" height="9" rx="2" fill="url(#waitHatch)"/><text x="{wait_x+24}" y="81" class="muted small">{waiting}</text>',
            f'<text x="{note_x}" y="81" class="muted small">{overlap_note}</text>',
        ]
        if any(row.get('estimated') for row in chart_rows):
            estimate_note = label("* 部分区间按产物时间回填", "* Some intervals use file timestamps")
            pieces.append(f'<text x="{estimate_x}" y="81" class="muted small">{estimate_note}</text>')
        english_wait_reasons = {
            "storyboard_dependency": "Waiting for storyboard",
            "storyboard_candidate": "Waiting for storyboard candidate",
            "video_worker_queue": "Waiting for video worker",
        }
        tick_minutes = next(
            (step for step in (1, 2, 5, 10, 15, 20, 30, 60, 120, 240, 480, 1440)
             if total / (step * 60) <= 14),
            max(1, int(total / (14 * 60)) + 1),
        )
        tick = 0
        while tick * tick_minutes * 60 <= total + 0.01:
            tx = left + tick * tick_minutes * 60 / total * plot_w
            pieces.append(f'<line x1="{tx:.1f}" y1="96" x2="{tx:.1f}" y2="{height-37}" stroke="#334155" stroke-width="1"/>')
            pieces.append(f'<text x="{tx:.1f}" y="{height-15}" text-anchor="middle" class="muted small">{tick * tick_minutes}m</text>')
            tick += 1
        for index, row in enumerate(chart_rows):
            y = top + index * row_h
            pieces.append(f'<text x="{left-12}" y="{y+17}" text-anchor="end" class="label">{html.escape(row["label"])}</text>')
            total_row = 0.0
            wait_row = 0.0
            grouped_segments = [segment for group in row.get("auxiliary_groups", [])
                                for segment in group["segments"]]
            for group_index, group in enumerate(row.get("auxiliary_groups", [])):
                segments = group["segments"]
                start_x, end_x = x(segments[0][0]), x(segments[-1][1])
                clip_id = f"composition-{index}-{group_index}"
                # One silhouette and tooltip, not a rounded pill for every ffmpeg
                # or file operation. Subpaths preserve every original time gap.
                path = " ".join(
                    f'M {x(start):.3f},{y+2} H {x(end):.3f} V {y+24} H {x(start):.3f} Z'
                    for start, end in segments
                )
                active = sum(end-start for start, end in segments)
                pieces.append(
                    f'<g data-phase="intro-composition" data-operation-count="{group["operation_count"]}">'
                    f'<title>{label(html.escape(group["label"]), "Intro editing")} · '
                    f'{label("裁剪、拼接、旁白、字幕和保存等", "Trimming, assembly, narration, subtitles, and export")} · '
                    f'{label("活动", "Active")} {fmt_duration(active)}'
                    f'{label("（保留实际空隙）", "")}</title>'
                    f'<defs><clipPath id="{clip_id}"><rect x="{start_x:.3f}" y="{y+2}" '
                    f'width="{max(0.0,end_x-start_x):.3f}" height="22" rx="4"/></clipPath></defs>'
                    f'<path d="{path}" fill="{row["color"]}" opacity="0.92" '
                    f'shape-rendering="crispEdges" clip-path="url(#{clip_id})"/></g>'
                )
            for start, end in subtract_segments(row.get("auxiliary_segments", []), grouped_segments):
                start_x, end_x = x(start), x(end)
                pieces.append(
                    f'<rect x="{start_x:.1f}" y="{y+2}" '
                    f'width="{max(0.0,end_x-start_x):.3f}" height="22" rx="4" '
                    f'fill="{row["color"]}" opacity="0.92">'
                    f'<title>{label("非 H3 工作（准备、交付、检查或合成）", "Preparation, delivery, checks, or assembly")}'
                    f' · {fmt_duration(end-start)}</title></rect>'
                )
            for start, end in row.get("wait_segments", []):
                start_x, end_x = x(start), x(end)
                wait_row += end - start
                reasons = {
                    (detail.get("reason"),
                     english_wait_reasons.get(detail.get("reason"), "Waiting") if english else detail["label"])
                    for detail in row.get("wait_details", [])
                    if min(end, detail["end"]) > max(start, detail["start"])
                }
                description = " / ".join(sorted({text for _, text in reasons})) or waiting
                pieces.append(
                    f'<rect x="{start_x:.1f}" y="{y+2}" width="{max(0.0,end_x-start_x):.3f}" '
                    f'height="22" rx="3" fill="url(#waitHatch)">'
                    f'<title>{html.escape(description)} · {fmt_duration(end-start)}</title></rect>')
                inline_description = " / ".join(sorted({
                    text for reason, text in reasons
                    if reason not in {"storyboard_dependency", "storyboard_candidate"}
                }))
                minimum_label_width = len(inline_description) * 7 + 8 if english else 75
                if inline_description and end_x-start_x >= minimum_label_width:
                    pieces.append(f'<text x="{(start_x+end_x)/2:.1f}" y="{y+17}" '
                                  f'text-anchor="middle" class="small">{html.escape(inline_description)}</text>')
            for start, end in row["segments"]:
                start_x, end_x = x(start), x(end)
                total_row += end - start
                work_label = label("H3 推理", "H3 inference") if row.get("request_segments") else row["label"]
                pieces.append(
                    f'<rect x="{start_x:.1f}" y="{y+2}" width="{max(0.0,end_x-start_x):.3f}" '
                    f'height="22" rx="4" fill="{row["color"]}" opacity="0.92">'
                    f'<title>{html.escape(work_label)} · {fmt_duration(end-start)}</title></rect>')
            for start, end in row.get("highlight_segments", []):
                start_x, end_x = x(start), x(end)
                pieces.append(
                    f'<rect x="{start_x:.1f}" y="{y+5}" '
                    f'width="{max(0.0,end_x-start_x):.3f}" height="16" rx="3" '
                    f'fill="{row.get("highlight_color") or row["color"]}" opacity="0.98"/>'
                )
            # Keep individual requests visible with low-contrast dividers; full
            # light outlines compete with the annotation text on narrow bars.
            for start, end in row.get("request_segments", []):
                start_x, end_x = x(start), x(end)
                pieces.append(
                    f'<line x1="{start_x:.1f}" y1="{y+4}" x2="{start_x:.1f}" y2="{y+22}" '
                    'stroke="#172033" stroke-width="0.8" opacity="0.55"/>'
                )
            # The intro is one continuous production stage. Use the same subtle
            # dark dividers as the Shot row to mark its four completed H3 beats.
            for timestamp in row.get("marker_times", []):
                marker_x = x(timestamp)
                pieces.append(
                    f'<line x1="{marker_x:.1f}" y1="{y+4}" x2="{marker_x:.1f}" y2="{y+22}" '
                    'stroke="#172033" stroke-width="0.8" opacity="0.55"/>'
                )
            custom_annotation_lines = [
                str(value)
                for value in row.get("annotation_lines", [])
                if str(value).strip()
            ]
            annotation = (
                f'{label("工作", "Working")} {fmt_duration(total_row)}'
                if row.get("show_work_duration", True)
                else ""
            )
            if wait_row >= 0.1:
                annotation += (" / " if annotation else "") + f'{label("等待", "Waiting")} {fmt_duration(wait_row)}'
            if row["note"]:
                annotation += (" · " if annotation else "") + row["note"]
            annotation_lines = custom_annotation_lines or [annotation]
            annotation_x = left + plot_w + 12
            anchor = "start"
            if len(annotation_lines) == 1:
                pieces.append(
                    f'<text x="{annotation_x:.1f}" y="{y+17}" text-anchor="{anchor}" class="small">'
                    f'{html.escape(annotation_lines[0])}</text>'
                )
            else:
                first_y = y + 10
                for line_index, line in enumerate(annotation_lines):
                    pieces.append(
                        f'<text x="{annotation_x:.1f}" y="{first_y + line_index * 13}" '
                        f'text-anchor="{anchor}" class="small">'
                        f'{html.escape(line)}</text>'
                    )
        pieces.append("</svg>")
        return "\n".join(pieces) + "\n"

    # Convert the finished SVG directly, so PNG and SVG always share exactly
    # the same layout.  Fontconfig discovers the repository's bundled CJK font
    # through XDG_DATA_HOME before CairoSVG initializes.
    font_data_root = Path(__file__).resolve().parents[2] / "assets"
    font_path = font_data_root / "fonts" / "NotoSansCJKsc-Regular.otf"
    if not font_path.is_file():
        raise FileNotFoundError(f"missing Gantt CJK font: {font_path}")
    os.environ["XDG_DATA_HOME"] = str(font_data_root)
    from cairosvg import svg2png

    variants = [(chart_rows, output, png_output, False)]
    if args.also_english:
        variants.append((
            english_rows,
            output.with_suffix(".en" + output.suffix),
            png_output.with_suffix(".en" + png_output.suffix),
            True,
        ))
    for rows, svg_path, png_path, english in variants:
        svg = render_svg(rows, english=english).encode("utf-8")
        svg_path.write_bytes(svg)
        svg2png(bytestring=svg, write_to=str(png_path), output_width=width, output_height=height)
        print(svg_path)
        print(png_path)
    print(json_output)


if __name__ == "__main__":
    main()
