from __future__ import annotations

import os
import math
import re
import shlex
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from shortdrama_pipeline.core.io_utils import ensure_dir, write_json


_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_BLACK_RE = re.compile(r"black_start:(?P<start>[\d.]+)\s+black_end:(?P<end>[\d.]+)\s+black_duration:(?P<duration>[\d.]+)")
_FREEZE_START_RE = re.compile(r"freeze_start:\s*(?P<value>[\d.]+)")
_FREEZE_END_RE = re.compile(r"freeze_end:\s*(?P<value>[\d.]+)\s*\|\s*freeze_duration:\s*(?P<duration>[\d.]+)")
_VIDEO_GEOMETRY_RE = re.compile(
    r"Video:.*?\b(?P<width>\d{3,5})x(?P<height>\d{3,5})\b.*?"
    r"(?P<fps>\d+(?:\.\d+)?)\s+fps",
    re.IGNORECASE,
)
_LOCAL_MOTION_RE = re.compile(
    r"\(LM\s+(?P<dx>-?\d+)\s+(?P<dy>-?\d+)\s+"
    r"(?P<x>\d+)\s+(?P<y>\d+)\s+"
)
_SCENE_TIME_RE = re.compile(r"pts_time:(?P<time>[\d.]+)")
_SCENE_SCORE_RE = re.compile(r"lavfi\.scene_score=(?P<score>[\d.]+)")


def analyze_camera_continuity(
    clip_path: Path,
    run_dir: Path,
    shot_id: str,
    *,
    ffmpeg_binary: str = "",
    duration_seconds: float = 0.0,
    threshold: float = 0.12,
    scale_step_threshold: float = 0.025,
    attempt: int = 1,
    report_label: str = "",
) -> dict[str, Any]:
    """Detect a sudden internal cut/reframe while allowing smooth camera moves."""
    started_at = time.monotonic()
    clip_path = Path(clip_path)
    run_dir = Path(run_dir)
    qa_dir = ensure_dir(run_dir / "qa" / "clips")
    safe_id = re.sub(
        r"[^A-Za-z0-9_.-]+", "_", str(shot_id or clip_path.stem)
    ).strip("_") or "shot"
    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(report_label)).strip("_")
    report_suffix = safe_label or f"{int(attempt):02d}"
    report_path = qa_dir / f"{safe_id}.camera-continuity-{report_suffix}.json"
    report: dict[str, Any] = {
        "schema_version": 1,
        "shot_id": shot_id,
        "stage": safe_label or "raw_generation",
        "status": "warning",
        "abrupt_reframe": False,
        "threshold": float(threshold),
        "scale_step_threshold": float(scale_step_threshold),
        "maximum_scene_score": 0.0,
        "maximum_scale_step": 0.0,
        "scale_step_time_seconds": None,
        "transition_time_seconds": None,
        "processing_seconds": 0.0,
        "report_path": str(report_path.resolve()),
    }
    transform_path: Path | None = None
    try:
        if not clip_path.is_file() or clip_path.stat().st_size <= 0:
            raise FileNotFoundError(str(clip_path))
        ffmpeg = _resolve_ffmpeg(ffmpeg_binary)
        result = _run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(clip_path),
                "-vf",
                "select='gt(scene,0)',metadata=print:file=-",
                "-an",
                "-f",
                "null",
                "-",
            ],
            timeout=90,
        )
        if result.returncode != 0:
            raise RuntimeError("camera continuity analysis failed")
        events = _parse_scene_change_events(result.stdout)
        duration = max(0.0, float(duration_seconds or 0.0))
        eligible = [
            event
            for event in events
            if event[0] >= 0.30 and (duration <= 0 or event[0] <= duration - 0.30)
        ]
        strongest = max(eligible, key=lambda item: item[1], default=(0.0, 0.0))
        report["maximum_scene_score"] = strongest[1]
        with tempfile.NamedTemporaryFile(
            prefix=f"{safe_id}.", suffix=".continuity.trf", delete=False
        ) as handle:
            transform_path = Path(handle.name)
        motion_result = _run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(clip_path),
                "-vf",
                (
                    "fps=12,scale=480:-2,"
                    "vidstabdetect=shakiness=5:accuracy=15:stepsize=6:"
                    "mincontrast=0.12:tripod=1:show=0:"
                    f"result={transform_path}:fileformat=ascii"
                ),
                "-an",
                "-f",
                "null",
                "-",
            ],
            timeout=90,
        )
        if motion_result.returncode != 0 or not transform_path.is_file():
            raise RuntimeError("camera scale continuity analysis failed")
        timeline = _parse_radial_motion_timeline(
            transform_path.read_text(encoding="utf-8"), sample_fps=12.0
        )
        scale_steps: list[tuple[float, float]] = []
        for previous, current in zip(timeline, timeline[1:]):
            transition_time = float(current[0])
            if transition_time < 0.30 or (
                duration > 0 and transition_time > duration - 0.30
            ):
                continue
            delta_x = float(current[2] - previous[2])
            delta_y = float(current[3] - previous[3])
            delta_scale = float(current[1] - previous[1])
            # Both spatial axes must change coherently. This rejects local
            # actor motion while retaining a rapid whole-frame size jump.
            if delta_x * delta_y > 0 and min(abs(delta_x), abs(delta_y)) >= 0.012:
                scale_steps.append((transition_time, abs(delta_scale)))
        strongest_scale = max(scale_steps, key=lambda item: item[1], default=(0.0, 0.0))
        report["maximum_scale_step"] = strongest_scale[1]
        report["scale_step_time_seconds"] = (
            strongest_scale[0] if strongest_scale[1] > 0 else None
        )
        scene_failure = strongest[1] >= float(threshold)
        scale_failure = strongest_scale[1] >= float(scale_step_threshold)
        report["abrupt_reframe"] = scene_failure or scale_failure
        if scale_failure and (
            not scene_failure or strongest_scale[1] / max(scale_step_threshold, 1e-6)
            >= strongest[1] / max(threshold, 1e-6)
        ):
            report["transition_time_seconds"] = strongest_scale[0]
            report["failure_mode"] = "rapid_scale_step"
        elif scene_failure:
            report["transition_time_seconds"] = strongest[0]
            report["failure_mode"] = "scene_or_composition_jump"
        else:
            report["transition_time_seconds"] = None
        report["status"] = "failed" if report["abrupt_reframe"] else "pass"
    except Exception as exc:
        report["status"] = "warning"
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if transform_path is not None:
            transform_path.unlink(missing_ok=True)
        report["processing_seconds"] = round(time.monotonic() - started_at, 3)
        write_json(report_path, report)
    return report


def _parse_scene_change_events(text: str) -> list[tuple[float, float]]:
    events: list[tuple[float, float]] = []
    current_time: float | None = None
    for line in str(text or "").splitlines():
        time_match = _SCENE_TIME_RE.search(line)
        if time_match:
            current_time = float(time_match.group("time"))
        score_match = _SCENE_SCORE_RE.search(line)
        if score_match and current_time is not None:
            events.append((current_time, float(score_match.group("score"))))
    return events


def _parse_radial_motion_timeline(
    text: str, *, sample_fps: float
) -> list[tuple[float, float, float, float, int]]:
    """Return (time, radial scale, x slope, y slope, vector count) samples."""
    frames: list[tuple[float, float, float, float, int]] = []
    for line in str(text or "").splitlines():
        frame_match = re.match(r"Frame\s+(\d+)", line)
        points = [
            tuple(int(match.group(key)) for key in ("dx", "dy", "x", "y"))
            for match in _LOCAL_MOTION_RE.finditer(line)
        ]
        if frame_match is None or len(points) < 40:
            continue
        slope_x = _linear_slope(
            [point[2] for point in points], [point[0] for point in points]
        )
        slope_y = _linear_slope(
            [point[3] for point in points], [point[1] for point in points]
        )
        frames.append(
            (
                int(frame_match.group(1)) / max(float(sample_fps), 1e-6),
                -(slope_x + slope_y) / 2.0,
                slope_x,
                slope_y,
                len(points),
            )
        )
    return frames


def stabilize_unintended_dialogue_zoom(
    clip_path: Path,
    run_dir: Path,
    shot_id: str,
    *,
    ffmpeg_binary: str = "",
    duration_seconds: float = 0.0,
    threshold: float = 0.035,
    maximum_start_crop: float = 0.12,
) -> dict[str, Any]:
    """Detect and cancel a global H3 push-in without regenerating the clip.

    The detector fits local background motion against x/y image position. A
    real camera push moves both axes radially toward the frame centre; actor
    motion is local and therefore does not satisfy this two-axis background
    geometry test. Only a persistent late-shot push is corrected.
    """
    started_at = time.monotonic()
    clip_path = Path(clip_path)
    run_dir = Path(run_dir)
    qa_dir = ensure_dir(run_dir / "qa" / "clips")
    safe_id = re.sub(
        r"[^A-Za-z0-9_.-]+", "_", str(shot_id or clip_path.stem)
    ).strip("_") or "shot"
    report_path = qa_dir / f"{safe_id}.camera-stability.json"
    report: dict[str, Any] = {
        "schema_version": 1,
        "shot_id": shot_id,
        "clip_path": _relative_path(run_dir, clip_path),
        "status": "not_needed",
        "corrected": False,
        "radial_push": 0.0,
        "threshold": float(threshold),
        "start_crop": 0.0,
        "processing_seconds": 0.0,
    }
    transform_path: Path | None = None
    temporary_output: Path | None = None
    try:
        if not clip_path.is_file() or clip_path.stat().st_size <= 0:
            raise FileNotFoundError(str(clip_path))
        ffmpeg = _resolve_ffmpeg(ffmpeg_binary)
        probe = _run(
            [ffmpeg, "-hide_banner", "-i", str(clip_path)],
            timeout=30,
        )
        geometry = _VIDEO_GEOMETRY_RE.search(probe.stderr or "")
        if not geometry:
            raise RuntimeError("could not determine clip geometry")
        width = int(geometry.group("width"))
        height = int(geometry.group("height"))
        fps = float(geometry.group("fps"))
        duration = max(
            0.0,
            float(duration_seconds or 0.0),
            _parse_duration(probe.stderr),
        )
        with tempfile.NamedTemporaryFile(
            prefix=f"{safe_id}.", suffix=".vidstab.trf", delete=False
        ) as handle:
            transform_path = Path(handle.name)
        detect = _run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(clip_path),
                "-vf",
                (
                    "fps=6,scale=320:-2,"
                    "vidstabdetect=shakiness=5:accuracy=15:stepsize=6:"
                    "mincontrast=0.15:tripod=1:show=0:"
                    f"result={transform_path}:fileformat=ascii"
                ),
                "-an",
                "-f",
                "null",
                "-",
            ],
            timeout=90,
        )
        if detect.returncode != 0 or not transform_path.is_file():
            raise RuntimeError("camera motion detection failed")
        motion = _parse_radial_camera_motion(transform_path.read_text(encoding="utf-8"))
        report.update(motion)
        radial_push = float(motion.get("radial_push") or 0.0)
        axis_x = float(motion.get("axis_x") or 0.0)
        axis_y = float(motion.get("axis_y") or 0.0)
        enough_vectors = int(motion.get("median_vector_count") or 0) >= 40
        persistent_push = (
            radial_push >= float(threshold)
            and axis_x <= -float(threshold) * 0.55
            and axis_y <= -float(threshold) * 0.55
            and enough_vectors
        )
        if not persistent_push:
            report["status"] = "pass"
            return report

        # Empirically, a linear zoompan crop changes the fitted vidstab radial
        # coefficient by roughly 0.65 per unit crop. Bound the correction so
        # pathological motion never destroys the composition.
        start_crop = min(
            max(0.0, float(maximum_start_crop)),
            max(0.0, radial_push / 0.65),
        )
        start_zoom = 1.0 + start_crop
        frame_count = max(2, int(round(max(duration, 0.1) * max(fps, 1.0))))
        temporary_output = clip_path.with_name(
            f".{clip_path.stem}.camera-stable{clip_path.suffix}"
        )
        temporary_output.unlink(missing_ok=True)
        filter_graph = (
            f"zoompan=z='{start_zoom:.8f}-({start_crop:.8f}*on/{frame_count - 1})':"
            "x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d=1:s={width}x{height}:fps={fps:.8f}"
        )
        correction = _run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(clip_path),
                "-vf",
                filter_graph,
                "-map",
                "0:v:0",
                "-map",
                "0:a?",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                str(temporary_output),
            ],
            timeout=180,
        )
        if correction.returncode != 0 or not temporary_output.is_file():
            raise RuntimeError("camera zoom correction failed")
        os.replace(temporary_output, clip_path)
        temporary_output = None
        report.update(
            {
                "status": "corrected",
                "corrected": True,
                "start_crop": start_crop,
            }
        )
        return report
    except Exception as exc:
        report["status"] = "warning"
        report["error"] = f"{type(exc).__name__}: {exc}"
        return report
    finally:
        if transform_path is not None:
            transform_path.unlink(missing_ok=True)
        if temporary_output is not None:
            temporary_output.unlink(missing_ok=True)
        report["processing_seconds"] = round(time.monotonic() - started_at, 3)
        write_json(report_path, report)


def _parse_radial_camera_motion(text: str) -> dict[str, Any]:
    """Summarize persistent radial scale motion from vidstab ASCII output."""
    frames: list[tuple[float, float, int]] = []
    for line in str(text or "").splitlines():
        points = [
            tuple(int(match.group(key)) for key in ("dx", "dy", "x", "y"))
            for match in _LOCAL_MOTION_RE.finditer(line)
        ]
        if len(points) < 20:
            continue
        slope_x = _linear_slope(
            [point[2] for point in points], [point[0] for point in points]
        )
        slope_y = _linear_slope(
            [point[3] for point in points], [point[1] for point in points]
        )
        frames.append((slope_x, slope_y, len(points)))
    if not frames:
        return {
            "radial_push": 0.0,
            "axis_x": 0.0,
            "axis_y": 0.0,
            "analyzed_frames": 0,
            "median_vector_count": 0,
        }
    tail_count = max(3, int(round(len(frames) * 0.25)))
    tail = frames[-tail_count:]
    axis_x = statistics.median(item[0] for item in tail)
    axis_y = statistics.median(item[1] for item in tail)
    return {
        "radial_push": max(0.0, -(axis_x + axis_y) / 2.0),
        "axis_x": axis_x,
        "axis_y": axis_y,
        "analyzed_frames": len(frames),
        "median_vector_count": int(statistics.median(item[2] for item in tail)),
    }


def _linear_slope(independent: list[int], dependent: list[int]) -> float:
    mean_x = sum(independent) / len(independent)
    mean_y = sum(dependent) / len(dependent)
    denominator = sum((value - mean_x) ** 2 for value in independent)
    if denominator <= 0:
        return 0.0
    return sum(
        (value_x - mean_x) * (value_y - mean_y)
        for value_x, value_y in zip(independent, dependent)
    ) / denominator


def analyze_clip_visuals(
    clip_path: Path,
    run_dir: Path,
    shot_id: str,
    *,
    ffmpeg_binary: str = "",
    frame_count: int = 6,
    duration_seconds: float = 0.0,
    srun_config: dict[str, Any] | None = None,
    identity_review: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a contact sheet and non-semantic technical QA for one clip."""
    clip_path = Path(clip_path)
    run_dir = Path(run_dir)
    qa_dir = ensure_dir(run_dir / "qa" / "clips")
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(shot_id or clip_path.stem)).strip("_") or "shot"
    contact_sheet = qa_dir / f"{safe_id}.contact-sheet.jpg"
    report_path = qa_dir / f"{safe_id}.visual-qa.json"
    report: dict[str, Any] = {
        "schema_version": 2,
        "status": "warning",
        "shot_id": shot_id,
        "clip_path": _relative_path(run_dir, clip_path),
        "contact_sheet_path": "",
        "duration_seconds": 0.0,
        "planned_duration_seconds": max(0.0, float(duration_seconds or 0.0)),
        "duration_source": "media_probe",
        "sample_frame_count": max(4, min(10, int(frame_count))),
        "black_segments": [],
        "freeze_segments": [],
        "issues": [],
        "checks": {
            "decodable": False,
            "contact_sheet_created": False,
            "no_long_black_segment": True,
            "no_long_freeze_segment": True,
        },
    }
    if not clip_path.exists() or clip_path.stat().st_size <= 0:
        report["status"] = "failed"
        report["issues"].append("clip_missing_or_empty")
        write_json(report_path, report)
        return report

    try:
        ffmpeg = _resolve_ffmpeg(ffmpeg_binary)
        # Planning duration is not the delivered media duration (workers may
        # round it or append a native-audio tail). Probe the file header with
        # stream copy and zero output time: no extra full decode or GPU work.
        probe = _run(
            [ffmpeg, "-nostdin", "-hide_banner", "-i", str(clip_path),
             "-map", "0:v:0", "-t", "0", "-c:v", "copy", "-an", "-f", "null", "-"],
            timeout=30,
            srun_config=None,
        )
        duration = _parse_duration(probe.stderr)
        report["duration_seconds"] = duration
        report["checks"]["decodable"] = probe.returncode == 0 and duration > 0
        if not report["checks"]["decodable"]:
            report["issues"].append("video_decode_failed")

        if duration > 0:
            sample_count = report["sample_frame_count"]
            columns = 3 if sample_count > 4 else 2
            rows = (sample_count + columns - 1) // columns
            # Include the delivered tail. fps=count/duration used to stop one
            # sampling interval early and missed late continuity defects.
            end = max(0.0, duration - min(0.08, duration * 0.05))
            sampling_fps = max(12, math.ceil((sample_count - 1) / max(end, 0.001)))
            sample_times = [end * index / (sample_count - 1) for index in range(sample_count)]
            frame_indices = [round(at * sampling_fps) for at in sample_times]
            selected = '+'.join(f'eq(n,{index})' for index in frame_indices)
            report['sample_times_seconds'] = sample_times
            sheet_command = [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(clip_path),
                    "-vf",
                    f"fps={sampling_fps},tpad=stop_mode=clone:stop_duration=0.25,"
                    f"select='{selected}',scale=320:-2:flags=lanczos,"
                    f"tile={columns}x{rows}:padding=4:margin=4",
                    "-frames:v",
                    "1",
                    str(contact_sheet),
                ]
            diagnostics_command = [
                ffmpeg,
                "-hide_banner",
                "-i",
                str(clip_path),
                "-vf",
                "blackdetect=d=0.35:pix_th=0.10,freezedetect=n=-50dB:d=1.5",
                "-an",
                "-f",
                "null",
                "-",
            ]
            combined = _run_shell_commands(
                [sheet_command, diagnostics_command],
                timeout=240,
                srun_config=srun_config,
            )
            # CPU partitions are not guaranteed to expose the same ffmpeg
            # executable as the web host (for example, mixed-architecture
            # clusters can reject imageio-ffmpeg's host binary).  Contact-sheet
            # generation is lightweight, so retry locally instead of turning a
            # healthy, decodable clip into a false QA failure.
            if combined.returncode != 0 and bool((srun_config or {}).get("enabled", False)):
                combined = _run_shell_commands(
                    [sheet_command, diagnostics_command],
                    timeout=240,
                    srun_config=None,
                )
            if combined.returncode != 0:
                report["checks"]["decodable"] = False
                if "video_decode_failed" not in report["issues"]:
                    report["issues"].append("video_decode_failed")
            if contact_sheet.exists() and contact_sheet.stat().st_size > 0:
                report["contact_sheet_path"] = _relative_path(run_dir, contact_sheet)
                report["checks"]["contact_sheet_created"] = True
            else:
                report["issues"].append("contact_sheet_failed")
            report["black_segments"] = _black_segments(combined.stderr)
            report["freeze_segments"] = _freeze_segments(combined.stderr, duration)
            long_black = [item for item in report["black_segments"] if float(item["duration"]) >= 0.6]
            long_freeze = [item for item in report["freeze_segments"] if float(item["duration"]) >= 2.5]
            report["checks"]["no_long_black_segment"] = not long_black
            report["checks"]["no_long_freeze_segment"] = not long_freeze
            if long_black:
                report["issues"].append("long_black_segment")
            if long_freeze:
                # A held frame can be intentional, so this remains a warning rather than a hard failure.
                report["issues"].append("long_frozen_segment_review_required")

        hard_failures = {"clip_missing_or_empty", "video_decode_failed", "contact_sheet_failed", "long_black_segment"}
        report["status"] = "failed" if hard_failures.intersection(report["issues"]) else (
            "warning" if report["issues"] else "pass"
        )
    except Exception as exc:
        report["status"] = "warning"
        report["issues"].append(f"visual_qa_unavailable:{type(exc).__name__}")
        report["error"] = str(exc)
    if identity_review:
        report["identity_review"] = identity_review
        if identity_review.get("status") not in {"pass", "skipped"}:
            report["issues"].extend(identity_review.get("issues") or ["video_identity_review_unavailable"])
            if report["status"] == "pass":
                report["status"] = "warning" if identity_review.get("accepted_with_warning") else "failed"
            report["accepted_with_warning"] = identity_review.get("accepted_with_warning") is True
    write_json(report_path, report)
    return report


def _resolve_ffmpeg(configured: str) -> str:
    candidates = [configured, os.environ.get("FFMPEG_BINARY", "")]
    for candidate in candidates:
        path = Path(str(candidate or "")).expanduser()
        if path.is_file():
            return str(path)
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _run(
    command: list[str],
    *,
    timeout: float,
    srun_config: dict[str, Any] | None = None,
) -> subprocess.CompletedProcess[str]:
    wrapped_command = _wrap_srun(command, srun_config)
    if wrapped_command != command and bool(
        (srun_config or {}).get("persistent_pool", False)
    ):
        try:
            from shortdrama_pipeline.media.cpu_command_pool import run_persistent_cpu_command

            return run_persistent_cpu_command(
                command,
                config=dict(srun_config or {}),
                timeout=timeout,
            )
        except (RuntimeError, OSError, subprocess.TimeoutExpired):
            pass
    return subprocess.run(
        wrapped_command,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _run_shell_commands(
    commands: list[list[str]],
    *,
    timeout: float,
    srun_config: dict[str, Any] | None,
) -> subprocess.CompletedProcess[str]:
    script = "; ".join(shlex.join(command) for command in commands)
    return _run(["bash", "-lc", script], timeout=timeout, srun_config=srun_config)


def _wrap_srun(command: list[str], config: dict[str, Any] | None) -> list[str]:
    from shortdrama_pipeline.providers.local import _inside_cpu_allocation

    if _inside_cpu_allocation():
        return command
    config = config if isinstance(config, dict) else {}
    if not bool(config.get("enabled", False)):
        return command
    wrapped = ["srun"]
    options = (
        ("account", "--account"),
        ("partition", "--partition"),
        ("cpus_per_task", "--cpus-per-task"),
        ("mem", "--mem"),
        ("time", "--time"),
    )
    for key, flag in options:
        value = str(config.get(key) or "").strip()
        if value:
            wrapped.extend([flag, value])
    # The web service itself is commonly launched inside a persistent CPU
    # allocation.  A nested step that requests all allocated CPUs otherwise
    # waits behind sibling QA steps even though these ffmpeg checks are safe to
    # overlap.  This produced multi-minute tails after GPU inference finished.
    if str(os.environ.get("SLURM_JOB_ID") or "").strip():
        wrapped.append("--overlap")
    wrapped.extend(["--nodes", "1", "--ntasks", "1", "--job-name", "shortdrama_clip_qa"])
    return [*wrapped, *command]


def _parse_duration(stderr: str) -> float:
    match = _DURATION_RE.search(stderr or "")
    if not match:
        return 0.0
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _black_segments(stderr: str) -> list[dict[str, float]]:
    return [
        {"start": float(match.group("start")), "end": float(match.group("end")), "duration": float(match.group("duration"))}
        for match in _BLACK_RE.finditer(stderr or "")
    ]


def _freeze_segments(stderr: str, duration: float) -> list[dict[str, float]]:
    events: list[tuple[str, float, float]] = []
    for line in (stderr or "").splitlines():
        start = _FREEZE_START_RE.search(line)
        if start:
            events.append(("start", float(start.group("value")), 0.0))
        end = _FREEZE_END_RE.search(line)
        if end:
            events.append(("end", float(end.group("value")), float(end.group("duration"))))
    segments: list[dict[str, float]] = []
    open_start: float | None = None
    for kind, value, event_duration in events:
        if kind == "start":
            open_start = value
        elif open_start is not None:
            segments.append({"start": open_start, "end": value, "duration": event_duration or max(0.0, value - open_start)})
            open_start = None
    if open_start is not None and duration > open_start:
        segments.append({"start": open_start, "end": duration, "duration": duration - open_start})
    return segments


def _relative_path(run_dir: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(run_dir.resolve()))
    except ValueError:
        return str(path)
