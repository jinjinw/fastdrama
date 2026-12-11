"""Carry an accepted, subtitle-free video tail across an authored cut."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from math import isfinite
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple

from PIL import Image

from shortdrama_pipeline.core.io_utils import media_modified_at, read_json, write_json
from shortdrama_pipeline.core.models import Shot, StoryPlan


class ClipTail(NamedTuple):
    path: Path
    revision: list[int]


def previous_clip_tail_index(plan: Any, shot: Any, index: int) -> int | None:
    opening = (shot.visual_directive or {}).get("opening_frame") or {}
    if index <= 1 or not isinstance(opening, dict) or opening.get("continue_previous_clip_tail") is not True:
        return None
    return index - 1 if plan.shots[index - 2].scene_id == shot.scene_id else None


def shot_boundary_metadata(plan: StoryPlan, shot: Shot, index: int, *,
                           config: dict[str, Any]) -> dict[str, Any]:
    """Use the planned neighbours without depending on their generated videos."""
    previous = plan.shots[index - 2] if index > 1 else None
    following = plan.shots[index] if index < len(plan.shots) else None
    entry = (shot.visual_directive.get("performance_states") or {}).get("dialogue_entry")
    result: dict[str, Any] = {}
    if shot.dialogues and entry == "after_beat":
        result["dialogue_entry"] = entry
    if (shot.dialogues and entry == "direct_reply" and previous and shot.scene_id
            and previous.dialogues and previous.scene_id == shot.scene_id):
        result["dialogue_entry"] = entry
    if not following or not shot.scene_id or following.scene_id != shot.scene_id:
        return result
    following_entry = (following.visual_directive.get("performance_states") or {}).get("dialogue_entry")
    if shot.dialogues and following.dialogues and following_entry == "direct_reply":
        result["direct_reply_follows"] = True
        transition = (config.get("joiner") or {}).get("transition") or {}
        if isinstance(transition, dict) and not transition.get("enabled"):
            result["omit_reply_padding"] = True

    facts, changed = _carried_ending_facts(plan, shot, following)
    if facts:
        result["ending_continuity"] = facts
        result["review_ending_change"] = changed
    return result


def _carried_ending_facts(plan: StoryPlan, shot: Shot, following: Shot) -> tuple[list[dict[str, Any]], bool]:
    """Find authored endings for assets seen again at the next opening."""
    ending = (shot.visual_directive.get("performance_states") or {}).get("end_state") or {}
    next_opening = following.visual_directive.get("opening_frame") or {}
    spatial = shot.visual_directive.get("spatial_state") or {}
    next_spatial = following.visual_directive.get("spatial_state") or {}
    opening_facts = spatial.get("opening_facts") or {}
    ending_facts = spatial.get("ending_facts") or {}
    next_ending_facts = next_spatial.get("ending_facts") or {}
    opening = shot.visual_directive.get("opening_frame") or {}
    opening_props = opening.get("prop_states") or {}
    props_at_end = set(ending.get("prop_names") or [])
    subjects_at_end = set(ending.get("subject_ids") or [])
    carried: list[dict[str, Any]] = []
    changed = False

    next_props = next_opening.get("prop_states") or {}
    for prop in plan.props:
        if prop.id in shot.props and prop.name in props_at_end and prop.id in next_props:
            state = ending_facts.get(prop.id)
            if state:
                fact: dict[str, Any] = {"name": prop.name, "expected_state": state}
                if state == opening_props.get(prop.id):
                    fact["same_as_opening"] = True
                carried.append(fact)
                changed |= (opening_facts.get(prop.id, state) != state
                            or next_ending_facts.get(prop.id, next_props[prop.id]) != next_props[prop.id])

    ending_positions = spatial.get("ending_positions") or {}
    opening_positions = spatial.get("opening_positions") or {}
    next_positions = next_spatial.get("opening_positions") or {}
    next_ending_positions = next_spatial.get("ending_positions") or {}
    next_subjects = set(next_opening.get("subject_ids") or [])
    next_subject_states = next_opening.get("subject_states") or {}
    stations = spatial.get("station_descriptions") or {}
    for subject in plan.subjects:
        sid = subject.id
        if sid not in subjects_at_end or sid not in next_subjects:
            continue
        state = ending_facts.get(sid)
        if state and sid in next_subject_states:
            carried.append({"name": subject.name, "expected_state": state})
            changed |= (opening_facts.get(sid, state) != state
                        or next_ending_facts.get(sid, next_subject_states[sid]) != next_subject_states[sid])
        position = ending_positions.get(sid)
        if position and sid in next_positions and position in stations:
            carried.append({"name": subject.name, "expected_position": stations[position]})
            changed |= (opening_positions.get(sid, position) != position
                        or next_ending_positions.get(sid, next_positions[sid]) != next_positions[sid])
    return carried, changed


def _clip_revision(path: Path) -> list[int]:
    info = path.stat()
    return [info.st_ino, info.st_mtime_ns, info.st_size]


def record_dialogue_span(clip: Path, qa: dict[str, Any]) -> None:
    """Record the accepted clip's observed speech times after media processing."""
    if qa.get("status") != "pass":
        return
    transcript = qa.get("transcript")
    if not isinstance(transcript, dict):
        return
    words = transcript.get("words") or []
    times = [
        (word["start"], word["end"]) for word in words
        if isinstance(word, dict) and word.get("type") == "word"
        and any(char.isalnum() for char in str(word.get("text") or ""))
        and isinstance(word.get("start"), (int, float)) and isinstance(word.get("end"), (int, float))
        and isfinite(word["start"]) and isfinite(word["end"]) and 0 <= word["start"] < word["end"]
    ]
    if times:
        try:
            write_json(clip.with_suffix(clip.suffix + ".speech-timing.json"), {
                "clip_revision": _clip_revision(clip),
                "first_word_seconds": min(start for start, _ in times),
                "last_word_seconds": max(end for _, end in times),
            })
        except OSError as error:
            print(f"[dialogue-timing] {clip.name}: could not save speech times ({error})", flush=True)


def observed_reply_gap(previous_clip: Path, next_clip: Path, previous_duration: float) -> float | None:
    """Measure a cut only when both files still match their accepted transcripts."""
    try:
        previous, following = [
            read_json(clip.with_suffix(clip.suffix + ".speech-timing.json"))
            for clip in (previous_clip, next_clip)
        ]
        if (previous["clip_revision"] == _clip_revision(previous_clip)
                and following["clip_revision"] == _clip_revision(next_clip)):
            return round(max(0.0, previous_duration - previous["last_word_seconds"])
                         + following["first_word_seconds"], 3)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _tail_path(clip: Path) -> Path:
    return clip.with_suffix(clip.suffix + ".tail.png")


def capture_clip_tail(source: Path, output: Path, config: dict[str, Any]) -> Path:
    from shortdrama_pipeline.inference.h3_dialogue_segments import extract_last_frame

    draft = output.with_name(f".{output.name}.tail.pending.png")
    draft.unlink(missing_ok=True)
    try:
        extract_last_frame(source, draft, config)
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        draft.unlink(missing_ok=True)
        raise RuntimeError("could not extract the accepted video tail") from error
    return draft


def publish_clip_tail(frame: Path, clip: Path) -> None:
    target = _tail_path(clip)
    frame.replace(target)
    write_json(target.with_suffix(".json"), {"clip_revision": _clip_revision(clip)})


def accepted_clip_tail(clip: Path) -> ClipTail | None:
    target = _tail_path(clip)
    try:
        if target.is_file():
            revision = _clip_revision(clip)
            if read_json(target.with_suffix(".json")).get("clip_revision") == revision:
                return ClipTail(target, revision)
    except (OSError, ValueError, AttributeError):
        pass
    return None


def _opening_luma_offset(tail: Path, first_frame: Path) -> float | None:
    size = (96, 54)
    with Image.open(tail) as image:
        before = image.convert("L").resize(size, Image.Resampling.BOX)
    with Image.open(first_frame) as image:
        after = image.convert("L")

    # Compare textured patches above the subtitle area. A cut or moving object
    # usually changes the pattern within a patch, not just its luma offset.
    offsets = []
    textured = 0
    for y in range(0, 42, 6):
        for x in range(0, 96, 8):
            box = (x, y, x + 8, y + 6)
            previous = before.crop(box).tobytes()
            incoming = after.crop(box).tobytes()
            if min(max(previous) - min(previous), max(incoming) - min(incoming)) < 10:
                continue
            textured += 1
            difference = [a - b for a, b in zip(previous, incoming)]
            offset = median(difference)
            if median(abs(value - offset) for value in difference) <= 3:
                offsets.append(offset)
    if len(offsets) < 12:
        return None
    center = median(offsets)
    consistent = [offset for offset in offsets if abs(offset - center) <= 2.5]
    if len(consistent) < 12 or len(consistent) * 3 < textured * 2:
        return None
    offset = float(median(consistent))
    # Small or very large differences may be compression noise or a deliberate
    # lighting change. Only correct a modest, coherent brightness step.
    return offset if 2 <= abs(offset) <= 12 else None


def match_opening_exposure(clip: Path, tail: Path, config: dict[str, Any]) -> float | None:
    """Match the opening of a tail-conditioned shot before rendering captions."""
    from shortdrama_pipeline.providers.local import (
        _ffmpeg_env, _ffmpeg_executable, _positive_int, _run_command, _srun_config,
    )

    ffmpeg = _ffmpeg_executable(config)
    if ffmpeg is None:
        return None
    threads = str(_positive_int(config.get("ffmpeg_threads"), default=1))
    base = [ffmpeg, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-threads", threads, "-filter_threads", threads]
    srun = _srun_config(config)
    env = _ffmpeg_env()
    try:
        with TemporaryDirectory(prefix=".opening-exposure-", dir=clip.parent) as directory:
            first_frame = Path(directory) / "opening.png"
            _run_command(
                [*base, "-i", str(clip), "-map", "0:v:0", "-an", "-frames:v", "1",
                 "-vf", "scale=96:54:flags=area", "-update", "1", str(first_frame)],
                env=env, srun=srun, job_name="shortdrama_exposure_probe",
            )
            offset = _opening_luma_offset(tail, first_frame)
            if offset is None:
                return None
            output = Path(directory) / clip.name
            # The luminance probe uses full-range values. FFmpeg's video luma
            # uses the 219-code limited range. Ease back over the opening beat.
            luma = offset * 219 / 255
            filter_graph = (
                f"geq=lum='clip(lum(X,Y){luma:+.5f}*pow(max(0,1-T/1.5),2),0,255)'"
                ":cb='cb(X,Y)':cr='cr(X,Y)':interpolation=nearest:enable='lt(t,1.5)'"
            )
            _run_command(
                [*base, "-i", str(clip), "-map", "0:v:0", "-map", "0:a?",
                 "-vf", filter_graph, "-c:v", "libx264", "-preset", "veryfast",
                 "-crf", "16", "-threads", threads, "-c:a", "copy",
                 "-movflags", "+faststart", str(output)],
                env=env, srun=srun, job_name="shortdrama_opening_exposure",
            )
            if output.stat().st_size > 0:
                output.replace(clip)
                return offset
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        if getattr(error, "_shortdrama_control", False):
            raise
        print(f"[clip-continuity] {clip.name} exposure match unavailable: {error}", flush=True)
    return None


def record_clip_tail_input(clip: Path, previous: Path, tail: ClipTail) -> None:
    write_json(clip.with_suffix(clip.suffix + ".tail-input.json"), {
        "clip_revision": _clip_revision(clip),
        "previous_revision": tail.revision,
        "previous_name": previous.name,
    })


def clip_tail_input_is_current(clip: Path, previous: Path) -> bool:
    try:
        record = read_json(clip.with_suffix(clip.suffix + ".tail-input.json"))
        if record.get("clip_revision") == _clip_revision(clip):
            return (
                record.get("previous_name") == previous.name
                and record.get("previous_revision") == _clip_revision(previous)
            )
    except (OSError, ValueError, AttributeError):
        pass
    if accepted_clip_tail(previous) is not None:
        return False
    # Older clips can use the storyboard fallback when no clean tail was saved.
    try:
        previous_info = previous.stat()
        return previous_info.st_size > 0 and (
            media_modified_at(previous, previous_info) <= media_modified_at(clip, clip.stat())
        )
    except OSError:
        return False


class ClipContinuationQueue:
    """Release a linked shot when its source settles, without occupying a worker."""

    def __init__(self, executor: ThreadPoolExecutor):
        self.executor = executor
        self._futures: dict[int, Future] = {}
        self._registered: set[int] = set()

    def register_existing(self, index: int) -> None:
        self._registered.add(index)
        self._future(index).set_result(None)

    def submit(self, index: int, source_index: int | None, work, *args) -> Future:
        result = self._future(index)
        self._registered.add(index)

        def finish(task: Future) -> None:
            try:
                value = task.result()
            except BaseException as error:
                result.set_exception(error)
            else:
                result.set_result(value)

        def launch(source: Future | None = None) -> None:
            if not result.set_running_or_notify_cancel():
                return
            try:
                if source is not None:
                    source.result()
                task = self.executor.submit(work, *args)
            except BaseException as error:
                result.set_exception(error)
                return
            task.add_done_callback(finish)

        if source_index is None:
            launch()
        else:
            self._future(source_index).add_done_callback(launch)
        return result

    def finish_inputs(self) -> None:
        # A sampled run may leave a predecessor outside the requested work.
        for index, future in list(self._futures.items()):
            if index not in self._registered:
                future.set_result(None)

    def _future(self, index: int) -> Future:
        return self._futures.setdefault(index, Future())
