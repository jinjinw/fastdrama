"""Caption timing, bilingual subtitle layout, and subtitle/audio muxing."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from shortdrama_pipeline.core.io_utils import ensure_dir
from shortdrama_pipeline.providers.base import AssetResult
from shortdrama_pipeline.providers.local import (
    _ass_time,
    _ffmpeg_env,
    _ffmpeg_executable,
    _ffmpeg_filter_path,
    _probe_duration,
    _paired_bilingual_subtitle_display_events,
    _run_command,
    _srt_time,
    _subtitle_display_events,
    _subtitle_font_size,
    _wrap_subtitle_for_box,
)
from .media_utils import _positive_float
from .narration_support import _alignment_times, _segment_text_spans


def _full_video_caption_events(
    segment_texts: list[str],
    segments: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    alignment_payload: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    i2v = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
    width = int(i2v.get("width", 1440))
    height = int(i2v.get("height", 1080))
    font_size = int(i2v.get("font_size", 70))
    full_text = "\n".join(segment_texts)
    alignment = _alignment_times(full_text, alignment_payload or {})
    spans = _segment_text_spans(segment_texts)
    events: list[dict[str, Any]] = []
    for position, (text, segment) in enumerate(zip(segment_texts, segments)):
        start = float(segment["start"])
        end = float(segment["end"])
        duration = max(0.01, end - start)
        caption_events = _caption_display_events_for_segment(
            segment,
            text,
            duration,
            width=width,
            height=height,
            font_size=font_size,
            config=config,
        )
        if alignment and position < len(spans):
            caption_events = _align_caption_events_to_character_times(
                caption_events,
                spoken_text=text,
                segment_start=start,
                segment_end=end,
                span_start_char=int(spans[position]["start_char"]),
                alignment_starts=alignment["starts"],
                alignment_ends=alignment["ends"],
            )
        for local_start, local_end, caption in caption_events:
            events.append(
                {
                    "start": start + local_start,
                    "end": start + local_end,
                    "text": _short_video_subtitle_text(caption, config),
                    "segment_index": segment.get("index"),
                    "segment_id": segment.get("segment_id"),
                    "kind": segment.get("kind"),
                }
            )
    return events


def _short_video_subtitle_text(text: str, config: dict[str, Any]) -> str:
    i2v = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
    if not bool(i2v.get("subtitle_short_video_style", True)):
        return str(text or "")
    value = str(text or "")
    if not re.search(r"[\u3400-\u9fff]", value):
        return value
    lines = value.split("\\N")
    cleaned: list[str] = []
    for line in lines:
        line = re.sub(r"([！？!?])\1+", r"\1", line.strip())
        line = re.sub(r"[。．，、；：,. ;:]+$", "", line).strip()
        cleaned.append(line)
    return "\\N".join(cleaned)


def _align_caption_events_to_character_times(
    caption_events: list[tuple[float, float, str]],
    *,
    spoken_text: str,
    segment_start: float,
    segment_end: float,
    span_start_char: int,
    alignment_starts: list[float | None],
    alignment_ends: list[float | None],
) -> list[tuple[float, float, str]]:
    omitted_display_punctuation = set(
        "。．，、；：,. ;:！？!?…—-（）()【】[]“”‘’\"'"
    )

    def is_timing_character(char: str) -> bool:
        return not char.isspace() and char not in omitted_display_punctuation

    def visible_text(value: str) -> str:
        return "".join(
            char
            for char in value.replace("\\N", "")
            if is_timing_character(char)
        )

    spoken_visible = visible_text(spoken_text)
    caption_visible = [visible_text(caption) for _, _, caption in caption_events]
    if not spoken_visible or "".join(caption_visible) != spoken_visible:
        return caption_events

    spoken_positions = [
        index
        for index, char in enumerate(spoken_text)
        if is_timing_character(char)
    ]
    result: list[tuple[float, float, str]] = []
    visible_cursor = 0
    segment_duration = max(0.01, segment_end - segment_start)
    for fallback_start, fallback_end, caption in caption_events:
        page_length = len(caption_visible[len(result)])
        if page_length <= 0:
            result.append((fallback_start, fallback_end, caption))
            continue
        first_position = spoken_positions[visible_cursor]
        last_position = spoken_positions[visible_cursor + page_length - 1]
        visible_cursor += page_length
        first_index = span_start_char + first_position
        last_index = span_start_char + last_position
        if first_index >= len(alignment_starts) or last_index >= len(alignment_ends):
            return caption_events
        absolute_start = alignment_starts[first_index]
        absolute_end = alignment_ends[last_index]
        if absolute_start is None or absolute_end is None:
            return caption_events
        local_start = max(0.0, min(segment_duration, float(absolute_start) - segment_start))
        local_end = max(local_start + 0.01, min(segment_duration, float(absolute_end) - segment_start))
        result.append((local_start, local_end, caption))
    continuous: list[tuple[float, float, str]] = []
    for index, (local_start, local_end, caption) in enumerate(result):
        if index + 1 < len(result):
            local_end = max(local_start + 0.01, result[index + 1][0])
        continuous.append((local_start, min(segment_duration, local_end), caption))

    for aligned, fallback in zip(continuous, caption_events):
        aligned_duration = aligned[1] - aligned[0]
        fallback_duration = fallback[1] - fallback[0]
        minimum_reasonable = min(0.35, max(0.08, fallback_duration * 0.25))
        if aligned_duration < minimum_reasonable:
            return caption_events
    return continuous


def _caption_display_events_for_segment(
    segment: dict[str, Any],
    fallback_text: str,
    duration: float,
    *,
    width: int,
    height: int,
    font_size: int,
    config: dict[str, Any],
) -> list[tuple[float, float, str]]:
    zh_text = str(segment.get("caption_text") or fallback_text or "").strip()
    en_text = str(segment.get("caption_text_en") or "").strip()
    if _subtitle_bilingual_enabled(config):
        if not zh_text or not en_text:
            raise ValueError(
                "Bilingual subtitles require paired Chinese and English text "
                "for every segment"
            )
        return _bilingual_subtitle_display_events(
            zh_text,
            en_text,
            duration,
            width=width,
            height=height,
            font_size=font_size,
            config=config,
        )

    lines = _wrap_subtitle_for_box(
        zh_text,
        width=width,
        height=height,
        font_size=font_size,
        margin_lr=70,
        max_lines=8,
        truncate=False,
    )
    return _subtitle_display_events(lines, duration)


def _bilingual_subtitle_display_events(
    zh_text: str,
    en_text: str,
    duration: float,
    *,
    width: int,
    height: int,
    font_size: int,
    config: dict[str, Any],
) -> list[tuple[float, float, str]]:
    return _paired_bilingual_subtitle_display_events(
        zh_text,
        en_text,
        duration,
        width=width,
        height=height,
        font_size=font_size,
        english_font_scale=_subtitle_english_scale(config),
    )


def _wrap_all_subtitle_lines_for_box(
    text: str,
    *,
    width: int,
    height: int,
    font_size: int,
    margin_lr: int,
) -> list[str]:
    compact = " ".join(str(text or "").split())
    if not compact:
        return []
    max_lines = max(8, len(compact))
    return [
        line
        for line in _wrap_subtitle_for_box(
            compact,
            width=width,
            height=height,
            font_size=font_size,
            margin_lr=margin_lr,
            max_lines=max_lines,
            truncate=False,
        )
        if line.strip()
    ]


def _chunk_subtitle_lines(lines: list[str], lines_per_page: int) -> list[list[str]]:
    lines_per_page = max(1, int(lines_per_page or 1))
    return [lines[index : index + lines_per_page] for index in range(0, len(lines), lines_per_page)]


def _weighted_caption_page_events(
    pages: list[str],
    weights: list[int],
    duration_seconds: float,
) -> list[tuple[float, float, str]]:
    visible = [page for page in pages if page.strip()]
    if not visible:
        return [(0.0, max(0.01, duration_seconds), "")]
    duration = max(0.01, duration_seconds)
    if len(visible) == 1:
        return [(0.0, duration, visible[0])]
    visible_weights = [max(1, weight) for page, weight in zip(pages, weights) if page.strip()]
    total_weight = max(1, sum(visible_weights))
    events: list[tuple[float, float, str]] = []
    cursor = 0.0
    for index, (page, weight) in enumerate(zip(visible, visible_weights)):
        if index == len(visible) - 1:
            end = duration
        else:
            end = min(duration, cursor + duration * weight / total_weight)
        if end <= cursor:
            end = min(duration, cursor + 0.01)
        events.append((cursor, end, page))
        cursor = end
    return events


def _subtitle_bilingual_enabled(config: dict[str, Any]) -> bool:
    i2v = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
    for key in ("subtitle_bilingual", "bilingual_subtitles", "burn_bilingual_subtitles"):
        if key in i2v:
            return bool(i2v.get(key))
    return False


def _subtitle_english_scale(config: dict[str, Any]) -> float:
    i2v = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
    return max(0.45, min(1.0, _positive_float(i2v.get("subtitle_english_font_scale"), default=0.72)))


def _subtitle_background_enabled(config: dict[str, Any]) -> bool:
    i2v = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
    if "subtitle_background" in i2v:
        return bool(i2v.get("subtitle_background"))
    if "subtitle_box" in i2v:
        return bool(i2v.get("subtitle_box"))
    return False


def _build_global_ass(events: list[dict[str, Any]], config: dict[str, Any]) -> str:
    i2v = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
    width = int(i2v.get("width", 1440))
    height = int(i2v.get("height", 1080))
    font_name = str(i2v.get("font_name", "Noto Sans CJK SC"))
    font_size = int(i2v.get("font_size", 70))
    margin_v = int(i2v.get("margin_v", 68))
    sample_text = " ".join(str(event.get("text") or "").replace("\\N", " ") for event in events[:6])
    sample_line_count = max(
        1,
        max((str(event.get("text") or "").count("\\N") + 1 for event in events[:6]), default=1),
    )
    actual_font_size = _subtitle_font_size(
        sample_text,
        width=width,
        height=height,
        configured_size=font_size,
        line_count=sample_line_count,
    )
    background = _subtitle_background_enabled(config)
    border_style = 4 if background else 1
    outline = int(i2v.get("subtitle_outline", 2 if background else 3))
    shadow = int(i2v.get("subtitle_shadow", 0 if background else 1))
    back_colour = str(i2v.get("subtitle_back_colour", "&H9A000000" if background else "&H00000000"))
    lines = []
    for event in events:
        start = max(0.0, float(event.get("start") or 0.0))
        end = max(start + 0.01, float(event.get("end") or start + 0.01))
        text = str(event.get("text") or "").replace("{", "").replace("}", "")
        lines.append(f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Default,,0,0,0,,{text}")
    return f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{actual_font_size},&H00FFFFFF,&H000000FF,&H7A000000,{back_colour},-1,0,0,0,100,100,0,0,{border_style},{outline},{shadow},2,70,70,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
{chr(10).join(lines)}
"""


def _build_global_srt(events: list[dict[str, Any]]) -> str:
    blocks = []
    for index, event in enumerate(events, start=1):
        start = max(0.0, float(event.get("start") or 0.0))
        end = max(start + 0.01, float(event.get("end") or start + 0.01))
        text = str(event.get("text") or "").replace("\\N", "\n")
        blocks.append(f"{index}\n{_srt_time(start)} --> {_srt_time(end)}\n{text}\n")
    return "\n".join(blocks)


def _burn_global_subtitles_and_mux_voice(
    *,
    video_path: Path,
    audio_path: Path,
    subtitle_path: Path,
    output_path: Path,
    config: dict[str, Any],
) -> AssetResult:
    ffmpeg = _ffmpeg_executable()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is not available")
    ensure_dir(output_path.parent)
    i2v = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
    joiner = config.get("joiner") if isinstance(config.get("joiner"), dict) else {}
    subtitle_filter = f"subtitles={_ffmpeg_filter_path(subtitle_path)}"
    fonts_dir = Path(str(i2v.get("font_file") or "assets/fonts/NotoSansCJKsc-Regular.otf")).parent
    if fonts_dir.exists():
        subtitle_filter += f":fontsdir={_ffmpeg_filter_path(fonts_dir)}"
    audio_duration = _probe_duration(audio_path)
    video_duration = _probe_duration(video_path)
    tail_padding = _positive_float(
        (config.get("tts") if isinstance(config.get("tts"), dict) else {}).get("full_video_tail_padding_seconds"),
        default=0.35,
    )
    target_duration = max(video_duration, audio_duration) + max(0.0, tail_padding)
    video_filters: list[str] = []
    if video_duration > 0 and target_duration > video_duration + 0.01:
        video_filters.append(f"tpad=stop_mode=clone:stop_duration={target_duration - video_duration:.3f}")
    video_filters.append(subtitle_filter)
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-vf",
        ",".join(video_filters),
        "-r",
        str(i2v.get("fps", 30)),
        "-c:v",
        "libx264",
        "-threads",
        str(joiner.get("ffmpeg_threads") or i2v.get("ffmpeg_threads") or 4),
        "-filter_threads",
        str(joiner.get("filter_threads") or i2v.get("filter_threads") or 4),
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-t",
        f"{target_duration:.3f}",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    _run_command(
        command,
        env=_ffmpeg_env(),
        srun=joiner.get("srun") if isinstance(joiner.get("srun"), dict) else {},
        job_name="full_voiceover",
    )
    return AssetResult(
        path=output_path,
        provider="ffmpeg_global_subtitle_voice_mux",
        kind="final_video",
        metadata={
            "voiceover_audio": str(audio_path),
            "subtitle_ass": str(subtitle_path),
            "subtitle_timing": "global_from_voice_alignment",
            "voiceover_audio_duration_seconds": audio_duration,
            "source_video_duration_seconds": video_duration,
            "output_target_duration_seconds": target_duration,
        },
    )
