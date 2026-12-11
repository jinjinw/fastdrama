from __future__ import annotations

import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from shortdrama_pipeline.core.io_utils import ensure_dir, read_json, write_json, write_text
from shortdrama_pipeline.media.music_mix import music_volume_envelope

from .base import AssetResult, I2VProvider, VideoJoiner


class StaticSlideshowVideoProvider(I2VProvider):
    provider_name = "static_slideshow"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        config = config or {}
        self.width = int(config.get("width", 1080))
        self.height = int(config.get("height", 1920))
        self.fps = int(config.get("fps", 24))
        self.min_duration_seconds = float(config.get("min_duration_seconds", 3.0))
        self.max_duration_seconds = float(config.get("max_duration_seconds", 12.0))
        self.padding_seconds = float(config.get("padding_seconds", 0.7))
        self.audio_lead_in_seconds = _bounded_float(
            config.get("audio_lead_in_seconds"),
            default=0.0,
            minimum=0.0,
            maximum=2.0,
        )
        self.audio_tail_silence_seconds = _bounded_float(
            config.get("audio_tail_silence_seconds"),
            default=max(0.0, self.padding_seconds),
            minimum=0.0,
            maximum=3.0,
        )
        self.chars_per_second = float(config.get("chars_per_second", 5.5))
        self.font_name = str(config.get("font_name", "Sans"))
        self.font_file = str(config.get("font_file", "")).strip()
        self.font_size = int(config.get("font_size", 54))
        self.margin_v = int(config.get("margin_v", 135))
        self.subtitle_background = bool(config.get("subtitle_background", False) or config.get("subtitle_box", False))
        self.subtitle_outline = int(config.get("subtitle_outline", 2 if self.subtitle_background else 3))
        self.subtitle_shadow = int(config.get("subtitle_shadow", 0 if self.subtitle_background else 1))
        self.subtitle_mode = str(config.get("subtitle_mode", "soft"))
        self.motion_enabled = bool(config.get("motion_enabled", True))
        self.motion_zoom = max(1.0, float(config.get("motion_zoom", 1.12)))
        self.motion_axis = str(config.get("motion_axis", "vertical")).strip().lower()
        self.motion_direction = str(config.get("motion_direction", "alternate")).strip().lower()
        self.motion_style = str(config.get("motion_style", "legacy")).strip().lower()
        self.motion_styles = _string_list(config.get("motion_styles"))
        self.motion_render_mode = str(config.get("motion_render_mode", "oversampled_zoompan") or "").strip().lower()
        self.motion_oversample = _positive_float(config.get("motion_oversample"), default=4.0)
        self.motion_easing = str(config.get("motion_easing", "smoothstep") or "").strip().lower()
        self.stable_motion_only = bool(config.get("stable_motion_only", False) or config.get("disable_pan_motion", False))
        self.stable_motion_style = str(config.get("stable_motion_style", "zoom_in_center") or "zoom_in_center").strip().lower()
        self.subtitle_switch_lines = bool(config.get("subtitle_switch_lines", True))
        self.srun = _srun_config(config)
        default_threads = _positive_int(self.srun.get("cpus_per_task"), default=1) if self.srun.get("enabled") else 1
        self.ffmpeg_threads = _positive_int(config.get("ffmpeg_threads"), default=default_threads)
        self.filter_threads = _positive_int(
            config.get("filter_threads"),
            default=max(1, min(4, self.ffmpeg_threads)),
        )
        self.filter_complex_threads = _positive_int(
            config.get("filter_complex_threads"),
            default=self.filter_threads,
        )
    def generate(
        self,
        image_path: Path,
        output_path: Path,
        *,
        prompt: str,
        duration_seconds: float,
        audio_paths: list[Path] | None = None,
        reference_images: list[Path] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        ffmpeg_exe = _ffmpeg_executable()
        if ffmpeg_exe is None:
            raise RuntimeError("ffmpeg is not available on PATH")

        metadata = metadata or {}
        ensure_dir(output_path.parent)
        subtitle = str(metadata.get("subtitle") or metadata.get("shot_title") or "").strip()
        if not subtitle:
            subtitle = _subtitle_from_prompt(prompt)
        audio_path = _first_media_audio(audio_paths or [])
        sync_duration = _positive_float(metadata.get("sync_duration_seconds"), default=0.0)
        duration = max(0.05, sync_duration) if sync_duration > 0 else self._clip_duration(subtitle, duration_seconds, audio_paths or [])
        ass_path = output_path.with_suffix(".ass")
        write_text(
            ass_path,
            build_ass_subtitle(
                subtitle,
                width=self.width,
                height=self.height,
                duration_seconds=duration,
                font_name=self.font_name,
                font_size=self.font_size,
                margin_v=self.margin_v,
                background=self.subtitle_background,
                outline=self.subtitle_outline,
                shadow=self.subtitle_shadow,
                switch_lines=self.subtitle_switch_lines,
                start_offset_seconds=self._subtitle_start_offset(audio_path),
                end_padding_seconds=self._subtitle_end_padding(audio_path),
            ),
        )

        subtitle_mode = self.subtitle_mode.strip().lower()
        if subtitle_mode == "burn":
            command = self._burned_subtitle_command(
                ffmpeg_exe,
                image_path,
                output_path,
                ass_path,
                duration,
                audio_path,
                metadata,
            )
        elif subtitle_mode in {"none", "off", "false", "no"}:
            command = self._plain_video_command(
                ffmpeg_exe,
                image_path,
                output_path,
                duration,
                audio_path,
                metadata,
            )
        else:
            srt_path = output_path.with_suffix(".srt")
            write_text(
                srt_path,
                build_srt_subtitle(
                    subtitle,
                    duration,
                    start_offset_seconds=self._subtitle_start_offset(audio_path),
                    end_padding_seconds=self._subtitle_end_padding(audio_path),
                ),
            )
            command = self._soft_subtitle_command(
                ffmpeg_exe,
                image_path,
                output_path,
                srt_path,
                duration,
                audio_path,
                metadata,
            )
        _run_command(
            command,
            env=_ffmpeg_env(),
            srun=self.srun,
            job_name=str(metadata.get("shot_id") or "shortdrama_i2v"),
        )
        return AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="video",
            metadata={
                "duration_seconds": duration,
                "subtitle": subtitle,
                "image_path": str(image_path),
                "audio_paths": [str(path) for path in audio_paths or []],
                "audio_lead_in_seconds": self._subtitle_start_offset(audio_path),
                "audio_tail_silence_seconds": self._subtitle_end_padding(audio_path),
                "reference_images": [str(path) for path in reference_images or []],
                "motion": self._motion_metadata(metadata),
                **metadata,
            },
        )

    def _clip_duration(
        self,
        subtitle: str,
        requested_duration: float,
        audio_paths: list[Path],
    ) -> float:
        audio_duration = max((_probe_duration(path) for path in audio_paths), default=0.0)
        if audio_duration > 0:
            duration = audio_duration + self.audio_lead_in_seconds + self.audio_tail_silence_seconds
            return max(self.min_duration_seconds, duration)
        else:
            readable_chars = max(1, len([char for char in subtitle if not char.isspace()]))
            duration = readable_chars / self.chars_per_second + self.padding_seconds
            duration = max(duration, float(requested_duration or 0))
        return max(self.min_duration_seconds, min(self.max_duration_seconds, duration))

    def _base_video_filter(self, duration: float, metadata: dict[str, Any] | None = None) -> str:
        if not self.motion_enabled or self.motion_zoom <= 1.0001:
            return (
                f"scale={self.width}:{self.height}:force_original_aspect_ratio=increase,"
                f"crop={self.width}:{self.height},format=yuv420p"
            )
        metadata = metadata or {}
        style = self._motion_style(metadata)
        if style in {"zoom_in", "zoom_in_center", "push_in", "dolly_in"}:
            return self._zoompan_filter(duration, start_zoom=1.0, end_zoom=self.motion_zoom, focus="center")
        if style in {"zoom_out", "zoom_out_center", "pull_out", "dolly_out"}:
            return self._zoompan_filter(duration, start_zoom=self.motion_zoom, end_zoom=1.0, focus="center")
        if style in {"zoom_in_left", "push_in_left"}:
            return self._zoompan_filter(duration, start_zoom=1.0, end_zoom=self.motion_zoom, focus="left")
        if style in {"zoom_in_right", "push_in_right"}:
            return self._zoompan_filter(duration, start_zoom=1.0, end_zoom=self.motion_zoom, focus="right")
        if style in {"pan_left_to_right", "left_to_right", "slide_right"}:
            return self._pan_filter(duration, axis="horizontal", direction="down")
        if style in {"pan_right_to_left", "right_to_left", "slide_left"}:
            return self._pan_filter(duration, axis="horizontal", direction="up")
        if style in {"pan_top_to_bottom", "top_to_bottom", "slide_down"}:
            return self._pan_filter(duration, axis="vertical", direction="down")
        if style in {"pan_bottom_to_top", "bottom_to_top", "slide_up"}:
            return self._pan_filter(duration, axis="vertical", direction="up")
        return self._legacy_pan_filter(duration, metadata)

    def _legacy_pan_filter(self, duration: float, metadata: dict[str, Any]) -> str:
        return self._pan_filter(duration, axis=self.motion_axis, direction=self._motion_direction(metadata))

    def _pan_filter(self, duration: float, *, axis: str, direction: str) -> str:
        scale_width = _even_int(self.width * self.motion_zoom)
        scale_height = _even_int(self.height * self.motion_zoom)
        progress = f"min(t/{max(0.001, duration):.3f}\\,1)"
        if direction in {"up", "bottom-to-top", "reverse"}:
            progress = f"1-{progress}"
        if axis in {"horizontal", "x"}:
            x_expr = f"trunc(((iw-ow)*({progress}))/2)*2"
            y_expr = "trunc(((ih-oh)/2)/2)*2"
        else:
            x_expr = "trunc(((iw-ow)/2)/2)*2"
            y_expr = f"trunc(((ih-oh)*({progress}))/2)*2"
        return (
            f"scale={scale_width}:{scale_height}:force_original_aspect_ratio=increase,"
            f"crop={self.width}:{self.height}:x='{x_expr}':y='{y_expr}',"
            "setsar=1,format=yuv420p"
        )

    def _zoompan_filter(self, duration: float, *, start_zoom: float, end_zoom: float, focus: str) -> str:
        frames = max(1, int(round(max(0.001, duration) * self.fps)) - 1)
        start = max(1.0, float(start_zoom))
        end = max(1.0, float(end_zoom))
        delta = end - start
        zoom_expr = f"{start:.6f}+({delta:.6f})*on/{frames}"
        if focus == "left":
            x_expr = "0"
        elif focus == "right":
            x_expr = "iw-iw/zoom"
        else:
            x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
        if self.motion_render_mode in {"oversampled_zoompan", "oversampled", "stable", "smooth"}:
            return self._oversampled_zoompan_filter(
                duration,
                start_zoom=start,
                end_zoom=end,
                focus=focus,
            )
        return (
            f"scale={_even_int(self.width * self.motion_zoom)}:{_even_int(self.height * self.motion_zoom)}:"
            "force_original_aspect_ratio=increase,"
            f"zoompan=z='{zoom_expr}':x='{x_expr}':y='{y_expr}':d=1:s={self.width}x{self.height}:fps={self.fps},"
            "setsar=1,format=yuv420p"
        )

    def _oversampled_zoompan_filter(
        self,
        duration: float,
        *,
        start_zoom: float,
        end_zoom: float,
        focus: str,
    ) -> str:
        frames = max(1, int(round(max(0.001, duration) * self.fps)) - 1)
        start = max(1.0, float(start_zoom))
        end = max(1.0, float(end_zoom))
        delta = end - start
        progress = self._motion_progress_expr(frames)
        zoom_expr = f"{start:.6f}+({delta:.6f})*({progress})"
        if focus == "left":
            x_expr = "0"
        elif focus == "right":
            x_expr = "trunc((iw-iw/zoom)/2)*2"
        else:
            x_expr = "trunc((iw/2-(iw/zoom/2))/2)*2"
        y_expr = "trunc((ih/2-(ih/zoom/2))/2)*2"
        oversample = max(1.0, min(8.0, self.motion_oversample))
        scaled_width = _even_int(self.width * oversample)
        scaled_height = _even_int(self.height * oversample)
        return (
            f"scale={scaled_width}:{scaled_height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={scaled_width}:{scaled_height},"
            f"zoompan=z='{zoom_expr}':x='{x_expr}':y='{y_expr}':d=1:s={self.width}x{self.height}:fps={self.fps},"
            "setsar=1,format=yuv420p"
        )

    def _motion_progress_expr(self, frames: int) -> str:
        linear = f"on/{max(1, frames)}"
        if self.motion_easing in {"linear", "none", "off"}:
            return linear
        if self.motion_easing in {"smoothstep", "ease", "ease_in_out", "ease-in-out"}:
            return f"({linear})*({linear})*(3-2*({linear}))"
        return linear

    def _motion_style(self, metadata: dict[str, Any]) -> str:
        explicit = self._metadata_motion_style(metadata)
        if explicit:
            return self._stable_motion_style(explicit)
        if self.motion_style and self.motion_style not in {"auto", "legacy"}:
            return self._stable_motion_style(self.motion_style)
        if self.motion_styles:
            material = str(metadata.get("shot_id") or metadata.get("index") or metadata.get("shot_title") or "")
            digits = re.findall(r"\d+", material)
            index = int(digits[-1]) if digits else sum(ord(char) for char in material)
            return self._stable_motion_style(self.motion_styles[index % len(self.motion_styles)])
        return self._stable_motion_style("legacy")

    def _stable_motion_style(self, style: str) -> str:
        style = str(style or "").strip().lower()
        if not self.stable_motion_only:
            return style
        if style in {
            "zoom_in",
            "zoom_in_center",
            "push_in",
            "dolly_in",
            "zoom_out",
            "zoom_out_center",
            "pull_out",
            "dolly_out",
            "zoom_in_left",
            "push_in_left",
            "zoom_in_right",
            "push_in_right",
        }:
            return style
        return self.stable_motion_style

    def _metadata_motion_style(self, metadata: dict[str, Any]) -> str:
        for key in ("motion_style", "display_motion", "display_style"):
            value = str(metadata.get(key) or "").strip().lower()
            if value:
                return value
        visual = metadata.get("visual_directive")
        if isinstance(visual, dict):
            for key in ("motion_style", "display_motion", "display_style"):
                value = str(visual.get(key) or "").strip().lower()
                if value:
                    return value
        return ""


    def _motion_direction(self, metadata: dict[str, Any]) -> str:
        if self.motion_direction != "alternate":
            return self.motion_direction
        material = str(metadata.get("shot_id") or metadata.get("index") or metadata.get("shot_title") or "")
        digits = re.findall(r"\d+", material)
        if digits:
            return "up" if int(digits[-1]) % 2 == 0 else "down"
        return "down" if sum(ord(char) for char in material) % 2 else "up"

    def _motion_metadata(self, metadata: dict[str, Any]) -> dict[str, Any]:
        return {
            "enabled": self.motion_enabled,
            "zoom": self.motion_zoom,
            "axis": self.motion_axis,
            "direction": self._motion_direction(metadata),
            "style": self._motion_style(metadata),
            "render_mode": self.motion_render_mode,
            "oversample": self.motion_oversample,
            "easing": self.motion_easing,
        }

    def _subtitle_start_offset(self, audio_path: Path | None) -> float:
        return self.audio_lead_in_seconds if audio_path is not None else 0.0

    def _subtitle_end_padding(self, audio_path: Path | None) -> float:
        return self.audio_tail_silence_seconds if audio_path is not None else 0.0

    def _clip_audio_filter(self) -> str:
        filters: list[str] = []
        if self.audio_lead_in_seconds > 0:
            delay_ms = int(round(self.audio_lead_in_seconds * 1000))
            filters.append(f"adelay={delay_ms}:all=1")
        filters.append("apad")
        return ",".join(filters)

    def _burned_subtitle_command(
        self,
        ffmpeg_exe: str,
        image_path: Path,
        output_path: Path,
        ass_path: Path,
        duration: float,
        audio_path: Path | None,
        metadata: dict[str, Any],
    ) -> list[str]:
        filter_graph = f"{self._base_video_filter(duration, metadata)},{self._subtitles_filter(ass_path)}"
        command = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            str(self.ffmpeg_threads),
            "-filter_threads",
            str(self.filter_threads),
            "-loop",
            "1",
            "-framerate",
            str(self.fps),
            "-i",
            str(image_path),
        ]
        if audio_path is not None:
            command.extend(["-i", str(audio_path)])
        command.extend(
            [
            "-t",
            f"{duration:.3f}",
            "-map",
            "0:v:0",
            ]
        )
        if audio_path is not None:
            command.extend(["-map", "1:a:0"])
        command.extend(
            [
            "-vf",
            filter_graph,
            ]
        )
        if audio_path is not None:
            command.extend(["-af", self._clip_audio_filter()])
        command.extend(
            [
            "-r",
            str(self.fps),
            "-c:v",
            "libx264",
            "-threads",
            str(self.ffmpeg_threads),
            "-preset",
            "veryfast",
            "-crf",
            "18",
            ]
        )
        if audio_path is not None:
            command.extend(["-c:a", "aac", "-b:a", "128k"])
        command.extend(
            [
            "-movflags",
            "+faststart",
            str(output_path),
            ]
        )
        return command

    def _subtitles_filter(self, ass_path: Path) -> str:
        filter_text = f"subtitles={_ffmpeg_filter_path(ass_path)}"
        if self.font_file:
            font_file = Path(self.font_file)
            if not font_file.is_absolute():
                font_file = Path.cwd() / font_file
            filter_text += f":fontsdir={_ffmpeg_filter_path(font_file.parent)}"
        return filter_text

    def _soft_subtitle_command(
        self,
        ffmpeg_exe: str,
        image_path: Path,
        output_path: Path,
        srt_path: Path,
        duration: float,
        audio_path: Path | None,
        metadata: dict[str, Any],
    ) -> list[str]:
        command = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            str(self.ffmpeg_threads),
            "-filter_threads",
            str(self.filter_threads),
            "-loop",
            "1",
            "-framerate",
            str(self.fps),
            "-i",
            str(image_path),
            "-f",
            "srt",
            "-i",
            str(srt_path),
        ]
        if audio_path is not None:
            command.extend(["-i", str(audio_path)])
        command.extend(
            [
            "-t",
            f"{duration:.3f}",
            "-map",
            "0:v:0",
            ]
        )
        if audio_path is not None:
            command.extend(["-map", "2:a:0"])
        command.extend(
            [
            "-map",
            "1:s:0",
            "-vf",
            self._base_video_filter(duration, metadata),
            ]
        )
        if audio_path is not None:
            command.extend(["-af", self._clip_audio_filter()])
        command.extend(
            [
            "-r",
            str(self.fps),
            "-c:v",
            "libx264",
            "-threads",
            str(self.ffmpeg_threads),
            "-preset",
            "veryfast",
            "-crf",
            "18",
            ]
        )
        if audio_path is not None:
            command.extend(["-c:a", "aac", "-b:a", "128k"])
        command.extend(
            [
            "-c:s",
            "mov_text",
            "-metadata:s:s:0",
            "language=chi",
            "-disposition:s:0",
            "default",
            "-movflags",
            "+faststart",
            str(output_path),
            ]
        )
        return command

    def _plain_video_command(
        self,
        ffmpeg_exe: str,
        image_path: Path,
        output_path: Path,
        duration: float,
        audio_path: Path | None,
        metadata: dict[str, Any],
    ) -> list[str]:
        command = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            str(self.ffmpeg_threads),
            "-filter_threads",
            str(self.filter_threads),
            "-loop",
            "1",
            "-framerate",
            str(self.fps),
            "-i",
            str(image_path),
        ]
        if audio_path is not None:
            command.extend(["-i", str(audio_path)])
        command.extend(
            [
                "-t",
                f"{duration:.3f}",
                "-map",
                "0:v:0",
            ]
        )
        if audio_path is not None:
            command.extend(["-map", "1:a:0"])
        command.extend(["-vf", self._base_video_filter(duration, metadata)])
        if audio_path is not None:
            command.extend(["-af", self._clip_audio_filter()])
        command.extend(
            [
                "-r",
                str(self.fps),
                "-c:v",
                "libx264",
                "-threads",
                str(self.ffmpeg_threads),
                "-preset",
                "veryfast",
                "-crf",
                "18",
            ]
        )
        if audio_path is not None:
            command.extend(["-c:a", "aac", "-b:a", "128k"])
        command.extend(["-movflags", "+faststart", str(output_path)])
        return command


class NarratedMontageVideoProvider(StaticSlideshowVideoProvider):
    """Render several editorial keyframes under one continuous narration segment."""

    provider_name = "narrated_montage"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        config = config or {}
        self.min_beat_seconds = _bounded_float(
            config.get("min_beat_seconds"), default=0.75, minimum=0.25, maximum=4.0
        )

    def generate(
        self,
        image_path: Path,
        output_path: Path,
        *,
        prompt: str,
        duration_seconds: float,
        audio_paths: list[Path] | None = None,
        reference_images: list[Path] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        ffmpeg_exe = _ffmpeg_executable()
        if ffmpeg_exe is None:
            raise RuntimeError("ffmpeg is not available on PATH")
        metadata = dict(metadata or {})
        sync_duration = _positive_float(metadata.get("sync_duration_seconds"), default=0.0)
        duration = max(0.05, sync_duration or duration_seconds)
        keyframes = self._keyframe_records(image_path, metadata)
        beat_durations = self._beat_durations(keyframes, duration)
        ensure_dir(output_path.parent)

        command = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            str(self.ffmpeg_threads),
            "-filter_threads",
            str(self.filter_threads),
            "-filter_complex_threads",
            str(self.filter_complex_threads),
        ]
        for record, seconds in zip(keyframes, beat_durations):
            command.extend(
                ["-loop", "1", "-framerate", str(self.fps), "-t", f"{seconds:.6f}", "-i", record["path"]]
            )

        filters: list[str] = []
        labels: list[str] = []
        for index, (record, seconds) in enumerate(zip(keyframes, beat_durations)):
            beat_metadata = {**metadata, "motion_style": record.get("motion_style") or ""}
            label = f"v{index}"
            filters.append(
                f"[{index}:v]{self._base_video_filter(seconds, beat_metadata)},"
                f"fps={self.fps},trim=duration={seconds:.6f},setpts=PTS-STARTPTS[{label}]"
            )
            labels.append(f"[{label}]")
        filters.append(
            "".join(labels)
            + f"concat=n={len(labels)}:v=1:a=0,trim=duration={duration:.6f},setpts=PTS-STARTPTS[v]"
        )
        command.extend(
            [
                "-filter_complex",
                ";".join(filters),
                "-map",
                "[v]",
                "-an",
                "-t",
                f"{duration:.6f}",
                "-r",
                str(self.fps),
                "-c:v",
                "libx264",
                "-threads",
                str(self.ffmpeg_threads),
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
        _run_command(
            command,
            env=_ffmpeg_env(),
            srun=self.srun,
            job_name=str(metadata.get("shot_id") or "shortdrama_montage"),
        )
        return AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="video",
            metadata={
                **metadata,
                "duration_seconds": duration,
                "montage_keyframes": keyframes,
                "montage_beat_durations": [round(value, 6) for value in beat_durations],
                "montage_cut_count": max(0, len(keyframes) - 1),
                "audio_paths": [str(path) for path in audio_paths or []],
                "reference_images": [str(path) for path in reference_images or []],
            },
        )

    def _keyframe_records(self, image_path: Path, metadata: dict[str, Any]) -> list[dict[str, Any]]:
        records = [{"path": str(image_path), "duration_weight": 1.0, "motion_style": ""}]
        supplied = metadata.get("montage_keyframes")
        if isinstance(supplied, list):
            for item in supplied:
                if not isinstance(item, dict):
                    continue
                path = Path(str(item.get("path") or ""))
                if not path.exists():
                    continue
                if path.resolve() == image_path.resolve():
                    records[0].update(
                        {
                            "id": str(item.get("id") or ""),
                            "description": str(item.get("description") or ""),
                            "emphasis": str(item.get("emphasis") or ""),
                            "duration_weight": max(
                                0.2, _positive_float(item.get("duration_weight"), default=1.0)
                            ),
                            "motion_style": str(item.get("motion_style") or ""),
                            "transition": str(item.get("transition") or "cut"),
                        }
                    )
                    continue
                records.append(
                    {
                        "path": str(path),
                        "id": str(item.get("id") or ""),
                        "description": str(item.get("description") or ""),
                        "emphasis": str(item.get("emphasis") or ""),
                        "duration_weight": max(
                            0.2, _positive_float(item.get("duration_weight"), default=1.0)
                        ),
                        "motion_style": str(item.get("motion_style") or ""),
                        "transition": str(item.get("transition") or "cut"),
                    }
                )
        if not image_path.exists():
            raise FileNotFoundError(f"montage keyframe not found: {image_path}")
        return records

    def _beat_durations(self, records: list[dict[str, Any]], duration: float) -> list[float]:
        if len(records) == 1:
            return [duration]
        minimum = min(self.min_beat_seconds, duration / len(records))
        remainder = max(0.0, duration - minimum * len(records))
        weights = [max(0.2, float(item.get("duration_weight") or 1.0)) for item in records]
        total_weight = sum(weights) or float(len(weights))
        values = [minimum + remainder * weight / total_weight for weight in weights]
        values[-1] += duration - sum(values)
        return values


class FlashbackIntroVideoProvider:
    provider_name = "flashback_intro"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        config = config or {}
        self.config = config
        self.width = int(config.get("width", 1440))
        self.height = int(config.get("height", 1080))
        self.fps = _positive_int(config.get("fps"), default=30)
        self.keyframe_seconds = _positive_float(config.get("keyframe_seconds"), default=0.42)
        self.keyframe_max_seconds = _positive_float(config.get("keyframe_max_seconds"), default=1.5)
        self.cover_min_seconds = _positive_float(config.get("cover_min_seconds"), default=1.4)
        self.cover_target_seconds = _positive_float(config.get("cover_target_seconds"), default=2.0)
        self.cover_fit_mode = str(config.get("cover_fit_mode") or "contain").strip().lower()
        self.padding_seconds = _positive_float(config.get("padding_seconds"), default=0.35)
        self.audio_lead_in_seconds = _bounded_float(
            config.get("audio_lead_in_seconds"),
            default=0.0,
            minimum=0.0,
            maximum=2.0,
        )
        self.audio_tail_silence_seconds = _bounded_float(
            config.get("audio_tail_silence_seconds"),
            default=max(0.0, self.padding_seconds),
            minimum=0.0,
            maximum=3.0,
        )
        self.max_keyframes = _positive_int(config.get("max_keyframes"), default=4)
        self.transition_duration_seconds = _bounded_float(
            config.get("transition_duration_seconds"),
            default=0.16,
            minimum=0.0,
            maximum=0.6,
        )
        configured_transitions = config.get("transition_types")
        self.transition_types = (
            [str(value).strip() for value in configured_transitions if str(value).strip()]
            if isinstance(configured_transitions, list)
            else ["fadefast", "hblur", "dissolve", "smoothleft"]
        )
        self.video_crf = str(config.get("crf", "18") or "18")
        self.video_preset = str(config.get("preset", "veryfast") or "veryfast")
        self.audio_bitrate = str(config.get("audio_bitrate", "128k") or "128k")
        self.srun = _srun_config(config)
        self.ffmpeg_threads = _positive_int(
            config.get("ffmpeg_threads"),
            default=_positive_int(self.srun.get("cpus_per_task"), default=1),
        )
        self.filter_threads = _positive_int(
            config.get("filter_threads"),
            default=max(1, min(4, self.ffmpeg_threads)),
        )

    def generate(
        self,
        keyframe_paths: list[Path],
        cover_path: Path,
        output_path: Path,
        *,
        audio_path: Path | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        ffmpeg_exe = _ffmpeg_executable()
        if ffmpeg_exe is None:
            raise RuntimeError("ffmpeg is not available on PATH")
        if not cover_path.exists():
            raise FileNotFoundError(f"cover image not found: {cover_path}")

        metadata = metadata or {}
        keyframes = [path for path in keyframe_paths if path.exists()]
        keyframes = keyframes[: self.max_keyframes]
        audio = audio_path if audio_path is not None and _is_media_audio_path(audio_path) and audio_path.exists() else None
        audio_duration = _probe_duration(audio) if audio is not None else 0.0
        sync_duration = _positive_float(metadata.get("sync_duration_seconds") if metadata else None, default=0.0)
        if sync_duration <= 0:
            sync_duration = _positive_float(self.config.get("sync_duration_seconds"), default=0.0)
        duration = max(
            0.05,
            sync_duration,
            audio_duration + self.audio_lead_in_seconds + self.audio_tail_silence_seconds,
            self.cover_min_seconds,
        )
        keyframes, frame_seconds, cover_seconds = self._timeline(keyframes, duration)
        segments = [(path, frame_seconds, True) for path in keyframes]
        segments.append((cover_path, cover_seconds, False))
        transition_duration = min(
            self.transition_duration_seconds,
            max(0.0, min((seconds for _path, seconds, _flash in segments), default=0.0) * 0.35),
        )
        if len(segments) < 2:
            transition_duration = 0.0
        render_segments = list(segments)
        if transition_duration > 0:
            last_path, last_seconds, last_flash = render_segments[-1]
            render_segments[-1] = (
                last_path,
                last_seconds + transition_duration * (len(render_segments) - 1),
                last_flash,
            )

        ensure_dir(output_path.parent)
        command = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            str(self.ffmpeg_threads),
            "-filter_threads",
            str(self.filter_threads),
        ]
        for path, seconds, _flash in render_segments:
            command.extend(["-loop", "1", "-t", f"{seconds:.3f}", "-i", str(path)])
        if audio is not None:
            command.extend(["-i", str(audio)])

        filter_parts: list[str] = []
        labels: list[str] = []
        for index, (_path, seconds, flash) in enumerate(render_segments):
            filters = [
                f"[{index}:v]{self._image_fit_filter(flash=flash)}",
                "setsar=1",
                "format=yuv420p",
                f"trim=duration={seconds:.3f}",
                "setpts=PTS-STARTPTS",
                # FFmpeg 7 clears the filter-link frame_rate metadata after
                # setpts. xfade rejects that link as 1/0 even when an fps
                # filter ran earlier. Reassert CFR after timestamp reset so
                # every xfade input has the required matching frame rate.
                f"fps={self.fps}",
            ]
            if flash and transition_duration <= 0:
                out_start = max(0.0, seconds - 0.10)
                filters.extend(
                    [
                        "eq=contrast=1.08:saturation=0.78",
                        "fade=t=in:st=0:d=0.055:color=white",
                        f"fade=t=out:st={out_start:.3f}:d=0.100:color=white",
                    ]
                )
            elif transition_duration <= 0:
                filters.append("fade=t=in:st=0:d=0.180:color=white")
            label = f"v{index}"
            filter_parts.append(",".join(filters) + f"[{label}]")
            labels.append(f"[{label}]")
        if transition_duration > 0:
            current = labels[0]
            elapsed = render_segments[0][1]
            for index in range(1, len(labels)):
                transition = self.transition_types[(index - 1) % len(self.transition_types)]
                offset = max(0.01, elapsed - transition_duration)
                output_label = "vout" if index == len(labels) - 1 else f"vx{index}"
                filter_parts.append(
                    f"{current}{labels[index]}xfade=transition={transition}:"
                    f"duration={transition_duration:.3f}:offset={offset:.3f}[{output_label}]"
                )
                current = f"[{output_label}]"
                elapsed = elapsed + render_segments[index][1] - transition_duration
            filter_parts.append(f"{current}trim=duration={duration:.3f},setpts=PTS-STARTPTS[v]")
        else:
            filter_parts.append("".join(labels) + f"concat=n={len(labels)}:v=1:a=0[v]")

        command.extend(["-filter_complex", ";".join(filter_parts), "-map", "[v]"])
        if audio is not None:
            audio_index = len(segments)
            command.extend(["-map", f"{audio_index}:a:0", "-af", self._audio_filter()])
        else:
            command.append("-an")
        command.extend(
            [
                "-t",
                f"{duration:.3f}",
                "-r",
                str(self.fps),
                "-c:v",
                "libx264",
                "-threads",
                str(self.ffmpeg_threads),
                "-preset",
                self.video_preset,
                "-crf",
                self.video_crf,
                "-pix_fmt",
                "yuv420p",
            ]
        )
        if audio is not None:
            command.extend(["-c:a", "aac", "-b:a", self.audio_bitrate])
        command.extend(["-movflags", "+faststart", str(output_path)])
        try:
            _run_command(
                command,
                env=_ffmpeg_env(),
                srun=self.srun,
                job_name=str(metadata.get("job_name") or "shortdrama_intro"),
            )
        except subprocess.CalledProcessError:
            if len(segments) <= 1:
                raise
            print("[intro] filter graph render failed; retrying intro with segment concat", flush=True)
            self._generate_with_segment_concat(
                ffmpeg_exe,
                segments,
                output_path,
                audio=audio,
                duration=duration,
                metadata=metadata,
            )
        actual_duration = _probe_duration(output_path)
        if len(segments) > 1 and actual_duration < max(0.05, duration - 0.25):
            print("[intro] filter graph render produced invalid media; retrying intro with segment concat", flush=True)
            self._generate_with_segment_concat(
                ffmpeg_exe,
                segments,
                output_path,
                audio=audio,
                duration=duration,
                metadata=metadata,
            )
        return AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="intro_video",
            metadata={
                "duration_seconds": duration,
                "keyframe_seconds": frame_seconds,
                "cover_seconds": cover_seconds,
                "cover_path": str(cover_path),
                "cover_fit_mode": self.cover_fit_mode,
                "keyframes": [str(path) for path in keyframes],
                "audio_path": str(audio) if audio is not None else "",
                "audio_lead_in_seconds": self.audio_lead_in_seconds if audio is not None else 0.0,
                "audio_tail_silence_seconds": self.audio_tail_silence_seconds if audio is not None else 0.0,
                **metadata,
            },
        )

    def _timeline(self, keyframes: list[Path], duration: float) -> tuple[list[Path], float, float]:
        """Spread flashbacks across the intro, then settle briefly on the cover."""
        duration = max(0.05, float(duration))
        if not keyframes:
            return [], 0.0, duration

        minimum_cover = min(self.cover_min_seconds, duration)
        desired_cover = min(max(minimum_cover, self.cover_target_seconds), duration)
        available_flash = max(0.0, duration - minimum_cover)
        max_frame_seconds = max(self.keyframe_seconds, self.keyframe_max_seconds)
        desired_flash = max(len(keyframes) * self.keyframe_seconds, duration - desired_cover)
        flash_duration = min(available_flash, len(keyframes) * max_frame_seconds, desired_flash)
        if flash_duration < self.keyframe_seconds:
            return [], 0.0, duration

        keep_count = min(len(keyframes), int(flash_duration // self.keyframe_seconds))
        keyframes = keyframes[:keep_count]
        frame_seconds = min(max_frame_seconds, flash_duration / keep_count)
        cover_seconds = max(0.05, duration - frame_seconds * keep_count)
        return keyframes, frame_seconds, cover_seconds

    def _image_fit_filter(self, *, flash: bool) -> str:
        if not flash and self.cover_fit_mode in {"contain", "fit", "pad"}:
            return (
                f"scale={self.width}:{self.height}:force_original_aspect_ratio=decrease:flags=lanczos,"
                f"pad={self.width}:{self.height}:(ow-iw)/2:(oh-ih)/2:color=black"
            )
        return (
            f"scale={self.width}:{self.height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={self.width}:{self.height}"
        )

    def _generate_with_segment_concat(
        self,
        ffmpeg_exe: str,
        segments: list[tuple[Path, float, bool]],
        output_path: Path,
        *,
        audio: Path | None,
        duration: float,
        metadata: dict[str, Any],
    ) -> None:
        segment_dir = ensure_dir(output_path.parent / f".{output_path.stem}_segments")
        segment_paths: list[Path] = []
        for index, (image_path, seconds, flash) in enumerate(segments):
            segment_path = segment_dir / f"{index:03d}.mp4"
            filters = [
                self._image_fit_filter(flash=flash),
                "setsar=1",
                f"fps={self.fps}",
                "format=yuv420p",
            ]
            if flash:
                out_start = max(0.0, seconds - 0.10)
                filters.extend(
                    [
                        "eq=contrast=1.08:saturation=0.78",
                        "fade=t=in:st=0:d=0.055:color=white",
                        f"fade=t=out:st={out_start:.3f}:d=0.100:color=white",
                    ]
                )
            else:
                filters.append("fade=t=in:st=0:d=0.180:color=white")
            _run_command(
                [
                    ffmpeg_exe,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-threads",
                    str(self.ffmpeg_threads),
                    "-filter_threads",
                    str(self.filter_threads),
                    "-loop",
                    "1",
                    "-t",
                    f"{seconds:.3f}",
                    "-i",
                    str(image_path),
                    "-vf",
                    ",".join(filters),
                    "-an",
                    "-t",
                    f"{seconds:.3f}",
                    "-r",
                    str(self.fps),
                    "-c:v",
                    "libx264",
                    "-threads",
                    str(self.ffmpeg_threads),
                    "-preset",
                    self.video_preset,
                    "-crf",
                    self.video_crf,
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(segment_path),
                ],
                env=_ffmpeg_env(),
                srun=self.srun,
                job_name=str(metadata.get("job_name") or "shortdrama_intro_segment"),
            )
            segment_paths.append(segment_path)

        concat_file = segment_dir / "concat.txt"
        write_text(
            concat_file,
            "\n".join(f"file {shlex.quote(str(path.resolve()))}" for path in segment_paths) + "\n",
        )
        video_only_path = segment_dir / "video_only.mp4"
        _run_command(
            [
                ffmpeg_exe,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-threads",
                str(self.ffmpeg_threads),
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_file),
                "-an",
                "-c:v",
                "copy",
                "-movflags",
                "+faststart",
                str(video_only_path),
            ],
            env=_ffmpeg_env(),
            srun=self.srun,
            job_name=str(metadata.get("job_name") or "shortdrama_intro_concat"),
        )
        mux_command = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            str(self.ffmpeg_threads),
            "-i",
            str(video_only_path),
        ]
        if audio is not None:
            mux_command.extend(["-i", str(audio)])
        mux_command.extend(["-map", "0:v:0"])
        if audio is not None:
            mux_command.extend(["-map", "1:a:0", "-af", self._audio_filter()])
        else:
            mux_command.append("-an")
        mux_command.extend(
            [
                "-t",
                f"{duration:.3f}",
                "-c:v",
                "copy",
            ]
        )
        if audio is not None:
            mux_command.extend(["-c:a", "aac", "-b:a", self.audio_bitrate])
        mux_command.extend(["-movflags", "+faststart", str(output_path)])
        _run_command(
            mux_command,
            env=_ffmpeg_env(),
            srun=self.srun,
            job_name=str(metadata.get("job_name") or "shortdrama_intro_mux"),
        )

    def _audio_filter(self) -> str:
        filters: list[str] = []
        if self.audio_lead_in_seconds > 0:
            delay_ms = int(round(self.audio_lead_in_seconds * 1000))
            filters.append(f"adelay={delay_ms}:all=1")
        filters.append("apad")
        return ",".join(filters)


class FFmpegVideoJoiner(VideoJoiner):
    provider_name = "ffmpeg_joiner"
    default_transition_types = [
        "fade",
        "dissolve",
        "fadefast",
        "fadeslow",
        "fadeblack",
        "fadewhite",
        "hblur",
        "wipeleft",
        "wiperight",
        "wipeup",
        "wipedown",
        "wipetl",
        "wipetr",
        "wipebl",
        "wipebr",
        "slideleft",
        "slideright",
        "slideup",
        "slidedown",
        "smoothleft",
        "smoothright",
        "smoothup",
        "smoothdown",
        "coverleft",
        "coverright",
        "coverup",
        "coverdown",
        "revealleft",
        "revealright",
        "revealup",
        "revealdown",
        "circleopen",
        "circleclose",
        "radial",
        "rectcrop",
        "zoomin",
    ]

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        config = config or {}
        self.config = dict(config)
        self.srun = _srun_config(config)
        join_mode = str(config.get("mode") or config.get("join_mode") or "transitions")
        self.join_mode = join_mode.strip().lower().replace("-", "_")
        self.hard_cut_enabled = self.join_mode in {"cut", "hardcut", "hard_cut"}
        transition_cfg = config.get("transition") if isinstance(config.get("transition"), dict) else {}
        self.transition_enabled = bool(
            transition_cfg.get("enabled", config.get("transition_enabled", False))
        ) and not self.hard_cut_enabled
        self.transition_duration = _positive_float(
            transition_cfg.get("duration_seconds", config.get("transition_duration_seconds")),
            default=0.45,
        )
        self.transition_types = _string_list(
            transition_cfg.get(
                "types",
                config.get("transition_types", self.default_transition_types),
            )
        )
        self.model_transition_enabled = bool(
            transition_cfg.get("model_selected", config.get("model_selected_transitions", True))
        )
        self.fps = _positive_int(transition_cfg.get("fps", config.get("fps")), default=24)
        self.ffmpeg_threads = _positive_int(
            config.get("ffmpeg_threads"),
            default=_positive_int(self.srun.get("cpus_per_task"), default=1),
        )
        self.filter_threads = _positive_int(
            config.get("filter_threads"),
            default=max(1, min(4, self.ffmpeg_threads)),
        )
        self.filter_complex_threads = _positive_int(
            config.get("filter_complex_threads"),
            default=self.filter_threads,
        )
        self.transition_batch_size = max(
            2,
            _positive_int(config.get("transition_batch_size"), default=4),
        )
        available_cpus = (
            _positive_int(self.srun.get("cpus_per_task"), default=1)
            if self.srun.get("enabled")
            else max(1, min(8, os.cpu_count() or 1))
        )
        worker_capacity = max(1, available_cpus // max(1, self.ffmpeg_threads))
        self.parallel_ffmpeg_workers = max(
            1,
            min(
                worker_capacity,
                _positive_int(config.get("parallel_ffmpeg_workers"), default=worker_capacity),
            ),
        )
        self.transition_precompose_workers = max(
            1,
            _positive_int(config.get("transition_precompose_workers"), default=6),
        )
        self.output_width = _positive_int(config.get("width"), default=1280)
        self.output_height = _positive_int(config.get("height"), default=720)
        audio_norm = config.get("audio_normalization") if isinstance(config.get("audio_normalization"), dict) else {}
        self.audio_normalization_enabled = bool(
            audio_norm.get("enabled", config.get("audio_normalization_enabled", False))
        )
        # A quiet native ambience track must not be raised to a dialogue LUFS
        # target merely because it belongs to a dialogue-free reaction shot.
        self.normalize_non_dialogue_audio = bool(
            audio_norm.get("normalize_non_dialogue", False)
        )
        self.non_dialogue_audio_gain = _bounded_float(
            audio_norm.get("non_dialogue_gain"),
            default=0.35,
            minimum=0.0,
            maximum=1.0,
        )
        self.audio_normalization_method = str(audio_norm.get("method", "loudnorm") or "loudnorm").strip().lower()
        self.audio_target_i = _bounded_float(audio_norm.get("target_i"), default=-18.0, minimum=-36.0, maximum=-8.0)
        self.audio_target_lra = _bounded_float(audio_norm.get("target_lra"), default=11.0, minimum=1.0, maximum=50.0)
        self.audio_target_tp = _bounded_float(audio_norm.get("target_tp"), default=-2.0, minimum=-9.0, maximum=0.0)
        self.audio_sample_rate = _positive_int(audio_norm.get("sample_rate"), default=48000)
        self.audio_channel_layout = str(audio_norm.get("channel_layout", "stereo") or "stereo").strip()
        self.audio_final_limiter = bool(audio_norm.get("final_limiter", True))
        self.audio_limiter_limit = _bounded_float(audio_norm.get("limiter_limit"), default=0.95, minimum=0.1, maximum=1.0)
        self.audio_bitrate = str(audio_norm.get("audio_bitrate", config.get("audio_bitrate", "192k")) or "192k")
        audio_transition = (
            config.get("audio_transition")
            if isinstance(config.get("audio_transition"), dict)
            else {}
        )
        self.audio_crossfade_curve1 = _audio_fade_curve(audio_transition.get("curve1"), default="qsin")
        self.audio_crossfade_curve2 = _audio_fade_curve(audio_transition.get("curve2"), default="qsin")
        self.audio_edge_fade_seconds = _bounded_float(
            audio_transition.get("edge_fade_seconds"),
            default=0.10,
            minimum=0.0,
            maximum=0.6,
        )
        self.audio_edge_fade_curve = _audio_fade_curve(audio_transition.get("edge_fade_curve"), default="qsin")
        self.progress_callback = None

    def _report_progress(self, event: str, **details: Any) -> None:
        callback = self.progress_callback
        if not callable(callback):
            return
        try:
            callback({"event": event, **details})
        except Exception as error:
            print(f"[warning] joiner progress callback failed: {type(error).__name__}: {error}", flush=True)

    def _assembly_output_path(self, output_path: Path) -> Path:
        """Spill large final muxes to local disk when the shared FS is full."""
        threshold = _positive_int(
            self.config.get("local_spool_free_space_threshold_bytes"),
            default=512 * 1024 * 1024,
        )
        try:
            free_bytes = shutil.disk_usage(output_path.parent).free
        except OSError:
            free_bytes = threshold
        if free_bytes >= threshold:
            return output_path
        spool_root = Path(
            str(
                self.config.get("local_spool_root")
                or os.environ.get("SHORTDRAMA_FINAL_SPOOL_ROOT")
                or "/tmp/shortdrama_final_spool"
            )
        ).expanduser()
        run_id = output_path.parent.parent.name or "run"
        actual = spool_root / run_id / output_path.name
        ensure_dir(actual.parent)
        print(
            f"[ffmpeg-spool] shared filesystem free={free_bytes}; writing final to {actual}",
            flush=True,
        )
        return actual

    @staticmethod
    def _publish_spooled_output(actual_path: Path, output_path: Path) -> None:
        if actual_path == output_path:
            return
        link_path = output_path.with_name(f".{output_path.name}.spool-link")
        link_path.unlink(missing_ok=True)
        link_path.symlink_to(actual_path)
        os.replace(link_path, output_path)

    def concat(
        self,
        video_paths: list[Path],
        output_path: Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        if not video_paths:
            raise ValueError("video_paths must not be empty")
        ffmpeg_exe = _ffmpeg_executable()
        if ffmpeg_exe is None:
            raise RuntimeError("ffmpeg is not available on PATH")

        ensure_dir(output_path.parent)
        if self.hard_cut_enabled and len(video_paths) > 1:
            return self._concat_hard_cut(
                ffmpeg_exe,
                video_paths,
                output_path,
                metadata=metadata,
            )
        if self.transition_enabled and len(video_paths) > 1:
            try:
                if len(video_paths) > self.transition_batch_size:
                    transitioned = self._concat_with_transitions_batched(
                        ffmpeg_exe,
                        video_paths,
                        output_path,
                        metadata=metadata,
                    )
                else:
                    transitioned = self._concat_with_transitions(
                        ffmpeg_exe,
                        video_paths,
                        output_path,
                        metadata=metadata,
                    )
            except subprocess.CalledProcessError as error:
                output = str(error.output or "")
                if not _is_retryable_ffmpeg_resource_failure(output):
                    raise
                print(
                    "[fallback] transition graph exceeded local ffmpeg resources; "
                    "using serial re-encode concat for a synchronized timeline",
                    flush=True,
                )
                fallback_metadata = {
                    **(metadata or {}),
                    "transition_fallback": "serial_reencode_after_ffmpeg_resource_limit",
                }
                return self._concat_serial_reencode(
                    ffmpeg_exe,
                    video_paths,
                    output_path,
                    metadata=fallback_metadata,
                )
            if transitioned is not None:
                return transitioned
        if self.audio_normalization_enabled and len(video_paths) > 1:
            normalized = self._concat_reencode(ffmpeg_exe, video_paths, output_path, metadata=metadata)
            if normalized is not None:
                return normalized
        return self._concat_copy(ffmpeg_exe, video_paths, output_path, metadata=metadata)

    def prepare_transition_groups(
        self,
        video_groups: list[list[Path]],
        output_dir: Path,
        *,
        transition_specs: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> list[Path]:
        """Pre-render independent groups without joining their boundaries."""
        if not video_groups:
            return []
        if not self.transition_enabled:
            raise RuntimeError("transition precomposition requires transitions to be enabled")
        ffmpeg_exe = _ffmpeg_executable()
        if ffmpeg_exe is None:
            raise RuntimeError("ffmpeg is not available on PATH")
        ensure_dir(output_dir)
        specs = list(transition_specs or [])
        commands: list[list[str]] = []
        rendered: list[tuple[list[Path], Path, list[str]]] = []
        outputs: list[Path] = []
        source_offset = 0
        for group_index, group in enumerate(video_groups):
            paths = [Path(path) for path in group]
            if not paths:
                continue
            if len(paths) == 1:
                outputs.append(paths[0])
                source_offset += 1
                continue
            output_path = output_dir / f"group_{group_index:04d}.mp4"
            prepared = self._build_transition_command(
                ffmpeg_exe,
                paths,
                output_path,
                metadata={
                    **(metadata or {}),
                    "shot_transitions": specs[
                        source_offset : source_offset + len(paths) - 1
                    ],
                },
            )
            if prepared is None:
                raise RuntimeError("transition precomposition returned no command")
            command, _transition_metadata = prepared
            commands.append(command)
            rendered.append((paths, output_path, command))
            outputs.append(output_path)
            source_offset += len(paths)

        if commands:
            workers = min(len(commands), self.transition_precompose_workers)
            precompose_srun = dict(self.srun)
            if precompose_srun.get("enabled"):
                precompose_srun["cpus_per_task"] = max(
                    _positive_int(precompose_srun.get("cpus_per_task"), default=1),
                    workers * max(1, self.ffmpeg_threads),
                )
            _run_command_batch(
                commands,
                script_path=output_dir / "render_precomposed_groups.sh",
                parallel_workers=workers,
                env=_ffmpeg_env(),
                srun=precompose_srun,
                job_name="shortdrama_xfade_precompose",
            )
            for source_paths, output_path, command in rendered:
                self._validate_transition_output(source_paths, output_path, command)
        return outputs

    def _concat_copy(
        self,
        ffmpeg_exe: str,
        video_paths: list[Path],
        output_path: Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        concat_file = output_path.with_suffix(".concat.txt")
        lines = []
        for path in video_paths:
            escaped = str(path.resolve()).replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        write_text(concat_file, "\n".join(lines) + "\n")
        _run_command(
            [
                ffmpeg_exe,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_file),
                "-map",
                "0",
                "-c",
                "copy",
                str(output_path),
            ],
            srun=self.srun,
            job_name="shortdrama_concat",
        )
        return AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="final_video",
            metadata={"clip_count": len(video_paths), **(metadata or {})},
        )

    def _concat_hard_cut(
        self,
        ffmpeg_exe: str,
        video_paths: list[Path],
        output_path: Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        """Join standardized clips without decoding video while smoothing audio cuts."""
        published_output_path = output_path
        output_path = self._assembly_output_path(output_path)
        concat_file = output_path.with_suffix(".concat.txt")
        durations = [
            max(0.05, _frame_aligned_duration(_probe_video_duration(path), self.fps))
            for path in video_paths
        ]
        lines = []
        for path, duration in zip(video_paths, durations, strict=True):
            escaped = str(path.resolve()).replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
            # The concat demuxer otherwise advances by the longest stream in
            # each MP4. AAC commonly extends ~80 ms beyond its video stream,
            # while the dialogue graph below is deliberately trimmed to the
            # video duration. Pinning every boundary to the video stream keeps
            # picture and dialogue from drifting farther apart after each cut.
            lines.append(f"duration {duration:.9f}")
        write_text(concat_file, "\n".join(lines) + "\n")

        command = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
        ]
        joined_label = "ahardcut"
        filter_parts = self._hard_cut_audio_filters(video_paths, durations, metadata, joined_label)
        has_audio = bool(filter_parts)

        if has_audio:
            # Keep video on the concat-demuxer input, but open each source once
            # more for its audio stream. Applying fades per source avoids a
            # click at a hard-cut boundary without ever decoding video.
            for path in video_paths:
                command.extend(["-i", str(path)])
            output_label = joined_label
            if self.audio_final_limiter:
                output_label = "ahardcutout"
                filter_parts.append(
                    f"[{joined_label}]alimiter=limit={self.audio_limiter_limit:.4f}[{output_label}]"
                )
            command.extend(
                [
                    "-filter_complex",
                    ";".join(filter_parts),
                    "-map",
                    "0:v:0",
                    "-map",
                    f"[{output_label}]",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    self.audio_bitrate,
                ]
            )
        else:
            command.extend(["-map", "0:v:0", "-c:v", "copy"])
        command.extend(["-movflags", "+faststart", str(output_path)])
        _run_command(
            command,
            srun=self.srun,
            job_name="shortdrama_hard_cut",
        )
        self._publish_spooled_output(output_path, published_output_path)
        return AssetResult(
            path=published_output_path,
            provider=self.provider_name,
            kind="final_video",
            metadata={
                "clip_count": len(video_paths),
                "join_mode": "hard_cut",
                "video_stream_copy": True,
                "audio_boundaries_smoothed": max(0, len(video_paths) - 1) if has_audio else 0,
                "audio_normalization": self._audio_normalization_metadata(),
                **(metadata or {}),
            },
        )

    def concat_with_background_music(
        self,
        video_paths: list[Path],
        output_path: Path,
        *,
        prepared_music: tuple[dict[str, Any], Path],
        music_config: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        """Hard-cut, normalize dialogue and mix BGM in one audio encode."""
        if not self.hard_cut_enabled:
            raise RuntimeError("one-pass BGM assembly requires hard-cut mode")
        if not video_paths:
            raise ValueError("video_paths must not be empty")
        ffmpeg_exe = _ffmpeg_executable()
        if ffmpeg_exe is None:
            raise RuntimeError("ffmpeg is not available on PATH")
        ensure_dir(output_path.parent)
        published_output_path = output_path
        output_path = self._assembly_output_path(output_path)
        ensure_dir(output_path.parent)
        video_concat_paths = list(video_paths)
        normalized_first_path: Path | None = None
        if len(video_paths) > 1 and bool(
            self.config.get("normalize_first_clip_for_hard_cut", False)
        ):
            normalized_first_path = output_path.with_name(
                f".{output_path.stem}.normalized-first.mp4"
            )
            normalized_first_path.unlink(missing_ok=True)
            target_fps = max(1, int(self.fps))
            video_track_timescale = target_fps * 512
            _run_command(
                [
                    ffmpeg_exe,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(video_paths[0]),
                    "-an",
                    "-vf",
                    (
                        f"scale={self.output_width}:{self.output_height}:"
                        "force_original_aspect_ratio=decrease:flags=lanczos,"
                        f"pad={self.output_width}:{self.output_height}:"
                        "(ow-iw)/2:(oh-ih)/2:color=black,"
                        f"fps={target_fps}"
                    ),
                    "-c:v",
                    "libx264",
                    "-threads",
                    str(self.ffmpeg_threads),
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-video_track_timescale",
                    str(video_track_timescale),
                    "-movflags",
                    "+faststart",
                    str(normalized_first_path),
                ],
                env=_ffmpeg_env(),
                srun=self.srun,
                job_name="shortdrama_hard_cut_intro_normalize",
            )
            video_concat_paths[0] = normalized_first_path
        # Use the actual video duration of the normalized concat inputs for
        # both the picture boundaries and the independently assembled audio
        # timeline. Container duration is unsuitable here because AAC padding
        # makes it longer than the video in otherwise valid per-shot files.
        cached_durations: dict[str, float] = {}
        clip_timeline = (
            metadata.get("clip_timeline")
            if isinstance(metadata, dict) and isinstance(metadata.get("clip_timeline"), list)
            else []
        )
        for item in clip_timeline:
            if not isinstance(item, dict):
                continue
            source_path = str(item.get("path") or "").strip()
            try:
                duration = float(item.get("duration_seconds") or 0.0)
                if duration <= 0:
                    duration = float(item.get("end") or 0.0) - float(item.get("start") or 0.0)
            except (TypeError, ValueError):
                continue
            if source_path and duration > 0:
                cached_durations[str(Path(source_path).resolve())] = duration
        durations = []
        for original_path, concat_path in zip(video_paths, video_concat_paths, strict=True):
            cached_duration = (
                cached_durations.get(str(Path(original_path).resolve()))
                if Path(original_path).resolve() == Path(concat_path).resolve()
                else None
            )
            raw_duration = float(
                cached_duration
                if cached_duration is not None
                else (_probe_video_duration(concat_path) or 0.0)
            )
            durations.append(
                max(0.05, _frame_aligned_duration(raw_duration, self.fps))
            )
        concat_file = output_path.with_suffix(".concat.txt")
        lines = []
        for path, duration in zip(video_concat_paths, durations, strict=True):
            escaped = str(path.resolve()).replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
            lines.append(f"duration {duration:.9f}")
        write_text(concat_file, "\n".join(lines) + "\n")

        track, music_path = prepared_music
        mixer = BackgroundMusicMixer(music_config)
        volume = mixer._mix_volume(track)
        total_duration = sum(durations)
        filters = self._hard_cut_audio_filters(video_paths, durations, metadata, "dialogue")
        has_audio = bool(filters)
        command = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
        ]
        for path in video_paths:
            command.extend(["-i", str(path)])
        command.extend(["-stream_loop", "-1", "-i", str(music_path)])

        dialogue_label = ""
        if has_audio:
            dialogue_label = "dialogue"
            if self.audio_final_limiter:
                filters.append(
                    f"[dialogue]alimiter=limit={self.audio_limiter_limit:.4f}[dialoguemaster]"
                )
                dialogue_label = "dialoguemaster"

        # Use the same frame-aligned durations as the actual audio/video join.
        # Rounded probe/container timestamps can otherwise drift across shots.
        music_timeline = []
        timeline_by_path = {
            str(Path(str(item["path"])).resolve()): item
            for item in clip_timeline if isinstance(item, dict) and item.get("path")
        }
        cursor = 0.0
        for path, duration in zip(video_paths, durations, strict=True):
            item = timeline_by_path.get(str(Path(path).resolve()), {})
            music_timeline.append({**item, "start": cursor, "end": cursor + duration})
            cursor += duration
        music_filters, mix_profile = mixer._music_filters(
            duration_seconds=total_duration,
            has_original_audio=has_audio,
            volume=volume,
            metadata={**(metadata or {}), "clip_timeline": music_timeline},
        )
        music_input = len(video_paths) + 1
        filters.append(f"[{music_input}:a]{','.join(music_filters)}[bgm]")
        mix_inputs = f"[{dialogue_label}][bgm]" if dialogue_label else "[bgm]"
        if dialogue_label:
            filters.append(
                f"{mix_inputs}amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
                "alimiter=limit=0.95[aout]"
            )
        else:
            filters.append("[bgm]alimiter=limit=0.95[aout]")
        command.extend(
            [
                "-filter_complex",
                ";".join(filters),
                "-map",
                "0:v:0",
                "-map",
                "[aout]",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                mixer.audio_bitrate,
                "-t",
                f"{total_duration:.3f}",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
        try:
            _run_command(command, env=_ffmpeg_env(), srun=self.srun, job_name="shortdrama_hard_cut_bgm")
        finally:
            if normalized_first_path is not None:
                normalized_first_path.unlink(missing_ok=True)

        output_video_duration = _probe_video_duration(output_path) or _probe_duration(output_path)
        output_audio_duration = _probe_audio_duration(output_path) or _probe_duration(output_path)
        if (
            output_video_duration <= 0
            or output_audio_duration <= 0
            or abs(output_video_duration - output_audio_duration) > 0.35
            or abs(output_video_duration - total_duration) > 0.35
        ):
            raise RuntimeError(
                "one-pass hard-cut/BGM assembly produced an unsynchronized timeline: "
                f"expected={total_duration:.3f}s video={output_video_duration:.3f}s "
                f"audio={output_audio_duration:.3f}s"
            )
        self._publish_spooled_output(output_path, published_output_path)
        return AssetResult(
            path=published_output_path,
            provider="ffmpeg_hard_cut_bgm",
            kind="final_video",
            metadata={
                **(metadata or {}),
                "clip_count": len(video_paths),
                "join_mode": "hard_cut",
                "video_stream_copy": True,
                "normalized_first_video_track": normalized_first_path is not None,
                "one_pass_audio_package": True,
                "local_spool": str(output_path) if output_path != published_output_path else "",
                "audio_boundaries_smoothed": max(0, len(video_paths) - 1) if has_audio else 0,
                "audio_normalization": self._audio_normalization_metadata(),
                "background_music": {
                    "track_id": track.get("id", ""),
                    "title": track.get("title", ""),
                    "file": str(music_path),
                    "mood": track.get("mood", ""),
                    "tempo": track.get("tempo", ""),
                    "energy": track.get("energy", ""),
                    "bpm": track.get("bpm", ""),
                    "volume": volume,
                    "mix_profile": mix_profile,
                    "fade_in_seconds": mixer.fade_in_seconds,
                    "fade_out_seconds": mixer.fade_out_seconds,
                    "loudness_normalized": mixer.normalize_music_loudness,
                    "music_target_lufs": mixer.music_target_lufs if mixer.normalize_music_loudness else None,
                    "has_original_audio": has_audio,
                    "provider": track.get("provider", "library"),
                    "video_duration_seconds": output_video_duration,
                    "audio_duration_seconds": output_audio_duration,
                    "prompt": track.get("prompt", ""),
                    "model_id": track.get("model_id", ""),
                    "song_id": track.get("song_id", ""),
                },
            },
        )

    def _concat_with_transitions_batched(
        self,
        ffmpeg_exe: str,
        video_paths: list[Path],
        output_path: Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        """Compose long timelines in bounded transition graphs."""
        if self.srun.get("enabled") and not _inside_cpu_allocation():
            return self._concat_transition_tree_in_one_allocation(
                ffmpeg_exe,
                video_paths,
                output_path,
                metadata=metadata,
            )
        segment_dir = output_path.parent / f".{output_path.stem}.transition_batches"
        shutil.rmtree(segment_dir, ignore_errors=True)
        ensure_dir(segment_dir)
        specs = self._transition_specs(metadata)
        units = [
            {"path": path, "start": index, "end": index + 1}
            for index, path in enumerate(video_paths)
        ]
        planned_unit_count = len(units)
        level_batch_counts: list[int] = []
        while planned_unit_count > 1:
            batch_sizes = [
                min(self.transition_batch_size, planned_unit_count - offset)
                for offset in range(0, planned_unit_count, self.transition_batch_size)
            ]
            level_batch_counts.append(sum(1 for size in batch_sizes if size > 1))
            planned_unit_count = len(batch_sizes)
        total_batches = sum(level_batch_counts)
        completed_batches = 0
        self._report_progress(
            "transition_plan",
            level_count=len(level_batch_counts),
            total_batches=total_batches,
            clip_count=len(video_paths),
        )
        level = 0
        try:
            while len(units) > 1:
                next_units: list[dict[str, Any]] = []
                level_commands: list[list[str]] = []
                level_outputs: list[tuple[list[Path], Path, list[str]]] = []
                for batch_index, offset in enumerate(
                    range(0, len(units), self.transition_batch_size)
                ):
                    batch = units[offset : offset + self.transition_batch_size]
                    if len(batch) == 1:
                        next_units.append(batch[0])
                        continue
                    batch_path = segment_dir / f"level_{level:02d}_{batch_index:04d}.mp4"
                    boundary_specs = [
                        specs[int(left["end"]) - 1]
                        if int(left["end"]) - 1 < len(specs)
                        else {}
                        for left in batch[:-1]
                    ]
                    batch_metadata = {
                        **(metadata or {}),
                        "shot_transitions": boundary_specs,
                    }
                    batch_paths = [Path(unit["path"]) for unit in batch]
                    prepared = self._build_transition_command(
                        ffmpeg_exe,
                        batch_paths,
                        batch_path,
                        metadata=batch_metadata,
                    )
                    if prepared is None:
                        raise RuntimeError("batched transition composition returned no output")
                    command, transition_metadata = prepared
                    level_commands.append(command)
                    level_outputs.append((batch_paths, batch_path, command))
                    next_units.append(
                        {
                            "path": batch_path,
                            "start": batch[0]["start"],
                            "end": batch[-1]["end"],
                            "transition": transition_metadata,
                        }
                    )
                if level_commands:
                    self._report_progress(
                        "transition_level_started",
                        level=level + 1,
                        level_count=len(level_batch_counts),
                        level_batches=len(level_commands),
                        completed_batches=completed_batches,
                        total_batches=total_batches,
                    )
                    _run_command_batch(
                        level_commands,
                        script_path=segment_dir / f"render_level_{level:02d}.sh",
                        parallel_workers=self.parallel_ffmpeg_workers,
                        env=_ffmpeg_env(),
                        srun=self.srun,
                        job_name=f"shortdrama_xfade_level_{level:02d}",
                    )
                    for source_paths, batch_path, command in level_outputs:
                        self._validate_transition_output(source_paths, batch_path, command)
                    completed_batches += len(level_commands)
                    self._report_progress(
                        "transition_level_complete",
                        level=level + 1,
                        level_count=len(level_batch_counts),
                        level_batches=len(level_commands),
                        completed_batches=completed_batches,
                        total_batches=total_batches,
                    )
                units = next_units
                level += 1

            shutil.copy2(Path(units[0]["path"]), output_path)
            self._report_progress(
                "transition_complete",
                level_count=len(level_batch_counts),
                completed_batches=completed_batches,
                total_batches=total_batches,
            )
        finally:
            shutil.rmtree(segment_dir, ignore_errors=True)

        video_duration = _probe_video_duration(output_path)
        audio_duration = _probe_audio_duration(output_path)
        if video_duration <= 0 or (
            audio_duration > 0 and abs(video_duration - audio_duration) > 0.35
        ):
            print(
                "[fallback] batched transition timeline is unsynchronized; "
                "rebuilding from source clips with serial normalization: "
                f"video={video_duration:.3f}s audio={audio_duration:.3f}s",
                flush=True,
            )
            output_path.unlink(missing_ok=True)
            return self._concat_serial_reencode(
                ffmpeg_exe,
                video_paths,
                output_path,
                metadata={
                    **(metadata or {}),
                    "transition_fallback": {
                        "reason": "unsynchronized_batched_timeline",
                        "video_duration_seconds": video_duration,
                        "audio_duration_seconds": audio_duration,
                    },
                },
            )
        return AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="final_video",
            metadata={
                **(metadata or {}),
                "clip_count": len(video_paths),
                "batched_transitions": True,
                "transition_batch_size": self.transition_batch_size,
                "transition_levels": level,
                "video_duration_seconds": video_duration,
                "audio_duration_seconds": audio_duration,
            },
        )

    def _concat_transition_tree_in_one_allocation(
        self,
        ffmpeg_exe: str,
        video_paths: list[Path],
        output_path: Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        """Run the unchanged duration-aware tree inside one Slurm allocation."""
        request_path = output_path.with_suffix(output_path.suffix + ".transition-request.json")
        result_path = output_path.with_suffix(output_path.suffix + ".transition-result.json")
        serializable_config = json.loads(json.dumps(self.config, default=str))
        serializable_metadata = json.loads(json.dumps(metadata or {}, default=str))
        write_json(
            request_path,
            {
                "config": serializable_config,
                "ffmpeg_exe": ffmpeg_exe,
                "video_paths": [str(path) for path in video_paths],
                "output_path": str(output_path),
                "metadata": serializable_metadata,
                "result_path": str(result_path),
            },
        )
        try:
            _run_command(
                [
                    "env",
                    "SHORTDRAMA_CPU_ALLOCATION_ACTIVE=1",
                    sys.executable,
                    "-m",
                    "shortdrama_pipeline.media.transition_worker",
                    str(request_path),
                ],
                env=_ffmpeg_env(),
                srun=self.srun,
                job_name="shortdrama_xfade_tree",
            )
            payload = read_json(result_path)
            return AssetResult(
                path=Path(str(payload.get("path") or output_path)),
                provider=str(payload.get("provider") or self.provider_name),
                kind=str(payload.get("kind") or "final_video"),
                metadata=(
                    payload.get("metadata")
                    if isinstance(payload.get("metadata"), dict)
                    else serializable_metadata
                ),
            )
        finally:
            request_path.unlink(missing_ok=True)
            result_path.unlink(missing_ok=True)

    def _concat_serial_reencode(
        self,
        ffmpeg_exe: str,
        video_paths: list[Path],
        output_path: Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        """Normalize one clip at a time, then concatenate a shared timeline."""
        segment_dir = output_path.parent / f".{output_path.stem}.normalized_segments"
        if segment_dir.exists():
            shutil.rmtree(segment_dir)
        ensure_dir(segment_dir)
        normalized_paths: list[Path] = []
        normalization_commands: list[list[str]] = []
        try:
            for index, source_path in enumerate(video_paths):
                video_duration = _probe_video_duration(source_path)
                if video_duration <= 0:
                    raise RuntimeError(f"cannot determine video duration for {source_path}")
                normalized_path = segment_dir / f"{index:04d}.mp4"
                has_audio = _has_audio_stream(source_path)
                command = [
                    ffmpeg_exe,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-threads",
                    str(self.ffmpeg_threads),
                    "-filter_threads",
                    str(self.filter_threads),
                    "-i",
                    str(source_path),
                ]
                if not has_audio:
                    command.extend(
                        [
                            "-f",
                            "lavfi",
                            "-t",
                            f"{video_duration:.6f}",
                            "-i",
                            f"anullsrc=r={self.audio_sample_rate}:cl={self.audio_channel_layout}",
                        ]
                    )
                command.extend(
                    [
                        "-map",
                        "0:v:0",
                        "-map",
                        "0:a:0" if has_audio else "1:a:0",
                        "-vf",
                        (
                            f"scale={self.output_width}:{self.output_height}:"
                            "force_original_aspect_ratio=increase:flags=lanczos,"
                            f"crop={self.output_width}:{self.output_height},setsar=1,"
                            f"fps={self.fps},format=yuv420p,setpts=PTS-STARTPTS"
                        ),
                        "-af",
                        (
                            f"aformat=sample_rates={self.audio_sample_rate}:"
                            f"channel_layouts={self.audio_channel_layout},"
                            "aresample=async=1:first_pts=0,apad"
                        ),
                        "-t",
                        f"{video_duration:.6f}",
                        "-c:v",
                        "libx264",
                        "-threads",
                        str(self.ffmpeg_threads),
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
                        "-ar",
                        str(self.audio_sample_rate),
                        "-avoid_negative_ts",
                        "make_zero",
                        "-movflags",
                        "+faststart",
                        str(normalized_path),
                    ]
                )
                normalization_commands.append(command)
                normalized_paths.append(normalized_path)

            concat_file = segment_dir / "concat.txt"
            lines = []
            for path in normalized_paths:
                escaped = str(path.resolve()).replace("'", "'\\''")
                lines.append(f"file '{escaped}'")
            write_text(concat_file, "\n".join(lines) + "\n")
            concat_command = [
                    ffmpeg_exe,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-fflags",
                    "+genpts",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_file),
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0",
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(output_path),
                ]
            _run_command_batch(
                normalization_commands,
                trailing_commands=[concat_command],
                script_path=segment_dir / "normalize_and_concat.sh",
                parallel_workers=self.parallel_ffmpeg_workers,
                env=_ffmpeg_env(),
                srun=self.srun,
                job_name="shortdrama_normalize_concat",
            )
        finally:
            shutil.rmtree(segment_dir, ignore_errors=True)
        video_duration = _probe_video_duration(output_path)
        audio_duration = _probe_audio_duration(output_path)
        if video_duration <= 0 or audio_duration <= 0 or abs(video_duration - audio_duration) > 0.35:
            raise RuntimeError(
                "serial concat produced an unsynchronized timeline: "
                f"video={video_duration:.3f}s audio={audio_duration:.3f}s"
            )
        return AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="final_video",
            metadata={
                **(metadata or {}),
                "clip_count": len(video_paths),
                "serial_reencode": True,
                "batched_slurm": bool(self.srun.get("enabled", False)),
                "parallel_ffmpeg_workers": self.parallel_ffmpeg_workers,
                "video_duration_seconds": video_duration,
                "audio_duration_seconds": audio_duration,
            },
        )

    def _concat_reencode(
        self,
        ffmpeg_exe: str,
        video_paths: list[Path],
        output_path: Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult | None:
        has_audio = all(_has_audio_stream(path) for path in video_paths)
        if not has_audio:
            return None
        durations = [_probe_video_duration(path) or _probe_duration(path) for path in video_paths]

        command = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            str(self.ffmpeg_threads),
            "-filter_threads",
            str(self.filter_threads),
            "-filter_complex_threads",
            str(self.filter_complex_threads),
        ]
        for path in video_paths:
            command.extend(["-i", str(path)])

        filters: list[str] = []
        normalize_flags = self._clip_audio_normalization_flags(video_paths, metadata)
        for index in range(len(video_paths)):
            filters.append(
                f"[{index}:v]"
                f"scale={self.output_width}:{self.output_height}:"
                "force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop={self.output_width}:{self.output_height},setsar=1,"
                f"setpts=PTS-STARTPTS,fps={self.fps},format=yuv420p[v{index}]"
            )
            filters.append(
                f"[{index}:a]"
                f"{self._audio_input_filter(durations[index], normalize=normalize_flags[index])}"
                f"[a{index}]"
            )
        concat_inputs = "".join(f"[v{index}][a{index}]" for index in range(len(video_paths)))
        filters.append(f"{concat_inputs}concat=n={len(video_paths)}:v=1:a=1[v][a]")
        audio_label = "a"
        if self.audio_final_limiter:
            filters.append(f"[a]alimiter=limit={self.audio_limiter_limit:.4f}[aout]")
            audio_label = "aout"

        command.extend(
            [
                "-filter_complex",
                ";".join(filters),
                "-map",
                "[v]",
                "-map",
                f"[{audio_label}]",
                "-r",
                str(self.fps),
                "-c:v",
                "libx264",
                "-threads",
                str(self.ffmpeg_threads),
                "-filter_threads",
                str(self.filter_threads),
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
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
        _run_command(
            command,
            env=_ffmpeg_env(),
            srun=self.srun,
            job_name="shortdrama_concat",
        )
        return AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="final_video",
            metadata={
                **(metadata or {}),
                "clip_count": len(video_paths),
                "audio_normalization": self._audio_normalization_metadata(),
            },
        )

    def _concat_with_transitions(
        self,
        ffmpeg_exe: str,
        video_paths: list[Path],
        output_path: Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult | None:
        prepared = self._build_transition_command(
            ffmpeg_exe,
            video_paths,
            output_path,
            metadata=metadata,
        )
        if prepared is None:
            return None
        command, transition_metadata = prepared
        _run_command(
            command,
            env=_ffmpeg_env(),
            srun=self.srun,
            job_name="shortdrama_xfade",
        )
        motion_validation = self._validate_transition_output(video_paths, output_path, command)
        return AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="final_video",
            metadata={
                **(metadata or {}),
                "clip_count": len(video_paths),
                "transition": transition_metadata,
                "audio_normalization": self._audio_normalization_metadata()
                if transition_metadata["audio_crossfade"]
                else {"enabled": False},
                "motion_validation": motion_validation,
            },
        )

    def _build_transition_command(
        self,
        ffmpeg_exe: str,
        video_paths: list[Path],
        output_path: Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[list[str], dict[str, Any]] | None:
        # xfade offsets must use the actual video stream length.  A container can
        # legitimately be longer because its audio continues after the last
        # video frame; using that container duration makes xfade start after EOF
        # and silently drops every later clip.
        durations = [_probe_video_duration(path) or _probe_duration(path) for path in video_paths]
        valid_durations = [duration for duration in durations if duration > 0.2]
        if len(valid_durations) != len(video_paths):
            return None
        transition_duration = min(self.transition_duration, min(valid_durations) * 0.35)
        if transition_duration < 0.05:
            return None
        has_audio = all(_has_audio_stream(path) for path in video_paths)

        command = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            str(self.ffmpeg_threads),
            "-filter_threads",
            str(self.filter_threads),
            "-filter_complex_threads",
            str(self.filter_complex_threads),
        ]
        for path in video_paths:
            command.extend(["-i", str(path)])

        filters: list[str] = []
        for index in range(len(video_paths)):
            filters.append(
                f"[{index}:v]"
                f"scale={self.output_width}:{self.output_height}:"
                "force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop={self.output_width}:{self.output_height},setsar=1,"
                f"setpts=PTS-STARTPTS,fps={self.fps},format=yuv420p[v{index}]"
            )

        transition_specs = self._transition_specs(metadata)
        video_label = "v0"
        current_duration = durations[0]
        used_transitions: list[str] = []
        transition_records: list[dict[str, Any]] = []
        for index in range(1, len(video_paths)):
            transition, transition_record = self._transition_for_pair(index - 1, transition_specs)
            used_transitions.append(transition)
            transition_records.append(transition_record)
            offset = max(0.001, current_duration - transition_duration)
            out_label = f"vx{index}"
            filters.append(
                f"[{video_label}][v{index}]"
                f"xfade=transition={transition}:duration={transition_duration:.3f}:offset={offset:.3f}"
                f"[{out_label}]"
            )
            video_label = out_label
            current_duration = current_duration + durations[index] - transition_duration

        audio_label = ""
        if has_audio:
            normalize_flags = self._clip_audio_normalization_flags(video_paths, metadata)
            for index in range(len(video_paths)):
                filters.append(
                    f"[{index}:a]"
                    f"{self._audio_input_filter(durations[index], normalize=normalize_flags[index])}"
                    f"[a{index}]"
                )
            audio_label = "a0"
            for index in range(1, len(video_paths)):
                out_label = f"ax{index}"
                filters.append(
                    f"[{audio_label}][a{index}]"
                    f"acrossfade=d={transition_duration:.3f}:"
                    f"c1={self.audio_crossfade_curve1}:c2={self.audio_crossfade_curve2}"
                    f"[{out_label}]"
                )
                audio_label = out_label
            if self.audio_final_limiter:
                filters.append(f"[{audio_label}]alimiter=limit={self.audio_limiter_limit:.4f}[aout]")
                audio_label = "aout"

        command.extend(
            [
                "-filter_complex",
                ";".join(filters),
                "-map",
                f"[{video_label}]",
            ]
        )
        if audio_label:
            command.extend(["-map", f"[{audio_label}]"])
        command.extend(
            [
                "-r",
                str(self.fps),
                "-c:v",
                "libx264",
                "-threads",
                str(self.ffmpeg_threads),
                "-filter_threads",
                str(self.filter_threads),
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
            ]
        )
        if audio_label:
            command.extend(["-c:a", "aac", "-b:a", "128k"])
        command.extend(["-movflags", "+faststart", str(output_path)])

        return command, {
            "enabled": True,
            "duration_seconds": transition_duration,
            "types": used_transitions,
            "selections": transition_records,
            "audio_crossfade": has_audio,
            "audio_crossfade_seconds": transition_duration if has_audio else 0,
            "audio_crossfade_curve1": self.audio_crossfade_curve1,
            "audio_crossfade_curve2": self.audio_crossfade_curve2,
            "audio_edge_fade_seconds": self.audio_edge_fade_seconds if has_audio else 0,
            "audio_edge_fade_curve": self.audio_edge_fade_curve,
        }

    def _validate_transition_output(
        self,
        video_paths: list[Path],
        output_path: Path,
        command: list[str],
    ) -> dict[str, Any]:
        motion_validation = _validate_transition_motion(video_paths[0], output_path)
        if motion_validation["failed"]:
            print(
                "[retry] transition output lost source motion; "
                "rerendering on Slurm with single-thread settings",
                flush=True,
            )
            output_path.unlink(missing_ok=True)
            _run_command(
                _low_thread_ffmpeg_command(command),
                env=_low_thread_env(_ffmpeg_env()),
                srun=self.srun,
                job_name="shortdrama_xfade_retry",
            )
            motion_validation = _validate_transition_motion(video_paths[0], output_path)
            motion_validation["rerendered_single_thread"] = True
            if motion_validation["failed"]:
                output_path.unlink(missing_ok=True)
                raise RuntimeError(
                    "ffmpeg transition render produced a frozen output from a moving source: "
                    f"{motion_validation}"
                )
        return motion_validation

    def _hard_cut_audio_filters(
        self,
        video_paths: list[Path],
        durations: list[float],
        metadata: dict[str, Any] | None,
        output_label: str,
    ) -> list[str]:
        audio_streams = [_has_audio_stream(path) for path in video_paths]
        if not any(audio_streams):
            return []
        normalize_flags = self._clip_audio_normalization_flags(video_paths, metadata)
        filters = []
        for index, (has_audio, duration, normalize) in enumerate(
            zip(audio_streams, durations, normalize_flags, strict=True)
        ):
            if has_audio:
                source = f"[{index + 1}:a]{self._audio_input_filter(duration, normalize=normalize)}"
            else:
                source = f"anullsrc=r={self.audio_sample_rate}:cl={self.audio_channel_layout}:d={duration:.6f}"
            filters.append(f"{source}[a{index}]")
        inputs = "".join(f"[a{index}]" for index in range(len(video_paths)))
        filters.append(f"{inputs}concat=n={len(video_paths)}:v=0:a=1[{output_label}]")
        return filters

    def _audio_input_filter(
        self,
        duration_seconds: float | None = None,
        *,
        normalize: bool = True,
    ) -> str:
        filters = [
            "asetpts=PTS-STARTPTS",
            f"aformat=sample_rates={self.audio_sample_rate}:channel_layouts={self.audio_channel_layout}",
        ]
        if self.audio_normalization_enabled and normalize:
            method = self.audio_normalization_method
            if method in {"loudnorm", "ebu", "ebur128"}:
                filters.append(
                    "loudnorm="
                    f"I={self.audio_target_i:.3f}:"
                    f"LRA={self.audio_target_lra:.3f}:"
                    f"TP={self.audio_target_tp:.3f}:"
                    "print_format=none"
                )
                filters.append(f"aresample={self.audio_sample_rate}")
            elif method in {"dynaudnorm", "dynamic"}:
                filters.append(f"dynaudnorm=f=150:g=15:p={self.audio_limiter_limit:.4f}")
        elif not normalize and self.non_dialogue_audio_gain < 1.0:
            # Native ambience from a dialogue-free shot must stay below speech.
            # Never normalize it toward the dialogue target: that can amplify a
            # nearly silent room tone by tens of decibels.
            filters.append(f"volume={self.non_dialogue_audio_gain:.4f}")
        if duration_seconds and duration_seconds > 0:
            # Keep each audio leg exactly aligned with the corresponding video
            # leg before acrossfade.  This handles both short and overlong native
            # audio without allowing it to change the composed timeline length.
            filters.append(f"apad=pad_dur={duration_seconds:.6f}")
            filters.append(f"atrim=duration={duration_seconds:.6f}")
        edge_fade = self.audio_edge_fade_seconds
        if edge_fade > 0:
            filters.append(f"afade=t=in:st=0:d={edge_fade:.3f}:c={self.audio_edge_fade_curve}")
            if duration_seconds and duration_seconds > edge_fade * 2.5:
                start = max(0.0, duration_seconds - edge_fade)
                filters.append(
                    f"afade=t=out:st={start:.3f}:d={edge_fade:.3f}:c={self.audio_edge_fade_curve}"
                )
        return ",".join(filters)

    def _clip_audio_normalization_flags(
        self,
        video_paths: list[Path],
        metadata: dict[str, Any] | None,
    ) -> list[bool]:
        """Return whether each clip should use speech-target normalization."""
        flags = [True] * len(video_paths)
        if self.normalize_non_dialogue_audio or not isinstance(metadata, dict):
            return flags
        timeline = metadata.get("clip_timeline")
        if not isinstance(timeline, list):
            return flags
        by_path = {
            str(Path(str(item.get("path") or "")).resolve()): item
            for item in timeline
            if isinstance(item, dict) and item.get("path")
        }
        for index, path in enumerate(video_paths):
            item = by_path.get(str(Path(path).resolve()))
            if (
                isinstance(item, dict)
                and item.get("kind") == "shot"
                and item.get("has_dialogue") is False
            ):
                flags[index] = False
        return flags

    def _audio_normalization_metadata(self) -> dict[str, Any]:
        return {
            "enabled": self.audio_normalization_enabled,
            "method": self.audio_normalization_method if self.audio_normalization_enabled else "none",
            "target_i": self.audio_target_i,
            "target_lra": self.audio_target_lra,
            "target_tp": self.audio_target_tp,
            "sample_rate": self.audio_sample_rate,
            "channel_layout": self.audio_channel_layout,
            "final_limiter": self.audio_final_limiter,
            "limiter_limit": self.audio_limiter_limit,
            "edge_fade_seconds": self.audio_edge_fade_seconds,
            "edge_fade_curve": self.audio_edge_fade_curve,
            "normalize_non_dialogue": self.normalize_non_dialogue_audio,
            "non_dialogue_gain": self.non_dialogue_audio_gain,
        }

    def _transition_for_pair(self, index: int, specs: list[Any]) -> tuple[str, dict[str, Any]]:
        spec = specs[index] if self.model_transition_enabled and index < len(specs) else {}
        requested = self._requested_transition_type(spec)
        chosen = self._sanitize_transition_type(requested)
        source = "model" if chosen else "config_fallback"
        if not chosen:
            chosen = self._fallback_transition_for_pair(index)
        record: dict[str, Any] = {
            "pair_index": index,
            "type": chosen,
            "source": source,
        }
        if requested:
            record["requested_type"] = requested
        if isinstance(spec, dict):
            for key in ("from_shot_id", "to_shot_id", "reason"):
                value = str(spec.get(key) or "").strip()
                if value:
                    record[key] = value
        return chosen, record

    def _fallback_transition_for_pair(self, index: int) -> str:
        if not self.transition_types:
            return "fade"
        return self.transition_types[index % len(self.transition_types)]

    def _transition_specs(self, metadata: dict[str, Any] | None) -> list[Any]:
        if not isinstance(metadata, dict):
            return []
        value = metadata.get("shot_transitions")
        if value is None:
            value = metadata.get("transition_plan")
        if not isinstance(value, list):
            return []
        return value

    def _requested_transition_type(self, spec: Any) -> str:
        if isinstance(spec, str):
            return spec.strip()
        if not isinstance(spec, dict):
            return ""
        for key in ("type", "transition", "transition_type", "name"):
            value = str(spec.get(key) or "").strip()
            if value:
                return value
        nested = spec.get("transition_to_next")
        if isinstance(nested, dict):
            return self._requested_transition_type(nested)
        return ""

    def _sanitize_transition_type(self, value: str) -> str:
        key = re.sub(r"[\s_-]+", "", str(value or "").strip().lower())
        if not key or key in {"none", "cut", "hardcut", "no"}:
            return ""
        aliases = {
            "crossfade": "fade",
            "dissolve": "dissolve",
            "fadein": "fade",
            "fadeout": "fade",
            "淡入": "fade",
            "淡出": "fade",
            "淡化": "fade",
            "溶解": "dissolve",
            "快淡": "fadefast",
            "慢淡": "fadeslow",
            "黑场": "fadeblack",
            "白场": "fadewhite",
            "白闪": "fadewhite",
            "模糊": "hblur",
            "左擦": "wipeleft",
            "右擦": "wiperight",
            "上擦": "wipeup",
            "下擦": "wipedown",
            "左上擦": "wipetl",
            "右上擦": "wipetr",
            "左下擦": "wipebl",
            "右下擦": "wipebr",
            "左滑": "slideleft",
            "右滑": "slideright",
            "上滑": "slideup",
            "下滑": "slidedown",
            "向左滑入": "slideleft",
            "向右滑入": "slideright",
            "平滑左移": "smoothleft",
            "平滑右移": "smoothright",
            "左覆盖": "coverleft",
            "右覆盖": "coverright",
            "上覆盖": "coverup",
            "下覆盖": "coverdown",
            "左揭示": "revealleft",
            "右揭示": "revealright",
            "圆形打开": "circleopen",
            "圆形关闭": "circleclose",
            "径向": "radial",
            "矩形裁切": "rectcrop",
            "推近": "zoomin",
            "放大": "zoomin",
            "飞入": "slideleft",
            "flyin": "slideleft",
            "pushleft": "slideleft",
            "pushright": "slideright",
        }
        transition = aliases.get(key, key)
        allowed = set(self.transition_types or ["fade"])
        if transition in allowed:
            return transition
        return ""


class BackgroundMusicMixer:
    provider_name = "ffmpeg_bgm_mixer"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        config = config or {}
        self.config = dict(config)
        self.music_provider = str(config.get("provider") or config.get("source") or "library").strip().lower()
        self.index_path = Path(str(config.get("library_index", "assets/music/index.json")))
        self.track_id = str(config.get("track_id", "")).strip()
        self.mood = str(config.get("mood", "")).strip()
        self.tempo = str(config.get("tempo", "")).strip()
        self.energy = str(config.get("energy", "")).strip()
        self.volume = float(config.get("volume", 0) or 0)
        self.non_dialogue_boost_db = float(config.get("non_dialogue_boost_db", 8.0))
        self.volume_ramp_seconds = float(config.get("volume_ramp_seconds", 0.4))
        self.fade_in_seconds = _positive_float(config.get("fade_in_seconds"), default=1.5)
        self.fade_out_seconds = _positive_float(config.get("fade_out_seconds"), default=2.0)
        self.normalize_music_loudness = bool(config.get("normalize_music_loudness", True))
        self.music_target_lufs = max(-36.0, min(-10.0, float(config.get("music_target_lufs", -18.0) or -18.0)))
        self.music_target_lra = max(1.0, min(20.0, float(config.get("music_target_lra", 11.0) or 11.0)))
        self.music_true_peak_db = max(-6.0, min(-0.5, float(config.get("music_true_peak_db", -2.0) or -2.0)))
        self.audio_bitrate = str(config.get("audio_bitrate", "192k") or "192k")
        self.fallback_to_library = bool(config.get("fallback_to_library", True))
        self.srun = _srun_config(config)

    def mix(
        self,
        video_path: Path,
        output_path: Path,
        *,
        metadata: dict[str, Any] | None = None,
        prepared_music: tuple[dict[str, Any], Path] | None = None,
    ) -> AssetResult:
        ffmpeg_exe = _ffmpeg_executable()
        if ffmpeg_exe is None:
            raise RuntimeError("ffmpeg is not available on PATH")
        if video_path.resolve() == output_path.resolve():
            raise ValueError("background music output_path must differ from video_path")

        metadata = metadata or {}
        duration = _probe_video_duration(video_path) or _probe_duration(video_path)
        has_original_audio = _has_audio_stream(video_path)
        track, music_path = prepared_music or self._resolve_music(metadata, duration, output_path)
        volume = self._mix_volume(track)
        music_filters, mix_profile = self._music_filters(
            duration_seconds=duration,
            has_original_audio=has_original_audio,
            volume=volume,
            metadata=metadata,
        )
        filter_graph = self._filter_graph(
            duration_seconds=duration,
            has_original_audio=has_original_audio,
            volume=volume,
            music_filters=music_filters,
        )

        ensure_dir(output_path.parent)
        command = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-stream_loop",
            "-1",
            "-i",
            str(music_path),
        ]
        command.extend([
            "-filter_complex",
            filter_graph,
            "-map",
            "0:v:0",
            "-map",
            "[a]",
            "-map",
            "0:s?",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            self.audio_bitrate,
            "-c:s",
            "copy",
        ])
        if duration > 0:
            command.extend(["-t", f"{duration:.3f}"])
        else:
            # When the source duration cannot be probed, let the shortest mapped
            # stream terminate the mux.  Do not combine this with an explicit
            # duration: ffmpeg can treat the first pass through a looped MP3 as
            # the shortest input and truncate an otherwise complete timeline.
            command.append("-shortest")
        command.extend(
            [
            "-movflags",
            "+faststart",
            str(output_path),
            ]
        )
        _run_command(
            command,
            env=_ffmpeg_env(),
            srun=self.srun,
            job_name="shortdrama_bgm",
        )
        # Some deployment environments ship an ffmpeg binary without ffprobe.
        # Fall back to the container duration so a valid mux is not rejected as
        # a zero-length result solely because stream-level probing is unavailable.
        output_container_duration = _probe_duration(output_path)
        output_video_duration = _probe_video_duration(output_path) or output_container_duration
        output_audio_duration = _probe_audio_duration(output_path) or output_container_duration
        if (
            output_video_duration <= 0
            or output_audio_duration <= 0
            or abs(output_video_duration - output_audio_duration) > 0.35
            or (
                duration > 0
                and (
                    abs(output_video_duration - duration) > 0.35
                    or abs(output_audio_duration - duration) > 0.35
                )
            )
        ):
            raise RuntimeError(
                "background music mix produced an unsynchronized timeline: "
                f"expected={duration:.3f}s video={output_video_duration:.3f}s "
                f"audio={output_audio_duration:.3f}s"
            )
        return AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="final_video",
            metadata={
                **metadata,
                "source_video": str(video_path),
                "background_music": {
                    "track_id": track.get("id", ""),
                    "title": track.get("title", ""),
                    "file": str(music_path),
                    "mood": track.get("mood", ""),
                    "tempo": track.get("tempo", ""),
                    "energy": track.get("energy", ""),
                    "bpm": track.get("bpm", ""),
                    "volume": volume,
                    "mix_profile": mix_profile,
                    "fade_in_seconds": self.fade_in_seconds,
                    "fade_out_seconds": self.fade_out_seconds,
                    "loudness_normalized": self.normalize_music_loudness,
                    "music_target_lufs": self.music_target_lufs if self.normalize_music_loudness else None,
                    "has_original_audio": has_original_audio,
                    "provider": track.get("provider", "library"),
                    "video_duration_seconds": output_video_duration,
                    "audio_duration_seconds": output_audio_duration,
                    "prompt": track.get("prompt", ""),
                    "model_id": track.get("model_id", ""),
                    "song_id": track.get("song_id", ""),
                    "sections": metadata.get("music_sections", []),
                },
            },
        )

    def prepare_music(
        self,
        duration_seconds: float,
        output_path: Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], Path]:
        """Resolve or generate music without waiting for the video render."""
        return self._resolve_music(metadata or {}, duration_seconds, output_path)

    def _resolve_music(self, metadata: dict[str, Any], duration_seconds: float, output_path: Path) -> tuple[dict[str, Any], Path]:
        if self.music_provider in {"elevenlabs", "elevenlabs-music", "elevenlabs_music", "eleven_music"}:
            output_format = str(
                self.config.get("output_format", "mp3_48000_192")
                or "mp3_48000_192"
            ).strip()
            extension = ".wav" if output_format.startswith("wav") else ".mp3"
            existing = output_path.with_name(
                f"{output_path.stem}_elevenlabs_bgm{extension}"
            )
            sidecar = existing.with_suffix(existing.suffix + ".json")
            if (
                existing.is_file()
                and existing.stat().st_size > 0
                and not bool(metadata.get("force_regenerate", False))
            ):
                track: dict[str, Any] = {}
                if sidecar.is_file():
                    try:
                        payload = json.loads(sidecar.read_text(encoding="utf-8"))
                        if isinstance(payload, dict):
                            track = payload
                    except (OSError, json.JSONDecodeError):
                        pass
                return {
                    **track,
                    "provider": track.get("provider", "elevenlabs-music"),
                    "file": str(existing),
                    "reused": True,
                }, existing
            try:
                return self._generate_elevenlabs_music(metadata, duration_seconds, output_path)
            except Exception as error:
                if not self.fallback_to_library:
                    raise
                print(f"[bgm] ElevenLabs music failed; falling back to local library: {error}", flush=True)
        return self._resolve_library_music(metadata)

    def _resolve_library_music(self, metadata: dict[str, Any]) -> tuple[dict[str, Any], Path]:
        index = self._read_index()
        track = self._select_track(index, metadata.get("music_profile", {}))
        track = {**track, "provider": track.get("provider", "library")}
        return track, self._track_path(track)

    def _generate_elevenlabs_music(
        self,
        metadata: dict[str, Any],
        duration_seconds: float,
        output_path: Path,
    ) -> tuple[dict[str, Any], Path]:
        api_key_env = str(self.config.get("api_key_env", "ELEVENLABS_API_KEY")).strip()
        api_key = os.environ.get(api_key_env, "")
        if not api_key:
            raise RuntimeError(f"{api_key_env} is required for ElevenLabs Music")

        model_id = str(self.config.get("model_id", "music_v2") or "music_v2").strip()
        output_format = str(self.config.get("output_format", "mp3_48000_192") or "mp3_48000_192").strip()
        extension = ".wav" if output_format.startswith("wav") else ".mp3"
        music_path = output_path.with_name(f"{output_path.stem}_elevenlabs_bgm{extension}")
        maximum_ms = _positive_int(self.config.get("max_music_length_ms"), default=300000)
        sectional_chunk_seconds = max(
            30.0,
            min(
                float(self.config.get("sectional_chunk_seconds", 150.0)),
                maximum_ms / 1000.0,
            ),
        )
        if (
            bool(self.config.get("sectional_generation_enabled", True))
            and duration_seconds > sectional_chunk_seconds
        ):
            return self._generate_elevenlabs_music_sections(
                metadata,
                duration_seconds,
                music_path,
                api_key=api_key,
                model_id=model_id,
                output_format=output_format,
            )
        prompt = self._elevenlabs_prompt(metadata)
        length_ms = self._elevenlabs_length_ms(duration_seconds)
        payload: dict[str, Any] = {
            "prompt": prompt,
            "music_length_ms": length_ms,
            "model_id": model_id,
            "force_instrumental": bool(self.config.get("force_instrumental", True)),
        }
        if self.config.get("store_for_inpainting") is not None:
            payload["store_for_inpainting"] = bool(self.config.get("store_for_inpainting"))
        if self.config.get("sign_with_c2pa") is not None:
            payload["sign_with_c2pa"] = bool(self.config.get("sign_with_c2pa"))

        base_url = str(self.config.get("base_url", "https://api.elevenlabs.io/v1")).rstrip("/")
        query = urllib.parse.urlencode({"output_format": output_format})
        request = urllib.request.Request(
            f"{base_url}/music?{query}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "xi-api-key": api_key,
            },
            method="POST",
        )
        timeout_seconds = _positive_float(self.config.get("timeout_seconds"), default=600.0)
        ensure_dir(music_path.parent)
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                music_path.write_bytes(response.read())
                song_id = response.headers.get("song-id", "")
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ElevenLabs Music HTTP {error.code}: {detail[:500]}") from error

        meta = {
            "provider": "elevenlabs-music",
            "id": f"elevenlabs:{music_path.stem}",
            "title": "ElevenLabs generated BGM",
            "file": str(music_path),
            "mood": str((metadata.get("music_profile") or {}).get("mood", "")) if isinstance(metadata.get("music_profile"), dict) else "",
            "tempo": str((metadata.get("music_profile") or {}).get("tempo", "")) if isinstance(metadata.get("music_profile"), dict) else "",
            "energy": str((metadata.get("music_profile") or {}).get("energy", "")) if isinstance(metadata.get("music_profile"), dict) else "",
            "volume_hint": self.volume or float(self.config.get("generated_volume_hint", 0.10) or 0.10),
            "prompt": prompt,
            "model_id": model_id,
            "output_format": output_format,
            "music_length_ms": length_ms,
            "song_id": song_id,
        }
        write_text(music_path.with_suffix(music_path.suffix + ".prompt.txt"), prompt)
        write_json(music_path.with_suffix(music_path.suffix + ".json"), meta)
        return meta, music_path

    def _generate_elevenlabs_music_sections(
        self,
        metadata: dict[str, Any],
        duration_seconds: float,
        music_path: Path,
        *,
        api_key: str,
        model_id: str,
        output_format: str,
    ) -> tuple[dict[str, Any], Path]:
        """Generate long scores as evolving acts instead of looping one capped cue."""
        chunk_seconds = max(
            30.0,
            min(
                float(self.config.get("sectional_chunk_seconds", 150.0)),
                _positive_int(self.config.get("max_music_length_ms"), default=300000) / 1000.0,
            ),
        )
        chunk_count = max(2, int(math.ceil(duration_seconds / chunk_seconds)))
        chunk_duration = duration_seconds / chunk_count
        all_sections = metadata.get("music_sections") if isinstance(metadata.get("music_sections"), list) else []

        def generate_act(index: int) -> tuple[Path, dict[str, Any]]:
            start = index * chunk_duration
            end = duration_seconds if index == chunk_count - 1 else (index + 1) * chunk_duration
            local_sections = []
            for section in all_sections:
                if not isinstance(section, dict):
                    continue
                section_start = float(section.get("start") or 0.0)
                section_end = float(section.get("end") or section_start)
                if section_end <= start or section_start >= end:
                    continue
                local_sections.append(
                    {
                        **section,
                        "start": max(0.0, section_start - start),
                        "end": min(end, section_end) - start,
                    }
                )
            act_direction = self._sectional_act_direction(
                index=index,
                count=chunk_count,
                sections=local_sections,
            )
            act_profile = self._sectional_music_profile(
                local_sections,
                metadata.get("music_profile"),
            )
            act_metadata = {
                **metadata,
                "music_sections": local_sections,
                "music_profile": act_profile,
                "music_act_index": index + 1,
                "music_act_count": chunk_count,
                "music_act_duration": end - start,
                "music_act_direction": act_direction,
            }
            prompt = self._elevenlabs_prompt(act_metadata)
            path = music_path.with_name(f"{music_path.stem}_act_{index + 1:02d}{music_path.suffix}")
            length_ms = max(3000, int((end - start + 1.5) * 1000))
            song_id = self._request_elevenlabs_music(
                path,
                prompt=prompt,
                length_ms=length_ms,
                api_key=api_key,
                model_id=model_id,
                output_format=output_format,
            )
            return path, {
                "index": index + 1,
                "start": start,
                "end": end,
                "file": str(path),
                "prompt": prompt,
                "song_id": song_id,
                "profile": act_profile,
                "direction": act_direction,
                "sections": local_sections,
            }

        parallel_workers = max(
            1,
            min(
                chunk_count,
                _positive_int(
                    self.config.get("sectional_parallel_workers"),
                    default=min(4, chunk_count),
                ),
            ),
        )
        with ThreadPoolExecutor(
            max_workers=parallel_workers,
            thread_name_prefix="elevenlabs-music-act",
        ) as executor:
            generated = list(executor.map(generate_act, range(chunk_count)))
        chunk_paths = [item[0] for item in generated]
        chunk_meta = [item[1] for item in generated]

        self._crossfade_music_chunks(chunk_paths, music_path)
        meta = {
            "provider": "elevenlabs-music",
            "id": f"elevenlabs:{music_path.stem}",
            "title": "ElevenLabs sectional generated BGM",
            "file": str(music_path),
            "volume_hint": self.volume or float(self.config.get("generated_volume_hint", 0.10) or 0.10),
            "prompt": self._sectional_music_summary(chunk_meta),
            "model_id": model_id,
            "output_format": output_format,
            "music_length_ms": int(duration_seconds * 1000),
            "song_id": "",
            "acts": chunk_meta,
            "sectional_parallel_workers": parallel_workers,
        }
        write_json(music_path.with_suffix(music_path.suffix + ".json"), meta)
        return meta, music_path

    def _sectional_music_profile(
        self,
        sections: list[dict[str, Any]],
        fallback: Any,
    ) -> dict[str, str]:
        fallback = fallback if isinstance(fallback, dict) else {}
        states: list[tuple[str, str]] = []
        for section in sections:
            if not isinstance(section, dict):
                continue
            mood = str(section.get("mood") or "neutral").strip().lower()
            energy = str(section.get("energy") or "mid").strip().lower()
            state = (mood, energy)
            if not states or states[-1] != state:
                states.append(state)
        if not states:
            return {
                "mood": str(fallback.get("mood") or self.mood or "dramatic"),
                "tempo": str(fallback.get("tempo") or self.tempo or "medium"),
                "energy": str(fallback.get("energy") or self.energy or "mid"),
                "source": "fallback",
            }
        moods = list(dict.fromkeys(state[0] for state in states))
        energies = list(dict.fromkeys(state[1] for state in states))
        energy_rank = {"low": 0, "mid": 1, "medium": 1, "high": 2}
        peak = max((energy_rank.get(value, 1) for value in energies), default=1)
        tempo = "slow" if peak == 0 else "medium" if peak == 1 else "fast"
        return {
            "mood": " evolving to ".join(moods),
            "tempo": tempo,
            "energy": " evolving to ".join(energies),
            "source": "act_timeline",
        }

    def _sectional_music_summary(self, acts: list[dict[str, Any]]) -> str:
        summaries: list[str] = []
        for act in acts:
            sections = act.get("sections") if isinstance(act.get("sections"), list) else []
            states: list[str] = []
            for section in sections:
                if not isinstance(section, dict):
                    continue
                state = f"{section.get('mood') or 'neutral'} / {section.get('energy') or 'mid'}"
                if not states or states[-1] != state:
                    states.append(state)
            arc = " -> ".join(states) or "follow the dramatic action"
            summaries.append(f"Act {act.get('index')}: {arc}")
        return "; ".join(summaries)

    def _sectional_act_direction(
        self,
        *,
        index: int,
        count: int,
        sections: list[dict[str, Any]],
    ) -> str:
        configured = self.config.get("sectional_act_directions")
        if isinstance(configured, list) and configured:
            position = min(len(configured) - 1, round(index * (len(configured) - 1) / max(1, count - 1)))
            return str(configured[position]).strip()
        moods = ", ".join(
            dict.fromkeys(str(section.get("mood") or "").strip() for section in sections if section.get("mood"))
        )
        phase = index / max(1, count - 1)
        if phase < 0.25:
            direction = "Hook quickly, establish a memorable rhythmic motif, then build momentum."
        elif phase < 0.7:
            direction = "Increase pulse, harmonic pressure, and rhythmic density without masking dialogue."
        elif index < count - 1:
            direction = "Drive the reveal and climax with the strongest pulse, sharp stops, and a decisive payoff."
        else:
            direction = "Release tension briefly, then end with a concise ironic musical button."
        return f"{direction} Local moods: {moods or 'follow the dramatic action'}."

    def _request_elevenlabs_music(
        self,
        output_path: Path,
        *,
        prompt: str,
        length_ms: int,
        api_key: str,
        model_id: str,
        output_format: str,
    ) -> str:
        payload = {
            "prompt": prompt,
            "music_length_ms": length_ms,
            "model_id": model_id,
            "force_instrumental": bool(self.config.get("force_instrumental", True)),
        }
        base_url = str(self.config.get("base_url", "https://api.elevenlabs.io/v1")).rstrip("/")
        query = urllib.parse.urlencode({"output_format": output_format})
        request = urllib.request.Request(
            f"{base_url}/music?{query}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "xi-api-key": api_key},
            method="POST",
        )
        timeout_seconds = _positive_float(self.config.get("timeout_seconds"), default=600.0)
        ensure_dir(output_path.parent)
        for attempt in range(3):
            cancel_check = self.config.get("_cancel_check")
            if callable(cancel_check):
                cancel_check()
            try:
                with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                    output_path.write_bytes(response.read())
                    song_id = response.headers.get("song-id", "")
                break
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")
                # A 429 rejects the request before generation. Retry that
                # transient rejection, but never blindly repeat a potentially
                # accepted/charged request after a transport or server failure.
                if error.code != 429 or attempt == 2:
                    raise RuntimeError(f"ElevenLabs Music HTTP {error.code}: {detail[:500]}") from error
                try:
                    delay = float((error.headers or {}).get("Retry-After", 2 ** (attempt + 1)))
                except (TypeError, ValueError):
                    delay = 2 ** (attempt + 1)
                delay = min(30.0, max(0.1, delay))
                print(f"[music] HTTP 429; retry {attempt + 2}/3 after {delay:g}s", flush=True)
                time.sleep(delay)
        write_text(output_path.with_suffix(output_path.suffix + ".prompt.txt"), prompt)
        return song_id

    def _crossfade_music_chunks(self, paths: list[Path], output_path: Path) -> None:
        if len(paths) == 1:
            shutil.copy2(paths[0], output_path)
            return
        ffmpeg = _ffmpeg_executable()
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is required to assemble sectional BGM")
        command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
        for path in paths:
            command.extend(["-i", str(path)])
        fade = max(0.25, float(self.config.get("sectional_crossfade_seconds", 1.0)))
        filters: list[str] = []
        previous = "0:a"
        for index in range(1, len(paths)):
            label = f"m{index}"
            filters.append(
                f"[{previous}][{index}:a]acrossfade=d={fade:.3f}:c1=qsin:c2=qsin[{label}]"
            )
            previous = label
        command.extend(
            ["-filter_complex", ";".join(filters), "-map", f"[{previous}]", "-c:a", "libmp3lame", "-b:a", "192k", str(output_path)]
        )
        _run_command(command, env=_ffmpeg_env(), srun=self.srun, job_name="shortdrama_bgm_acts")

    def _elevenlabs_length_ms(self, duration_seconds: float) -> int:
        configured = self.config.get("music_length_ms")
        if configured:
            target = int(float(configured))
        else:
            pad_seconds = _positive_float(self.config.get("generation_padding_seconds"), default=2.0)
            target = int(max(0.0, duration_seconds + pad_seconds) * 1000)
        minimum = _positive_int(self.config.get("min_music_length_ms"), default=3000)
        maximum = _positive_int(self.config.get("max_music_length_ms"), default=300000)
        return max(minimum, min(maximum, target))

    def _elevenlabs_prompt(self, metadata: dict[str, Any]) -> str:
        configured = str(self.config.get("prompt", "") or "").strip()
        if configured:
            return configured[:4100]
        profile = metadata.get("music_profile")
        profile = profile if isinstance(profile, dict) else {}
        title = str(metadata.get("title") or "short drama").strip()
        story_brief = str(
            metadata.get("story_brief") or metadata.get("request") or ""
        ).strip()
        if len(story_brief) > 180:
            story_brief = story_brief[:179].rstrip(" ,.;，。；") + "."
        mood = str(profile.get("mood") or self.mood or "dramatic").strip()
        tempo = str(profile.get("tempo") or self.tempo or "medium").strip()
        energy = str(profile.get("energy") or self.energy or "mid").strip()
        prompt_template = str(
            self.config.get("prompt_template")
            or (
                "Create an original instrumental background music cue for a Chinese short-drama video. "
                "No vocals, no spoken words, no copyrighted artist or song references. "
                "Mood: {mood}. Tempo: {tempo}. Energy: {energy}. "
                "Use cinematic production, clean mix, emotional tension, short-video pacing, and enough space for narration. "
                "Story title: {title}. Story brief: {request}."
            )
        )
        base_prompt = prompt_template.format(
            mood=mood,
            tempo=tempo,
            energy=energy,
            title=title,
            request=story_brief,
        ).strip()
        act_direction = str(metadata.get("music_act_direction") or "").strip()
        if act_direction:
            base_prompt += f" Act direction: {act_direction}"
        sections = metadata.get("music_sections")
        timeline_prompt = ""
        if isinstance(sections, list) and sections:
            section_lines = []
            # Keep the complete dramatic arc when a detailed plan contains more
            # timeline states than fit comfortably in one music prompt. Taking
            # only the first entries drops the climax and resolution.
            if len(sections) <= 8:
                prompt_sections = sections
            else:
                sample_indices = {
                    round(index * (len(sections) - 1) / 7)
                    for index in range(8)
                }
                prompt_sections = [sections[index] for index in sorted(sample_indices)]
            for section in prompt_sections:
                if not isinstance(section, dict):
                    continue
                section_lines.append(
                    f"{float(section.get('start') or 0):.1f}-{float(section.get('end') or 0):.1f}s: "
                    f"{section.get('mood') or 'neutral'}, {section.get('energy') or 'mid'} energy; "
                    f"{str(section.get('purpose') or 'support narration')[:140]}"
                )
            if section_lines:
                timeline_prompt = (
                    " Follow this local emotional arc exactly; transition smoothly while retaining one motif. "
                    + " | ".join(section_lines)
                )
        # Keep the musical arc ahead of optional story prose so API truncation never
        # removes the timing instructions.
        return (base_prompt + timeline_prompt)[:1400]

    def _read_index(self) -> dict[str, Any]:
        index_path = self.index_path
        if not index_path.is_absolute():
            index_path = Path.cwd() / index_path
        if not index_path.exists():
            raise FileNotFoundError(f"background music index not found: {index_path}")
        with index_path.open(encoding="utf-8") as handle:
            index = json.load(handle)
        tracks = index.get("tracks")
        if not isinstance(tracks, list) or not tracks:
            raise ValueError(f"background music index has no tracks: {index_path}")
        return index

    def _select_track(self, index: dict[str, Any], profile: Any) -> dict[str, Any]:
        tracks = [track for track in index.get("tracks", []) if isinstance(track, dict)]
        if self.track_id:
            for track in tracks:
                if str(track.get("id", "")) == self.track_id:
                    return track
            raise ValueError(f"background music track_id not found: {self.track_id}")

        profile = profile if isinstance(profile, dict) else {}
        target = {
            "mood": self.mood or str(profile.get("mood", "")).strip() or "neutral",
            "tempo": self.tempo or str(profile.get("tempo", "")).strip(),
            "energy": self.energy or str(profile.get("energy", "")).strip(),
        }

        def score(track: dict[str, Any]) -> tuple[int, str]:
            value = 0
            if target["mood"] and str(track.get("mood", "")) == target["mood"]:
                value += 10
            if target["tempo"] and str(track.get("tempo", "")) == target["tempo"]:
                value += 4
            if target["energy"] and str(track.get("energy", "")) == target["energy"]:
                value += 3
            if str(track.get("mood", "")) == "neutral":
                value += 1
            return value, str(track.get("id", ""))

        return max(tracks, key=score)

    def _track_path(self, track: dict[str, Any]) -> Path:
        filename = str(track.get("file", "")).strip()
        if not filename:
            raise ValueError(f"background music track missing file: {track}")
        index_path = self.index_path if self.index_path.is_absolute() else Path.cwd() / self.index_path
        path = Path(filename)
        if not path.is_absolute():
            path = index_path.parent / path
        if not path.exists():
            raise FileNotFoundError(f"background music file not found: {path}")
        return path

    def _mix_volume(self, track: dict[str, Any]) -> float:
        value = self.volume if self.volume > 0 else float(track.get("volume_hint", 0.11) or 0.11)
        return max(0.0, min(1.0, value))

    def _music_filters(
        self,
        *,
        duration_seconds: float,
        has_original_audio: bool,
        volume: float,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[list[str], dict[str, Any]]:
        metadata = metadata or {}
        # A replacement full-film narration has its own timing. Do not assume
        # that the original shot dialogue flags describe that audio track.
        timeline = None if metadata.get("full_video_voiceover") else metadata.get("clip_timeline")
        volume_filter, mix_profile = music_volume_envelope(
            timeline,
            duration_seconds=duration_seconds,
            has_original_audio=has_original_audio,
            volume=volume,
            non_dialogue_boost_db=self.non_dialogue_boost_db,
            ramp_seconds=self.volume_ramp_seconds,
        )
        filters = ["asetpts=PTS-STARTPTS"]
        if self.normalize_music_loudness:
            filters.append(
                "loudnorm="
                f"I={self.music_target_lufs:.2f}:"
                f"LRA={self.music_target_lra:.2f}:"
                f"TP={self.music_true_peak_db:.2f}"
            )
        filters.extend([volume_filter, f"afade=t=in:st=0:d={self.fade_in_seconds:.3f}"])
        if duration_seconds > self.fade_out_seconds > 0:
            start = max(0.0, duration_seconds - self.fade_out_seconds)
            filters.append(f"afade=t=out:st={start:.3f}:d={self.fade_out_seconds:.3f}")
        return filters, mix_profile

    def _filter_graph(
        self,
        *,
        duration_seconds: float,
        has_original_audio: bool,
        volume: float,
        music_filters: list[str] | None = None,
    ) -> str:
        if music_filters is None:
            music_filters, _ = self._music_filters(
                duration_seconds=duration_seconds,
                has_original_audio=has_original_audio,
                volume=volume,
            )
        graph = "[1:a]" + ",".join(music_filters) + "[bgm]"
        labels = ["[0:a]"] if has_original_audio else []
        labels.append("[bgm]")
        graph += (
            ";" + "".join(labels) + f"amix=inputs={len(labels)}:duration=first:dropout_transition=0:normalize=0,"
            "alimiter=limit=0.95[a]"
        )
        return graph


def build_ass_subtitle(
    subtitle: str,
    *,
    width: int,
    height: int,
    duration_seconds: float,
    font_name: str,
    font_size: int,
    margin_v: int,
    background: bool = False,
    outline: int = 3,
    shadow: int = 1,
    switch_lines: bool = True,
    start_offset_seconds: float = 0.0,
    end_padding_seconds: float = 0.0,
) -> str:
    wrapped_lines = _wrap_subtitle_for_box(
        subtitle,
        width=width,
        height=height,
        font_size=font_size,
        margin_lr=70,
        max_lines=8 if switch_lines else 3,
        truncate=not switch_lines,
    )
    offset = max(0.0, float(start_offset_seconds or 0.0))
    display_duration = max(0.01, duration_seconds - offset - max(0.0, float(end_padding_seconds or 0.0)))
    display_events = _subtitle_display_events(wrapped_lines, display_duration) if switch_lines else [
        (0.0, display_duration, "\\N".join(wrapped_lines))
    ]
    actual_font_size = _subtitle_font_size(
        subtitle,
        width=width,
        height=height,
        configured_size=font_size,
        line_count=1 if switch_lines and len(wrapped_lines) > 1 else len(wrapped_lines),
    )
    event_lines = []
    for start, end, text in display_events:
        safe_text = text.replace("{", "").replace("}", "")
        shifted_start = min(duration_seconds, start + offset)
        shifted_end = min(duration_seconds, end + offset)
        if shifted_end <= shifted_start:
            shifted_end = min(duration_seconds, shifted_start + 0.01)
        event_lines.append(
            f"Dialogue: 0,{_ass_time(shifted_start)},{_ass_time(shifted_end)},Default,,0,0,0,,{safe_text}"
        )
    border_style = 4 if background else 1
    back_colour = "&H9A000000" if background else "&H00000000"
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
{chr(10).join(event_lines)}
"""


def build_ass_subtitle_cues(
    cues: list[dict[str, Any]],
    *,
    width: int,
    height: int,
    font_name: str = "Sans",
    font_size: int = 54,
    margin_v: int = 70,
    background: bool = False,
    outline: int = 3,
    shadow: int = 1,
    bilingual: bool = False,
    english_font_scale: float = 0.72,
) -> str:
    """Render timed dialogue cues without splitting ordinary English words."""
    event_lines: list[str] = []
    all_text = " ".join(str(cue.get("text") or "") for cue in cues)
    for cue in cues:
        text = " ".join(str(cue.get("text") or "").split()).strip()
        if not text:
            continue
        try:
            cue_alignment = int(cue.get("ass_alignment") or 0)
        except (TypeError, ValueError):
            cue_alignment = 0
        alignment_prefix = (
            rf"{{\an{cue_alignment}}}" if 1 <= cue_alignment <= 9 else ""
        )
        start = max(0.0, float(cue.get("start_seconds") or 0.0))
        end = max(start + 0.01, float(cue.get("end_seconds") or start + 0.01))
        text_zh = " ".join(str(cue.get("text_zh") or "").split()).strip()
        text_en = " ".join(str(cue.get("text_en") or "").split()).strip()
        if bilingual and (
            not text_zh
            or not text_en
            or not re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", text_zh)
            or not re.search(r"[A-Za-z]", text_en)
        ):
            raise ValueError(
                "Bilingual subtitles require paired Chinese and English text "
                f"for every spoken cue; missing translation for: {text[:80]}"
            )
        cue_bilingual = bool(
            bilingual
            and text_zh
            and text_en
            and re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", text_zh)
            and re.search(r"[A-Za-z]", text_en)
        )
        if cue_bilingual:
            bilingual_events = _paired_bilingual_subtitle_display_events(
                text_zh,
                text_en,
                end - start,
                width=width,
                height=height,
                font_size=font_size,
                english_font_scale=english_font_scale,
            )
            for local_start, local_end, caption in bilingual_events:
                safe_text = alignment_prefix + caption.replace("{", "").replace("}", "")
                event_lines.append(
                    f"Dialogue: 0,{_ass_time(start + local_start)},{_ass_time(start + local_end)},"
                    f"Default,,0,0,0,,{safe_text}"
                )
            continue
        text = text_zh or text_en or text
        wrapped = _wrap_subtitle_for_box(
            text,
            width=width,
            height=height,
            font_size=font_size,
            margin_lr=70,
            max_lines=8,
            truncate=False,
        )
        pages = ["\\N".join(wrapped[index:index + 2]) for index in range(0, len(wrapped), 2)]
        weights = [max(1, len(page.replace("\\N", " ").split())) for page in pages]
        if not _is_latin_subtitle(text):
            weights = [max(1, len(page.replace("\\N", ""))) for page in pages]
        total_weight = max(1, sum(weights))
        cursor = start
        for page_index, (page, weight) in enumerate(zip(pages, weights)):
            page_end = end if page_index == len(pages) - 1 else cursor + (end - start) * weight / total_weight
            safe_text = alignment_prefix + page.replace("{", "").replace("}", "")
            event_lines.append(
                f"Dialogue: 0,{_ass_time(cursor)},{_ass_time(page_end)},Default,,0,0,0,,{safe_text}"
            )
            cursor = page_end

    actual_font_size = _subtitle_font_size(
        all_text,
        width=width,
        height=height,
        configured_size=font_size,
        line_count=2,
    )
    border_style = 4 if background else 1
    back_colour = "&H9A000000" if background else "&H00000000"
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
{chr(10).join(event_lines)}
"""


def _paired_bilingual_subtitle_display_events(
    zh_text: str,
    en_text: str,
    duration: float,
    *,
    width: int,
    height: int,
    font_size: int,
    english_font_scale: float = 0.72,
) -> list[tuple[float, float, str]]:
    en = " ".join(str(en_text or "").split()).strip()
    zh = _space_known_latin_phrases(
        _space_mixed_cjk_latin_text(" ".join(str(zh_text or "").split()).strip()),
        en,
    )
    if not zh or not en:
        raise ValueError(
            "Bilingual subtitles require paired Chinese and English text; "
            f"zh_present={bool(zh)} en_present={bool(en)}"
        )

    zh_lines = _wrap_subtitle_for_box(
        zh,
        width=width,
        height=height,
        font_size=font_size,
        margin_lr=70,
        max_lines=max(8, len(zh)),
        truncate=False,
    )
    en_size = max(18, int(font_size * max(0.45, min(1.0, english_font_scale))))
    en_lines = _wrap_subtitle_for_box(
        en,
        width=width,
        height=height,
        font_size=en_size,
        margin_lr=80,
        max_lines=max(8, len(en)),
        truncate=False,
    )
    page_count = max(1, (len(zh_lines) + 1) // 2, (len(en_lines) + 1) // 2)
    while True:
        zh_parts = _balanced_bilingual_text_parts(zh, page_count, latin=False)
        zh_weights = [max(1, len(re.sub(r"\s+", "", part))) for part in zh_parts]
        zh_total = max(1, sum(zh_weights))
        cumulative = 0
        english_boundary_ratios: list[float] = []
        for weight in zh_weights[:-1]:
            cumulative += weight
            english_boundary_ratios.append(cumulative / zh_total)
        en_parts = _balanced_latin_text_parts_by_ratios(en, english_boundary_ratios)
        page_lines: list[list[str]] = []
        valid = True
        for zh_part, en_part in zip(zh_parts, en_parts):
            wrapped_zh = _wrap_subtitle_for_box(
                zh_part,
                width=width,
                height=height,
                font_size=font_size,
                margin_lr=70,
                max_lines=8,
                truncate=False,
            )
            wrapped_en = _wrap_subtitle_for_box(
                en_part,
                width=width,
                height=height,
                font_size=en_size,
                margin_lr=80,
                max_lines=8,
                truncate=False,
            )
            if len(wrapped_zh) > 2 or len(wrapped_en) > 2:
                valid = False
                break
            page_lines.append([*wrapped_zh, *wrapped_en])
        if valid or page_count >= 8:
            break
        page_count += 1

    pages = ["\\N".join(line.strip() for line in lines if line.strip()) for lines in page_lines]
    weights = [
        max(
            1,
            len([char for char in zh_part if not char.isspace()]),
            len(en_part.split()),
        )
        for zh_part, en_part in zip(zh_parts, en_parts)
    ]
    return _weighted_subtitle_pages(pages, weights, duration)


def _space_mixed_cjk_latin_text(text: str) -> str:
    """Add readable spacing at CJK/Latin boundaries without changing words."""
    value = re.sub(r"(?<=[\u3400-\u9fff])(?=[A-Za-z0-9])", " ", str(text or ""))
    value = re.sub(r"(?<=[A-Za-z0-9])(?=[\u3400-\u9fff])", " ", value)
    return re.sub(r"[ \t]+", " ", value).strip()


def _space_known_latin_phrases(text: str, english_text: str) -> str:
    """Recover spaces in proper names using their English caption spelling."""
    value = str(text or "")
    phrases = re.findall(
        r"\b(?:[A-Z]{2,}|[A-Z][a-z]+)(?:\s+(?:[A-Z]{2,}|[A-Z][a-z]+)){1,3}\b",
        str(english_text or ""),
    )
    for phrase in sorted(set(phrases), key=len, reverse=True):
        compact = phrase.replace(" ", "")
        value = value.replace(compact, phrase)
    return value


def _balanced_bilingual_text_parts(text: str, part_count: int, *, latin: bool) -> list[str]:
    value = " ".join(str(text or "").split()).strip()
    part_count = max(1, int(part_count or 1))
    if part_count == 1:
        return [value]
    if latin:
        words = value.split()
        if len(words) <= part_count:
            return words + [""] * (part_count - len(words))
        weights = [max(1, len(word)) for word in words]
        boundaries = _balanced_latin_boundaries(words, weights, part_count)
        return [
            " ".join(words[start:end])
            for start, end in zip([0, *boundaries], [*boundaries, len(words)])
        ]

    boundaries: list[int] = []
    cursor = 0
    connectors = ("但是", "然而", "所以", "因为", "如果", "直到", "从此", "而是", "后来", "原来", "就在", "然后", "却", "可")
    punctuation = "，。！？；：,.!?;:"
    for part_index in range(part_count - 1):
        remaining_parts = part_count - part_index
        target = cursor + round((len(value) - cursor) / remaining_parts)
        low = cursor + 2
        high = len(value) - (remaining_parts - 1) * 2
        candidates = [
            position
            for position in range(low, high + 1)
            if not _subtitle_boundary_is_forbidden(value, position)
        ] or list(range(low, high + 1)) or [target]

        def score(position: int) -> tuple[int, int]:
            previous = value[position - 1] if position > 0 else ""
            following = value[position] if position < len(value) else ""
            penalty = abs(position - target)
            if previous in punctuation:
                penalty -= 14
            if any(value.startswith(connector, position) for connector in connectors):
                penalty -= 8
            if previous.isascii() and following.isascii() and previous.isalnum() and following.isalnum():
                penalty += 100
            penalty += _cjk_boundary_penalty(value, position)
            return penalty, position

        boundary = min(candidates, key=score)
        boundaries.append(boundary)
        cursor = boundary
    return [
        value[start:end].strip()
        for start, end in zip([0, *boundaries], [*boundaries, len(value)])
    ]


def _balanced_latin_boundaries(
    words: list[str],
    weights: list[int],
    part_count: int,
) -> list[int]:
    """Balance English pages while keeping common phrase units together."""
    weak_end_words = {
        "a", "an", "and", "as", "at", "because", "but", "by", "for", "from",
        "if", "in", "into", "nor", "of", "on", "or", "so", "than", "that",
        "the", "to", "until", "when", "while", "with", "without",
    }
    bound_phrases = {
        ("according", "to"),
        ("as", "if"),
        ("as", "usual"),
        ("because", "of"),
        ("due", "to"),
        ("each", "other"),
        ("even", "though"),
        ("in", "order"),
        ("no", "longer"),
        ("not", "only"),
        ("rather", "than"),
        ("so", "that"),
        ("such", "as"),
    }
    total = sum(weights)
    boundaries: list[int] = []
    previous_boundary = 0
    for part_index in range(1, part_count):
        target = total * part_index / part_count
        minimum = previous_boundary + 1
        maximum = len(words) - (part_count - part_index)

        def score(boundary: int) -> tuple[float, int]:
            consumed = sum(weights[:boundary])
            distance = abs(consumed - target)
            previous = words[boundary - 1].strip("\"'()[]{}").lower()
            following = words[boundary].strip("\"'()[]{}").lower()
            previous_bare = previous.rstrip(",.;:!?")
            following_bare = following.rstrip(",.;:!?")
            penalty = distance
            if previous.endswith((".", "!", "?", ";", ":")):
                penalty -= 24
            elif previous.endswith(","):
                penalty -= 12
            if previous_bare in weak_end_words:
                penalty += 60
            if (previous_bare, following_bare) in bound_phrases:
                penalty += 80
            return penalty, boundary

        boundary = min(range(minimum, maximum + 1), key=score)
        boundaries.append(boundary)
        previous_boundary = boundary
    return boundaries


def _balanced_latin_text_parts_by_ratios(text: str, boundary_ratios: list[float]) -> list[str]:
    """Split a translation at semantic progress inherited from its CJK source."""
    words = str(text or "").split()
    part_count = len(boundary_ratios) + 1
    if not words or part_count <= 1:
        return [str(text or "").strip()]
    if len(words) <= part_count:
        return words + [""] * (part_count - len(words))

    weights = [max(1, len(word.strip("\"'()[]{}.,;:!?"))) for word in words]
    total = max(1, sum(weights))
    weak_end_words = {
        "a", "an", "and", "as", "at", "because", "but", "by", "for", "from",
        "if", "in", "into", "nor", "of", "on", "or", "so", "than", "that",
        "the", "to", "until", "when", "while", "with", "without",
    }
    boundaries: list[int] = []
    previous = 0
    for boundary_index, ratio in enumerate(boundary_ratios):
        remaining_parts = part_count - boundary_index - 1
        minimum = previous + 1
        maximum = len(words) - remaining_parts
        target = total * max(0.0, min(1.0, float(ratio)))

        def score(boundary: int) -> tuple[float, int]:
            consumed = sum(weights[:boundary])
            previous_word = words[boundary - 1]
            previous_bare = previous_word.strip("\"'()[]{}").rstrip(",.;:!?").lower()
            penalty = abs(consumed - target)
            if previous_word.endswith((".", "!", "?", ";", ":")):
                penalty -= 24
            elif previous_word.endswith(","):
                penalty -= 14
            if previous_bare in weak_end_words:
                penalty += 60
            return penalty, boundary

        boundary = min(range(minimum, maximum + 1), key=score)
        boundaries.append(boundary)
        previous = boundary
    return [
        " ".join(words[start:end])
        for start, end in zip([0, *boundaries], [*boundaries, len(words)])
    ]


def _balanced_unit_boundaries(weights: list[int], part_count: int) -> list[int]:
    boundaries: list[int] = []
    cursor = 0
    consumed = 0
    total = sum(weights)
    for part_index in range(1, part_count):
        target = total * part_index / part_count
        maximum = len(weights) - (part_count - part_index)
        while cursor < maximum and consumed + weights[cursor] < target:
            consumed += weights[cursor]
            cursor += 1
        boundary = max(part_index, min(maximum, cursor + 1))
        boundaries.append(boundary)
        consumed = sum(weights[:boundary])
        cursor = boundary
    return boundaries


def _weighted_subtitle_pages(
    pages: list[str],
    weights: list[int],
    duration_seconds: float,
) -> list[tuple[float, float, str]]:
    duration = max(0.01, float(duration_seconds))
    total = max(1, sum(max(1, weight) for weight in weights))
    events: list[tuple[float, float, str]] = []
    cursor = 0.0
    for index, (page, weight) in enumerate(zip(pages, weights)):
        end = duration if index == len(pages) - 1 else cursor + duration * max(1, weight) / total
        events.append((cursor, max(cursor + 0.01, min(duration, end)), page))
        cursor = end
    return events


def replace_video_audio_with_dialogue(
    video_path: Path,
    audio_paths: list[Path],
    cues: list[dict[str, Any]],
    output_path: Path,
    *,
    config: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> AssetResult:
    """Replace a generated clip's native audio with timed dialogue tracks."""
    if not audio_paths or len(audio_paths) != len(cues):
        raise ValueError("dialogue audio replacement requires one audio file per cue")
    ffmpeg_exe = _ffmpeg_executable()
    if ffmpeg_exe is None:
        raise RuntimeError("ffmpeg is not available on PATH")
    source_video_duration = _probe_video_duration(video_path)
    if source_video_duration <= 0:
        raise RuntimeError(f"cannot determine video duration for {video_path}")

    config = config or {}
    sample_rate = _positive_int(config.get("sample_rate"), default=48000)
    bitrate = str(config.get("audio_bitrate", "192k") or "192k")
    max_tempo = _bounded_float(
        config.get("max_tempo"),
        default=1.5,
        minimum=1.0,
        maximum=2.0,
    )
    srun = _srun_config(config)
    ffmpeg_threads = _positive_int(
        config.get("ffmpeg_threads"),
        default=_positive_int(srun.get("cpus_per_task"), default=1),
    )
    ensure_dir(output_path.parent)

    command = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        str(ffmpeg_threads),
        "-filter_threads",
        str(ffmpeg_threads),
        "-filter_complex_threads",
        "1",
        "-i",
        str(video_path),
    ]
    for audio_path in audio_paths:
        command.extend(["-i", str(audio_path)])

    audio_durations = [_probe_audio_duration(path) for path in audio_paths]
    for audio_path, audio_duration in zip(audio_paths, audio_durations):
        if audio_duration <= 0:
            raise RuntimeError(f"cannot determine dialogue audio duration for {audio_path}")
    video_duration = source_video_duration
    extension_seconds = 0.0
    timed_cues = [dict(cue) for cue in cues]
    if bool(config.get("extend_video_to_fit", False)):
        required_duration = _required_dialogue_video_duration(
            timed_cues,
            audio_durations,
            video_duration=source_video_duration,
            max_tempo=max_tempo,
        )
        extension_seconds = max(0.0, required_duration - source_video_duration)
        max_extension = _positive_float(
            config.get("max_extension_seconds"),
            default=8.0,
        )
        if extension_seconds > max_extension + 0.0005:
            raise RuntimeError(
                "dialogue audio requires excessive video extension: "
                f"required={extension_seconds:.3f}s max={max_extension:.3f}s"
            )
        if extension_seconds > 0.0005:
            video_duration = required_duration
            timed_cues[-1]["end_seconds"] = (
                float(timed_cues[-1].get("end_seconds") or source_video_duration)
                + extension_seconds
            )
    rendered_cues, tempo = _retime_dialogue_cues(
        timed_cues,
        audio_durations,
        video_duration=video_duration,
        max_tempo=max_tempo,
    )

    preserve_native_ambience = bool(
        config.get("preserve_native_ambience", False)
        and _probe_audio_duration(video_path) > 0
    )
    native_audio_gain = _bounded_float(
        config.get("native_audio_gain"), default=0.38, minimum=0.0, maximum=1.5
    )
    filters = [
        f"anullsrc=r={sample_rate}:cl=stereo,atrim=0:{video_duration:.6f}[silence]"
    ]
    native_label = ""
    if preserve_native_ambience:
        filters.append(
            f"[0:a]aresample={sample_rate},"
            f"aformat=sample_fmts=fltp:sample_rates={sample_rate}:channel_layouts=stereo,"
            f"volume={native_audio_gain:.4f},atrim=0:{video_duration:.6f},"
            "asetpts=PTS-STARTPTS[native]"
        )
        native_label = "[native]"
    dialogue_labels: list[str] = []
    for index, (audio_path, cue) in enumerate(
        zip(audio_paths, rendered_cues),
        start=1,
    ):
        start = float(cue["start_seconds"])
        trim_duration = float(cue["rendered_duration_seconds"])
        chain = [
            f"[{index}:a]aresample={sample_rate}",
            "aformat=sample_fmts=fltp:sample_rates="
            f"{sample_rate}:channel_layouts=stereo",
        ]
        if tempo > 1.0005:
            chain.append(_ffmpeg_atempo_chain(tempo))
        chain.extend(
            [
                f"atrim=0:{trim_duration:.6f}",
                "asetpts=PTS-STARTPTS",
                "afade=t=in:st=0:d=0.025",
                f"afade=t=out:st={max(0.0, trim_duration - 0.04):.6f}:d=0.04",
                f"adelay={int(round(start * 1000))}|{int(round(start * 1000))}",
            ]
        )
        label = f"dialogue{index}"
        filters.append(",".join(chain) + f"[{label}]")
        dialogue_labels.append(f"[{label}]")
        cue["source_audio"] = str(audio_path)

    mix_inputs = "[silence]" + native_label + "".join(dialogue_labels)
    filters.append(
        f"{mix_inputs}amix=inputs={len(dialogue_labels) + 1 + bool(native_label)}:"
        "duration=first:dropout_transition=0:normalize=0,"
        "alimiter=limit=0.95[aout]"
    )
    output_args = [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-t",
            f"{video_duration:.6f}",
    ]
    if extension_seconds > 0.0005:
        output_args.extend(
            [
                "-vf",
                f"tpad=stop_mode=clone:stop_duration={extension_seconds:.6f}",
                "-c:v",
                "libx264",
                "-threads",
                str(ffmpeg_threads),
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
            ]
        )
    else:
        output_args.extend(["-c:v", "copy"])
    output_args.extend(
        [
            "-c:a",
            "aac",
            "-b:a",
            bitrate,
            "-ar",
            str(sample_rate),
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    command.extend(output_args)
    _run_command(
        command,
        env=_ffmpeg_env(),
        srun=srun,
        job_name="shortdrama_dialogue_override",
    )
    output_video_duration = _probe_video_duration(output_path)
    output_audio_duration = _probe_audio_duration(output_path)
    if (
        output_video_duration <= 0
        or output_audio_duration <= 0
        or abs(output_video_duration - output_audio_duration) > 0.15
    ):
        raise RuntimeError(
            "dialogue replacement produced an unsynchronized clip: "
            f"video={output_video_duration:.3f}s audio={output_audio_duration:.3f}s"
        )
    return AssetResult(
        path=output_path,
        provider="ffmpeg_dialogue_override",
        kind="video",
        metadata={
            **(metadata or {}),
            "source_video": str(video_path),
            "native_audio_replaced": not preserve_native_ambience,
            "native_ambience_preserved": preserve_native_ambience,
            "dialogue_provider": "elevenlabs",
            "dialogue_cues": rendered_cues,
            "source_video_duration_seconds": source_video_duration,
            "video_extension_seconds": extension_seconds,
            "video_duration_seconds": output_video_duration,
            "audio_duration_seconds": output_audio_duration,
        },
    )


def _required_dialogue_video_duration(
    cues: list[dict[str, Any]],
    audio_durations: list[float],
    *,
    video_duration: float,
    max_tempo: float,
) -> float:
    """Return the shortest clip duration that preserves cue spacing and tempo."""
    if not cues or len(cues) != len(audio_durations):
        raise ValueError("dialogue duration requires one audio duration per cue")
    lead = max(0.0, min(video_duration, float(cues[0].get("start_seconds") or 0.0)))
    last_end = min(video_duration, float(cues[-1].get("end_seconds") or video_duration))
    tail = max(0.0, video_duration - last_end)
    gaps = sum(
        max(
            0.0,
            float(cues[index + 1].get("start_seconds") or 0.0)
            - float(cues[index].get("end_seconds") or 0.0),
        )
        for index in range(len(cues) - 1)
    )
    speech = sum(max(0.0, float(duration)) for duration in audio_durations) / max_tempo
    return max(video_duration, lead + gaps + speech + tail)


def _retime_dialogue_cues(
    cues: list[dict[str, Any]],
    audio_durations: list[float],
    *,
    video_duration: float,
    max_tempo: float,
) -> tuple[list[dict[str, Any]], float]:
    """Fit ordered dialogue to one clip using the actual synthesized durations."""
    if not cues or len(cues) != len(audio_durations):
        raise ValueError("dialogue retiming requires one audio duration per cue")

    lead = max(0.0, min(video_duration, float(cues[0].get("start_seconds") or 0.0)))
    last_end = min(
        video_duration,
        float(cues[-1].get("end_seconds") or video_duration),
    )
    tail = max(0.0, video_duration - last_end)
    gaps = [
        max(
            0.0,
            float(cues[index + 1].get("start_seconds") or 0.0)
            - float(cues[index].get("end_seconds") or 0.0),
        )
        for index in range(len(cues) - 1)
    ]
    available = video_duration - lead - tail - sum(gaps)
    if available <= 0.25:
        raise RuntimeError("dialogue timing leaves no usable speech window")

    total_audio = sum(max(0.0, float(duration)) for duration in audio_durations)
    tempo = max(1.0, total_audio / available)
    if tempo > max_tempo + 0.0005:
        raise RuntimeError(
            "dialogue audio cannot fit this clip without excessive speed-up: "
            f"source={total_audio:.3f}s available={available:.3f}s "
            f"required_tempo={tempo:.3f} max_tempo={max_tempo:.3f}; "
            "shorten the scripted exchange"
        )

    cursor = lead
    rendered: list[dict[str, Any]] = []
    for index, (cue, audio_duration) in enumerate(zip(cues, audio_durations)):
        rendered_duration = float(audio_duration) / tempo
        end = min(video_duration - tail, cursor + rendered_duration)
        rendered.append(
            {
                **cue,
                "start_seconds": round(cursor, 3),
                "end_seconds": round(end, 3),
                "source_duration_seconds": round(float(audio_duration), 3),
                "tempo": round(tempo, 4),
                "rendered_duration_seconds": round(max(0.0, end - cursor), 3),
            }
        )
        cursor = end + (gaps[index] if index < len(gaps) else 0.0)
    return rendered, tempo


def _ffmpeg_atempo_chain(speed: float) -> str:
    remaining = max(0.5, float(speed))
    filters: list[str] = []
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    filters.append(f"atempo={remaining:.6f}")
    return ",".join(filters)


def burn_subtitle_cues(
    video_path: Path,
    cues: list[dict[str, Any]],
    *,
    config: dict[str, Any] | None = None,
    audio_dynamics: dict[str, Any] | None = None,
) -> Path:
    """Burn timed cues into an existing video while preserving its native audio."""
    if not cues:
        return video_path
    config = config or {}
    ffmpeg_exe = _ffmpeg_executable(config)
    if ffmpeg_exe is None:
        raise RuntimeError("ffmpeg is not available on PATH")
    width = int(config.get("width", 1280))
    height = int(config.get("height", 720))
    ass_path = video_path.with_suffix(".ass")
    write_text(
        ass_path,
        build_ass_subtitle_cues(
            cues,
            width=width,
            height=height,
            font_name=str(config.get("font_name", "Sans")),
            font_size=int(config.get("font_size", 48)),
            margin_v=int(config.get("margin_v", 52)),
            background=bool(config.get("subtitle_background", False)),
            outline=int(config.get("subtitle_outline", 3)),
            shadow=int(config.get("subtitle_shadow", 1)),
            bilingual=bool(config.get("subtitle_bilingual", False)),
            english_font_scale=float(config.get("subtitle_english_font_scale", 0.72)),
        ),
    )
    return burn_subtitle_file(
        video_path,
        ass_path,
        config=config,
        dialogue_mix_filter=_dialogue_mix_volume_filter(
            cues,
            config,
            audio_dynamics=audio_dynamics,
        ),
    )


def _dialogue_mix_volume_filter(
    cues: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    audio_dynamics: dict[str, Any] | None = None,
    bypass_preview_gate: bool = False,
) -> str:
    """Build a conservative fader ride from planned 1-5 energy nodes.

    The loudest planned node stays at unity gain, so the operation cannot add
    clipping. Quieter nodes are attenuated and linearly connected across the
    actual ASR-aligned dialogue span. This changes neither timing nor pitch and
    keeps the complete H3-native waveform and ambience.
    """
    settings = config.get("dialogue_mix_automation")
    if not isinstance(settings, dict) or not bool(settings.get("enabled", False)):
        return ""
    preview_gate_enabled = bool(settings.get("preview_gate_enabled", False))
    if preview_gate_enabled and not bypass_preview_gate:
        dynamics = audio_dynamics if isinstance(audio_dynamics, dict) else {}
        preview = dynamics.get("dialogue_mix_preview")
        preview = preview if isinstance(preview, dict) else {}
        if str(preview.get("status") or "") != "ok":
            return ""
        try:
            source_lra = float(dynamics.get("lra_lu"))
            candidate_lra = float(preview.get("lra_lu"))
        except (TypeError, ValueError):
            return ""
        protect_source_lra = max(
            0.0,
            _positive_float(settings.get("protect_source_lra_lu"), default=1.8),
        )
        minimum_gain = max(
            0.0,
            _positive_float(
                settings.get("minimum_predicted_lra_gain_lu"),
                default=0.1,
            ),
        )
        # Already expressive native H3 speech is left byte-for-byte in its
        # original dynamics.  Flat speech receives a fader ride only when the
        # same QA decode predicts a real LRA improvement.
        if source_lra >= protect_source_lra or candidate_lra < source_lra + minimum_gain:
            return ""
    db_per_step = min(
        2.5,
        max(0.0, _positive_float(settings.get("db_per_energy_step"), default=1.8)),
    )
    max_attenuation = min(
        6.0,
        max(0.0, _positive_float(settings.get("max_attenuation_db"), default=4.5)),
    )
    minimum_span = max(
        0.5,
        _positive_float(settings.get("minimum_span_seconds"), default=1.2),
    )
    spans: list[tuple[float, float, tuple[float, float, float]]] = []
    for cue in cues:
        if not isinstance(cue, dict):
            continue
        performance = cue.get("performance")
        performance = performance if isinstance(performance, dict) else {}
        levels = [
            float(value)
            for value in re.findall(
                r"\b([1-5](?:\.\d+)?)\s*/\s*5\b",
                str(performance.get("energy") or ""),
            )
        ]
        if len(levels) < 2 or max(levels) - min(levels) < 0.25:
            continue
        if len(levels) == 2:
            levels.insert(1, (levels[0] + levels[1]) / 2.0)
        levels = levels[:3]
        try:
            start = max(0.0, float(cue.get("start_seconds")))
            end = float(cue.get("end_seconds"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(start) or not math.isfinite(end) or end - start < minimum_span:
            continue
        peak = max(levels)
        gains_db = tuple(
            -min(max_attenuation, max(0.0, (peak - level) * db_per_step))
            for level in levels
        )
        amplitudes = tuple(10.0 ** (gain / 20.0) for gain in gains_db)
        spans.append((start, end, amplitudes))
    if not spans:
        return ""

    expression = "1"
    for start, end, amplitudes in reversed(spans):
        middle = (start + end) / 2.0
        a0, a1, a2 = amplitudes
        rising = (
            f"{a0:.6f}+({a1:.6f}-{a0:.6f})*"
            f"(t-{start:.3f})/{max(0.001, middle - start):.3f}"
        )
        falling = (
            f"{a1:.6f}+({a2:.6f}-{a1:.6f})*"
            f"(t-{middle:.3f})/{max(0.001, end - middle):.3f}"
        )
        ride = f"if(lt(t,{middle:.3f}),{rising},{falling})"
        expression = (
            f"if(between(t,{start:.3f},{end:.3f}),{ride},{expression})"
        )
    return f"volume='{expression}':eval=frame"


def burn_subtitle_file(
    video_path: Path,
    ass_path: Path,
    *,
    config: dict[str, Any] | None = None,
    dialogue_mix_filter: str = "",
) -> Path:
    """Burn an existing ASS file after downstream video refinement."""
    config = config or {}
    if not ass_path.is_file():
        raise FileNotFoundError(f"subtitle file does not exist: {ass_path}")
    ffmpeg_exe = _ffmpeg_executable(config)
    if ffmpeg_exe is None:
        raise RuntimeError("ffmpeg is not available on PATH")
    temp_path = video_path.with_name(f"{video_path.stem}.subtitle_tmp{video_path.suffix}")
    subtitle_filter = f"subtitles={_ffmpeg_filter_path(ass_path)}"
    font_file_value = str(config.get("font_file") or "").strip()
    if font_file_value:
        font_file = Path(font_file_value)
        if not font_file.is_absolute():
            font_file = Path.cwd() / font_file
        if font_file.exists():
            subtitle_filter += f":fontsdir={_ffmpeg_filter_path(font_file.parent)}"
    # Subtitle burn is deliberately geometry-neutral. Camera language belongs
    # to generation or an explicit editing stage, never this text overlay.
    video_filter = subtitle_filter

    command = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        str(_positive_int(config.get("ffmpeg_threads"), default=1)),
        "-filter_threads",
        str(_positive_int(config.get("filter_threads"), default=1)),
        "-filter_complex_threads",
        str(_positive_int(config.get("filter_complex_threads"), default=1)),
        "-i",
        str(video_path),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-vf",
        video_filter,
        "-c:v",
        "libx264",
        "-threads",
        str(_positive_int(config.get("ffmpeg_threads"), default=1)),
        "-preset",
        str(config.get("subtitle_video_preset", "veryfast")),
        "-crf",
        str(config.get("subtitle_video_crf", 18)),
        "-pix_fmt",
        "yuv420p",
    ]
    if dialogue_mix_filter:
        mix_settings = config.get("dialogue_mix_automation")
        mix_settings = mix_settings if isinstance(mix_settings, dict) else {}
        command.extend(
            [
                "-af",
                dialogue_mix_filter,
                "-c:a",
                "aac",
                "-b:a",
                str(mix_settings.get("audio_bitrate") or "192k"),
            ]
        )
    else:
        command.extend(["-c:a", "copy"])
    command.extend(["-movflags", "+faststart", str(temp_path)])
    _run_command(
        command,
        env=_ffmpeg_env(),
        srun=_srun_config(config),
        job_name=str(config.get("subtitle_job_name") or "shortdrama_subtitles"),
    )
    temp_path.replace(video_path)
    write_json(
        video_path.with_suffix(video_path.suffix + ".subtitle-burned.json"),
        {
            "schema_version": 1,
            "video_path": video_path.name,
            "subtitle_path": ass_path.name,
            "video_mtime": video_path.stat().st_mtime,
            "subtitle_mtime": ass_path.stat().st_mtime,
            "completed_at": time.time(),
        },
    )
    return video_path


def append_silent_media_tail(
    video_path: Path,
    tail_seconds: float,
    *,
    config: dict[str, Any] | None = None,
    source_duration_seconds: float | None = None,
    has_audio: bool | None = None,
) -> Path:
    """Append a frozen visual tail and silence without replacing native speech."""
    tail_seconds = max(0.0, float(tail_seconds))
    if tail_seconds < 0.01:
        return video_path
    config = config or {}
    ffmpeg_exe = _ffmpeg_executable(config)
    if ffmpeg_exe is None:
        raise RuntimeError("ffmpeg is not available on PATH")
    source_duration = float(source_duration_seconds or 0.0)
    if source_duration <= 0:
        source_duration = _probe_video_duration(video_path)
    if source_duration <= 0:
        raise RuntimeError(f"cannot probe video duration for tail padding: {video_path}")
    target_duration = source_duration + tail_seconds
    temp_path = video_path.with_name(f"{video_path.stem}.tail_tmp{video_path.suffix}")
    command = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        str(_positive_int(config.get("ffmpeg_threads"), default=1)),
        "-filter_threads",
        str(_positive_int(config.get("filter_threads"), default=1)),
        "-i",
        str(video_path),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-vf",
        f"tpad=stop_mode=clone:stop_duration={tail_seconds:.6f}",
    ]
    media_has_audio = _has_audio_stream(video_path) if has_audio is None else bool(has_audio)
    if media_has_audio:
        command.extend(["-af", "apad"])
    command.extend(
        [
            "-t",
            f"{target_duration:.6f}",
            "-c:v",
            "libx264",
            "-threads",
            str(_positive_int(config.get("ffmpeg_threads"), default=1)),
            "-preset",
            str(config.get("tail_video_preset", "veryfast")),
            "-crf",
            str(config.get("tail_video_crf", 18)),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            str(config.get("tail_audio_bitrate", "192k")),
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            str(temp_path),
        ]
    )
    _run_command(
        command,
        env=_ffmpeg_env(),
        srun=_srun_config(config),
        job_name=str(config.get("tail_padding_job_name") or "shortdrama_native_tail"),
    )
    temp_path.replace(video_path)
    return video_path


def enforce_quiet_dialogue_lead(
    video_path: Path,
    first_cue_start_seconds: float,
    *,
    config: dict[str, Any] | None = None,
) -> Path:
    """Remove native-model vocal leakage before the first scripted dialogue cue."""
    cue_start = max(0.0, float(first_cue_start_seconds))
    config = config or {}
    if cue_start < 0.05 or not _has_audio_stream(video_path):
        return video_path
    ffmpeg_exe = _ffmpeg_executable(config)
    if ffmpeg_exe is None:
        raise RuntimeError("ffmpeg is not available on PATH")
    fade_seconds = max(
        0.01, float(config.get("dialogue_quiet_lead_fade_seconds", 0.08))
    )
    pre_roll_seconds = max(
        0.0, float(config.get("dialogue_quiet_lead_pre_roll_seconds", 0.04))
    )
    fade_start = max(0.0, cue_start - pre_roll_seconds)
    temp_path = video_path.with_name(
        f"{video_path.stem}.quiet_lead_tmp{video_path.suffix}"
    )
    audio_filter = (
        f"volume=0:enable='lt(t,{fade_start:.6f})',"
        f"afade=t=in:st={fade_start:.6f}:d={fade_seconds:.6f}"
    )
    command = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        str(_positive_int(config.get("ffmpeg_threads"), default=1)),
        "-i",
        str(video_path),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0",
        "-c:v",
        "copy",
        "-af",
        audio_filter,
        "-c:a",
        "aac",
        "-b:a",
        str(config.get("quiet_lead_audio_bitrate", "192k")),
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        str(temp_path),
    ]
    _run_command(
        command,
        env=_ffmpeg_env(),
        srun=_srun_config(config),
        job_name=str(config.get("quiet_lead_job_name") or "shortdrama_quiet_lead"),
    )
    temp_path.replace(video_path)
    return video_path


def build_srt_subtitle(
    subtitle: str,
    duration_seconds: float,
    *,
    start_offset_seconds: float = 0.0,
    end_padding_seconds: float = 0.0,
) -> str:
    lines = _wrap_subtitle(subtitle, max_chars=42, max_lines=8, truncate=False)
    offset = max(0.0, float(start_offset_seconds or 0.0))
    display_duration = max(0.01, duration_seconds - offset - max(0.0, float(end_padding_seconds or 0.0)))
    events = _subtitle_display_events(lines, display_duration)
    blocks = []
    for index, (start, end, text) in enumerate(events, start=1):
        shifted_start = min(duration_seconds, start + offset)
        shifted_end = min(duration_seconds, end + offset)
        if shifted_end <= shifted_start:
            shifted_end = min(duration_seconds, shifted_start + 0.01)
        blocks.append(f"{index}\n{_srt_time(shifted_start)} --> {_srt_time(shifted_end)}\n{text}\n")
    return "\n".join(blocks)


def _wrap_subtitle(
    text: str,
    max_chars: int = 19,
    max_lines: int = 3,
    *,
    truncate: bool = True,
) -> list[str]:
    compact = " ".join(text.split())
    if not compact:
        return [""]
    if _is_latin_subtitle(compact):
        return _wrap_latin_subtitle(
            compact,
            max_chars=max_chars,
            max_lines=max_lines,
            truncate=truncate,
        )
    lines = _wrap_cjk_subtitle_naturally(compact, max_chars=max_chars)
    lines = lines[:max_lines]
    if truncate and len(lines) == max_lines and len("".join(lines)) < len(compact):
        lines[-1] = lines[-1].rstrip("，。,. ") + "..."
    return lines


def _wrap_cjk_subtitle_naturally(text: str, *, max_chars: int) -> list[str]:
    max_chars = max(4, int(max_chars or 19))
    clauses = [
        match.group(0)
        for match in re.finditer(r"[^，。！？；：,.!?;:]+[，。！？；：,.!?;:]*", text)
        if match.group(0)
    ]
    if not clauses:
        clauses = [text]

    lines: list[str] = []
    current = ""
    for clause in clauses:
        if len(clause) > max_chars:
            if current:
                lines.append(current)
                current = ""
            lines.extend(_split_long_cjk_clause(clause, max_chars=max_chars))
            continue
        if not current or len(current) + len(clause) <= max_chars:
            current += clause
        else:
            lines.append(current)
            current = clause
    if current:
        lines.append(current)

    # A very short final page looks like a rendering bug. Keep the semantic
    # clause intact and allow a small width tolerance rather than orphaning it.
    if len(lines) >= 2 and len(lines[-1].rstrip("，。！？；：,.!?;:")) <= 2:
        if len(lines[-2]) + len(lines[-1]) <= max_chars + 4:
            lines[-2] += lines[-1]
            lines.pop()
    return [line for line in lines if line]


def _split_long_cjk_clause(clause: str, *, max_chars: int) -> list[str]:
    if len(clause) <= max_chars:
        return [clause]
    part_count = max(2, (len(clause) + max_chars - 1) // max_chars)
    lines: list[str] = []
    cursor = 0
    connectors = (
        "但是",
        "然而",
        "所以",
        "因为",
        "如果",
        "直到",
        "从此",
        "而是",
        "并且",
        "同时",
        "后来",
        "原来",
        "就在",
        "然后",
        "却",
        "可",
    )
    for part_index in range(part_count - 1):
        remaining_parts = part_count - part_index
        remaining_length = len(clause) - cursor
        target = cursor + max(1, round(remaining_length / remaining_parts))
        low = cursor + 2
        high = len(clause) - (remaining_parts - 1) * 2
        candidates = [
            position
            for position in range(low, high + 1)
            if not _subtitle_boundary_is_forbidden(clause, position)
        ] or list(range(low, high + 1)) or [target]

        def boundary_score(position: int) -> tuple[int, int]:
            previous = clause[position - 1] if position > 0 else ""
            following = clause[position] if position < len(clause) else ""
            ascii_split = (
                previous.isascii()
                and following.isascii()
                and previous.isalnum()
                and following.isalnum()
            )
            connector_break = any(clause.startswith(value, position) for value in connectors)
            penalty = 100 if ascii_split else 0
            if connector_break:
                penalty -= 8
            penalty += _cjk_boundary_penalty(clause, position)
            return penalty + abs(position - target), position

        boundary = min(candidates, key=boundary_score)
        lines.append(clause[cursor:boundary])
        cursor = boundary
    lines.append(clause[cursor:])
    return lines


def _cjk_boundary_penalty(value: str, position: int) -> int:
    """Discourage visually legal but linguistically awkward Chinese line breaks."""
    if position <= 0 or position >= len(value):
        return 0
    previous = value[position - 1]
    following = value[position]
    weak_end = "的地得和与及或在把被给向从对为是有将就都也还又"
    weak_start = "的地得了着过们吗呢吧啊呀嘛么而且以及"
    number_chars = "0123456789零一二三四五六七八九十百千万亿两"
    unit_chars = "十百千万亿元年月日时分秒米公里美元块岁个次套栋杯"
    penalty = 0
    if previous in weak_end:
        penalty += 45
    if following in weak_start:
        penalty += 45
    if previous in number_chars and following in unit_chars:
        penalty += 80
    if previous in number_chars and following in number_chars:
        penalty += 120
    if previous in unit_chars and following in number_chars:
        penalty += 120
    if previous in unit_chars and following in unit_chars:
        penalty += 40
    return penalty


def _subtitle_boundary_is_forbidden(value: str, position: int) -> bool:
    """Keep names, identifiers, and common Chinese compounds on one page."""
    if position <= 0 or position >= len(value):
        return False
    previous = value[position - 1]
    following = value[position]
    left_nonspace = value[:position].rstrip()
    right_nonspace = value[position:].lstrip()
    semantic_previous = left_nonspace[-1] if left_nonspace else previous
    semantic_following = right_nonspace[0] if right_nonspace else following
    if semantic_previous in "的地得和与及或在把被给向从对为将就都也还又":
        return True
    if semantic_following in "的地得了着过们吗呢吧啊呀嘛么而且以及":
        return True
    if previous.isascii() and following.isascii() and previous.isalnum() and following.isalnum():
        return True
    # Keep adjacent capitalized words in a proper name together even after
    # readable spaces have been restored from the English caption.
    left = re.search(r"([A-Za-z0-9]+)\s*$", value[:position])
    right = re.match(r"\s*([A-Za-z0-9]+)", value[position:])
    if left and right:
        left_word = left.group(1)
        right_word = right.group(1)
        if (
            (left_word.isupper() or left_word[:1].isupper())
            and (right_word.isupper() or right_word[:1].isupper())
        ):
            return True

    # These are language-level compounds and role nouns, not story-specific
    # entities. Protecting them avoids subtitle pages such as "投|资人" and
    # "工|程师" when a balanced character count lands inside a word.
    protected_terms = (
        "负责人", "投资人", "工程师", "程序员", "管理员", "主持人", "创始人",
        "董事会", "办公室", "会议室", "发布会", "控制台", "显示器", "服务器",
        "倒计时", "仪表盘", "工作流", "客户", "补丁", "系统", "算法", "合同",
        "授权", "审计", "贷款", "库存", "证据", "员工", "数字", "虚拟", "现实",
        "投资", "负责", "工程", "程序", "管理", "主持", "创始", "董事", "办公",
    )
    window_start = max(0, position - 5)
    window_end = min(len(value), position + 5)
    window = value[window_start:window_end]
    local_position = position - window_start
    for term in protected_terms:
        search_from = 0
        while True:
            start = window.find(term, search_from)
            if start < 0:
                break
            if start < local_position < start + len(term):
                return True
            search_from = start + 1
    return False


def _wrap_subtitle_for_box(
    text: str,
    *,
    width: int,
    height: int,
    font_size: int,
    margin_lr: int,
    max_lines: int,
    truncate: bool = True,
) -> list[str]:
    compact = " ".join(text.split())
    if not compact:
        return [""]
    available_width = max(240, width - margin_lr * 2)
    if _is_latin_subtitle(compact):
        line_chars = int(available_width / max(1.0, font_size * 0.43))
        return _wrap_latin_subtitle(
            compact,
            max_chars=max(32, min(58, line_chars)),
            max_lines=max_lines,
            truncate=truncate,
        )
    line_chars = int(available_width / max(1.0, font_size * 0.86))
    if height <= 1080 and width >= height:
        line_chars += 2
    return _wrap_subtitle(
        compact,
        max_chars=max(14, min(26, line_chars)),
        max_lines=max_lines,
        truncate=truncate,
    )


def _subtitle_font_size(
    text: str,
    *,
    width: int,
    height: int,
    configured_size: int,
    line_count: int,
) -> int:
    if not _is_latin_subtitle(text):
        return configured_size
    scale = 0.78 if width >= height else 0.86
    if line_count >= 3:
        scale *= 0.92
    return max(34, min(configured_size, int(round(configured_size * scale))))


def _wrap_latin_subtitle(text: str, *, max_chars: int, max_lines: int, truncate: bool = True) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    current = ""
    for word in words:
        if len(word) > max_chars:
            if current:
                lines.append(current)
                current = ""
                if len(lines) >= max_lines:
                    break
            chunks = _split_long_word(word, max_chars)
            for chunk in chunks:
                lines.append(chunk)
                if len(lines) >= max_lines:
                    break
            if len(lines) >= max_lines:
                break
            continue
        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            lines.append(current)
            if len(lines) >= max_lines:
                current = ""
                break
        current = word
    if current and len(lines) < max_lines:
        lines.append(current)
    if not lines:
        lines = [text[:max_chars]]
    if truncate and len(lines) == max_lines and len(" ".join(lines)) < len(text):
        lines[-1] = lines[-1].rstrip(" ,.;:!?") + "..."
    return lines


def _subtitle_display_events(lines: list[str], duration_seconds: float) -> list[tuple[float, float, str]]:
    visible = [line.strip() for line in lines if line.strip()]
    if not visible:
        return [(0.0, max(0.01, duration_seconds), "")]
    if len(visible) == 1:
        return [(0.0, max(0.01, duration_seconds), visible[0])]
    total_weight = sum(max(1, len([char for char in line if not char.isspace()])) for line in visible)
    events: list[tuple[float, float, str]] = []
    cursor = 0.0
    duration = max(0.01, duration_seconds)
    for index, line in enumerate(visible):
        if index == len(visible) - 1:
            end = duration
        else:
            weight = max(1, len([char for char in line if not char.isspace()]))
            end = min(duration, cursor + duration * weight / max(1, total_weight))
        if end <= cursor:
            end = min(duration, cursor + 0.01)
        events.append((cursor, end, line))
        cursor = end
    return events


def _split_long_word(word: str, max_chars: int) -> list[str]:
    if max_chars <= 1:
        return [word]
    chunks = []
    cursor = 0
    while cursor < len(word):
        end = min(len(word), cursor + max_chars - 1)
        suffix = "-" if end < len(word) else ""
        chunks.append(word[cursor:end] + suffix)
        cursor = end
    return chunks


def _even_int(value: float) -> int:
    rounded = int(round(value))
    return rounded if rounded % 2 == 0 else rounded + 1


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [item.strip().lower() for item in value.split(",") if item.strip()]
    if isinstance(value, list):
        return [str(item).strip().lower() for item in value if str(item).strip()]
    return []


def _is_latin_subtitle(text: str) -> bool:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return False
    latin = sum(1 for char in letters if ("A" <= char <= "Z") or ("a" <= char <= "z"))
    return latin / len(letters) >= 0.75


def _ass_time(seconds: float) -> str:
    total_centiseconds = int(round(seconds * 100))
    cs = total_centiseconds % 100
    total_seconds = total_centiseconds // 100
    sec = total_seconds % 60
    total_minutes = total_seconds // 60
    minute = total_minutes % 60
    hour = total_minutes // 60
    return f"{hour}:{minute:02d}:{sec:02d}.{cs:02d}"


def _srt_time(seconds: float) -> str:
    total_ms = int(round(seconds * 1000))
    ms = total_ms % 1000
    total_seconds = total_ms // 1000
    sec = total_seconds % 60
    total_minutes = total_seconds // 60
    minute = total_minutes % 60
    hour = total_minutes // 60
    return f"{hour:02d}:{minute:02d}:{sec:02d},{ms:03d}"


def _ffmpeg_filter_path(path: Path) -> str:
    escaped = str(path.resolve()).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    return f"'{escaped}'"


def _probe_duration(path: Path) -> float:
    if not path.exists() or path.suffix.lower() in {".txt", ".json"}:
        return 0.0

    ffprobe_exe = _ffprobe_executable()
    if ffprobe_exe is None:
        return _probe_duration_with_ffmpeg(path)

    try:
        result = subprocess.run(
            [
                ffprobe_exe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        data = json.loads(result.stdout)
        return float(data.get("format", {}).get("duration", 0) or 0)
    except (subprocess.SubprocessError, ValueError, json.JSONDecodeError):
        return 0.0


def _probe_video_duration(path: Path) -> float:
    return _probe_stream_duration(path, "v:0")


def _probe_audio_duration(path: Path) -> float:
    return _probe_stream_duration(path, "a:0")


def _probe_stream_duration(path: Path, stream_selector: str) -> float:
    if not path.exists():
        return 0.0
    ffprobe_exe = _ffprobe_executable()
    if ffprobe_exe is None:
        return _probe_stream_duration_with_ffmpeg(path, stream_selector)
    try:
        result = subprocess.run(
            [
                ffprobe_exe,
                "-v",
                "error",
                "-select_streams",
                stream_selector,
                "-show_entries",
                "stream=duration",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        streams = json.loads(result.stdout).get("streams") or []
        if not streams:
            return 0.0
        return float(streams[0].get("duration", 0) or 0)
    except (subprocess.SubprocessError, ValueError, json.JSONDecodeError):
        return 0.0


def _probe_stream_duration_with_ffmpeg(path: Path, stream_selector: str) -> float:
    ffmpeg_exe = _ffmpeg_executable()
    if ffmpeg_exe is None or not path.exists():
        return 0.0
    if stream_selector.startswith("v"):
        packet_duration = _probe_video_packet_duration_with_ffmpeg(
            path,
            ffmpeg_exe=ffmpeg_exe,
            stream_selector=stream_selector,
        )
        if packet_duration > 0:
            return packet_duration
    try:
        disable_other_stream = "-an" if stream_selector.startswith("v") else "-vn"
        result = subprocess.run(
            [
                ffmpeg_exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-progress",
                "pipe:1",
                "-nostats",
                "-i",
                str(path),
                "-map",
                f"0:{stream_selector}",
                disable_other_stream,
                "-c",
                "copy",
                "-f",
                "null",
                "-",
            ],
            check=False,
            capture_output=True,
            text=True,
            env=_ffmpeg_env(),
        )
    except subprocess.SubprocessError:
        return 0.0
    matches = re.findall(r"^out_time=(\d+):(\d+):(\d+(?:\.\d+)?)$", result.stdout, re.MULTILINE)
    if not matches:
        return 0.0
    hours, minutes, seconds = matches[-1]
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _probe_video_packet_duration_with_ffmpeg(
    path: Path,
    *,
    ffmpeg_exe: str,
    stream_selector: str = "v:0",
) -> float:
    """Return max presentation timestamp plus duration without decoding.

    FFmpeg's progress ``out_time`` follows decode timestamps when codecs use B
    frames, so the final value can be one or two frames shorter than the
    visible stream.  ``framecrc`` exposes packet PTS and duration while still
    stream-copying, which is both exact and cheap enough for final assembly.
    """
    try:
        result = subprocess.run(
            [
                ffmpeg_exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(path),
                "-map",
                f"0:{stream_selector}",
                "-an",
                "-c",
                "copy",
                "-f",
                "framecrc",
                "-",
            ],
            check=False,
            capture_output=True,
            text=True,
            env=_ffmpeg_env(),
        )
    except subprocess.SubprocessError:
        return 0.0
    time_base = re.search(r"^#tb\s+0:\s*(\d+)\s*/\s*(\d+)\s*$", result.stdout, re.MULTILINE)
    if not time_base:
        return 0.0
    numerator, denominator = int(time_base.group(1)), int(time_base.group(2))
    if numerator <= 0 or denominator <= 0:
        return 0.0
    maximum_end = 0
    for line in result.stdout.splitlines():
        if not line or line.startswith("#"):
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 4:
            continue
        try:
            pts = int(fields[2])
            packet_duration = int(fields[3])
        except ValueError:
            continue
        maximum_end = max(maximum_end, pts + max(0, packet_duration))
    return maximum_end * numerator / denominator if maximum_end > 0 else 0.0


def _frame_aligned_duration(duration: float, fps: int | float) -> float:
    """Snap a rounded timeline duration to the CFR video frame grid."""
    try:
        value = float(duration)
        frame_rate = float(fps)
    except (TypeError, ValueError):
        return 0.0
    if value <= 0 or frame_rate <= 0:
        return 0.0
    return round(value * frame_rate) / frame_rate


def _probe_duration_with_ffmpeg(path: Path) -> float:
    ffmpeg_exe = _ffmpeg_executable()
    if ffmpeg_exe is None:
        return 0.0
    try:
        result = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-i", str(path), "-f", "null", "-"],
            check=False,
            capture_output=True,
            text=True,
            env=_ffmpeg_env(),
        )
    except subprocess.SubprocessError:
        return 0.0

    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", result.stderr)
    if not match:
        return 0.0
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _has_audio_stream(path: Path) -> bool:
    ffprobe_exe = _ffprobe_executable()
    if not path.exists():
        return False
    if ffprobe_exe is None:
        return _has_audio_stream_with_ffmpeg(path)
    try:
        result = subprocess.run(
            [
                ffprobe_exe,
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=index",
                "-of",
                "csv=p=0",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return bool(result.stdout.strip())
    except subprocess.SubprocessError:
        return _has_audio_stream_with_ffmpeg(path)


def _has_audio_stream_with_ffmpeg(path: Path) -> bool:
    ffmpeg_exe = _ffmpeg_executable()
    if ffmpeg_exe is None or not path.exists():
        return False
    try:
        result = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-i", str(path)],
            check=False,
            capture_output=True,
            text=True,
            env=_ffmpeg_env(),
        )
    except subprocess.SubprocessError:
        return False
    return bool(re.search(r"Stream #\d+:\d+(?:\[[^\]]+\])?.*?: Audio:", result.stderr))


def _first_media_audio(paths: list[Path]) -> Path | None:
    ignored_suffixes = {".txt", ".json"}
    for path in paths:
        if path.exists() and path.suffix.lower() not in ignored_suffixes:
            return path
    return None


def _is_media_audio_path(path: Path) -> bool:
    return path.suffix.lower() not in {".txt", ".json", ".meta", ".prompt"}


def _ffmpeg_executable(config: dict[str, Any] | None = None) -> str | None:
    config = config or {}
    for key in ("ffmpeg_binary", "ffmpeg_path"):
        executable = _executable_from_value(str(config.get(key) or ""), "ffmpeg")
        if executable:
            return executable
    executable = _media_executable(
        "ffmpeg",
        env_keys=("FFMPEG_BINARY", "FFMPEG_PATH"),
    )
    if executable:
        return executable
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        pass
    if bool(_srun_config(config).get("enabled", False)) and shutil.which("srun"):
        # The login node may intentionally omit media packages while CPU Slurm
        # nodes provide ffmpeg. Resolution then belongs inside the srun job.
        return "ffmpeg"
    return None


def _ffprobe_executable() -> str | None:
    return _media_executable(
        "ffprobe",
        env_keys=("FFPROBE_BINARY", "FFPROBE_PATH", "FFMPEG_PATH"),
    )


def _media_executable(name: str, *, env_keys: tuple[str, ...]) -> str | None:
    for key in env_keys:
        executable = _executable_from_value(os.environ.get(key), name)
        if executable:
            return executable

    executable = shutil.which(name)
    if executable:
        return executable

    candidates: list[Path] = []
    for root_key in ("CONDA_PREFIX", "VIRTUAL_ENV"):
        root = os.environ.get(root_key)
        if root:
            candidates.append(Path(root).expanduser() / "bin" / name)
    try:
        candidates.append(Path(sys.executable).resolve().parent / name)
    except OSError:
        pass

    for candidate in candidates:
        executable = _executable_from_path(candidate)
        if executable:
            return executable
    return None


def _executable_from_value(value: str | None, name: str) -> str | None:
    if not value:
        return None
    expanded = os.path.expandvars(value).strip()
    if not expanded:
        return None
    path = Path(expanded).expanduser()
    if path.is_dir():
        path = path / name
    executable = _executable_from_path(path)
    if executable:
        return executable
    if not path.is_absolute():
        return shutil.which(expanded)
    return None


def _executable_from_path(path: Path) -> str | None:
    try:
        resolved = path.resolve()
    except OSError:
        return None
    if resolved.is_file() and os.access(resolved, os.X_OK):
        return str(resolved)
    return None


def _subtitle_from_prompt(prompt: str) -> str:
    for line in prompt.splitlines():
        if line.startswith("对白/口型："):
            value = line.split("：", 1)[1].strip()
            if value and value != "无对白":
                return value
        if line.startswith("画面动作："):
            value = line.split("：", 1)[1].strip()
            if value:
                return value
    return " "


def _ffmpeg_env() -> dict[str, str]:
    import os

    env = os.environ.copy()
    env.setdefault("XDG_CACHE_HOME", "/tmp")
    env.setdefault("FONTCONFIG_PATH", "/etc/fonts")
    return env


def _run_command(
    command: list[str],
    *,
    env: dict[str, str] | None = None,
    srun: dict[str, Any] | None = None,
    job_name: str = "shortdrama_cpu",
) -> None:
    srun = srun or {}
    final_command = _wrap_with_srun(command, srun=srun, job_name=job_name)
    uses_srun = final_command != command
    from shortdrama_pipeline.core.retry_policy import attempt_limit
    total_attempts = attempt_limit(srun.get("retry_attempts"))
    pool_attempts = 0
    srun_env = _fresh_srun_env(env) if uses_srun else env
    if uses_srun:
        print(f"[srun] {shlex.join(final_command)}", flush=True)

    if uses_srun and bool(srun.get("persistent_pool", False)):
        pool_attempts = 1
        try:
            from shortdrama_pipeline.media.cpu_command_pool import run_persistent_cpu_command

            completed = run_persistent_cpu_command(
                command,
                config=srun,
                env=env,
            )
            if completed.returncode != 0:
                raise subprocess.CalledProcessError(
                    completed.returncode,
                    command,
                    output=completed.stderr or completed.stdout,
                )
            return
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            if total_attempts <= pool_attempts:
                raise
            print(
                f"[fallback] persistent CPU pool unavailable ({error}); using one-shot srun",
                flush=True,
            )

    attempts = total_attempts - pool_attempts if uses_srun else 1
    retry_sleep = _positive_float(srun.get("retry_sleep_seconds"), default=8.0)
    last_output = ""
    for attempt in range(1, attempts + 1):
        try:
            _run_streamed(final_command, env=srun_env)
            return
        except subprocess.CalledProcessError as error:
            last_output = str(error.output or "")
            if uses_srun and attempt < attempts and _is_invalid_srun_partition_failure(last_output):
                configured_partition = str(srun.get("partition") or "").strip()
                fallback_partition = str(
                    srun.get("fallback_partition")
                    or os.environ.get("SHORTDRAMA_CPU_PARTITION_FALLBACK")
                    or "cpu"
                ).strip()
                if fallback_partition and fallback_partition != configured_partition:
                    fallback_srun = dict(srun)
                    fallback_srun["partition"] = fallback_partition
                    fallback_command = _wrap_with_srun(
                        command,
                        srun=fallback_srun,
                        job_name=job_name,
                    )
                    print(
                        f"[fallback] invalid Slurm partition {configured_partition!r}; "
                        f"retrying on {fallback_partition!r}",
                        flush=True,
                    )
                    _run_streamed(fallback_command, env=_fresh_srun_env(env))
                    return
            if uses_srun and attempt < attempts and _is_retryable_srun_failure(last_output):
                print(
                    f"[retry] srun failed with a transient resource error; "
                    f"attempt {attempt + 1}/{attempts}; sleeping {retry_sleep:g}s",
                    flush=True,
                )
                time.sleep(retry_sleep)
                continue
            if (
                not uses_srun
                and _is_ffmpeg_command(command)
                and _is_retryable_ffmpeg_resource_failure(last_output)
            ):
                retry_command = _low_thread_ffmpeg_command(command)
                print(
                    "[retry] ffmpeg hit a transient resource/thread limit; "
                    "retrying once with single-thread settings",
                    flush=True,
                )
                _run_streamed(retry_command, env=_low_thread_env(env))
                return
            raise
    raise subprocess.CalledProcessError(1, final_command, output=last_output)


def _fresh_srun_env(env: dict[str, str] | None) -> dict[str, str]:
    """Drop parent-allocation state so CPU post-processing gets a new job."""
    updated = dict(env or os.environ)
    preserved = {"SLURM_CONF", "SLURM_CLUSTER_NAME", "SLURM_BROKER_TOKEN"}
    for key in list(updated):
        if key.startswith("SLURM_") and key not in preserved:
            updated.pop(key, None)
    return updated


def _run_command_batch(
    commands: list[list[str]],
    *,
    script_path: Path,
    parallel_workers: int,
    trailing_commands: list[list[str]] | None = None,
    env: dict[str, str] | None = None,
    srun: dict[str, Any] | None = None,
    job_name: str = "shortdrama_cpu_batch",
) -> None:
    """Run many CPU commands inside one allocation with a bounded fan-out."""
    if not commands and not trailing_commands:
        return
    workers = max(1, min(int(parallel_workers), len(commands) or 1))
    srun_config = srun or {}
    if bool(srun_config.get("enabled", False)) and commands:
        cpu_budget = _positive_int(srun_config.get("cpus_per_task"), default=1)
        threads_per_command = max(1, min(4, cpu_budget // workers))
        commands = [
            _ffmpeg_thread_command(command, threads_per_command)
            if _is_ffmpeg_command(command)
            else command
            for command in commands
        ]
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "cleanup() {",
        "  local pids",
        "  pids=$(jobs -pr) || true",
        "  if [[ -n \"${pids}\" ]]; then kill ${pids} 2>/dev/null || true; fi",
        "}",
        "trap cleanup EXIT INT TERM",
        "pids=()",
    ]
    for command in commands:
        lines.extend(
            [
                f"( {shlex.join(command)} ) &",
                "pids+=(\"$!\")",
                f"if (( ${{#pids[@]}} >= {workers} )); then",
                "  wait \"${pids[0]}\"",
                "  pids=(\"${pids[@]:1}\")",
                "fi",
            ]
        )
    lines.extend(
        [
            "for pid in \"${pids[@]}\"; do wait \"${pid}\"; done",
            "pids=()",
        ]
    )
    for command in trailing_commands or []:
        lines.append(shlex.join(command))
    lines.extend(["trap - EXIT INT TERM", ""])
    write_text(script_path, "\n".join(lines))
    _run_command(
        ["bash", str(script_path)],
        env=env,
        srun=srun,
        job_name=job_name,
    )


def _validate_transition_motion(source_path: Path, output_path: Path) -> dict[str, Any]:
    source_score = _video_motion_score(source_path)
    output_score = _video_motion_score(output_path)
    minimum_output_score = max(0.15, source_score * 0.08)
    return {
        "enabled": True,
        "source_score": round(source_score, 4),
        "output_score": round(output_score, 4),
        "minimum_output_score": round(minimum_output_score, 4),
        "failed": source_score >= 0.5 and output_score < minimum_output_score,
    }


def _video_motion_score(path: Path) -> float:
    ffmpeg_exe = _ffmpeg_executable()
    if ffmpeg_exe is None or not path.exists():
        return 0.0
    width = 160
    height = 90
    frame_size = width * height
    command = [
        ffmpeg_exe,
        "-v",
        "error",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-i",
        str(path),
        "-t",
        "2.5",
        "-vf",
        f"fps=4,scale={width}:{height},format=gray",
        "-an",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_low_thread_env(_ffmpeg_env()),
            timeout=60,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return 0.0
    data = completed.stdout
    frames = [
        data[offset : offset + frame_size]
        for offset in range(0, len(data) - frame_size + 1, frame_size)
    ]
    if len(frames) < 2:
        return 0.0
    differences = [
        sum(abs(left - right) for left, right in zip(previous, current)) / frame_size
        for previous, current in zip(frames, frames[1:])
    ]
    return sum(differences) / len(differences)


def _run_streamed(command: list[str], *, env: dict[str, str] | None = None) -> None:
    process = subprocess.Popen(
        command,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    output_lines: list[str] = []
    if process.stdout:
        for line in process.stdout:
            text = line.rstrip()
            output_lines.append(text)
            print(text, flush=True)
    return_code = process.wait()
    if return_code:
        output = "\n".join(output_lines[-120:])
        raise subprocess.CalledProcessError(return_code, command, output=output)


def _is_retryable_srun_failure(output: str) -> bool:
    markers = (
        "Slurm controller not responding",
        "Socket timed out on send/recv operation",
        "Resource temporarily unavailable",
        "pthread_create error",
        "client_io_handler_start",
        "_msg_thr_create",
        "_start_msg_tree_internal",
        "pmixp_abort_agent_start",
    )
    return any(marker in output for marker in markers)


def _is_invalid_srun_partition_failure(output: str) -> bool:
    normalized = str(output or "").lower()
    return "invalid partition" in normalized or "invalid partition name" in normalized


def _is_retryable_ffmpeg_resource_failure(output: str) -> bool:
    markers = (
        "Resource temporarily unavailable",
        "pthread_create",
        "can't start new thread",
        "Failed initializing scaling graph",
        "Error while opening decoder",
        "Error while opening encoder",
    )
    return any(marker in output for marker in markers)


def _is_ffmpeg_command(command: list[str]) -> bool:
    return bool(command) and Path(str(command[0])).name.lower().startswith("ffmpeg")


def _low_thread_ffmpeg_command(command: list[str]) -> list[str]:
    return _ffmpeg_thread_command(command, 1)


def _ffmpeg_thread_command(command: list[str], threads: int) -> list[str]:
    rewritten = list(command)
    thread_count = str(max(1, int(threads)))
    index = 0
    while index < len(rewritten) - 1:
        if rewritten[index] in {"-threads", "-filter_threads", "-filter_complex_threads"}:
            rewritten[index + 1] = thread_count
            index += 2
            continue
        index += 1
    if "-threads" not in rewritten:
        rewritten[1:1] = ["-threads", thread_count]
    if "-filter_threads" not in rewritten:
        rewritten[1:1] = ["-filter_threads", thread_count]
    return rewritten


def _low_thread_env(env: dict[str, str] | None) -> dict[str, str]:
    updated = dict(env or os.environ)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        updated[key] = "1"
    return updated


def _wrap_with_srun(command: list[str], *, srun: dict[str, Any], job_name: str) -> list[str]:
    if _inside_cpu_allocation():
        return command
    if not bool(srun.get("enabled", False)):
        return command
    srun_exe = shutil.which("srun")
    if not srun_exe:
        raise RuntimeError("srun is enabled in config but is not available on PATH")

    prefix = [srun_exe]
    account = str(srun.get("account", "")).strip()
    if account:
        prefix.extend(["-A", account])
    partition = str(srun.get("partition", "")).strip()
    if partition:
        prefix.extend(["-p", partition])
    nodes = _positive_int(srun.get("nodes"), default=1)
    ntasks = _positive_int(srun.get("ntasks"), default=1)
    cpus = _positive_int(srun.get("cpus_per_task"), default=1)
    prefix.extend(["-N", str(nodes), "--ntasks", str(ntasks), "--cpus-per-task", str(cpus)])
    time_limit = str(srun.get("time", "")).strip()
    if time_limit:
        prefix.extend(["-t", time_limit])
    memory = str(srun.get("mem", "")).strip()
    if memory:
        prefix.append(f"--mem={memory}")
    cleaned_job_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", job_name)[:120] or "shortdrama_cpu"
    prefix.extend(["--job-name", cleaned_job_name])
    if bool(srun.get("cpu_bind_none", True)):
        prefix.append("--cpu-bind=none")
    if bool(srun.get("kill_on_bad_exit", True)):
        prefix.append("--kill-on-bad-exit=1")
    extra_args = srun.get("extra_args", [])
    if isinstance(extra_args, list):
        prefix.extend(str(arg) for arg in extra_args if str(arg).strip())
    return prefix + command


def _inside_cpu_allocation() -> bool:
    if os.environ.get("SHORTDRAMA_CPU_ALLOCATION_ACTIVE", "").strip() == "1":
        return True
    # Interactive HPC sessions already carry a CPU allocation.  Starting a
    # fresh one-shot ``srun`` from there needlessly consumes another node and
    # can sit forever behind per-user node limits.  Do not apply this shortcut
    # to GPU/batch allocations: CPU post-processing should not steal inference
    # cores on those workers.
    partition = os.environ.get("SLURM_JOB_PARTITION", "").strip().lower()
    return bool(os.environ.get("SLURM_JOB_ID", "").strip()) and (
        partition == "cpu" or partition.startswith("cpu-") or partition.endswith("-cpu")
    )


def _srun_config(config: dict[str, Any]) -> dict[str, Any]:
    value = config.get("srun", config.get("slurm", {}))
    if not isinstance(value, dict):
        return {}
    result = dict(value)
    if "cpus-per-task" in result and "cpus_per_task" not in result:
        result["cpus_per_task"] = result["cpus-per-task"]
    return result


def _positive_int(value: Any, *, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _positive_float(value: Any, *, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _bounded_float(value: Any, *, default: float, minimum: float, maximum: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def _audio_fade_curve(value: Any, *, default: str) -> str:
    curve = str(value or default or "").strip().lower()
    allowed = {
        "nofade",
        "tri",
        "qsin",
        "esin",
        "hsin",
        "log",
        "ipar",
        "qua",
        "cub",
        "squ",
        "cbr",
        "par",
        "exp",
        "iqsin",
        "ihsin",
        "dese",
        "desi",
        "losi",
        "sinc",
        "isinc",
        "quat",
        "quatr",
        "qsin2",
        "hsin2",
    }
    fallback = str(default or "qsin").strip().lower()
    if fallback not in allowed:
        fallback = "qsin"
    return curve if curve in allowed else fallback
