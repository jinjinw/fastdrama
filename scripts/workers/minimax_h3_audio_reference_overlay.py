"""Optional unit-gain mono-to-stereo upmix for H3 audio references.

Native H3 repeats a mono channel unchanged before audio VAE encoding. FFmpeg's
default ``-ac 2`` instead applies a -3 dB center-to-stereo mixing coefficient.
This opt-in wrapper corrects that input contract without changing source
samples, stereo references, resampling, audio encoders, or model arithmetic.
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
import os
from pathlib import Path
import subprocess
from typing import Any


_INSTALLED: dict[str, Any] | None = None


@lru_cache(maxsize=256)
def _probe_audio_channels_cached(path: str, size: int, mtime_ns: int) -> int:
    # File size and nanosecond mtime deliberately participate in the cache key.
    del size, mtime_ns
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=channels", "-of", "json", path],
        stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=30,
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1 or int(streams[0].get("channels", 0)) <= 0:
        raise ValueError("reference audio has no identifiable first audio stream")
    return int(streams[0]["channels"])


def _probe_audio_channels(path: str) -> int:
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return _probe_audio_channels_cached(str(resolved), stat.st_size, stat.st_mtime_ns)


def _decode_mono_f32le(
    path: str,
    *,
    material_chain: str = "audio",
    max_duration_seconds: float | None = None,
    start_time_seconds: float = 0.0,
    source_sample_rate: int | None = None,
    ffmpeg: str = "ffmpeg",
) -> tuple[bytes, int]:
    """Decode known-mono audio with duplicated samples, not a remix matrix."""
    if max_duration_seconds is not None:
        max_duration_seconds = float(max_duration_seconds)
        if not math.isfinite(max_duration_seconds) or max_duration_seconds <= 0:
            raise ValueError("reference audio duration bound must be positive")
    start_time_seconds = float(start_time_seconds)
    if not math.isfinite(start_time_seconds) or start_time_seconds < 0:
        raise ValueError("reference audio start time must be non-negative")
    if material_chain == "audio":
        if source_sample_rate is None or int(source_sample_rate) <= 0:
            raise ValueError("reference audio sample rate must be positive")
        source_rate = int(source_sample_rate)
    elif material_chain in {"video.reference_preserve", "video_audio.reference_preserve"}:
        source_rate = 44100
    else:
        raise ValueError(f"unsupported MiniMax H3 audio material chain {material_chain!r}")

    command = [ffmpeg, "-nostdin", "-v", "error"]
    if start_time_seconds > 0:
        command += ["-ss", f"{start_time_seconds:.9g}"]
    command += ["-i", str(path), "-map", "0:a:0", "-vn",
                "-af", "pan=stereo|c0=c0|c1=c0", "-ac", "2"]
    if material_chain != "audio":
        command += ["-ar", str(source_rate)]
    if max_duration_seconds is not None:
        command += ["-t", f"{max_duration_seconds:.9g}"]
    command += ["-f", "f32le", "pipe:1"]
    result = subprocess.run(
        command, stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=120,
    )
    if len(result.stdout) % 8:
        raise ValueError("FFmpeg returned a partial stereo float32 sample frame")
    return result.stdout, source_rate


def install_audio_reference_overlay() -> dict[str, Any] | None:
    """Enable explicitly with H3_AUDIO_REFERENCE_MONO_UPMIX=duplicate."""
    global _INSTALLED
    mode = os.environ.get("H3_AUDIO_REFERENCE_MONO_UPMIX", "upstream").strip().lower()
    if mode not in {"upstream", "duplicate"}:
        raise ValueError("H3_AUDIO_REFERENCE_MONO_UPMIX must be upstream or duplicate")
    if _INSTALLED is not None:
        if _INSTALLED["mode"] != mode:
            raise RuntimeError("cannot change H3 mono upmix policy in a running worker")
        return dict(_INSTALLED)
    if mode == "upstream":
        return None

    import numpy as np
    import torch
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
        reference_encoding,
    )

    original = reference_encoding._load_waveform

    def load_waveform(
        path: str,
        *,
        material_chain: str = "audio",
        max_duration_seconds: float | None = None,
        start_time_seconds: float = 0.0,
        source_sample_rate: int | None = None,
    ):
        arguments = {
            "material_chain": material_chain,
            "max_duration_seconds": max_duration_seconds,
            "start_time_seconds": start_time_seconds,
            "source_sample_rate": source_sample_rate,
        }
        if _probe_audio_channels(path) != 1:
            return original(path, **arguments)
        payload, sample_rate = _decode_mono_f32le(path, **arguments)
        waveform = np.frombuffer(payload, dtype=np.float32).reshape(-1, 2).T.copy()
        return torch.from_numpy(waveform), sample_rate

    reference_encoding._load_waveform = load_waveform
    _INSTALLED = {
        "mode": mode, "mono_channel_gain": 1.0,
        "stereo_and_multichannel": "upstream_unchanged",
        "channel_probe_cache_entries": 256,
    }
    return dict(_INSTALLED)


__all__ = ["install_audio_reference_overlay"]
