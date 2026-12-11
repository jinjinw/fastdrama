"""Cross-request cache for deterministic MiniMax-H3 image reference encodes.

The Ref2VA visual-condition recipe is deterministic (seed 42) and returns small
CPU condition rows.  In an offline episode the same identity/reference image is
normally used by many shots, so caching these rows avoids repeating the video
VAE encode while keeping the exact downstream tensor and sampling contract.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import os
from typing import Any

import torch


_INSTALLED = False
_CACHE: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()
_MAX_ENTRIES = 256


def _image_key(image: Any, arch_config: Any) -> tuple[Any, ...]:
    if not hasattr(image, "size") or not hasattr(image, "tobytes"):
        raise TypeError("MiniMax H3 reference encode cache requires a PIL image")
    digest = hashlib.sha1(image.tobytes()).hexdigest()
    return (
        digest,
        tuple(int(value) for value in image.size),
        tuple(float(value) for value in arch_config.latents_mean),
        tuple(float(value) for value in arch_config.latents_std),
    )


def install_reference_encode_cache_overlay() -> dict[str, Any]:
    """Install the cache once per worker process and return its audit record."""

    global _INSTALLED
    enabled = os.environ.get("H3_REFERENCE_ENCODE_CACHE", "1").strip() == "1"
    if _INSTALLED:
        return {"enabled": enabled, "max_entries": _MAX_ENTRIES}
    if not enabled:
        _INSTALLED = True
        return {"enabled": False, "max_entries": _MAX_ENTRIES}

    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
        keyframe_encoding,
    )

    original = keyframe_encoding.minimax_h3_encode_keyframe_cond_rows

    @torch.inference_mode()
    def cached_encode(video_vae: Any, image: Any, arch_config: Any) -> torch.Tensor:
        key = _image_key(image, arch_config)
        cached = _CACHE.get(key)
        if cached is not None:
            _CACHE.move_to_end(key)
            return cached.clone()
        rows = original(video_vae, image, arch_config).contiguous().cpu()
        _CACHE[key] = rows
        _CACHE.move_to_end(key)
        while len(_CACHE) > _MAX_ENTRIES:
            _CACHE.popitem(last=False)
        return rows.clone()

    keyframe_encoding.minimax_h3_encode_keyframe_cond_rows = cached_encode
    _INSTALLED = True
    return {"enabled": True, "max_entries": _MAX_ENTRIES}


__all__ = ["install_reference_encode_cache_overlay"]
