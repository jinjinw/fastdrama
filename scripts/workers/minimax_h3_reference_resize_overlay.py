"""Optional MiniMax-H3 Ref2VA reference-image resize policy overlay.

The pinned SGLang runtime always expands reference images to a 2048-pixel
short edge.  LightX2V's Ref2VA Turbo workflow instead defaults to matching the
target canvas pixel budget without upscaling.  This opt-in overlay lets
controlled experiments use that policy without modifying the installed
SGLang checkout or changing production defaults.
"""

from __future__ import annotations

import math
import os
from typing import Any


_INSTALLED: dict[str, Any] | None = None


def _nearest_multiple(value: float, multiple: int = 32) -> int:
    return max(multiple, int(round(float(value) / multiple)) * multiple)


def install_reference_resize_overlay() -> dict[str, Any] | None:
    """Install the configured resize policy and return its audit record."""

    global _INSTALLED
    mode = os.environ.get("H3_REF2VA_REFERENCE_RESIZE_MODE", "diffusers").strip().lower()
    if mode in {"", "diffusers"}:
        return None
    if mode not in {"match", "short_edge"}:
        raise ValueError(
            "H3_REF2VA_REFERENCE_RESIZE_MODE must be 'diffusers', 'match', or 'short_edge'"
        )
    if mode == "short_edge":
        target_short_edge = int(os.environ["H3_REF2VA_TARGET_SHORT_EDGE"])
        if target_short_edge <= 0 or target_short_edge % 32:
            raise ValueError("Ref2VA target short edge must be a positive multiple of 32")
        allow_upscale = os.environ.get(
            "H3_REF2VA_ALLOW_UPSCALE", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        target_width = target_height = 0
        requested = {
            "mode": mode,
            "target_short_edge": target_short_edge,
            "allow_upscale": allow_upscale,
            "multiple": 32,
        }
    else:
        target_width = int(os.environ["H3_REF2VA_TARGET_WIDTH"])
        target_height = int(os.environ["H3_REF2VA_TARGET_HEIGHT"])
        if target_width <= 0 or target_height <= 0:
            raise ValueError("Ref2VA target width and height must be positive")
        if target_width % 32 or target_height % 32:
            raise ValueError("Ref2VA target width and height must be multiples of 32")
        target_short_edge = 0
        allow_upscale = False
        requested = {
            "mode": mode,
            "target_width": target_width,
            "target_height": target_height,
            "target_pixels": target_width * target_height,
            "allow_upscale": False,
            "multiple": 32,
        }
    if _INSTALLED is not None:
        if _INSTALLED != requested:
            raise RuntimeError(
                f"a different Ref2VA resize overlay is already active: {_INSTALLED}"
            )
        return dict(_INSTALLED)

    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
        reference_encoding,
    )

    def resolve_reference_image_shape(
        *, width: int | float, height: int | float
    ) -> dict[str, Any]:
        source_width = float(width)
        source_height = float(height)
        if (
            not math.isfinite(source_width)
            or not math.isfinite(source_height)
            or source_width <= 0
            or source_height <= 0
        ):
            raise ValueError(
                "reference image width and height must be positive finite numbers"
            )
        if source_width > 4.0 * source_height or source_height > 4.0 * source_width:
            raise ValueError(
                "reference image ratio must be within the inclusive range 1:4 to 4:1"
            )

        if mode == "short_edge":
            scale = float(target_short_edge) / min(source_width, source_height)
            if not allow_upscale:
                scale = min(1.0, scale)
        else:
            scale = min(
                1.0,
                math.sqrt(
                    float(target_width * target_height)
                    / float(source_width * source_height)
                ),
            )
        resolved_width = _nearest_multiple(source_width * scale)
        resolved_height = _nearest_multiple(source_height * scale)
        return {
            "geometry": "reference_image_resolved",
            "shape_policy_version": (
                "reference_image_short_edge_cap_v1"
                if mode == "short_edge"
                else "reference_image_target_pixels_match_v1"
            ),
            "base_short_edge": target_short_edge or min(target_width, target_height),
            "effective_short_edge": min(resolved_width, resolved_height),
            "size_mode": "short_edge_cap" if mode == "short_edge" else "target_pixels_match",
            "max_pixels": None if mode == "short_edge" else target_width * target_height,
            "multiple": 32,
            "rounding": "nearest",
            "allow_upscale": allow_upscale,
            "width": resolved_width,
            "height": resolved_height,
        }

    reference_encoding.minimax_h3_resolve_reference_image_shape = (
        resolve_reference_image_shape
    )
    _INSTALLED = requested
    return dict(requested)


__all__ = ["install_reference_resize_overlay"]
