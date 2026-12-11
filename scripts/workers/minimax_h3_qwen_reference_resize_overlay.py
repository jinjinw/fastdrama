"""Opt-in independent image-reference preprocessing for the H3 Qwen encoder.

The ordinary reference geometry remains the VAE/packed-layout contract. Only
the Qwen Ref2VA text stage receives images resized from their original files
at the requested short edge; audio, prompt order and model math are unchanged.
"""

from __future__ import annotations

from contextvars import ContextVar
from functools import wraps
import json
import os
from pathlib import Path
import time
from typing import Any


_QWEN_CONTEXT: ContextVar[bool] = ContextVar("h3_qwen_reference_resize", default=False)
_INSTALLED_EDGE: int | None = None
_CACHE_KEY = "shortdrama_h3_qwen_prepared_reference_images"


def reference_size(width: int, height: int, short_edge: int) -> tuple[int, int]:
    """Keep the released proportional resize and nearest-32 rounding recipe."""
    if min(width, height, short_edge) <= 0 or short_edge % 32:
        raise ValueError("Image dimensions must be positive and short edge a multiple of 32")
    if max(width, height) > 4 * min(width, height):
        raise ValueError("H3 reference image aspect ratio must be between 1:4 and 4:1")
    scale = short_edge / min(width, height)
    return max(32, round(width * scale / 32) * 32), max(32, round(height * scale / 32) * 32)


def _audit(event: dict[str, Any]) -> None:
    path = os.environ.get("H3_REFERENCE_INPUT_AUDIT_PATH", "").strip()
    if not path:
        return
    target = Path(path.format(rank=os.environ.get("RANK", "0")))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"epoch": time.time(), **event}, ensure_ascii=False) + "\n")


def install_qwen_reference_resize_overlay() -> dict[str, Any] | None:
    global _INSTALLED_EDGE
    configured = os.environ.get("H3_REF2VA_QWEN_IMAGE_SHORT_EDGE", "").strip()
    if not configured:
        return None
    edge = int(configured)
    reference_size(32, 32, edge)
    if _INSTALLED_EDGE is not None:
        if edge != _INSTALLED_EDGE:
            raise RuntimeError("A different Qwen reference resize policy is already installed")
        return {"short_edge": edge, "source": "original_image_files"}

    from PIL import Image, ImageOps
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
        keyframe_encoding, reference_encoding,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.material_io import (
        minimax_h3_localize_material_uri,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.text_encoding import (
        MiniMaxH3TextEncodingStage,
    )

    original_prepared = reference_encoding.minimax_h3_prepared_reference_image
    original_encode = MiniMaxH3TextEncodingStage._encode_ref2va

    @wraps(original_prepared)
    def prepared(batch: Any, plan: Any) -> dict[str, Any]:
        if not _QWEN_CONTEXT.get():
            return original_prepared(batch, plan)
        cached = batch.extra.get(_CACHE_KEY)
        if cached is not None:
            return cached
        images = []
        for material in plan.materials:
            if material.material_chain != "image.reference_preserve":
                continue
            index = int(material.condition_index)
            path = minimax_h3_localize_material_uri(
                batch, material.uri, condition_type=material.condition_type,
                condition_index=index,
            )
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            source_size = image.size
            width, height = reference_size(*source_size, edge)
            image = reference_encoding.minimax_h3_resize_reference_image(
                image, target_width=width, target_height=height,
            )
            images.append({"image": image, "condition_index": index})
            _audit({"kind": "qwen_reference_image", "condition_index": index,
                    "source": str(path), "source_size": source_size,
                    "actual_input_size": image.size, "short_edge": edge})
        if not images:
            raise ValueError("Qwen reference resize requires at least one image reference")
        result = {"image": images[0]["image"], "images": images}
        batch.extra[_CACHE_KEY] = result
        return result

    @wraps(original_encode)
    def encode(self: Any, batch: Any, plan: Any, encode_ids: Any) -> dict[str, Any]:
        def audited_ids(ids: Any, **kwargs: Any) -> Any:
            grid = kwargs.get("image_grid_thw")
            _audit({"kind": "qwen_actual_encoder_input", "text_rows": int(ids.shape[0]),
                    "image_grid_thw": None if grid is None else grid.detach().cpu().tolist()})
            return encode_ids(ids, **kwargs)

        token = _QWEN_CONTEXT.set(True)
        try:
            return original_encode(self, batch, plan, audited_ids)
        finally:
            _QWEN_CONTEXT.reset(token)

    reference_encoding.minimax_h3_prepared_reference_image = prepared
    MiniMaxH3TextEncodingStage._encode_ref2va = encode

    if os.environ.get("H3_REFERENCE_INPUT_AUDIT_PATH", "").strip():
        original_vae = keyframe_encoding.minimax_h3_encode_keyframe_cond_rows

        @wraps(original_vae)
        def audited_vae(vae: Any, image: Any, arch_config: Any) -> Any:
            rows = original_vae(vae, image, arch_config)
            _audit({"kind": "vae_actual_encoder_input", "actual_input_size": image.size,
                    "output_rows_shape": list(rows.shape)})
            return rows

        keyframe_encoding.minimax_h3_encode_keyframe_cond_rows = audited_vae

    _INSTALLED_EDGE = edge
    return {"short_edge": edge, "source": "original_image_files"}


__all__ = ["install_qwen_reference_resize_overlay", "reference_size"]
