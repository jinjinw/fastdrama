"""Cache deterministic Qwen3-VL visual features across offline Ref2VA shots."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import os
from typing import Any

import torch


_INSTALLED = False
_ORIGINAL = None
_CACHE: OrderedDict[
    tuple[Any, ...], tuple[torch.Tensor, tuple[torch.Tensor, ...]]
] = OrderedDict()
_HITS = 0
_MISSES = 0
_MAX_ENTRIES = 32
_ENABLED = False


def _key(pixel_values: torch.Tensor, grid_thw: torch.Tensor | None) -> tuple[Any, ...]:
    """Make a cheap, deterministic key without copying the image tensor."""

    flat = pixel_values.detach().reshape(-1)
    stride = max(1, flat.numel() // 4096)
    sample = flat[::stride][:4096].to(device="cpu", dtype=torch.float32)
    digest = hashlib.sha1(sample.numpy().tobytes()).hexdigest()
    grid = tuple(grid_thw.detach().to(device="cpu", dtype=torch.int64).reshape(-1).tolist()) if grid_thw is not None else ()
    return (digest, tuple(pixel_values.shape), str(pixel_values.dtype), grid)


def _split_sizes(model: Any, grid_thw: torch.Tensor) -> list[int]:
    merge = int(model.visual.spatial_merge_size) ** 2
    return [int(row.prod().item()) // merge for row in grid_thw]


def _cache_outputs(
    model: Any,
    pixel_values: torch.Tensor,
    grid_thw: torch.Tensor,
    visual_out: tuple[torch.Tensor, list[torch.Tensor]],
) -> list[tuple[torch.Tensor, tuple[torch.Tensor, ...]]]:
    pooler, deepstack = visual_out
    sizes = _split_sizes(model, grid_thw)
    pool_parts = list(torch.split(pooler, sizes, dim=0))
    deep_parts = [list(torch.split(layer, sizes, dim=0)) for layer in deepstack]
    outputs = []
    patch_offset = 0
    for image_index, size in enumerate(sizes):
        patch_count = int(grid_thw[image_index].prod().item())
        chunk = pixel_values[patch_offset : patch_offset + patch_count]
        patch_offset += patch_count
        outputs.append(
            (
                pool_parts[image_index],
                tuple(layer[image_index] for layer in deep_parts),
            )
        )
        _CACHE[_key(chunk, grid_thw[image_index : image_index + 1])] = outputs[-1]
        _CACHE.move_to_end(_key(chunk, grid_thw[image_index : image_index + 1]))
        while len(_CACHE) > _MAX_ENTRIES:
            _CACHE.popitem(last=False)
    return outputs


def _join(parts: list[tuple[torch.Tensor, tuple[torch.Tensor, ...]]]):
    pooler = torch.cat([part[0] for part in parts], dim=0)
    num_layers = len(parts[0][1]) if parts else 0
    deepstack = [
        torch.cat([part[1][layer] for part in parts], dim=0)
        for layer in range(num_layers)
    ]
    return pooler, deepstack


def install_qwen_visual_cache_overlay() -> dict[str, Any]:
    global _INSTALLED, _ORIGINAL, _ENABLED
    enabled = os.environ.get("H3_QWEN_VISUAL_CACHE", "1").strip() == "1"
    if _INSTALLED:
        return cache_stats()
    _INSTALLED = True
    if not enabled:
        return {"enabled": False, "max_entries": _MAX_ENTRIES}
    _ENABLED = True

    from sglang.multimodal_gen.runtime.models.encoders.qwen3vl import Qwen3VLModel

    _ORIGINAL = Qwen3VLModel._get_flat_visual_features

    def cached(self, pixel_values, grid_thw):
        global _HITS, _MISSES
        if grid_thw is None or grid_thw.ndim != 2 or grid_thw.shape[0] <= 1:
            cache_key = _key(pixel_values, grid_thw)
            value = _CACHE.get(cache_key)
            if value is not None:
                _HITS += 1
                _CACHE.move_to_end(cache_key)
                return value
            _MISSES += 1
            value = _ORIGINAL(self, pixel_values, grid_thw)
            _CACHE[cache_key] = (value[0], tuple(value[1] or ()))
            _CACHE.move_to_end(cache_key)
            return value

        patch_counts = [int(row.prod().item()) for row in grid_thw]
        if sum(patch_counts) != int(pixel_values.shape[0]):
            # Preserve the upstream path for an unexpected processor layout.
            _MISSES += 1
            return _ORIGINAL(self, pixel_values, grid_thw)

        chunks = []
        offset = 0
        for patch_count in patch_counts:
            chunks.append(pixel_values[offset : offset + patch_count])
            offset += patch_count

        parts: list[tuple[torch.Tensor, tuple[torch.Tensor, ...]] | None] = []
        missing = []
        for index, chunk in enumerate(chunks):
            cache_key = _key(chunk, grid_thw[index : index + 1])
            value = _CACHE.get(cache_key)
            if value is None:
                _MISSES += 1
                missing.append((index, cache_key))
                parts.append(None)
            else:
                _HITS += 1
                _CACHE.move_to_end(cache_key)
                parts.append(value)

        if missing:
            missing_pixels = torch.cat([chunks[index] for index, _ in missing], dim=0)
            missing_grid = grid_thw[[index for index, _ in missing]]
            computed = _ORIGINAL(self, missing_pixels, missing_grid)
            computed_parts = _cache_outputs(self, missing_pixels, missing_grid, computed)
            for (index, _), value in zip(missing, computed_parts):
                parts[index] = value

        return _join([part for part in parts if part is not None])

    Qwen3VLModel._get_flat_visual_features = cached
    return cache_stats()


def cache_stats() -> dict[str, Any]:
    return {
        "enabled": _ENABLED,
        "max_entries": _MAX_ENTRIES,
        "entries": len(_CACHE),
        "hits": _HITS,
        "misses": _MISSES,
    }


qwen_visual_cache_stats = cache_stats


__all__ = [
    "cache_stats",
    "install_qwen_visual_cache_overlay",
    "qwen_visual_cache_stats",
]
