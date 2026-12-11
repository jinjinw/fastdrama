"""Alibaba PDD8 adapter for the four-GPU SGLang MiniMax-H3 Ref2VA runtime.

The released PDD checkpoint contains ordinary low-rank backbone deltas plus
32 parallel video/audio output heads.  The GB200 SOL path uses TP1 + Ulysses4:
each rank owns the complete weights while Ulysses shards the packed sequence
during attention. The merge helpers remain TP-aware for validation.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open


PDD_GRID_STEPS = 32
PDD_BLOCK_SIZE = 4
PDD_NFE = PDD_GRID_STEPS // PDD_BLOCK_SIZE
PDD_VIDEO_SHIFT = 12.0
PDD_AUDIO_SHIFT = 3.0
PDD_LORA_PAIRS = 362
PDD_TENSOR_COUNT = 728
DEFAULT_CHECKPOINT = (
    Path(os.environ.get("SHORTDRAMA_MODEL_ROOT", "models"))
    / "MiniMax-H3-Acc-LoRAs"
    / "MiniMax-H3-Ref2VA-Acc-8Step.safetensors"
)

_INSTALLED = False


def _checkpoint_path() -> Path:
    path = Path(os.environ.get("H3_PDD8_CHECKPOINT", str(DEFAULT_CHECKPOINT)))
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"PDD8 checkpoint not found: {path}")
    return path


def _shifted_sigma(shift: float, sigma: torch.Tensor) -> torch.Tensor:
    return shift * sigma / (1.0 + (shift - 1.0) * sigma)


def _fused_head_plan(shift: float) -> torch.Tensor:
    sigma = torch.linspace(1.0, 0.0, PDD_GRID_STEPS + 1, dtype=torch.float64)
    step_sizes = (1.0 - _shifted_sigma(shift, sigma)).diff()
    rows = []
    for start in range(0, PDD_GRID_STEPS, PDD_BLOCK_SIZE):
        block = step_sizes[start : start + PDD_BLOCK_SIZE]
        plan = torch.zeros(PDD_GRID_STEPS, dtype=torch.float64)
        plan[start : start + PDD_BLOCK_SIZE] = block / block.sum()
        rows.append(plan)
    return torch.stack(rows).to(torch.float32)


def _parameter_data(layer: Any) -> torch.Tensor:
    weight = getattr(layer, "weight", None)
    if weight is None:
        raise TypeError(f"layer has no weight parameter: {type(layer).__name__}")
    if hasattr(weight, "to_local"):
        weight = weight.to_local()
    return weight.data


@torch.no_grad()
def _add_low_rank_delta(
    destination: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    *,
    row_chunk: int = 2048,
) -> None:
    if destination.ndim != 2 or down.ndim != 2 or up.ndim != 2:
        raise ValueError(
            "PDD LoRA merge expects 2-D tensors, got "
            f"dst={tuple(destination.shape)} down={tuple(down.shape)} "
            f"up={tuple(up.shape)}"
        )
    if destination.shape != (up.shape[0], down.shape[1]):
        raise ValueError(
            f"PDD LoRA destination {tuple(destination.shape)} does not match "
            f"delta {(up.shape[0], down.shape[1])}"
        )
    device = destination.device
    down_device = down.to(device=device, dtype=torch.float32)
    for start in range(0, int(up.shape[0]), row_chunk):
        stop = min(start + row_chunk, int(up.shape[0]))
        delta = up[start:stop].to(device=device, dtype=torch.float32) @ down_device
        destination[start:stop].add_(delta.to(dtype=destination.dtype))


def _read_pair(handle: Any, prefix: str) -> tuple[torch.Tensor, torch.Tensor]:
    return handle.get_tensor(prefix + ".lora_down"), handle.get_tensor(
        prefix + ".lora_up"
    )


@torch.no_grad()
def _merge_attention(handle: Any, attention: Any, prefix: str, tp_rank: int, tp_size: int) -> int:
    qkv_weight = _parameter_data(attention.qkv_proj)
    local_outputs = []
    pairs = 0
    for name in ("to_q", "to_k", "to_v"):
        down, up = _read_pair(handle, f"{prefix}.attn.{name}")
        if up.shape[0] % tp_size:
            raise ValueError(f"{prefix}.{name} output is not divisible by TP={tp_size}")
        width = int(up.shape[0]) // tp_size
        local_outputs.append((down, up[tp_rank * width : (tp_rank + 1) * width]))
        pairs += 1
    expected_rows = sum(int(up.shape[0]) for _, up in local_outputs)
    if tuple(qkv_weight.shape) != (expected_rows, int(local_outputs[0][0].shape[1])):
        raise ValueError(
            f"unexpected local qkv shape {tuple(qkv_weight.shape)} for {prefix}"
        )
    offset = 0
    for down, up in local_outputs:
        rows = int(up.shape[0])
        _add_low_rank_delta(qkv_weight[offset : offset + rows], down, up)
        offset += rows

    down, up = _read_pair(handle, f"{prefix}.attn.to_out.0")
    if down.shape[1] % tp_size:
        raise ValueError(f"{prefix}.to_out input is not divisible by TP={tp_size}")
    width = int(down.shape[1]) // tp_size
    down = down[:, tp_rank * width : (tp_rank + 1) * width]
    _add_low_rank_delta(_parameter_data(attention.out_proj), down, up)
    return pairs + 1


@torch.no_grad()
def _merge_mlp(handle: Any, mlp: Any, prefix: str, tp_rank: int, tp_size: int) -> int:
    down, up = _read_pair(handle, f"{prefix}.ff.net.0.proj")
    if up.shape[0] % 2:
        raise ValueError(f"{prefix}.fc1 must contain gate and up projections")
    logical_width = int(up.shape[0]) // 2
    if logical_width % tp_size:
        raise ValueError(f"{prefix}.fc1 output is not divisible by TP={tp_size}")
    local_width = logical_width // tp_size
    # The released adapter targets Diffusers' SwiGLU projection, whose rows
    # are [value, gate]. SGLang's fused projection consumes [gate, value], so
    # undo the Diffusers conversion on the LoRA output rows as well. Shard
    # each logical half independently; slicing the concatenated matrix would
    # assign different projections to different TP ranks.
    value = up[tp_rank * local_width : (tp_rank + 1) * local_width]
    gate = up[
        logical_width + tp_rank * local_width : logical_width + (tp_rank + 1) * local_width
    ]
    local_up = torch.cat((gate, value), dim=0)
    _add_low_rank_delta(_parameter_data(mlp.fc1), down, local_up)

    down, up = _read_pair(handle, f"{prefix}.ff.net.2")
    if down.shape[1] % tp_size:
        raise ValueError(f"{prefix}.fc2 input is not divisible by TP={tp_size}")
    width = int(down.shape[1]) // tp_size
    down = down[:, tp_rank * width : (tp_rank + 1) * width]
    _add_low_rank_delta(_parameter_data(mlp.fc2), down, up)
    return 2


@torch.no_grad()
def _merge_adaln(handle: Any, block: Any, prefix: str, tp_rank: int, tp_size: int) -> int:
    down, up = _read_pair(handle, f"{prefix}.adaln_proj.linear")
    if up.shape[0] % tp_size:
        raise ValueError(f"{prefix}.adaln output is not divisible by TP={tp_size}")
    width = int(up.shape[0]) // tp_size
    up = up[tp_rank * width : (tp_rank + 1) * width]
    _add_low_rank_delta(_parameter_data(block.adaln_proj.linear), down, up)
    return 1


@torch.no_grad()
def _install_parallel_heads(handle: Any, final_layer: Any, tp_rank: int, tp_size: int) -> None:
    video_weight = handle.get_tensor("proj_out.weight").float()
    video_bias = handle.get_tensor("proj_out.bias").float()
    audio_weight = handle.get_tensor("audio_proj_out.weight").float()
    audio_bias = handle.get_tensor("audio_proj_out.bias").float()
    if video_weight.shape[0] != PDD_GRID_STEPS or audio_weight.shape[0] != PDD_GRID_STEPS:
        raise ValueError("PDD checkpoint does not contain the expected 32 parallel heads")

    video_plan = _fused_head_plan(PDD_VIDEO_SHIFT).to(dtype=video_weight.dtype)
    audio_plan = _fused_head_plan(PDD_AUDIO_SHIFT).to(dtype=audio_weight.dtype)
    fused_video_weight = torch.einsum("sn,noi->soi", video_plan, video_weight)
    fused_video_bias = torch.einsum("sn,no->so", video_plan, video_bias)
    fused_audio_weight = torch.einsum("sn,noi->soi", audio_plan, audio_weight)
    fused_audio_bias = torch.einsum("sn,no->so", audio_plan, audio_bias)

    def shard(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.shape[1] % tp_size:
            raise ValueError(f"PDD output width {tensor.shape[1]} is not divisible by TP={tp_size}")
        width = int(tensor.shape[1]) // tp_size
        return tensor[:, tp_rank * width : (tp_rank + 1) * width]

    video_out = _parameter_data(final_layer.video_out)
    audio_out = _parameter_data(final_layer.audio_out)
    device = video_out.device
    final_layer.register_buffer(
        "_pdd8_video_weight",
        shard(fused_video_weight).to(device=device, dtype=video_out.dtype),
        persistent=False,
    )
    final_layer.register_buffer(
        "_pdd8_video_bias",
        shard(fused_video_bias).to(device=device, dtype=video_out.dtype),
        persistent=False,
    )
    final_layer.register_buffer(
        "_pdd8_audio_weight",
        shard(fused_audio_weight).to(device=device, dtype=audio_out.dtype),
        persistent=False,
    )
    final_layer.register_buffer(
        "_pdd8_audio_bias",
        shard(fused_audio_bias).to(device=device, dtype=audio_out.dtype),
        persistent=False,
    )


@torch.no_grad()
def _apply_pdd8(model: Any, *, expected_tp_size: int) -> None:
    if getattr(model, "_pdd8_applied", False):
        return
    from sglang.multimodal_gen.runtime.distributed import get_tp_rank, get_tp_world_size

    tp_size = int(get_tp_world_size())
    tp_rank = int(get_tp_rank())
    if tp_size != expected_tp_size:
        topology = "TP1 + Ulysses4" if expected_tp_size == 1 else "TP2 + Ulysses2"
        raise RuntimeError(
            f"PDD8 overlay is pinned to {topology}, got TP={tp_size}"
        )

    checkpoint = _checkpoint_path()
    with safe_open(checkpoint, framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        if len(keys) != PDD_TENSOR_COUNT:
            raise ValueError(
                f"PDD checkpoint has {len(keys)} tensors; expected {PDD_TENSOR_COUNT}"
            )
        merged_pairs = 0
        for index, block in enumerate(model.token_refiner.blocks):
            prefix = f"token_refiner.refiner_blocks.{index}"
            merged_pairs += _merge_attention(handle, block.attn, prefix, tp_rank, tp_size)
            merged_pairs += _merge_mlp(handle, block.mlp, prefix, tp_rank, tp_size)
        for index, block in enumerate(model.blocks):
            prefix = f"transformer_blocks.{index}"
            merged_pairs += _merge_attention(handle, block.attn, prefix, tp_rank, tp_size)
            merged_pairs += _merge_mlp(handle, block.mlp, prefix, tp_rank, tp_size)
            merged_pairs += _merge_adaln(handle, block, prefix, tp_rank, tp_size)
        if merged_pairs != PDD_LORA_PAIRS:
            raise RuntimeError(
                f"merged {merged_pairs} PDD LoRA pairs; expected {PDD_LORA_PAIRS}"
            )
        _install_parallel_heads(handle, model.final_layer, tp_rank, tp_size)

    model._pdd8_applied = True
    print(
        f"[PDD8] merged {merged_pairs} TP-local LoRA pairs and installed "
        f"{PDD_NFE} fused heads on TP rank {tp_rank}",
        flush=True,
    )


def install_pdd8_sglang_overlay(
    target_module: Any | None = None,
    *,
    expected_tp_size: int | None = None,
) -> None:
    """Install PDD8 on the model class that the runtime will instantiate.

    ``target_module=None`` selects SGLang's stock MiniMax-H3 implementation.
    SOL profiles pass their registered vendored module explicitly.  Keep the
    expected TP degree configurable because both implementations are valid on
    TP1/full-Ulysses as well as the legacy stock TP2 topology.
    """
    global _INSTALLED
    if _INSTALLED:
        return
    from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context
    if target_module is None:
        from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as h3
        default_expected_tp_size = 2
    else:
        h3 = target_module
        default_expected_tp_size = 1
    resolved_expected_tp_size = (
        default_expected_tp_size
        if expected_tp_size is None
        else int(expected_tp_size)
    )
    if resolved_expected_tp_size < 1:
        raise ValueError(
            f"PDD8 expected_tp_size must be positive, got {resolved_expected_tp_size}"
        )

    original_post_load = h3.MiniMaxH3DiTModel.post_load_weights
    original_final_forward = h3.MiniMaxH3FinalLayer.forward

    def post_load_weights(self: Any) -> None:
        original_post_load(self)
        _apply_pdd8(self, expected_tp_size=resolved_expected_tp_size)

    def final_forward(
        self: Any,
        x: torch.Tensor,
        *,
        adaln_input: torch.Tensor,
        inverse_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not hasattr(self, "_pdd8_video_weight"):
            return original_final_forward(
                self,
                x,
                adaln_input=adaln_input,
                inverse_indices=inverse_indices,
            )
        step = int(get_forward_context().current_timestep)
        if step < 0 or step >= PDD_NFE:
            raise RuntimeError(f"PDD8 expected denoising step 0..7, got {step}")
        shift, scale = self.adaln_proj(adaln_input)
        hidden = self.norm(x)
        hidden = h3._modulate_scale_shift(
            hidden, shift, scale, inverse_indices, dtype=h3._BF16_DTYPE
        ).to(h3._FP32_DTYPE)
        video = F.linear(
            hidden, self._pdd8_video_weight[step], self._pdd8_video_bias[step]
        )
        audio = F.linear(
            hidden, self._pdd8_audio_weight[step], self._pdd8_audio_bias[step]
        )
        return video, audio

    post_load_weights._pdd8_sglang_overlay = True  # type: ignore[attr-defined]
    final_forward._pdd8_sglang_overlay = True  # type: ignore[attr-defined]
    h3.MiniMaxH3DiTModel.post_load_weights = post_load_weights
    h3.MiniMaxH3FinalLayer.forward = final_forward
    _INSTALLED = True
