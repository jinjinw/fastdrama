#!/usr/bin/env python3
"""Persistent Sana-optimized MiniMax-H3 Ref2VA filesystem worker."""

from __future__ import annotations

from dataclasses import asdict
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import time
import traceback
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SANA_ROOT = ROOT / "third_party" / "Sana-sol-engine"
SUPER_STAGE1_ROOT = (
    SANA_ROOT / "models" / "minimax_h3" / "super_acceleration" / "stage1"
)
for path in (ROOT, SANA_ROOT, SUPER_STAGE1_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

TAEH3_ENABLED = os.environ.get("H3_TAEH3_DECODER", "0") == "1"
if TAEH3_ENABLED:
    from taeh3_decoder_telemetry_overlay import install_delivery_overlay  # noqa: E402

    service_root = Path(os.environ["MINIMAX_H3_SERVICE_DIR"]).resolve()
    install_delivery_overlay(
        decoder_name="taeh3",
        decoder_telemetry_path=service_root / "taeh3_decoder.jsonl",
        encode_telemetry_path=service_root / "taeh3_encode_mux.jsonl",
        taehv_source_path=os.environ["H3_TAEH3_SOURCE"],
        taeh3_checkpoint_path=os.environ["H3_TAEH3_CHECKPOINT"],
    )

TURBO_LORA_PATH = os.environ.get("H3_REF2VA_TURBO_LORA_PATH", "").strip()
TURBO_LORA_NICKNAME = os.environ.get(
    "H3_REF2VA_TURBO_LORA_NICKNAME",
    "lightx2v_ref2v_4step_v01",
).strip()
TURBO_FORWARD_EVALUATIONS = int(
    os.environ.get("H3_REF2VA_TURBO_FORWARD_EVALUATIONS", "4")
)
TURBO_DISTILLED_NFE = int(
    os.environ.get("H3_REF2VA_TURBO_DISTILLED_NFE", str(TURBO_FORWARD_EVALUATIONS))
)
TURBO_VIDEO_SHIFT = float(os.environ.get("H3_REF2VA_TURBO_VIDEO_SHIFT", "12"))
TURBO_AUDIO_SHIFT = float(os.environ.get("H3_REF2VA_TURBO_AUDIO_SHIFT", "3"))
TURBO_LORA_SCALE = float(os.environ.get("H3_REF2VA_TURBO_LORA_SCALE", "0.0625"))
TURBO_LORA_MERGE_MODE = os.environ.get(
    "H3_REF2VA_TURBO_LORA_MERGE_MODE", "dynamic"
).strip().lower()
if TURBO_LORA_MERGE_MODE not in {"dynamic", "merge"}:
    raise RuntimeError(
        "H3_REF2VA_TURBO_LORA_MERGE_MODE must be 'dynamic' or 'merge', got "
        f"{TURBO_LORA_MERGE_MODE!r}"
    )
if TURBO_LORA_PATH:
    os.environ.setdefault("H3_FF_COMPILE", "0")
    os.environ.setdefault("H3_FF_STUDENT_WIDTH", "896")
    os.environ.setdefault("H3_FF_STUDENT_HEIGHT", "512")
    from sglang_h3_firstframe_lora_overlay import (  # noqa: E402
        install_firstframe_student_lora_overlay,
    )

    install_firstframe_student_lora_overlay(
        lora_path=TURBO_LORA_PATH,
        task="ref2va",
        lora_nickname=TURBO_LORA_NICKNAME,
        lora_scale=TURBO_LORA_SCALE,
        merge_mode=TURBO_LORA_MERGE_MODE,
        compile_enabled=False,
        forward_evaluations=TURBO_FORWARD_EVALUATIONS,
        distilled_nfe=TURBO_DISTILLED_NFE,
        recommended_nfe=(4,) if TURBO_DISTILLED_NFE == 4 else (8, 4),
        video_shift=TURBO_VIDEO_SHIFT,
        audio_shift=TURBO_AUDIO_SHIFT,
    )

PDD8_CHECKPOINT = os.environ.get("H3_PDD8_CHECKPOINT", "").strip()
if PDD8_CHECKPOINT:
    from minimax_h3_pdd8_sglang_overlay import (  # noqa: E402
        install_pdd8_sglang_overlay,
    )

from minimax_h3_reference_resize_overlay import (  # noqa: E402
    install_reference_resize_overlay,
)
from minimax_h3_reference_encode_cache_overlay import (  # noqa: E402
    install_reference_encode_cache_overlay,
)
from minimax_h3_qwen_visual_cache_overlay import (  # noqa: E402
    install_qwen_visual_cache_overlay,
    qwen_visual_cache_stats,
)
from minimax_h3_qwen_reference_resize_overlay import (  # noqa: E402
    install_qwen_reference_resize_overlay,
)
from minimax_h3_audio_reference_overlay import install_audio_reference_overlay  # noqa: E402

REFERENCE_RESIZE = install_reference_resize_overlay()
REFERENCE_ENCODE_CACHE = install_reference_encode_cache_overlay()
QWEN_VISUAL_CACHE = install_qwen_visual_cache_overlay()
QWEN_REFERENCE_RESIZE = install_qwen_reference_resize_overlay()
AUDIO_REFERENCE_MONO_UPMIX = install_audio_reference_overlay()

from models.minimax_h3.GB200.registration import register_runtime  # noqa: E402


# DiffGenerator workers use multiprocessing spawn. Register at module scope so
# child processes install the same optimized model class.
HARDWARE, PROFILE = register_runtime()

PDD8_MODEL_TARGET: str | None = None
if PDD8_CHECKPOINT:
    expected_tp_size = int(os.environ.get("H3_TP_SIZE", "1"))
    uses_registered_sol_model = PROFILE.sol_attention or PROFILE.cache != "none"
    if uses_registered_sol_model:
        # register_runtime() selected the vendored implementation for SOL or
        # cache profiles, so patch that exact registered class.
        from models.minimax_h3.H100 import model as sol_h3_model  # noqa: E402

        install_pdd8_sglang_overlay(
            sol_h3_model,
            expected_tp_size=expected_tp_size,
        )
        PDD8_MODEL_TARGET = "sol"
    else:
        # Dense/no-cache profiles deliberately retain SGLang's stock model.
        # Patching the unused vendored class silently ran Base weights for only
        # eight denoising evaluations and caused severe temporal instability.
        install_pdd8_sglang_overlay(expected_tp_size=expected_tp_size)
        PDD8_MODEL_TARGET = "sglang"

# Slurm exposes each task through a four-device NVML cgroup while
# CUDA_VISIBLE_DEVICES retains node-physical IDs. SGLang's default conversion
# applies the physical offset twice for the second task on a node. Keep CUDA's
# device selection intact and make only NVML inspection task-local.
from sglang.multimodal_gen.runtime.platforms import cuda as cuda_platform  # noqa: E402

cuda_platform.device_id_to_physical_device_id = lambda device_id: device_id

from sglang.multimodal_gen.runtime.entrypoints.diffusion_generator import (  # noqa: E402
    DiffGenerator,
)
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (  # noqa: E402
    MiniMaxH3PipelineConfig,
)

from shortdrama_pipeline.core.io_utils import ensure_dir, write_json  # noqa: E402


RESTART_EXIT_CODE = 75
SUPPORTED_NUM_GPUS = (2, 4, 8)
EXPECTED_TP_SIZE = 1


def _parallel_topology() -> tuple[int, int, int]:
    """Validate TP1 + full-Ulysses topology for the supported GPU counts."""
    num_gpus = int(os.environ.get("H3_NUM_GPUS", "4"))
    tp_size = int(os.environ.get("H3_TP_SIZE", str(EXPECTED_TP_SIZE)))
    ulysses_degree = int(os.environ.get("H3_ULYSSES_DEGREE", str(num_gpus)))
    if (
        num_gpus not in SUPPORTED_NUM_GPUS
        or tp_size != EXPECTED_TP_SIZE
        or ulysses_degree != num_gpus
    ):
        raise RuntimeError(
            "MiniMax-H3 GB200 requires TP1 + full Ulysses on 2, 4, or 8 GPUs; "
            f"got num_gpus={num_gpus}, tp_size={tp_size}, "
            f"ulysses_degree={ulysses_degree}"
        )
    return num_gpus, tp_size, ulysses_degree


def _install_h3_model_completeness_patch() -> None:
    """Accept the released Ref2VA VAE layout during local-model resolution."""
    from sglang.multimodal_gen.runtime.utils import hf_diffusers_utils

    if getattr(hf_diffusers_utils, "_shortdrama_h3_completeness_installed", False):
        return
    original = hf_diffusers_utils._verify_diffusers_model_complete

    def verify(model_path: str) -> bool:
        path = Path(model_path).expanduser()
        if (
            (path / "model_index.json").is_file()
            and (path / "video_vae" / "source" / "model.safetensors").is_file()
            and (path / "text_encoder").is_dir()
            and (path / "transformer").is_dir()
            and (path / "audio_vae" / "model.safetensors").is_file()
        ):
            return True
        return original(model_path)

    hf_diffusers_utils._verify_diffusers_model_complete = verify
    hf_diffusers_utils._shortdrama_h3_completeness_installed = True


def _requires_worker_restart(error: Exception) -> bool:
    """CUDA execution failures can leave the persistent process unusable."""
    text = f"{type(error).__name__}: {error}".lower()
    return any(
        marker in text
        for marker in (
            "out of memory",
            "cuda error",
            "nccl",
            "stale file handle",
            "expected one minimax-h3 result, got none",
        )
    )


def _metric_seconds(metrics: dict[str, Any], fallback: float) -> float:
    if "total_duration_s" in metrics:
        return float(metrics["total_duration_s"])
    if "total_duration_ms" in metrics:
        return float(metrics["total_duration_ms"]) / 1000.0
    return float(fallback)


def _result_record(result: Any) -> dict[str, Any]:
    metrics = dict(result.metrics or {})
    peak_memory = result.peak_memory_mb
    if isinstance(peak_memory, (list, tuple)):
        peak_memory = [float(value) for value in peak_memory]
    elif peak_memory is not None:
        peak_memory = float(peak_memory)
    return {
        "inference_time_s": _metric_seconds(metrics, result.generation_time),
        "generation_wall_s": float(result.generation_time),
        "peak_memory_mb_per_gpu": peak_memory,
        "generated_output_file": result.output_file_path,
        "metrics": metrics,
    }


def _status(
    path: Path,
    *,
    status: str,
    worker_index: int,
    started_at: float,
    active_request: str | None = None,
    error: str | None = None,
) -> None:
    write_json(
        path,
        {
            "schema_version": 1,
            "status": status,
            "worker_index": worker_index,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "slurm_job_id": os.getenv("SLURM_JOB_ID"),
            "slurm_procid": os.getenv("SLURM_PROCID"),
            "profile": PROFILE.name,
            "pdd8": (
                {
                    "enabled": True,
                    "model_target": PDD8_MODEL_TARGET,
                    "checkpoint": PDD8_CHECKPOINT,
                    "expected_tp_size": int(os.environ.get("H3_TP_SIZE", "1")),
                }
                if PDD8_CHECKPOINT
                else None
            ),
            "video_decoder": "taeh3" if TAEH3_ENABLED else "official_h3_video_vae",
            "turbo": (
                {
                    "lora_path": TURBO_LORA_PATH,
                    "lora_nickname": TURBO_LORA_NICKNAME,
                    "lora_scale": TURBO_LORA_SCALE,
                    "lora_merge_mode": TURBO_LORA_MERGE_MODE,
                    "forward_evaluations": TURBO_FORWARD_EVALUATIONS,
                    "distilled_nfe": TURBO_DISTILLED_NFE,
                    "video_shift": TURBO_VIDEO_SHIFT,
                    "audio_shift": TURBO_AUDIO_SHIFT,
                }
                if TURBO_LORA_PATH
                else None
            ),
            "reference_resize": REFERENCE_RESIZE or {"mode": "diffusers"},
            "qwen_reference_resize": QWEN_REFERENCE_RESIZE,
            "audio_reference_mono_upmix": AUDIO_REFERENCE_MONO_UPMIX,
            "reference_encode_cache": REFERENCE_ENCODE_CACHE,
            "qwen_visual_cache": qwen_visual_cache_stats(),
            "hardware": asdict(HARDWARE),
            "topology": {
                "num_gpus": int(os.environ.get("H3_NUM_GPUS", "4")),
                "tp_size": int(os.environ.get("H3_TP_SIZE", "1")),
                "ulysses_degree": int(os.environ.get("H3_ULYSSES_DEGREE", "4")),
                "fsdp_inference": False,
                "experimental": os.environ.get("H3_ALLOW_EXPERIMENTAL_TOPOLOGY") == "1",
            },
            "started_at": started_at,
            "updated_at": time.time(),
            "active_request": active_request,
            "error": error,
        },
    )


def _materialize_result(result: Any, output_path: Path) -> None:
    source_value = getattr(result, "output_file_path", None)
    source = Path(str(source_value)).expanduser().resolve() if source_value else None
    if output_path.is_file() and output_path.stat().st_size >= 1024:
        return
    if source is None or not source.is_file():
        raise RuntimeError(
            f"MiniMax-H3 returned no usable output file: {source_value!r}"
        )
    ensure_dir(output_path.parent)
    temporary = output_path.with_suffix(output_path.suffix + ".worker-tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(output_path)


def _process_request(generator: DiffGenerator, request: dict[str, Any]) -> dict[str, Any]:
    request_id = str(request["id"])
    payload = dict(request["payload"])
    output_path = Path(str(request["output_path"])).expanduser().resolve()
    ensure_dir(output_path.parent)
    payload.update(
        {
            "num_outputs_per_prompt": 1,
            "output_path": str(output_path.parent),
            "output_file_name": output_path.name,
            "save_output": True,
            "return_file_paths_only": True,
        }
    )
    # Reset the SOL adapter's step counter for every persistent-worker request.
    epoch_path = os.environ.get("H3_REQUEST_EPOCH_FILE")
    if epoch_path:
        Path(epoch_path).write_text(request_id, encoding="utf-8")
    wall_start = time.monotonic()
    result = generator.generate(sampling_params_kwargs=payload)
    if result is None or isinstance(result, list):
        raise RuntimeError(f"Expected one MiniMax-H3 result, got {result!r}")
    _materialize_result(result, output_path)
    return {
        "schema_version": 1,
        "id": request_id,
        "state": "completed",
        "output_path": str(output_path),
        "worker_total_wall_s": time.monotonic() - wall_start,
        **_result_record(result),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--service-dir", required=True, type=Path)
    parser.add_argument("--worker-index", required=True, type=int)
    parser.add_argument("--master-port", required=True, type=int)
    parser.add_argument("--poll-seconds", type=float, default=0.25)
    args = parser.parse_args()

    service_dir = args.service_dir.expanduser().resolve()
    requests_dir = ensure_dir(service_dir / "requests")
    responses_dir = ensure_dir(service_dir / "responses")
    failed_dir = ensure_dir(service_dir / "failed_requests")
    status_path = service_dir / "worker.json"
    started_at = time.time()
    num_gpus, tp_size, ulysses_degree = _parallel_topology()
    _status(
        status_path,
        status="loading",
        worker_index=args.worker_index,
        started_at=started_at,
    )

    # This pinned SGLang container resolves the released partition through
    # model_variant.  Passing Ref2VA as the repository root triggers a second
    # completeness check in the spawned scheduler before parent monkey patches
    # can apply.
    model_path = Path(args.model_path).expanduser().resolve()
    generator_kwargs = dict(
        local_mode=True,
        model_path=str(model_path),
        model_subfolder=None,
        model_variant="ref2va",
        pipeline_class_name="MiniMaxH3Pipeline",
        pipeline_config=MiniMaxH3PipelineConfig(),
        trust_remote_code=True,
        attention_backend="torch_sdpa",
        revision=os.environ["H3_MODEL_REVISION"],
        num_gpus=num_gpus,
        tp_size=tp_size,
        ulysses_degree=ulysses_degree,
        enable_cfg_parallel=False,
        performance_mode="speed",
        use_fsdp_inference=False,
        layerwise_offload_components=[],
        enable_torch_compile=False,
        regional_compile=False,
        server_warmup=False,
        master_port=args.master_port,
    )
    if TURBO_LORA_PATH:
        generator_kwargs.update(
            {
                "lora_path": TURBO_LORA_PATH,
                "lora_nickname": TURBO_LORA_NICKNAME,
                "lora_scale": TURBO_LORA_SCALE,
                "lora_merge_mode": TURBO_LORA_MERGE_MODE,
                "lora_target_modules": [
                    "qkv_proj",
                    "out_proj",
                    "mlp.fc1",
                    "mlp.fc2",
                ],
            }
        )
    generator = DiffGenerator.from_pretrained(**generator_kwargs)
    _status(
        status_path,
        status="ready",
        worker_index=args.worker_index,
        started_at=started_at,
    )
    try:
        while True:
            request_paths = sorted(requests_dir.glob("*.json"))
            if not request_paths:
                time.sleep(max(0.05, args.poll_seconds))
                continue
            request_path = request_paths[0]
            try:
                request = json.loads(request_path.read_text(encoding="utf-8"))
                request_id = str(request["id"])
            except Exception as error:
                request_path.replace(failed_dir / request_path.name)
                print(f"[worker] invalid request {request_path}: {error}", flush=True)
                continue

            started_request_at = time.time()
            _status(
                status_path,
                status="busy",
                worker_index=args.worker_index,
                started_at=started_at,
                active_request=request_id,
            )
            restart_required = False
            try:
                response = _process_request(generator, request)
                response.update(
                    {
                        "started_at": started_request_at,
                        "completed_at": time.time(),
                        "worker_index": args.worker_index,
                        "host": socket.gethostname(),
                        "profile": PROFILE.name,
                    }
                )
                write_json(responses_dir / f"{request_id}.json", response)
                request_path.unlink(missing_ok=True)
                print(
                    f"[worker {args.worker_index}] completed {request_id} in "
                    f"{response['worker_total_wall_s']:.2f}s",
                    flush=True,
                )
            except Exception as error:
                restart_required = _requires_worker_restart(error)
                response = {
                    "schema_version": 1,
                    "id": request_id,
                    "state": "failed",
                    "started_at": started_request_at,
                    "completed_at": time.time(),
                    "worker_index": args.worker_index,
                    "host": socket.gethostname(),
                    "profile": PROFILE.name,
                    "error": f"{type(error).__name__}: {error}",
                    "worker_restart_required": restart_required,
                    "traceback": traceback.format_exc(),
                }
                write_json(responses_dir / f"{request_id}.json", response)
                request_path.replace(failed_dir / request_path.name)
                print(response["traceback"], flush=True)
            finally:
                _status(
                    status_path,
                    status="restarting" if restart_required else "ready",
                    worker_index=args.worker_index,
                    started_at=started_at,
                    error=(
                        "CUDA/runtime failure; restarting persistent worker"
                        if restart_required
                        else None
                    ),
                )
            if restart_required:
                print(
                    f"[worker {args.worker_index}] restarting after a fatal CUDA/runtime failure",
                    flush=True,
                )
                return RESTART_EXIT_CODE
    finally:
        generator.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
