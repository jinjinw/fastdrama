#!/usr/bin/env python3
"""Persistent two-node/eight-GPU SOL Ref2VA filesystem worker."""

from __future__ import annotations

import argparse
from concurrent.futures import Future
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import threading
import time
import traceback
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SANA_ROOT = ROOT / "third_party" / "Sana-sol-engine"
for path in (ROOT, SANA_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

# Installs the same SOL, PDD8, reference-resize, and encoder-cache overlays as
# the single-host worker without starting DiffGenerator's local launcher.
import minimax_h3_sol_ref2va_worker as runtime  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams  # noqa: E402
from sglang.multimodal_gen.runtime.distributed import (  # noqa: E402
    maybe_init_distributed_environment_and_model_parallel,
)
from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request  # noqa: E402
from sglang.multimodal_gen.runtime.entrypoints import utils as entrypoint_utils  # noqa: E402
from sglang.multimodal_gen.runtime.managers import gpu_worker as gpu_worker_module  # noqa: E402
from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker  # noqa: E402
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (  # noqa: E402
    configure_layerwise_offload_modules,
)
from sglang.multimodal_gen.runtime.pipelines_core import build_pipeline  # noqa: E402
from sglang.multimodal_gen.runtime.server_args import set_global_server_args  # noqa: E402
from sglang.srt.utils.network import NetworkAddress  # noqa: E402

from shortdrama_pipeline.core.io_utils import ensure_dir, write_json  # noqa: E402
from shortdrama_pipeline.inference.async_video_save import AsyncCudaVideoWriter  # noqa: E402


_LAST_SAVE_OUTPUTS_S = 0.0
_stock_save_outputs = gpu_worker_module.save_outputs


def _timed_save_outputs(*args: Any, **kwargs: Any) -> Any:
    """Measure stock output materialization/encoding without changing it."""

    global _LAST_SAVE_OUTPUTS_S
    started = time.perf_counter()
    try:
        return _stock_save_outputs(*args, **kwargs)
    finally:
        _LAST_SAVE_OUTPUTS_S = time.perf_counter() - started


# GPUWorker imported save_outputs into its module namespace, so patch that
# binding rather than the entrypoint utility module.  The wrapper delegates to
# the exact stock implementation and therefore cannot alter encoded output.
gpu_worker_module.save_outputs = _timed_save_outputs

_ASYNC_VIDEO_WRITER: AsyncCudaVideoWriter | None = None
if (
    os.environ.get("H3_ASYNC_VIDEO_SAVE", "0") == "1"
    and int(os.environ.get("RANK", "0")) == 0
):
    _ASYNC_VIDEO_WRITER = AsyncCudaVideoWriter(entrypoint_utils)
    _ASYNC_VIDEO_WRITER.install()

_pending_async_events: set[threading.Event] = set()
_pending_async_events_lock = threading.Lock()


class MultiNodeGPUWorker(GPUWorker):
    """GPUWorker whose process group uses Slurm's cross-node rendezvous."""

    def init_device_and_model(self) -> None:
        torch.get_device_module().set_device(self.local_rank)
        threads = gpu_worker_module._worker_cpu_intra_op_threads(
            self.server_args.num_gpus
        )
        if threads is not None:
            torch.set_num_threads(threads)
        master_addr = os.environ["MASTER_ADDR"]
        master_port = int(os.environ["MASTER_PORT"])
        os.environ.update(
            LOCAL_RANK=str(self.local_rank),
            RANK=str(self.rank),
            WORLD_SIZE=str(self.server_args.num_gpus),
        )
        gpu_worker_module.setproctitle(
            f"sgl_diffusion::multinode_scheduler_{self.rank}"
        )
        maybe_init_distributed_environment_and_model_parallel(
            tp_size=self.server_args.tp_size,
            cfg_degree=self.server_args.cfg_parallel_degree or 1,
            ulysses_degree=self.server_args.ulysses_degree,
            ring_degree=self.server_args.ring_degree,
            sp_size=self.server_args.sp_degree,
            dp_size=self.server_args.dp_size,
            distributed_init_method=NetworkAddress(master_addr, master_port).to_tcp(),
            dist_timeout=self.server_args.dist_timeout,
        )
        self.pipeline = build_pipeline(self.server_args)
        if self.server_args.layerwise_offload_components:
            configure_layerwise_offload_modules(
                self.pipeline.modules,
                self.server_args,
                component_names=self.server_args.layerwise_offload_components,
                warn_missing=False,
            )


def _make_worker(model_path: Path, master_port: int) -> MultiNodeGPUWorker:
    num_gpus, tp_size, ulysses_degree = runtime._parallel_topology()
    text_attention_backend = os.environ.get(
        "H3_TEXT_ATTENTION_BACKEND", "torch_sdpa"
    ).strip()
    server_args = gpu_worker_module.ServerArgs.from_kwargs(
        model_path=str(model_path.resolve() / "Ref2VA"),
        model_variant=None,
        pipeline_class_name="MiniMaxH3Pipeline",
        trust_remote_code=True,
        attention_backend="torch_sdpa",
        component_attention_backends={"text_encoder": text_attention_backend},
        revision=os.environ["H3_MODEL_REVISION"],
        num_gpus=num_gpus,
        tp_size=tp_size,
        ulysses_degree=ulysses_degree,
        encoder_parallel=os.environ.get("H3_ENCODER_PARALLEL", "fold"),
        batching_max_size=1,
        enable_cfg_parallel=False,
        performance_mode="speed",
        use_fsdp_inference=False,
        layerwise_offload_components=[],
        enable_torch_compile=False,
        regional_compile=False,
        server_warmup=False,
        master_port=master_port,
    )
    set_global_server_args(server_args)
    return MultiNodeGPUWorker(
        local_rank=int(os.environ.get("LOCAL_RANK", "0")),
        rank=int(os.environ["RANK"]),
        master_port=master_port,
        server_args=server_args,
    )


def _execute(worker: MultiNodeGPUWorker, request: dict[str, Any]) -> dict[str, Any]:
    global _LAST_SAVE_OUTPUTS_S

    request_id = str(request["id"])
    output_path = Path(str(request["output_path"])).expanduser().resolve()
    payload = dict(request["payload"])
    if int(os.environ["RANK"]) == 0 and _ASYNC_VIDEO_WRITER is not None:
        _ASYNC_VIDEO_WRITER.set_enabled(bool(request.get("async_video_save", True)))
    ensure_dir(output_path.parent)
    staged_output_path = output_path
    if os.environ.get("H3_STAGE_OUTPUT_LOCAL", "1") == "1":
        local_root = Path(
            os.environ.get(
                "H3_LOCAL_OUTPUT_ROOT",
                f"/tmp/shortdrama-h3-output-{os.environ.get('SLURM_JOB_ID', 'local')}",
            )
        )
        ensure_dir(local_root)
        staged_output_path = local_root / f"{request_id}{output_path.suffix}"
        staged_output_path.unlink(missing_ok=True)
    payload.update(
        num_outputs_per_prompt=1,
        output_path=str(staged_output_path.parent),
        output_file_name=staged_output_path.name,
        save_output=True,
        return_file_paths_only=True,
        request_id=request_id,
    )
    sampling = SamplingParams.from_user_sampling_params_args(
        worker.server_args.model_path,
        server_args=worker.server_args,
        **payload,
    )
    req = prepare_request(worker.server_args, sampling)
    sampling.prepare_video_request_for_queue(req)
    dist.barrier()
    started_epoch = time.time()
    started = time.perf_counter()
    _LAST_SAVE_OUTPUTS_S = 0.0
    forward_started = time.perf_counter()
    output_batch = worker.execute_forward([req])
    forward_s = time.perf_counter() - forward_started
    synchronize_started = time.perf_counter()
    torch.cuda.synchronize()
    synchronize_s = time.perf_counter() - synchronize_started
    barrier_started = time.perf_counter()
    dist.barrier()
    post_forward_barrier_s = time.perf_counter() - barrier_started
    if output_batch.error:
        raise RuntimeError(output_batch.error)
    metrics = output_batch.metrics.to_dict() if output_batch.metrics else {}
    async_future = None
    if int(os.environ["RANK"]) == 0 and _ASYNC_VIDEO_WRITER is not None:
        async_future = _ASYNC_VIDEO_WRITER.take_future(staged_output_path)
    async_state: list[Any] = [async_future is not None]
    dist.broadcast_object_list(async_state, src=0)
    async_save = bool(async_state[0])
    delivery_s = 0.0
    if int(os.environ["RANK"]) == 0 and not async_save:
        delivery_started = time.perf_counter()
        if staged_output_path != output_path:
            if not staged_output_path.is_file() or staged_output_path.stat().st_size < 1024:
                raise RuntimeError(
                    f"Distributed Ref2VA returned no usable staged MP4: {staged_output_path}"
                )
            delivery_path = output_path.with_name(f".{output_path.name}.{request_id}.tmp")
            shutil.copyfile(staged_output_path, delivery_path)
            os.replace(delivery_path, output_path)
            staged_output_path.unlink(missing_ok=True)
        if not output_path.is_file() or output_path.stat().st_size < 1024:
            raise RuntimeError(f"Distributed Ref2VA returned no usable MP4: {output_path}")
        delivery_s = time.perf_counter() - delivery_started
    delivery_barrier_started = time.perf_counter()
    dist.barrier()
    delivery_barrier_s = time.perf_counter() - delivery_barrier_started
    wall_s = time.perf_counter() - started
    response = {
        "schema_version": 1,
        "id": request_id,
        "state": "completed",
        "output_path": str(output_path),
        "worker_total_wall_s": wall_s,
        "inference_time_s": runtime._metric_seconds(metrics, wall_s),
        "generation_wall_s": wall_s,
        "peak_memory_mb_per_gpu": None,
        "generated_output_file": str(output_path),
        "metrics": metrics,
        "worker_stage_seconds": {
            "execute_forward_including_save": forward_s,
            "save_outputs": _LAST_SAVE_OUTPUTS_S,
            "post_forward_cuda_synchronize": synchronize_s,
            "post_forward_barrier": post_forward_barrier_s,
            "deliver_staged_output": delivery_s,
            "delivery_barrier": delivery_barrier_s,
        },
    }
    if int(os.environ["RANK"]) == 0 and async_save:
        response.update(
            _async_save_future=async_future,
            _async_started_perf=started,
            _async_started_epoch=started_epoch,
            _async_staged_output=str(staged_output_path),
            _async_output=str(output_path),
        )
    return response


def _schedule_async_completion(
    *,
    response: dict[str, Any],
    request_id: str,
    request_path: Path,
    responses_dir: Path,
    failed_dir: Path,
    worker_index: int,
) -> None:
    """Publish the response after the background encoder and delivery finish."""

    future = response.pop("_async_save_future")
    assert isinstance(future, Future)
    started_perf = float(response.pop("_async_started_perf"))
    started_epoch = float(response.pop("_async_started_epoch"))
    staged_output = Path(str(response.pop("_async_staged_output")))
    output_path = Path(str(response.pop("_async_output")))
    completion_event = threading.Event()
    with _pending_async_events_lock:
        _pending_async_events.add(completion_event)

    def complete(encode_future: Future[float]) -> None:
        try:
            encode_finished_perf = float(encode_future.result())
            delivery_started = time.perf_counter()
            if not staged_output.is_file() or staged_output.stat().st_size < 1024:
                raise RuntimeError(
                    f"Distributed Ref2VA returned no usable staged MP4: {staged_output}"
                )
            delivery_path = output_path.with_name(
                f".{output_path.name}.{request_id}.tmp"
            )
            shutil.copyfile(staged_output, delivery_path)
            os.replace(delivery_path, output_path)
            staged_output.unlink(missing_ok=True)
            if not output_path.is_file() or output_path.stat().st_size < 1024:
                raise RuntimeError(
                    f"Distributed Ref2VA returned no usable MP4: {output_path}"
                )
            completed_perf = time.perf_counter()
            wall_s = completed_perf - started_perf
            response.update(
                worker_total_wall_s=wall_s,
                generation_wall_s=wall_s,
                started_at=started_epoch,
                completed_at=time.time(),
                worker_index=worker_index,
                host=socket.gethostname(),
                profile=runtime.PROFILE.name,
                async_video_save=True,
            )
            response["worker_stage_seconds"].update(
                async_encode_until_complete=encode_finished_perf - started_perf,
                deliver_staged_output=completed_perf - delivery_started,
            )
            write_json(responses_dir / f"{request_id}.json", response)
            request_path.unlink(missing_ok=True)
            print(
                f"[8gpu worker] completed {request_id} asynchronously in {wall_s:.2f}s",
                flush=True,
            )
        except Exception as error:
            failed_response = {
                "schema_version": 1,
                "id": request_id,
                "state": "failed",
                "started_at": started_epoch,
                "completed_at": time.time(),
                "worker_index": worker_index,
                "host": socket.gethostname(),
                "profile": runtime.PROFILE.name,
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
            write_json(responses_dir / f"{request_id}.json", failed_response)
            if request_path.exists():
                request_path.replace(failed_dir / request_path.name)
            print(failed_response["traceback"], flush=True)
        finally:
            completion_event.set()
            with _pending_async_events_lock:
                _pending_async_events.discard(completion_event)

    future.add_done_callback(complete)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--service-dir", required=True, type=Path)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--master-port", required=True, type=int)
    parser.add_argument("--poll-seconds", type=float, default=0.25)
    parser.add_argument(
        "--max-requests",
        type=int,
        default=0,
        help="Exit cleanly after this many requests; zero keeps the service persistent.",
    )
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    service_dir = args.service_dir.expanduser().resolve()
    requests_dir = ensure_dir(service_dir / "requests")
    responses_dir = ensure_dir(service_dir / "responses")
    failed_dir = ensure_dir(service_dir / "failed_requests")
    encoding_dir = ensure_dir(service_dir / "encoding_requests")
    status_path = service_dir / "worker.json"
    started_at = time.time()
    if rank == 0:
        runtime._status(
            status_path,
            status="loading",
            worker_index=args.worker_index,
            started_at=started_at,
        )
    # Direct multi-node workers pass the Ref2VA partition directory itself;
    # install the released-layout check before SGLang resolves that directory.
    runtime._install_h3_model_completeness_patch()
    worker = _make_worker(args.model_path, args.master_port)
    dist.barrier()
    if rank == 0:
        runtime._status(
            status_path,
            status="ready",
            worker_index=args.worker_index,
            started_at=started_at,
        )
    processed_requests = 0
    while True:
        command: list[Any] = [None]
        if rank == 0:
            paths = sorted(requests_dir.glob("*.json"))
            for queued_path in paths:
                # Claim before reading or running inference.  More than one
                # Slurm allocation can briefly overlap on the same persistent
                # service directory during a frontend restart.  Scanning the
                # queue and moving only after inference let both allocations
                # execute the same request; the loser then emitted a false
                # FileNotFound failure even though the MP4 had been written.
                # A rename on the shared filesystem is the queue's atomic
                # compare-and-swap: only the process that moved the file owns
                # this request.
                request_path = encoding_dir / queued_path.name
                try:
                    queued_path.replace(request_path)
                except FileNotFoundError:
                    continue
                try:
                    command[0] = {
                        "request": json.loads(request_path.read_text(encoding="utf-8")),
                        "request_path": str(request_path),
                    }
                except Exception as error:
                    request_path.replace(failed_dir / request_path.name)
                    print(f"[8gpu worker] invalid request {request_path}: {error}", flush=True)
                break
        dist.broadcast_object_list(command, src=0)
        if command[0] is None:
            time.sleep(max(0.05, args.poll_seconds))
            continue
        request = command[0]["request"]
        request_path = Path(command[0]["request_path"])
        request_id = str(request["id"])
        if rank == 0:
            epoch_path = os.environ.get("H3_REQUEST_EPOCH_FILE")
            if epoch_path:
                Path(epoch_path).write_text(request_id, encoding="utf-8")
            runtime._status(
                status_path,
                status="busy",
                worker_index=args.worker_index,
                started_at=started_at,
                active_request=request_id,
            )
        try:
            response = _execute(worker, request)
            if rank == 0:
                if "_async_save_future" in response:
                    _schedule_async_completion(
                        response=response,
                        request_id=request_id,
                        request_path=request_path,
                        responses_dir=responses_dir,
                        failed_dir=failed_dir,
                        worker_index=args.worker_index,
                    )
                    print(
                        f"[8gpu worker] dispatched asynchronous MP4 save for {request_id}",
                        flush=True,
                    )
                else:
                    response.update(
                        started_at=time.time() - response["worker_total_wall_s"],
                        completed_at=time.time(),
                        worker_index=args.worker_index,
                        host=socket.gethostname(),
                        profile=runtime.PROFILE.name,
                    )
                    write_json(responses_dir / f"{request_id}.json", response)
                    request_path.unlink(missing_ok=True)
                    print(
                        f"[8gpu worker] completed {request_id} in "
                        f"{response['worker_total_wall_s']:.2f}s",
                        flush=True,
                    )
        except Exception as error:
            if rank == 0:
                response = {
                    "schema_version": 1,
                    "id": request_id,
                    "state": "failed",
                    "started_at": time.time(),
                    "completed_at": time.time(),
                    "worker_index": args.worker_index,
                    "host": socket.gethostname(),
                    "profile": runtime.PROFILE.name,
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(),
                }
                write_json(responses_dir / f"{request_id}.json", response)
                # The asynchronous MP4 path moves the request into
                # ``encoding_requests`` before dispatch.  If dispatch itself
                # raises, blindly moving the original path raises a second
                # FileNotFoundError and kills the whole 8-GPU worker.  Archive
                # whichever request copy still exists; the failure response is
                # already authoritative when neither copy remains.
                failure_source = request_path
                encoding_request = encoding_dir / request_path.name
                if not failure_source.exists() and encoding_request.exists():
                    failure_source = encoding_request
                if failure_source.exists():
                    failure_source.replace(failed_dir / request_path.name)
                print(response["traceback"], flush=True)
        finally:
            dist.barrier()
            processed_requests += 1
            if rank == 0:
                runtime._status(
                    status_path,
                    status="ready",
                    worker_index=args.worker_index,
                    started_at=started_at,
                )
        if args.max_requests > 0 and processed_requests >= args.max_requests:
            break

    if rank == 0:
        while True:
            with _pending_async_events_lock:
                pending_events = tuple(_pending_async_events)
            if not pending_events:
                break
            for event in pending_events:
                event.wait()
        if _ASYNC_VIDEO_WRITER is not None:
            _ASYNC_VIDEO_WRITER.close()
    dist.barrier()


if __name__ == "__main__":
    raise SystemExit(main())
