"""Asynchronous wrapper for SGLang's direct CUDA-to-MP4 writer.

The GPU-to-registered-host-memory copy stays synchronous, so the generated
tensor can be released safely before the next request.  Only the stock ffmpeg
command is moved to a single background thread.  Keeping that command and its
raw bytes unchanged preserves the encoded result while allowing CPU encoding
to overlap the following GPU request.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import os
import subprocess
import tempfile
import threading
import time
from typing import Any

import torch


class AsyncCudaVideoWriter:
    """Install and track an asynchronous form of the stock direct writer."""

    def __init__(self, entrypoint_utils: Any) -> None:
        self._utils = entrypoint_utils
        self._original_affinity = tuple(sorted(os.sched_getaffinity(0)))
        reserve = int(os.environ.get("H3_ASYNC_VIDEO_CPU_RESERVE", "0"))
        reserve = max(0, min(reserve, len(self._original_affinity) - 1))
        self._encoder_cpus = self._original_affinity[:reserve]
        self._main_cpus = self._original_affinity[reserve:]
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="h3-mp4-writer",
        )
        self._lock = threading.Lock()
        self._pending: dict[str, Future[float]] = {}
        self._stock = entrypoint_utils._try_save_cuda_video_direct
        self._enabled = True

    def install(self) -> None:
        if self._encoder_cpus:
            os.sched_setaffinity(0, self._main_cpus)
        self._utils._try_save_cuda_video_direct = self._try_save_cuda_video_direct

    def take_future(self, path: os.PathLike[str] | str) -> Future[float] | None:
        with self._lock:
            return self._pending.pop(os.fspath(path), None)

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        self._utils._try_save_cuda_video_direct = self._stock
        os.sched_setaffinity(0, self._original_affinity)

    def _try_save_cuda_video_direct(
        self,
        *,
        save_file_path: str,
        sample: Any,
        fps: int,
        audio_sample_rate: int | None,
        output_compression: int | None,
    ) -> bool:
        utils = self._utils
        if not self._enabled:
            return self._stock(
                save_file_path=save_file_path,
                sample=sample,
                fps=fps,
                audio_sample_rate=audio_sample_rate,
                output_compression=output_compression,
            )
        if not hasattr(os, "memfd_create") or not os.path.isdir("/proc/self/fd"):
            return False

        sample_without_audio, audio = utils._split_sample_audio(sample)
        if not (
            isinstance(sample_without_audio, torch.Tensor)
            and sample_without_audio.device.type == "cuda"
            and sample_without_audio.dim() in (3, 4)
        ):
            return False
        if os.path.splitext(save_file_path)[1].lower() != ".mp4":
            return False

        video = sample_without_audio
        if video.dim() == 3:
            video = video.unsqueeze(1)
        if video.shape[0] != 3:
            return False

        frames = (video * 255).clamp_(0, 255).to(torch.uint8)
        frames = frames.permute(1, 2, 3, 0).contiguous()
        num_frames, height, width, _ = frames.shape
        quality = output_compression / 10 if output_compression is not None else 5
        if not 1 <= quality <= 10:
            return False
        crf = int((1 - quality / 10.0) * 51)

        audio_np = utils._normalize_audio_to_numpy(audio)
        tmp_wav_path: str | None = None
        buffer_context = None
        try:
            if audio_np is not None:
                if utils.scipy_wavfile is None:
                    return False
                selected_sr = utils._pick_audio_sample_rate(
                    audio_np=audio_np,
                    audio_sample_rate=audio_sample_rate,
                    fps=fps,
                    num_frames=num_frames,
                )
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
                    tmp_wav_path = handle.name
                utils.scipy_wavfile.write(tmp_wav_path, selected_sr, audio_np)

            ffmpeg_exe = utils._resolve_ffmpeg_exe()
            buffer_context = utils._acquire_cuda_video_buffer(tuple(frames.shape))
            buffer = buffer_context.__enter__()
            assert buffer.tensor is not None
            buffer.tensor.copy_(frames, non_blocking=True)
            torch.cuda.current_stream(frames.device).synchronize()
            del frames
            os.lseek(buffer.fd, 0, os.SEEK_SET)

            command = [
                ffmpeg_exe,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-s",
                f"{width}x{height}",
                "-pix_fmt",
                "rgb24",
                "-r",
                f"{fps:.02f}",
                "-i",
                f"/proc/self/fd/{buffer.fd}",
            ]
            if tmp_wav_path is None:
                command += ["-an"]
            else:
                command += ["-i", tmp_wav_path]
            command += [
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                str(crf),
            ]
            if width % 16 or height % 16:
                output_width = width if width % 16 == 0 else width + 16 - width % 16
                output_height = (
                    height if height % 16 == 0 else height + 16 - height % 16
                )
                command += ["-vf", f"scale={output_width}:{output_height}"]
            cpu_limit = max(1, len(self._original_affinity) * 3 // 2)
            row_limit = max(1, ((height + 15) // 16) // 2)
            stock_threads = min(cpu_limit, row_limit, 128)
            thread_count = int(
                os.environ.get("H3_ASYNC_VIDEO_THREADS", stock_threads)
            )
            if thread_count < 1:
                raise ValueError("H3_ASYNC_VIDEO_THREADS must be positive")
            command += ["-threads", str(thread_count)]
            if tmp_wav_path is not None:
                command += ["-acodec", "aac", "-map", "0:v:0", "-map", "1:a:0"]
            command += ["-v", "warning", save_file_path]

            # Keep the stock x264 thread count (and therefore its exact coding
            # decisions), but yield CPU scheduling priority to the next H3
            # request while encoding overlaps it.
            nice_level = int(os.environ.get("H3_ASYNC_VIDEO_NICE", "10"))
            if nice_level:
                command = ["nice", "-n", str(nice_level), *command]
            if self._encoder_cpus:
                cpu_list = ",".join(str(cpu) for cpu in self._encoder_cpus)
                command = ["taskset", "-c", cpu_list, *command]

            future = self._executor.submit(
                self._encode,
                command,
                buffer.fd,
                buffer_context,
                tmp_wav_path,
                # Encoding already runs in a low-priority background thread and
                # can overlap the next GPU request.  A fixed delay only extends
                # clip publication latency when no useful contention exists.
                float(os.environ.get("H3_ASYNC_VIDEO_DELAY_SECONDS", "0.0")),
            )
            buffer_context = None
            tmp_wav_path = None
            with self._lock:
                self._pending[save_file_path] = future
            return True
        except Exception as error:
            utils.logger.warning(
                "Async direct CUDA video save failed; falling back to stock path: %s",
                str(error),
            )
            return False
        finally:
            if buffer_context is not None:
                buffer_context.__exit__(None, None, None)
            if tmp_wav_path:
                try:
                    os.remove(tmp_wav_path)
                except OSError:
                    pass

    @staticmethod
    def _encode(
        command: list[str],
        buffer_fd: int,
        buffer_context: Any,
        tmp_wav_path: str | None,
        delay_seconds: float,
    ) -> float:
        try:
            if delay_seconds > 0:
                time.sleep(delay_seconds)
            subprocess.run(
                command,
                check=True,
                pass_fds=(buffer_fd,),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            return time.perf_counter()
        finally:
            buffer_context.__exit__(None, None, None)
            if tmp_wav_path:
                try:
                    os.remove(tmp_wav_path)
                except OSError:
                    pass
