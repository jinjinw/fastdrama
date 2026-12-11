from __future__ import annotations

import atexit
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Any


class PersistentCpuCommandPool:
    """Multiplex short CPU commands through one long-lived Slurm job."""

    def __init__(self, config: dict[str, Any]):
        self.config = dict(config)
        self.process: subprocess.Popen[str] | None = None
        self.write_lock = threading.Lock()
        self.pending_lock = threading.Lock()
        self.pending: dict[str, queue.Queue[Any]] = {}
        self.ready = threading.Event()
        self.start_lock = threading.Lock()

    def _prefix(self) -> list[str]:
        srun = shutil.which("srun")
        if not srun:
            raise RuntimeError("srun is not available for the persistent CPU pool")
        prefix = [srun]
        options = (
            ("account", "--account"),
            ("partition", "--partition"),
            ("nodes", "--nodes"),
            ("cpus_per_task", "--cpus-per-task"),
            ("mem", "--mem"),
            ("time", "--time"),
        )
        for key, flag in options:
            value = str(self.config.get(key) or "").strip()
            if value:
                prefix.append(f"{flag}={value}")
        prefix.extend(["--ntasks=1", "--job-name=shortdrama_cpu_pool"])
        if bool(self.config.get("cpu_bind_none", True)):
            prefix.append("--cpu-bind=none")
        if bool(self.config.get("kill_on_bad_exit", True)):
            prefix.append("--kill-on-bad-exit=1")
        extra = self.config.get("extra_args")
        if isinstance(extra, list):
            prefix.extend(str(item) for item in extra if str(item).strip())
        return prefix

    def _ensure_started(self) -> None:
        if self.process is not None and self.process.poll() is None and self.ready.is_set():
            return
        with self.start_lock:
            if self.process is not None and self.process.poll() is None and self.ready.is_set():
                return
            self.stop()
            env = dict(os.environ)
            for key in list(env):
                if key.startswith("SLURM_") and key not in {
                    "SLURM_CONF",
                    "SLURM_CLUSTER_NAME",
                    "SLURM_BROKER_TOKEN",
                }:
                    env.pop(key, None)
            env.update(
                {
                    "TERM": "dumb",
                    "NO_COLOR": "1",
                    "SHORTDRAMA_CPU_POOL_WORKERS": str(
                        max(1, int(self.config.get("pool_workers") or 8))
                    ),
                }
            )
            command = [
                *self._prefix(),
                "env",
                "SHORTDRAMA_CPU_ALLOCATION_ACTIVE=1",
                sys.executable,
                "-m",
                "shortdrama_pipeline.media.cpu_command_worker",
            ]
            self.ready.clear()
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                env=env,
            )
            threading.Thread(target=self._read_responses, daemon=True).start()
            startup_timeout = max(30.0, float(self.config.get("pool_startup_timeout_seconds") or 300))
            if not self.ready.wait(timeout=startup_timeout):
                code = self.process.poll() if self.process is not None else None
                self.stop()
                raise RuntimeError(f"persistent CPU pool did not become ready (exit={code})")

    def _read_responses(self) -> None:
        process = self.process
        if process is None or process.stdout is None:
            return
        for line in process.stdout:
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if payload.get("type") == "ready":
                self.ready.set()
                continue
            request_id = str(payload.get("id") or "")
            with self.pending_lock:
                response_queue = self.pending.pop(request_id, None)
            if response_queue is not None:
                response_queue.put(payload)
        with self.pending_lock:
            pending = list(self.pending.values())
            self.pending.clear()
        for response_queue in pending:
            response_queue.put(RuntimeError("persistent CPU pool exited"))

    def run(
        self,
        command: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        self._ensure_started()
        request_id = uuid.uuid4().hex
        response_queue: queue.Queue[Any] = queue.Queue(maxsize=1)
        with self.pending_lock:
            self.pending[request_id] = response_queue
        payload = {
            "id": request_id,
            "command": list(command),
            "env": dict(env or {}),
            "cwd": str(Path.cwd()),
            "timeout": timeout,
        }
        try:
            with self.write_lock:
                if self.process is None or self.process.stdin is None:
                    raise RuntimeError("persistent CPU pool is not writable")
                self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                self.process.stdin.flush()
            wait_timeout = None if timeout is None else max(1.0, timeout + 30.0)
            response = response_queue.get(timeout=wait_timeout)
        except queue.Empty as exc:
            with self.pending_lock:
                self.pending.pop(request_id, None)
            raise subprocess.TimeoutExpired(command, timeout) from exc
        if isinstance(response, Exception):
            raise response
        return subprocess.CompletedProcess(
            command,
            int(response.get("returncode") or 0),
            str(response.get("stdout") or ""),
            str(response.get("stderr") or ""),
        )

    def stop(self) -> None:
        process = self.process
        self.process = None
        self.ready.clear()
        if process is None:
            return
        try:
            if process.stdin is not None:
                process.stdin.write(json.dumps({"type": "shutdown"}) + "\n")
                process.stdin.flush()
            process.wait(timeout=3)
        except Exception:
            process.terminate()
            try:
                process.wait(timeout=2)
            except Exception:
                process.kill()


_POOLS: dict[str, PersistentCpuCommandPool] = {}
_POOLS_LOCK = threading.Lock()


def _pool_key(config: dict[str, Any]) -> str:
    keys = (
        "account",
        "partition",
        "nodes",
        "cpus_per_task",
        "mem",
        "time",
        "pool_workers",
    )
    return json.dumps({key: config.get(key) for key in keys}, sort_keys=True)


def run_persistent_cpu_command(
    command: list[str],
    *,
    config: dict[str, Any],
    env: dict[str, str] | None = None,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    key = _pool_key(config)
    with _POOLS_LOCK:
        pool = _POOLS.get(key)
        if pool is None:
            pool = PersistentCpuCommandPool(config)
            _POOLS[key] = pool
    return pool.run(command, env=env, timeout=timeout)


def shutdown_persistent_cpu_pools() -> None:
    with _POOLS_LOCK:
        pools = list(_POOLS.values())
        _POOLS.clear()
    for pool in pools:
        pool.stop()


atexit.register(shutdown_persistent_cpu_pools)
