from __future__ import annotations

import fcntl
import getpass
import glob
import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Slurm's controller can briefly time out while a resident H3 allocation keeps
# serving requests normally.  Treating one failed ``squeue`` call as an empty
# cluster made the streaming scheduler block behind a false 0/N readiness
# result.  Retain only the last *successful* query for a short outage window;
# a successful empty query still clears the cache, so genuinely exited jobs are
# not kept alive by this fallback.
_SLURM_JOB_IDS_CACHE: set[str] = set()
_SLURM_JOB_IDS_CACHE_AT = 0.0
_SLURM_JOB_IDS_CACHE_LOCK = threading.Lock()
_SLURM_JOB_IDS_CACHE_TTL_SECONDS = 10 * 60.0
_READY_WORKER_EMPTY_SLURM_GRACE_SECONDS = 4 * 60 * 60.0


def ensure_h3_worker_pool(
    config: dict[str, Any],
    *,
    progress: Callable[[str], None] | None = None,
    renew_expiring: bool = False,
) -> list[Path]:
    """Ensure the configured filesystem worker pool is live and ready."""
    i2v = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
    runtime = config.get("runtime") if isinstance(config.get("runtime"), dict) else {}
    if str(i2v.get("transport") or "").lower() != "filesystem_pool":
        return []
    _raise_if_cancelled(config)
    if not bool(runtime.get("auto_start_workers", False)):
        return live_h3_workers(i2v)
    if os.getenv("SHORTDRAMA_AUTO_START_H3", "1").strip().lower() in {"0", "false", "no"}:
        return live_h3_workers(i2v)

    expected = max(1, int(runtime.get("workers") or 1))
    timeout = max(30.0, float(i2v.get("worker_startup_timeout_seconds") or 2400))
    renew_before_expiry_seconds = max(
        0.0,
        float(runtime.get("renew_before_expiry_seconds") or 2400.0),
    )
    ready = live_h3_workers(i2v)
    if len(ready) >= expected:
        expiring = (
            _expiring_idle_pool_job_ids(i2v, renew_before_expiry_seconds)
            if renew_expiring and renew_before_expiry_seconds > 0
            else set()
        )
        if not expiring:
            _notify(progress, f"H3 worker 就绪：{len(ready)}/{expected}")
            return ready

    launcher_value = str(runtime.get("worker_launcher") or "").strip()
    if not launcher_value:
        raise RuntimeError("runtime.worker_launcher is required for automatic H3 startup")
    launcher = (PROJECT_ROOT / launcher_value).resolve()
    if not launcher.is_file():
        raise FileNotFoundError(f"H3 worker launcher does not exist: {launcher}")
    if os.getenv("MINIMAX_H3_AUTHORIZED") != "1":
        raise RuntimeError(
            "MiniMax-H3 startup requires MINIMAX_H3_AUTHORIZED=1 after license authorization"
        )

    lock_path = PROJECT_ROOT / "outputs" / ".h3_pool_launch.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        ready = live_h3_workers(i2v)
        expiring = (
            _expiring_idle_pool_job_ids(i2v, renew_before_expiry_seconds)
            if renew_expiring and renew_before_expiry_seconds > 0
            else set()
        )
        if expiring:
            _notify(
                progress,
                "H3 worker 剩余寿命不足，正在策划窗口内提前续租",
            )
            _cancel_slurm_jobs(expiring)
            # ``scancel`` returns before an allocation necessarily disappears
            # from ``squeue``.  During that short CG window the old
            # ``worker.json`` still points at a listed job, so an immediate
            # readiness check can incorrectly return the cancelled worker and
            # skip launching its replacement.  Wait for Slurm to retire the
            # exact allocation ids before re-evaluating the pool.
            _wait_for_slurm_jobs_to_exit(expiring)
            ready = []
        runtime_environment = dict(runtime.get("environment") or {})
        pool_identity = str(
            runtime.get("pool_id")
            or runtime_environment.get("MINIMAX_H3_SOL_SERVICE_ROOT")
            or runtime_environment.get("MINIMAX_H3_OFFICIAL_FS_SERVICE_ROOT")
            or runtime_environment.get("MINIMAX_H3_SERVICE_ROOT")
            or "|".join(str(item) for item in (i2v.get("service_dirs") or []))
            or launcher
        )
        pool_suffix = hashlib.sha256(pool_identity.encode("utf-8")).hexdigest()[:12]
        marker_path = (
            PROJECT_ROOT / "outputs" / f".h3_pool_{launcher.stem}_{pool_suffix}.json"
        )
        launch_in_progress = _launcher_is_live(marker_path)
        if (
            len(ready) < expected
            and not _pool_has_live_slurm_job(i2v)
            and not launch_in_progress
        ):
            _launch_worker_pool(launcher, runtime, marker_path, progress)
        elif len(ready) < expected:
            _notify(progress, "H3 worker 池已在 Slurm 中启动，继续等待模型就绪")
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    deadline = time.monotonic() + timeout
    last_count = -1
    while time.monotonic() < deadline:
        _raise_if_cancelled(config)
        ready = live_h3_workers(i2v)
        if len(ready) != last_count:
            _notify(progress, f"H3 worker 就绪：{len(ready)}/{expected}")
            last_count = len(ready)
        if len(ready) >= expected:
            return ready
        if not _pool_has_live_slurm_job(i2v) and not _launcher_is_live(marker_path):
            with lock_path.open("a+", encoding="utf-8") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                if not _pool_has_live_slurm_job(i2v) and not _launcher_is_live(marker_path):
                    _launch_worker_pool(launcher, runtime, marker_path, progress)
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        time.sleep(5.0)
    raise TimeoutError(f"H3 worker pool startup timed out: {len(ready)}/{expected} ready")


def _raise_if_cancelled(config: dict[str, Any]) -> None:
    cancel_check = config.get("_cancel_check")
    if callable(cancel_check):
        cancel_check()


def _launch_worker_pool(
    launcher: Path,
    runtime: dict[str, Any],
    marker_path: Path,
    progress: Callable[[str], None] | None,
) -> None:
    env = _standalone_slurm_launcher_env(os.environ, runtime)
    log_path = PROJECT_ROOT / "logs" / f"{marker_path.stem}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab", buffering=0) as log_file:
        process = subprocess.Popen(
            [str(launcher)],
            cwd=PROJECT_ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    marker_path.write_text(
        json.dumps(
            {"pid": process.pid, "started_at": time.time(), "launcher": str(launcher)},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _notify(progress, f"已提交 H3 worker 池，launcher pid={process.pid}")


def _standalone_slurm_launcher_env(
    source: dict[str, str] | os._Environ[str],
    runtime: dict[str, Any],
) -> dict[str, str]:
    """Build an environment for a new allocation, not a parent job step.

    The web server is often started from an interactive CPU allocation.  If
    its SLURM_JOB_ID and task context leak into an H3 launcher, ``srun -N 2``
    is interpreted as a step inside that one-node CPU allocation and can never
    request the configured two-node/eight-GPU pool.
    """
    preserved_slurm = {"SLURM_BROKER_TOKEN", "SLURM_CLUSTER_NAME", "SLURM_CONF"}
    env = {
        str(key): str(value)
        for key, value in source.items()
        if not str(key).startswith("SLURM_") or str(key) in preserved_slurm
    }
    inherited_account = str(
        source.get("SLURM_ACCOUNT")
        or source.get("SHORTDRAMA_SLURM_ACCOUNT")
        or source.get("SLURM_JOB_ACCOUNT")
        or ""
    ).strip()
    env.update(
        {
            str(key): str(value)
            for key, value in dict(runtime.get("environment") or {}).items()
        }
    )

    nodes = max(1, int(runtime.get("nodes") or 1))
    workers = max(1, int(runtime.get("workers") or nodes))
    distributed_worker = bool(runtime.get("distributed_worker"))
    if not distributed_worker and workers % nodes:
        raise ValueError(
            f"runtime.workers ({workers}) must be divisible by runtime.nodes ({nodes})"
        )
    if distributed_worker:
        if nodes % workers:
            raise ValueError(
                f"runtime.nodes ({nodes}) must be divisible by distributed "
                f"runtime.workers ({workers})"
            )
        tasks_per_node = max(1, int(runtime.get("tasks_per_node") or 1))
        gpus_per_task = max(1, int(runtime.get("gpus_per_task") or 1))
    else:
        tasks_per_node = workers // nodes
        gpus_per_task = max(1, int(runtime.get("gpus_per_worker") or 1))
    gpus_per_worker = max(1, int(runtime.get("gpus_per_worker") or 1))

    account = str(runtime.get("account") or inherited_account or "").strip()
    if account:
        env["SLURM_ACCOUNT"] = account
    else:
        env.pop("SLURM_ACCOUNT", None)
    env["SLURM_PARTITION"] = str(runtime.get("partition") or "batch")
    env["SLURM_QOS"] = str(runtime.get("qos") or "interactive")
    # Keep a bounded default allocation; deployments can override it in config.
    env["SLURM_TIME"] = str(runtime.get("time_limit") or "04:00:00")
    env["SLURM_NODES"] = str(nodes)
    env["SLURM_TASKS_PER_NODE"] = str(tasks_per_node)
    # SLURM_GPUS_PER_TASK is interpreted by srun as an allocation request,
    # not just topology metadata. Request per-node resources and keep rank
    # topology under the H3-prefixed variables instead.
    env.pop("SLURM_GPUS_PER_TASK", None)
    env["SLURM_GPUS_PER_NODE"] = str(tasks_per_node * gpus_per_task)
    env["H3_SLURM_NODES"] = str(nodes)
    env["H3_SLURM_TASKS_PER_NODE"] = str(tasks_per_node)
    env["H3_SLURM_GPUS_PER_TASK"] = str(gpus_per_task)
    env["H3_NODES_REQUESTED"] = str(nodes)
    env["H3_DISTRIBUTED_WORKER"] = "1" if distributed_worker else "0"
    env["H3_DISTRIBUTED_WORKERS"] = str(workers if distributed_worker else 0)
    env["H3_NODES_PER_DISTRIBUTED_WORKER"] = str(
        nodes // workers if distributed_worker else 1
    )
    env["H3_GPUS_PER_WORKER"] = str(gpus_per_worker)
    env.setdefault("TERM", "dumb")
    env.setdefault("NO_COLOR", "1")
    return env


def live_h3_workers(i2v: dict[str, Any]) -> list[Path]:
    workers = _worker_directories(i2v)
    live_jobs = _slurm_job_ids()
    ready: list[Path] = []
    for worker in workers:
        try:
            state = json.loads((worker / "worker.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError):
            continue
        if str(state.get("status") or "").lower() not in {"ready", "busy"}:
            continue
        job_id = str(state.get("slurm_job_id") or "").strip()
        if job_id and (job_id in live_jobs or _slurm_job_is_live(job_id)):
            ready.append(worker)
            continue
        # A long-lived frontend can occasionally receive an empty result from
        # Slurm even while resident GPU workers continue serving normally.
        # Only use the worker's own ready record when the *entire* Slurm view
        # is empty, and bound that trust to the allocation's four-hour window.
        # If Slurm returns any jobs at all, a missing worker job remains dead.
        if not live_jobs:
            worker_started_at = float(
                state.get("started_at") or state.get("updated_at") or 0.0
            )
            if (
                job_id
                and worker_started_at > 0.0
                and time.time() - worker_started_at
                <= _READY_WORKER_EMPTY_SLURM_GRACE_SECONDS
            ):
                ready.append(worker)
    return ready


def _slurm_job_is_live(job_id: str) -> bool:
    """Verify one allocation when the aggregate user view omits GPU jobs."""
    job_id = str(job_id or "").strip()
    if not job_id:
        return False
    try:
        result = subprocess.run(
            ["squeue", "--jobs", job_id, "--noheader", "--format=%A"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    seen = {line.strip() for line in result.stdout.splitlines() if line.strip()}
    return job_id in seen


def _worker_directories(i2v: dict[str, Any]) -> list[Path]:
    raw_dirs = i2v.get("service_dirs") or []
    if isinstance(raw_dirs, str):
        raw_dirs = [raw_dirs]
    values = [Path(str(value)).expanduser().resolve() for value in raw_dirs]
    raw_globs = i2v.get("service_dir_globs") or []
    if isinstance(raw_globs, str):
        raw_globs = [raw_globs]
    for pattern in raw_globs:
        values.extend(Path(value).resolve() for value in glob.glob(str(pattern)))
    return list(dict.fromkeys(values))


def _slurm_job_ids() -> set[str]:
    global _SLURM_JOB_IDS_CACHE, _SLURM_JOB_IDS_CACHE_AT
    # ``squeue --me`` is not reliable from a long-lived process that itself
    # runs inside a different Slurm allocation: on this cluster it can scope
    # the query to the hosting CPU allocation and hide separately launched GPU
    # jobs.  Query the account user explicitly so resident filesystem workers
    # remain discoverable across frontend restarts and parent allocations.
    user = str(
        os.getenv("SLURM_JOB_USER")
        or os.getenv("USER")
        or getpass.getuser()
    ).strip()
    try:
        result = subprocess.run(
            ["squeue", "--user", user, "--noheader", "--format=%A"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        with _SLURM_JOB_IDS_CACHE_LOCK:
            if (
                _SLURM_JOB_IDS_CACHE_AT > 0.0
                and time.monotonic() - _SLURM_JOB_IDS_CACHE_AT
                <= _SLURM_JOB_IDS_CACHE_TTL_SECONDS
            ):
                return set(_SLURM_JOB_IDS_CACHE)
        return set()
    job_ids = {
        line.strip() for line in result.stdout.splitlines() if line.strip()
    }
    with _SLURM_JOB_IDS_CACHE_LOCK:
        _SLURM_JOB_IDS_CACHE = set(job_ids)
        _SLURM_JOB_IDS_CACHE_AT = time.monotonic()
    return job_ids


def _slurm_job_remaining_seconds() -> dict[str, float]:
    """Return live allocation time-left values without treating lookup errors as expiry."""
    try:
        result = subprocess.run(
            ["squeue", "--me", "--noheader", "--format=%A|%L"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    remaining: dict[str, float] = {}
    for raw_line in result.stdout.splitlines():
        job_id, separator, raw_duration = raw_line.strip().partition("|")
        if not separator or not job_id:
            continue
        parsed = _slurm_duration_seconds(raw_duration)
        if parsed is not None:
            remaining[job_id] = parsed
    return remaining


def _slurm_duration_seconds(value: str) -> float | None:
    """Parse Slurm's `[days-]hours:minutes:seconds` or `minutes:seconds`."""
    text = str(value or "").strip()
    if not text or text.upper() in {"N/A", "UNLIMITED", "NOT_SET"}:
        return None
    days = 0
    if "-" in text:
        raw_days, text = text.split("-", 1)
        try:
            days = int(raw_days)
        except ValueError:
            return None
    parts = text.split(":")
    try:
        if len(parts) == 3:
            hours, minutes, seconds = (int(part) for part in parts)
        elif len(parts) == 2:
            hours = 0
            minutes, seconds = (int(part) for part in parts)
        else:
            return None
    except ValueError:
        return None
    if min(days, hours, minutes, seconds) < 0 or minutes >= 60 or seconds >= 60:
        return None
    return float((((days * 24) + hours) * 60 + minutes) * 60 + seconds)


def _expiring_idle_pool_job_ids(
    i2v: dict[str, Any],
    minimum_remaining_seconds: float,
) -> set[str]:
    remaining = _slurm_job_remaining_seconds()
    expiring: set[str] = set()
    for worker in _worker_directories(i2v):
        try:
            state = json.loads((worker / "worker.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError):
            continue
        # Never interrupt an in-flight inference. Renewal is only a prewarm
        # optimization for an otherwise idle resident service.
        if str(state.get("status") or "").lower() != "ready":
            continue
        job_id = str(state.get("slurm_job_id") or "").strip()
        seconds = remaining.get(job_id)
        if seconds is not None and seconds < minimum_remaining_seconds:
            expiring.add(job_id)
    return expiring


def _cancel_slurm_jobs(job_ids: set[str]) -> None:
    if not job_ids:
        return
    subprocess.run(
        ["scancel", *sorted(job_ids)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _wait_for_slurm_jobs_to_exit(
    job_ids: set[str],
    *,
    timeout_seconds: float = 180.0,
    poll_seconds: float = 2.0,
) -> None:
    """Wait until cancelled allocations are no longer reported by squeue."""
    pending = {str(job_id).strip() for job_id in job_ids if str(job_id).strip()}
    if not pending:
        return
    deadline = time.monotonic() + max(0.0, float(timeout_seconds))
    while pending and time.monotonic() < deadline:
        pending &= _slurm_job_ids()
        if pending:
            time.sleep(max(0.1, float(poll_seconds)))
    if pending:
        raise TimeoutError(
            "cancelled H3 Slurm jobs did not exit before renewal: "
            + ", ".join(sorted(pending))
        )


def _pool_has_live_slurm_job(i2v: dict[str, Any]) -> bool:
    live_jobs = _slurm_job_ids()
    for worker in _worker_directories(i2v):
        try:
            state = json.loads((worker / "worker.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError):
            continue
        if str(state.get("slurm_job_id") or "").strip() in live_jobs:
            return True
    return False


def _launcher_is_live(marker_path: Path) -> bool:
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        pid = int(marker.get("pid") or 0)
        started_at = float(marker.get("started_at") or 0.0)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False
    if pid <= 0 or time.time() - started_at > 6 * 60 * 60:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    # A detached launcher can remain unreaped after its Slurm job exits.
    # kill(pid, 0) succeeds for zombies, but they cannot launch a replacement.
    try:
        process_state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        pass
    else:
        if process_state in {"Z", "X"}:
            return False
    return True


def _notify(progress: Callable[[str], None] | None, message: str) -> None:
    print(f"[h3-runtime] {message}", flush=True)
    if progress:
        progress(message)
