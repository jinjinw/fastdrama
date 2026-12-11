"""Background job execution, run locks, cancellation, persistence, and progress."""
from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any
from shortdrama_pipeline.planning.progress import read_planning_progress

from .reports import profile_chart_media


class JobService:
    def __init__(self, application: Any) -> None:
        self.application = application
        self._history_lock = threading.Lock()
        self._history_jobs: list[dict[str, Any]] = []
        self._history_loading = False
        self._history_loaded_at = 0.0
        self._history_error = ""

    def _persisted_jobs_snapshot(self) -> tuple[list[dict[str, Any]], bool, str]:
        """Never make live progress wait for a historical filesystem crawl."""
        with self._history_lock:
            if not self._history_loading and time.monotonic() - self._history_loaded_at >= 15:
                self._history_loading = True
                threading.Thread(target=self._refresh_persisted_jobs, daemon=True).start()
            return [dict(job) for job in self._history_jobs], self._history_loading, self._history_error

    def _refresh_persisted_jobs(self) -> None:
        try:
            jobs = self.application._load_persisted_jobs()
        except Exception as exc:
            with self._history_lock:
                self._history_error = type(exc).__name__
        else:
            with self._history_lock:
                self._history_jobs = jobs
                self._history_error = ""
        finally:
            with self._history_lock:
                self._history_loaded_at = time.monotonic()
                self._history_loading = False

    def _create_job(self, kind: str, run_id: str) -> str:
        app = self.application
        job_id = uuid.uuid4().hex[:12]
        now = time.time()
        with app.JOBS_LOCK:
            app.JOBS[job_id] = {
                "job_id": job_id,
                "kind": kind,
                "run_id": run_id,
                "status": "queued",
                "created_at": now,
                "started_at": None,
                "finished_at": None,
                "deadline_at": None,
                "timeout_seconds": app._job_timeout_seconds(kind, run_id),
                "log": [],
                "events": [
                    {
                        "type": "queued",
                        "created_at": now,
                        "message": "任务已提交",
                    }
                ],
                "result": None,
                "error": None,
                "error_detail": {},
                "cancel_requested": False,
            }
            snapshot = dict(app.JOBS[job_id])
        app._persist_job_snapshot(snapshot)
        return job_id

    def _cancel_active_jobs_for_run(self, run_id: str, reason: str) -> None:
        app = self.application
        snapshots: list[dict[str, Any]] = []
        now = time.time()
        with app.JOBS_LOCK:
            for job in app.JOBS.values():
                if str(job.get("run_id") or "") != run_id:
                    continue
                if job.get("status") not in {"queued", "running", "cancelling"}:
                    continue
                job["cancel_requested"] = True
                job["status"] = "cancelling"
                job["cancel_requested_at"] = now
                job["error"] = reason
                job.setdefault("log", []).append(f"[cancel] {reason}")
                job.setdefault("events", []).append(
                    {
                        "type": "cancel_requested",
                        "created_at": now,
                        "message": reason,
                    }
                )
                snapshots.append(dict(job))
        for snapshot in snapshots:
            app._persist_job_snapshot(snapshot)

    def _run_job(self, job_id: str, fn) -> None:
        app = self.application
        run_id = app._job_run_id(job_id)
        run_lock = app._run_execution_lock(run_id)
        acquired = app._acquire_run_execution_lock(run_lock, job_id)
        if not acquired:
            app._append_job_event(job_id, "queue_waiting", "同一项目已有任务在写入，等待旧任务退出", stage="queue")
            acquired = app._wait_for_run_execution_lock(run_lock, job_id)
        if not acquired:
            if app._job_cancel_requested(job_id):
                app._finalize_cancelled_job(job_id, "任务已停止")
                return
            app._mark_job_stale_lock_failed(job_id, run_lock)
            return
        try:
            app._run_job_locked(job_id, fn)
        finally:
            app._release_run_execution_lock(run_lock, job_id)

    def _job_run_id(self, job_id: str) -> str:
        app = self.application
        with app.JOBS_LOCK:
            return str((app.JOBS.get(job_id) or {}).get("run_id") or "")

    def _run_execution_lock(self, run_id: str) -> _RunExecutionLock:
        app = self.application
        key = run_id or "__global__"
        with app.RUN_LOCKS_LOCK:
            lock = app.RUN_LOCKS.get(key)
            if lock is None:
                lock = app._RunExecutionLock()
                app.RUN_LOCKS[key] = lock
            return lock

    def _acquire_run_execution_lock(self, run_lock: _RunExecutionLock, job_id: str) -> bool:
        app = self.application
        acquired = run_lock.lock.acquire(blocking=False)
        if acquired:
            app._set_run_lock_owner(run_lock, job_id)
        return acquired

    def _wait_for_run_execution_lock(self, run_lock: _RunExecutionLock, job_id: str) -> bool:
        app = self.application
        last_notice_at = 0.0
        while True:
            if app._job_cancel_requested(job_id):
                return False
            if run_lock.lock.acquire(timeout=app.RUN_LOCK_POLL_SECONDS):
                app._set_run_lock_owner(run_lock, job_id)
                return True
            owner = run_lock.owner_snapshot()
            now = time.time()
            owner_job_id = str(owner.get("owner_job_id") or "")
            if owner_job_id:
                app._mark_stale_lock_owner_if_needed(owner_job_id, owner)
            if now - last_notice_at >= 15:
                detail = f"旧任务 {owner_job_id} 仍在释放写锁" if owner_job_id else "旧任务仍在释放写锁"
                app._append_job_event(job_id, "queue_waiting", detail, stage="queue", metadata=owner)
                last_notice_at = now
            if owner_job_id and app._is_run_lock_owner_stale(owner_job_id, owner):
                return False

    def _set_run_lock_owner(self, run_lock: _RunExecutionLock, job_id: str) -> None:
        now = time.time()
        run_lock.owner_job_id = job_id
        run_lock.owner_thread_id = threading.get_ident()
        run_lock.acquired_at = now
        run_lock.last_seen_at = now

    def _release_run_execution_lock(self, run_lock: _RunExecutionLock, job_id: str) -> None:
        if run_lock.owner_job_id == job_id:
            run_lock.owner_job_id = ""
            run_lock.owner_thread_id = 0
            run_lock.acquired_at = 0.0
            run_lock.last_seen_at = 0.0
        run_lock.lock.release()

    def _mark_stale_lock_owner_if_needed(self, owner_job_id: str, owner: dict[str, Any]) -> None:
        app = self.application
        if not app._is_run_lock_owner_stale(owner_job_id, owner):
            return
        message = "旧任务仍占用项目写锁，疑似外部 provider/judge 调用未返回；请稍后重试或重启服务释放锁。"
        now = time.time()
        snapshot: dict[str, Any] | None = None
        with app.JOBS_LOCK:
            job = app.JOBS.get(owner_job_id)
            if not job or job.get("status") not in {"running", "queued", "cancelling"}:
                return
            if job.get("stale_lock_reported"):
                return
            job["stale_lock_reported"] = True
            job.setdefault("events", []).append(
                {
                    "type": "stale_lock",
                    "stage": "queue",
                    "message": message,
                    "metadata": owner,
                    "created_at": now,
                }
            )
            job["events"] = app._bounded_job_events(job["events"])
            snapshot = dict(job)
        if snapshot:
            app._persist_job_snapshot(snapshot)

    def _is_run_lock_owner_stale(self, owner_job_id: str, owner: dict[str, Any]) -> bool:
        app = self.application
        if not owner_job_id:
            return False
        acquired_at = app._float_or_none(owner.get("acquired_at")) or 0.0
        if not acquired_at or time.time() - acquired_at < app.RUN_LOCK_STALE_SECONDS:
            return False
        with app.JOBS_LOCK:
            owner_job = app.JOBS.get(owner_job_id) or {}
            owner_status = str(owner_job.get("status") or "")
            deadline_at = app._float_or_none(owner_job.get("deadline_at"))
        if deadline_at and time.time() > deadline_at:
            return True
        return owner_status in {"cancelled", "failed", "complete", "cancelling"}

    def _mark_job_stale_lock_failed(self, job_id: str, run_lock: _RunExecutionLock) -> None:
        app = self.application
        owner = run_lock.owner_snapshot()
        message = "同一项目的旧任务长时间没有释放写锁；请重试，必要时重启服务释放旧线程。"
        with app.JOBS_LOCK:
            job = app.JOBS.get(job_id)
            if not job:
                return
            job["status"] = "failed"
            job["error"] = message
            job["error_detail"] = {"code": "job.run_lock_stale", "message": message, "owner": owner}
            job["finished_at"] = time.time()
            job.setdefault("events", []).append(
                {
                    "type": "failed",
                    "stage": "queue",
                    "message": message,
                    "metadata": owner,
                    "created_at": job["finished_at"],
                }
            )
            snapshot = dict(job)
        app._record_job_timing(snapshot)
        app._persist_job_snapshot(snapshot)

    def _finalize_cancelled_job(self, job_id: str, message: str = "任务已停止") -> None:
        app = self.application
        with app.JOBS_LOCK:
            job = app.JOBS.get(job_id)
            if not job or job.get("status") in {"complete", "failed", "cancelled"}:
                return
            job["status"] = "cancelled"
            job["error"] = message
            job["finished_at"] = time.time()
            job.setdefault("events", []).append({"type": "cancelled", "created_at": job["finished_at"], "message": message})
            snapshot = dict(job)
        app._record_job_timing(snapshot)
        app._persist_job_snapshot(snapshot)

    def _run_job_locked(self, job_id: str, fn) -> None:
        app = self.application
        with app.JOBS_LOCK:
            job = app.JOBS[job_id]
            if job.get("cancel_requested"):
                job["status"] = "cancelled"
                job["error"] = "任务已停止"
                job["finished_at"] = time.time()
                job.setdefault("events", []).append({"type": "cancelled", "created_at": job["finished_at"], "message": "任务已停止"})
                cancelled_job = dict(job)
                app._record_job_timing(cancelled_job)
                app._persist_job_snapshot(cancelled_job)
                return
            job["status"] = "running"
            job["started_at"] = time.time()
            timeout_seconds = job.get("timeout_seconds")
            if timeout_seconds is None:
                timeout_seconds = app._job_timeout_seconds(
                    str(job.get("kind") or ""), str(job.get("run_id") or "")
                )
            timeout_seconds = float(timeout_seconds or 0)
            job["deadline_at"] = job["started_at"] + timeout_seconds if timeout_seconds > 0 else None
            job.setdefault("events", []).append({"type": "started", "created_at": job["started_at"], "message": "任务开始执行"})
            started_job = dict(job)
        app._record_job_timing(started_job)
        app._persist_job_snapshot(started_job)
        writer = app._JobWriter(job_id)
        profile_run_id = ""
        try:
            with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
                result = fn()
            with app.JOBS_LOCK:
                job = app.JOBS[job_id]
                if job.get("cancel_requested") or job.get("status") == "cancelled":
                    job["status"] = "cancelled"
                    job["error"] = "任务已停止"
                    job["finished_at"] = time.time()
                    job.setdefault("events", []).append({"type": "cancelled", "created_at": job["finished_at"], "message": "任务已停止"})
                    cancelled_job = dict(job)
                    app._record_job_timing(cancelled_job)
                    app._persist_job_snapshot(cancelled_job)
                    return
                job["status"] = "complete"
                job["result"] = result
                job["finished_at"] = time.time()
                if job.get("kind") in {"generate", "final", "stage:final"}:
                    profile_run_id = str(job.get("run_id") or "")
                    job["profile_pending"] = bool(profile_run_id)
                job.setdefault("events", []).append({"type": "complete", "created_at": job["finished_at"], "message": "任务完成"})
                finished_job = dict(job)
            app._record_job_timing(finished_job)
            app._persist_job_snapshot(finished_job)
        except app.JobCancelled as exc:
            writer.write(f"{exc}\n")
            with app.JOBS_LOCK:
                job = app.JOBS[job_id]
                job["status"] = "cancelled"
                job["error"] = str(exc) or "任务已停止"
                job["finished_at"] = time.time()
                job.setdefault("events", []).append({"type": "cancelled", "created_at": job["finished_at"], "message": job["error"]})
                cancelled_job = dict(job)
            app._record_job_timing(cancelled_job)
            app._persist_job_snapshot(cancelled_job)
        except app.JobTimeout as exc:
            writer.write(f"{exc}\n")
            with app.JOBS_LOCK:
                job = app.JOBS[job_id]
                job["status"] = "failed"
                job["error"] = str(exc) or "任务超时"
                job["error_detail"] = {"code": "job.timeout", "message": job["error"]}
                job["finished_at"] = time.time()
                job.setdefault("events", []).append({"type": "failed", "created_at": job["finished_at"], "message": job["error"]})
                failed_job = dict(job)
            app._record_job_timing(failed_job)
            app._persist_job_snapshot(failed_job)
        except Exception as exc:  # pragma: no cover - exposed in browser
            writer.write(traceback.format_exc())
            with app.JOBS_LOCK:
                current = dict(app.JOBS.get(job_id) or {})
            published_error = exc
            if current.get('failure_stop'):
                from shortdrama_pipeline.core.workflow_errors import ProductionStoppedError
                published_error = ProductionStoppedError(current['failure_stop'])
                published_error.__cause__ = exc
            envelope = app.error_envelope(
                published_error,
                where=f"job.{current.get('kind') or 'unknown'}",
                run_id=str(current.get("run_id") or ""),
                job_id=job_id,
            )
            if current.get('failure_stop'):
                envelope['retryable'] = False
            app.append_error_log(envelope)
            with app.JOBS_LOCK:
                job = app.JOBS[job_id]
                if job.get("cancel_requested") or job.get("status") == "cancelled":
                    job["status"] = "cancelled"
                    job["error"] = "任务已停止"
                    job["finished_at"] = time.time()
                    job.setdefault("events", []).append({"type": "cancelled", "created_at": job["finished_at"], "message": "任务已停止"})
                    cancelled_job = dict(job)
                    app._record_job_timing(cancelled_job)
                    app._persist_job_snapshot(cancelled_job)
                    return
                job["status"] = "failed"
                job["error"] = app.public_error_message(envelope)
                job["error_detail"] = app._public_error_detail(envelope)
                job["finished_at"] = time.time()
                job.setdefault("events", []).append({"type": "failed", "created_at": job["finished_at"], "message": job["error"]})
                failed_job = dict(job)
            app._record_job_timing(failed_job)
            app._persist_job_snapshot(failed_job)
        try:
            app._notify_agent_sessions_for_job(job_id)
        except Exception as exc:  # pragma: no cover - notification should never break jobs
            app.append_error_log(app.error_envelope(exc, where="agent.job_notification", job_id=job_id))
        # This job already runs off the HTTP thread. Notify delivery before the
        # report, while retaining the run lock until reporting has finished.
        if profile_run_id:
            try:
                app._build_profile_after_final_video(profile_run_id, job_id)
            finally:
                with app.JOBS_LOCK:
                    profiled_job = {**app.JOBS[job_id], "profile_pending": False}
                # Persist completion before a standalone CLI can observe it and exit.
                app._persist_job_snapshot(profiled_job)
                with app.JOBS_LOCK:
                    app.JOBS[job_id]["profile_pending"] = False

    def _build_profile_after_final_video(self, run_id: str, job_id: str) -> None:
        """Create the plain-language timing report after a final video is delivered."""
        app = self.application
        if not run_id:
            return
        run_dir = app._run_dir(run_id)
        final_dir = run_dir / "final"
        if not any(
            path.is_file() and path.stat().st_size > 0
            for path in final_dir.glob("*.mp4")
        ):
            return
        app._append_job_event(
            job_id,
            "profile_started",
            "成片已完成，正在生成流水线耗时甘特图",
            stage="profile",
        )
        script_path = app.ROOT / "scripts" / "tools" / "profile_run_gantt.py"
        env = dict(os.environ)
        env["TERM"] = "dumb"
        env["NO_COLOR"] = "1"
        try:
            try:
                timeout = float(env.get("SHORTDRAMA_PROFILE_TIMEOUT_SECONDS", "300"))
            except ValueError:
                timeout = 300.0
            if timeout <= 0 or not timeout < float("inf"):
                timeout = 300.0
            reports = run_dir / "reports"
            reports.mkdir(parents=True, exist_ok=True)
            log_path = reports / "profile_build.log"
            with log_path.open("ab") as log:
                child = subprocess.Popen(
                    [sys.executable, str(script_path), str(run_dir), "--also-english"],
                    cwd=str(app.ROOT), env=env, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
                (reports / "profile_build.pid").write_text(f"{child.pid}\n", encoding="utf-8")
                try:
                    returncode = child.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                    raise
            if returncode != 0:
                with log_path.open("rb") as log:
                    log.seek(max(0, log_path.stat().st_size - 2000))
                    detail = log.read(2000).decode("utf-8", errors="replace")
                raise RuntimeError(detail or f"profile command exited {returncode}")
            svg_path = run_dir / "reports" / "profile_gantt.svg"
            png_path = run_dir / "reports" / "profile_gantt.png"
            json_path = run_dir / "reports" / "profile.json"
            if not svg_path.is_file() or not png_path.is_file() or not json_path.is_file():
                raise RuntimeError(
                    "profile command did not create profile_gantt.svg, profile_gantt.png and profile.json"
                )
            manifest_path = run_dir / "manifest.json"
            if manifest_path.is_file():
                manifest = app.read_json(manifest_path)
                if isinstance(manifest, dict):
                    manifest["profile_gantt"] = {
                        "path": str(svg_path),
                        "kind": "pipeline_profile_gantt",
                    }
                    manifest["profile_gantt_png"] = {
                        "path": str(png_path),
                        "kind": "pipeline_profile_gantt_png",
                    }
                    manifest["profile_report"] = {
                        "path": str(json_path),
                        "kind": "pipeline_profile_json",
                    }
                    app.write_json(manifest_path, manifest)
        except Exception as exc:
            app._append_job_event(
                job_id,
                "profile_failed",
                f"成片已完成，但甘特图生成失败：{exc}",
                stage="profile",
            )
            return
        app._append_job_event(
            job_id,
            "profile_complete",
            "流水线耗时甘特图已生成",
            stage="profile",
            metadata={
                "svg": str(svg_path),
                "png": str(png_path),
                "json": str(json_path),
            },
        )

    def _job_payload(self, job_id: str, *, profile_only: bool = False) -> dict[str, Any]:
        app = self.application
        with app.JOBS_LOCK:
            job = dict(app.JOBS[job_id]) if job_id in app.JOBS else None
        loaded_from_disk = False
        if job is None:
            job = app._load_persisted_job(job_id)
            loaded_from_disk = job is not None
        if job is None:
            if profile_only:
                return {"pending": False}
            envelope = app.error_envelope(KeyError(f"unknown job {job_id}"), where="job.poll", job_id=job_id)
            return {
                "job_id": job_id,
                "kind": "unknown",
                "run_id": "",
                "status": "failed",
                "created_at": None,
                "started_at": None,
                "finished_at": time.time(),
                "log": [],
                "events": [],
                "result": None,
                "error": app.public_error_message(envelope),
                "error_detail": app._public_error_detail(envelope),
                "stale": True,
            }
        if profile_only:
            payload = {"pending": bool(job.get("profile_pending")) and not loaded_from_disk}
            if any(event.get("type") == "profile_complete" for event in job.get("events") or []):
                payload.update(profile_chart_media(app, app._run_dir(job["run_id"])))
            return payload
        if loaded_from_disk:
            job = app._mark_orphaned_persisted_job(job)
        app._maybe_notify_agent_sessions_for_terminal_job(job)
        payload = app._public_job_payload(job)
        if job.get("kind") == "plan" and job.get("run_id"):
            progress = read_planning_progress(app._run_dir(job["run_id"]))
            progress_started = float(progress.get("started_at") or 0)
            started = float(job.get("started_at") or job.get("created_at") or 0)
            finished = float(job.get("finished_at") or 0)
            # A replan reuses its run directory, not its predecessor's progress.
            if progress_started < started - 0.1 or (finished and progress_started > finished):
                progress = {}
            payload["planning_progress"] = progress
        return payload

    def _jobs_payload(self, *, run_id: str = "") -> dict[str, Any]:
        app = self.application
        with app.JOBS_LOCK:
            jobs_by_id = {str(job.get("job_id") or ""): dict(job) for job in app.JOBS.values()
                          if not run_id or job.get("run_id") == run_id}
        history, history_loading, history_error = self._persisted_jobs_snapshot()
        for job in history:
            if run_id and job.get("run_id") != run_id:
                continue
            job_id = str(job.get("job_id") or "")
            if job_id and job_id not in jobs_by_id:
                job = app._mark_orphaned_persisted_job(job)
                jobs_by_id[job_id] = job
        for job in list(jobs_by_id.values()):
            app._maybe_notify_agent_sessions_for_terminal_job(job)
        # The list is for discovery/status, not downloading every historical
        # project's full plan, prompts and media catalog. Detailed results stay
        # available from GET /api/jobs/{id}.
        public_jobs = [
            app._public_job_payload(job, log_limit=0, event_limit=0, result_mode="summary")
            for job in jobs_by_id.values()
        ]
        return {
            "jobs": sorted(public_jobs, key=lambda item: float(item.get("created_at") or 0), reverse=True),
            "history_loading": history_loading,
            "history_error": history_error,
            "active_jobs": [
                item for item in sorted(public_jobs, key=lambda item: float(item.get("created_at") or 0), reverse=True)
                if item.get("status") in {"queued", "running", "cancelling"}
            ],
        }

    def _maybe_notify_agent_sessions_for_terminal_job(self, job: dict[str, Any]) -> None:
        app = self.application
        if str(job.get("status") or "") not in {"complete", "failed", "cancelled"}:
            return
        job_id = str(job.get("job_id") or "")
        if not job_id:
            return
        with app.AGENT_LOCK:
            should_notify = any(
                str(session.get("last_job_id") or "") == job_id and job_id not in set(session.get("job_notices") or [])
                for session in app.AGENT_SESSIONS.values()
            )
        if not should_notify:
            return
        try:
            app._notify_agent_sessions_for_job(job_id)
        except Exception as exc:  # pragma: no cover - surfaced through agent logs
            app.append_error_log(app.error_envelope(exc, where="agent.job_notification_recovery", job_id=job_id))

    def _cancel_job(self, job_id: str) -> dict[str, Any]:
        app = self.application
        with app.JOBS_LOCK:
            job = app.JOBS.get(job_id)
            if not job:
                raise KeyError(f"unknown job {job_id}")
            if job.get("status") in {"complete", "failed", "cancelled"}:
                return {"job": app._job_payload(job_id)}
            job["cancel_requested"] = True
            job["status"] = "cancelling"
            job["cancel_requested_at"] = time.time()
            job["error"] = "任务停止请求已提交，等待后台调用退出"
            job.setdefault("log", []).append("[cancel] stop requested")
            job.setdefault("events", []).append({"type": "cancel_requested", "created_at": time.time(), "message": "停止请求已提交"})
            snapshot = dict(job)
        app._persist_job_snapshot(snapshot)
        return {"job": app._job_payload(job_id)}

    def _mark_orphaned_persisted_job(self, job: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        # Disk scanning can finish after a new job entered the in-memory store.
        # Recheck the live registry rather than treating that newer job as an
        # orphan merely because it was absent from the caller's older snapshot.
        with app.JOBS_LOCK:
            live = app.JOBS.get(str(job.get("job_id") or ""))
            if live is not None:
                return dict(live)
        if job.get("status") not in {"queued", "running", "cancelling"}:
            return job
        stale = {
            **job,
            "status": "failed",
            "stale": True,
            "error": "服务已重启，后台任务线程不存在；请根据已有产物继续或重新提交。",
            "finished_at": job.get("finished_at") or time.time(),
        }
        events = list(stale.get("events") or [])
        if not any(event.get("type") == "stale" for event in events if isinstance(event, dict)):
            events.append(
                {
                    "type": "stale",
                    "created_at": stale["finished_at"],
                    "message": stale["error"],
                }
            )
        stale["events"] = app._bounded_job_events(events)
        with contextlib.suppress(Exception):
            app._persist_job_snapshot(stale)
        return stale

    def _job_cancel_requested(self, job_id: str | None) -> bool:
        app = self.application
        if not job_id:
            return False
        with app.JOBS_LOCK:
            return bool(app.JOBS.get(job_id, {}).get("cancel_requested") or app.JOBS.get(job_id, {}).get("status") == "cancelled")

    def _stop_job_on_failure(self, job_id: str | None, error: Exception) -> None:
        """Publish the first terminal failure and stop admission of sibling work."""
        app = self.application
        if not job_id:
            return
        with app.JOBS_LOCK:
            job = app.JOBS.get(job_id)
            if not job or job.get('failure_stop') or job.get('cancel_requested'):
                return
            envelope = app.error_envelope(error, where='job.production', job_id=job_id,
                                          run_id=str(job.get('run_id') or ''))
            job['failure_stop'] = {
                'code': envelope['code'], 'message': envelope['message'],
                'category': envelope['category'], 'debug_id': envelope['debug_id'],
                'recovery': (envelope.get('extra') or {}).get('recovery') or {},
            }
            # A sibling may hit the stop guard before the producer's future
            # is consumed. Persist that first exception before releasing the
            # lock, so its public debug ID cannot point only to the guard.
            try:
                app.append_error_log(envelope)
            except Exception as log_error:
                job['failure_stop']['diagnostic_log_error'] = type(log_error).__name__
        app._append_job_event(job_id, 'production_stopped',
            '本次操作无法继续自动重试，已停止后续派发，保留失败报告和已完成素材。',
            metadata={'failure': job['failure_stop']})

    def _raise_if_job_cancelled(self, job_id: str | None) -> None:
        app = self.application
        if not job_id:
            return
        with app.JOBS_LOCK:
            job = app.JOBS.get(job_id) or {}
            deadline_at = job.get("deadline_at")
            if deadline_at and time.time() > float(deadline_at):
                raise app.JobTimeout("任务超过建议上限，已停止")
            failure = job.get('failure_stop')
        if app._job_cancel_requested(job_id):
            raise app.JobCancelled("任务已停止")
        if failure:
            from shortdrama_pipeline.core.workflow_errors import ProductionStoppedError
            raise ProductionStoppedError(failure)

    def _append_job_event(self,
        job_id: str | None,
        event_type: str,
        message: str,
        *,
        stage: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        app = self.application
        if not job_id:
            return
        event = {
            "type": event_type,
            "stage": stage,
            "message": message,
            "metadata": metadata or {},
            "created_at": time.time(),
        }
        snapshot: dict[str, Any] | None = None
        with app.JOBS_LOCK:
            job = app.JOBS.get(job_id)
            if not job:
                return
            if (job.get("cancel_requested") or job.get("status") in {"cancelled", "cancelling"}) and event_type not in {"cancel_requested", "cancelled", "stale", "stale_lock"}:
                return
            job.setdefault("events", []).append(event)
            job["events"] = app._bounded_job_events(job["events"])
            progress = job.get("progress") if isinstance(job.get("progress"), dict) else None
            if progress is not None and str(progress.get("stage") or "") == stage:
                app._apply_item_event_to_job_progress(progress, event)
            snapshot = dict(job)
        if snapshot:
            app._persist_job_snapshot(snapshot)
            app._record_job_event_timing(snapshot, event)

    def _bounded_job_events(self, events: list[dict[str, Any]], limit: int = 1000) -> list[dict[str, Any]]:
        """Keep stage milestones while bounding verbose per-candidate QA history."""
        if len(events) <= limit:
            return events
        milestone_types = {
            "queued",
            "started",
            "complete",
            "failed",
            "cancelled",
            "stage_started",
            "stage_complete",
            "parallel_started",
            "parallel_complete",
            "runtime_prewarm_started",
            "runtime_status",
            "quality_retry",
            "item_retry_scheduled",
            "item_failed",
            "profile_started",
            "profile_complete",
            "profile_failed",
        }
        recent_start = max(0, len(events) - 800)
        selected = [
            event
            for index, event in enumerate(events)
            if index >= recent_start or str(event.get("type") or "") in milestone_types
        ]
        if len(selected) > limit:
            milestones = [
                event
                for event in selected
                if str(event.get("type") or "") in milestone_types
            ]
            recent_budget = max(0, limit - len(milestones))
            recent_details = [
                event
                for event in selected
                if str(event.get("type") or "") not in milestone_types
            ]
            selected = (
                [*milestones, *recent_details[-recent_budget:]]
                if recent_budget
                else milestones[-limit:]
            )
            selected.sort(key=lambda event: float(event.get("created_at") or 0))
        return selected

    def _initialize_job_item_progress(self,
        job_id: str,
        *,
        stage: str,
        label: str,
        total: int,
    ) -> None:
        app = self.application
        snapshot: dict[str, Any] | None = None
        with app.JOBS_LOCK:
            job = app.JOBS.get(job_id)
            if not job:
                return
            job["progress"] = {
                "stage": stage,
                "label": label,
                "phase": "preparing",
                "total": max(0, int(total)),
                "completed": 0,
                "failed": 0,
                "skipped": 0,
                "processed": 0,
                "queued": max(0, int(total)),
                "active": [],
                "completed_ids": [],
                "failed_ids": [],
                "skipped_ids": [],
                "percent": 0,
                "message": f"准备生成 {max(0, int(total))} 个{label}",
                "updated_at": time.time(),
            }
            snapshot = dict(job)
        if snapshot:
            app._persist_job_snapshot(snapshot)

    def _initialize_job_phase_progress(self,
        job_id: str | None,
        *,
        stage: str,
        label: str,
        message: str,
    ) -> None:
        app = self.application
        if not job_id:
            return
        snapshot: dict[str, Any] | None = None
        with app.JOBS_LOCK:
            job = app.JOBS.get(job_id)
            if not job:
                return
            job["progress"] = {
                "stage": stage,
                "label": label,
                "phase": "preparing",
                "total": 100,
                "processed": 0,
                "queued": 100,
                "active": [],
                "percent": 0,
                "message": message,
                "updated_at": time.time(),
            }
            snapshot = dict(job)
        if snapshot:
            app._persist_job_snapshot(snapshot)

    def _update_job_phase_progress(self,
        job_id: str | None,
        *,
        stage: str,
        phase: str,
        percent: int | float,
        message: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        app = self.application
        bounded_percent = max(0, min(100, round(float(percent))))
        app._append_job_event(
            job_id,
            "phase_progress",
            message,
            stage=stage,
            metadata={
                **(metadata or {}),
                "phase": phase,
                "percent": bounded_percent,
            },
        )

    def _apply_item_event_to_job_progress(self, progress: dict[str, Any], event: dict[str, Any]) -> None:
        event_type = str(event.get("type") or "")
        metadata = event.get("metadata") if isinstance(event.get("metadata"), dict) else {}
        if event_type == "phase_progress" and metadata.get("percent") is not None:
            percent = max(0, min(100, round(float(metadata.get("percent") or 0))))
            progress["phase"] = str(metadata.get("phase") or progress.get("phase") or "running")
            progress["total"] = 100
            progress["processed"] = percent
            progress["queued"] = max(0, 100 - percent)
            progress["percent"] = percent
            progress["message"] = str(event.get("message") or progress.get("message") or "")
            progress["updated_at"] = event.get("created_at") or time.time()
            return
        item_id = str(metadata.get("id") or metadata.get("shot_id") or "").strip()
        active = [item for item in progress.get("active", []) if isinstance(item, dict)]
        if event_type in {"item_started", "provider_started"} and item_id:
            active = [item for item in active if str(item.get("id") or "") != item_id]
            active.append(
                {
                    "id": item_id,
                    "name": str(metadata.get("name") or metadata.get("shot_title") or item_id),
                    "index": metadata.get("index"),
                    "started_at": event.get("created_at"),
                }
            )
            progress["phase"] = "generating"
        elif event_type in {"item_complete", "item_failed", "item_skipped"} and item_id:
            active = [item for item in active if str(item.get("id") or "") != item_id]
            bucket = {
                "item_complete": "completed_ids",
                "item_failed": "failed_ids",
                "item_skipped": "skipped_ids",
            }[event_type]
            values = [str(value) for value in progress.get(bucket, []) if str(value)]
            if item_id not in values:
                values.append(item_id)
            progress[bucket] = values
        elif event_type == "runtime_status":
            progress["phase"] = "runtime"

        completed_ids = set(str(value) for value in progress.get("completed_ids", []) if str(value))
        failed_ids = set(str(value) for value in progress.get("failed_ids", []) if str(value))
        skipped_ids = set(str(value) for value in progress.get("skipped_ids", []) if str(value))
        processed_ids = completed_ids | failed_ids | skipped_ids
        total = max(0, int(progress.get("total") or 0))
        progress["active"] = active
        progress["completed"] = len(completed_ids)
        progress["failed"] = len(failed_ids)
        progress["skipped"] = len(skipped_ids)
        progress["processed"] = len(processed_ids)
        progress["queued"] = max(0, total - len(processed_ids) - len(active))
        progress["percent"] = round(len(processed_ids) * 100 / total) if total else 0
        progress["message"] = str(event.get("message") or progress.get("message") or "")
        progress["updated_at"] = event.get("created_at") or time.time()

    def _record_job_event_timing(self, job: dict[str, Any], event: dict[str, Any]) -> None:
        app = self.application
        event_type = str(event.get("type") or "")
        start_types = {
            "stage_complete": ("stage_started",),
            "item_complete": ("item_started",),
            "provider_complete": ("provider_started",),
            "provider_failed": ("provider_started",),
            "quality_pass": ("local_evaluation_started",),
            "quality_failed": ("local_evaluation_started", "item_started"),
            "semantic_evaluation_complete": ("semantic_evaluation_started",),
        }
        if event_type not in start_types:
            return
        run_id = str(job.get("run_id") or "").strip()
        if not run_id:
            return
        events = [item for item in job.get("events", []) if isinstance(item, dict)]
        event_stage = str(event.get("stage") or "")
        event_id = app._job_event_item_id(event)
        event_metadata = event.get("metadata") if isinstance(event.get("metadata"), dict) else {}
        event_attempt = event_metadata.get("attempt")
        started_at = None
        matched_start_type = ""
        for start_type in start_types[event_type]:
            for previous in reversed(events[:-1]):
                if previous.get("type") != start_type:
                    continue
                if str(previous.get("stage") or "") != event_stage:
                    continue
                if event_id and app._job_event_item_id(previous) != event_id:
                    continue
                previous_metadata = previous.get("metadata") if isinstance(previous.get("metadata"), dict) else {}
                if event_attempt is not None and previous_metadata.get("attempt") not in {None, event_attempt}:
                    continue
                started_at = app._float_or_none(previous.get("created_at"))
                matched_start_type = start_type
                break
            if started_at is not None:
                break
        finished_at = app._float_or_none(event.get("created_at")) or time.time()
        if started_at is None:
            return
        timing = {
            "job_id": job.get("job_id"),
            "kind": f"event:{event_type}",
            "stage": event_stage,
            "status": "failed" if event_type in {"quality_failed", "provider_failed"} else "complete",
            "created_at": started_at,
            "started_at": started_at,
            "finished_at": finished_at,
            "duration_ms": max(0, int((finished_at - started_at) * 1000)),
            "item_id": event_id,
            "message": event.get("message"),
            "attempt": event_attempt,
            "activity": (
                "provider" if matched_start_type == "provider_started"
                else "quality" if matched_start_type in {"local_evaluation_started", "semantic_evaluation_started"}
                else "envelope"
            ),
        }
        if event_type in {"quality_failed", "provider_failed"}:
            timing["error"] = event.get("message")
        app._append_run_timing(run_id, timing)

    def _job_event_item_id(self, event: dict[str, Any]) -> str:
        metadata = event.get("metadata") if isinstance(event.get("metadata"), dict) else {}
        return str(metadata.get("id") or metadata.get("shot_id") or "")

    def _job_timeout_seconds(self, kind: str, run_id: str = "") -> int:
        # Provider calls have their own request timeouts and retries. A wall-clock
        # deadline on the enclosing job incorrectly kills healthy long-form runs.
        return 0

    def _job_store_dir(self, run_id: str) -> Path:
        app = self.application
        return app.ensure_dir(app._run_dir(run_id) / "jobs")

    def _job_store_path(self, run_id: str, job_id: str) -> Path:
        app = self.application
        return app._job_store_dir(run_id) / f"{app._clean_run_id(job_id)}.json"

    def _persist_job_snapshot(self, job: dict[str, Any]) -> None:
        app = self.application
        run_id = str(job.get("run_id") or "").strip()
        job_id = str(job.get("job_id") or "").strip()
        if not run_id or not job_id:
            return
        with contextlib.suppress(Exception):
            app.write_json(
                app._job_store_path(run_id, job_id),
                app._public_job_payload(job, log_limit=1000, event_limit=1000, result_mode="summary"),
            )

    def _load_persisted_job(self, job_id: str) -> dict[str, Any] | None:
        app = self.application
        clean = app._clean_run_id(job_id)
        jobs_root = app.ROOT / "outputs"
        if not jobs_root.exists():
            return None
        for path in jobs_root.glob(f"*/jobs/{clean}.json"):
            with contextlib.suppress(Exception):
                data = app.read_json(path)
                if isinstance(data, dict) and str(data.get("job_id") or "") == clean:
                    return data
        return None

    def _load_persisted_jobs(self, limit: int = 200) -> list[dict[str, Any]]:
        app = self.application
        jobs_root = app.ROOT / "outputs"
        if not jobs_root.exists():
            return []
        paths = sorted(jobs_root.glob("*/jobs/*.json"), key=lambda path: path.stat().st_mtime, reverse=True)[:limit]
        jobs: list[dict[str, Any]] = []
        for path in paths:
            with contextlib.suppress(Exception):
                data = app.read_json(path)
                if isinstance(data, dict):
                    jobs.append(data)
        return jobs

    def _public_job_payload(self,
        job: dict[str, Any],
        *,
        log_limit: int = 500,
        event_limit: int = 200,
        result_mode: str = "full",
    ) -> dict[str, Any]:
        app = self.application
        payload = dict(job)
        if isinstance(payload.get("error_detail"), dict) and payload["error_detail"]:
            payload["error_detail"] = app._public_error_detail(payload["error_detail"])
        payload["log"] = list(payload.get("log") or [])[-log_limit:] if log_limit > 0 else []
        payload["events"] = list(payload.get("events") or [])[-event_limit:] if event_limit > 0 else []
        if result_mode == "summary":
            payload["result"] = app._public_job_result_summary(payload.get("result"))
        return payload

    def _public_job_result_summary(self, result: Any) -> Any:
        if not isinstance(result, dict):
            return result
        summary: dict[str, Any] = {}
        for key in (
            "stage",
            "planning_draft",
            "summary",
            "asset",
            "clip",
            "final_video",
            "runs",
            "run_id",
            "source_run_id",
            "title",
            "project",
        ):
            if key in result:
                summary[key] = result.get(key)
        run = result.get("run")
        if isinstance(run, dict) and run.get("partial"):
            summary["run"] = run
        elif isinstance(run, dict):
            summary["run"] = {
                "run_id": run.get("run_id"),
                "exists": run.get("exists"),
                "final_video": run.get("final_video"),
                "artifact_checklist": run.get("artifact_checklist"),
                "api_usage": run.get("api_usage"),
                "api_usage_call_count": run.get("api_usage_call_count"),
            }
        manifest = result.get("manifest")
        if isinstance(manifest, dict):
            summary["manifest"] = {
                "run_id": manifest.get("run_id"),
                "final_video": manifest.get("final_video"),
                "api_usage": manifest.get("api_usage"),
                "api_usage_path": manifest.get("api_usage_path"),
            }
        return summary or None
