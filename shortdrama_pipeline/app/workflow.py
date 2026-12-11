from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable


ProgressCallback = Callable[[dict[str, Any]], None]


class FrontendWorkflowError(RuntimeError):
    """Raised when a job submitted through the frontend workflow fails."""

    def __init__(self, job: dict[str, Any]) -> None:
        self.job = dict(job)
        job_id = str(job.get("job_id") or "unknown")
        status = str(job.get("status") or "failed")
        message = str(job.get("error") or f"frontend job ended with status {status}")
        super().__init__(f"{message} (job_id={job_id}, status={status})")


def wait_for_frontend_job(
    job_id: str,
    *,
    poll_seconds: float = 1.0,
    progress: ProgressCallback | None = None,
    wait_for_profile: bool = False,
) -> dict[str, Any]:
    """Wait for the job, including its timing report when requested."""
    from . import server as web_server

    seen_events = 0
    while True:
        job = web_server._job_payload(job_id)
        events = job.get("events") if isinstance(job.get("events"), list) else []
        if progress is not None:
            for event in events[seen_events:]:
                if isinstance(event, dict):
                    progress({"job_id": job_id, **event})
        seen_events = len(events)
        status = str(job.get("status") or "")
        if status == "complete" and (not wait_for_profile or not job.get("profile_pending")):
            return job
        if status in {"failed", "cancelled"}:
            raise FrontendWorkflowError(job)
        time.sleep(max(0.05, float(poll_seconds)))


def run_frontend_workflow(
    request: str,
    *,
    config: Path,
    output_root: Path | None = None,
    run_id: str | None = None,
    shot_count: int | None = None,
    strict_shot_count: bool = False,
    plan_only: bool = False,
    force_regenerate: bool = False,
    poll_seconds: float = 1.0,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run through the browser's plan/generate job entry points synchronously.

    This intentionally does not call :meth:`ShortDramaPipeline.run`. The web
    entry points add configuration binding, planning lifecycle state, worker
    prewarm, DAG production scheduling, job events, artifact synchronization,
    final assembly, and automatic profile generation.
    """
    from . import server as web_server

    request = str(request or "").strip()
    if not request:
        raise ValueError("request is required")
    config_path = Path(config).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"missing config: {config_path}")
    if shot_count is not None and int(shot_count) < 1:
        raise ValueError("shot_count must be at least 1")

    body: dict[str, Any] = {
        "request": request,
        "config": str(config_path),
        "strict_shot_count": bool(strict_shot_count),
        "delivery_promise_type": "planning_only" if plan_only else "generated_motion",
    }
    if output_root is not None:
        requested_output = Path(output_root).expanduser().resolve()
        frontend_output = (web_server.ROOT / "outputs").resolve()
        if requested_output != frontend_output:
            raise ValueError(
                "custom output roots are not supported by the frontend workflow; "
                f"use {frontend_output}"
            )
    if run_id:
        body["run_id"] = str(run_id)
    if shot_count is not None:
        body["shot_count"] = int(shot_count)

    plan_submission = web_server._start_plan_job(dict(body))
    resolved_run_id = str(plan_submission["run_id"])
    plan_job = wait_for_frontend_job(
        str(plan_submission["job_id"]),
        poll_seconds=poll_seconds,
        progress=progress,
    )
    jobs = {"plan": plan_job}
    draft = (plan_job.get("result") or {}).get("planning_draft")

    if not plan_only and not draft:
        generate_body = dict(body)
        generate_body.pop("request", None)
        generate_body.pop("run_id", None)
        generate_body["force_regenerate"] = bool(force_regenerate)
        generate_submission = web_server._start_generate_job(
            resolved_run_id,
            generate_body,
        )
        jobs["generate"] = wait_for_frontend_job(
            str(generate_submission["job_id"]),
            poll_seconds=poll_seconds,
            progress=progress,
            wait_for_profile=True,
        )

    run = web_server._run_payload(resolved_run_id)
    return {
        "run_id": resolved_run_id,
        "run_dir": str(web_server._run_dir(resolved_run_id)),
        "jobs": jobs,
        "planning_draft": draft,
        "run": run,
        "manifest": run.get("manifest") if isinstance(run.get("manifest"), dict) else {},
    }
