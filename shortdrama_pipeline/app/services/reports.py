"""Project traces, image-attempt pages, usage summaries, and stage timing records."""
from __future__ import annotations

import contextlib
import filecmp
import html
import json
import re
import time
from pathlib import Path
from typing import Any


def profile_chart_media(app: Any, run_dir: Path) -> dict[str, Any]:
    reports = run_dir / "reports"
    records = {}
    for key, filename in (
        ("profile_gantt", "profile_gantt.svg"),
        ("profile_gantt_png", "profile_gantt.png"),
        ("profile_gantt_en", "profile_gantt.en.svg"),
        ("profile_gantt_png_en", "profile_gantt.en.png"),
    ):
        path = reports / filename
        if path.is_file():
            with contextlib.suppress(FileNotFoundError):
                records[key] = app._media_record(path, key)
    return records


class ReportService:
    def __init__(self, application: Any) -> None:
        self.application = application

    def _run_trace_payload(self, run_id: str) -> dict[str, Any]:
        app = self.application
        run_id = app._clean_run_id(run_id)
        run_dir = app._run_dir(run_id)
        if not run_id or not run_dir.exists():
            return {
                "schema_version": 1,
                "generated_at": time.time(),
                "run_id": run_id,
                "exists": False,
                "error": "run not found",
            }

        run_payload = app._run_payload(run_id)
        usage = app._read_json_file(run_dir / "usage.json") or {}
        timings = app._read_json_file(run_dir / "timings.json") or {"events": []}
        evaluations = app._read_json_file(run_dir / "evaluations.json") or {"evaluations": []}
        image_attempts = app._run_trace_image_attempts(run_dir)
        jobs = app._run_trace_jobs(run_dir)
        agent = app._run_trace_agent_records(run_id)
        trace = {
            "schema_version": 1,
            "generated_at": time.time(),
            "run_id": run_id,
            "run_dir": str(run_dir.relative_to(app.ROOT)),
            "summary": app._run_trace_summary(run_payload, jobs, usage, timings, evaluations, agent, image_attempts),
            "current_state": run_payload,
            "records": {
                "manifest": app._read_json_file(run_dir / "manifest.json"),
                "plan": app._read_json_file(run_dir / "plan.json"),
                "artifact_checklist": app._read_json_file(run_dir / "artifacts" / "checklist.json"),
                "pipeline_contract": app._read_json_file(run_dir / "artifacts" / "pipeline_contract.json"),
                "tool_contracts": app._read_json_file(run_dir / "artifacts" / "tool_contracts.json"),
                "decision_log": app._read_json_file(run_dir / "artifacts" / "decision_log.json"),
                "usage": usage,
                "timings": timings,
                "evaluations": evaluations,
                "image_attempts": image_attempts,
                "jobs": jobs,
                "agent": agent,
            },
            "source_files": app._run_trace_source_files(run_dir, agent),
        }
        trace = app._redact_trace_value(trace)
        app.write_json(run_dir / "run_trace.json", trace)
        return trace

    def _run_image_attempts_payload(self, run_id: str, *, stage: str = "", item_id: str = "") -> dict[str, Any]:
        app = self.application
        run_id = app._clean_run_id(run_id)
        run_dir = app._run_dir(run_id)
        if not run_id or not run_dir.exists():
            return {
                "run_id": run_id,
                "exists": False,
                "attempts": [],
                "groups": [],
                "summary": {"attempt_count": 0, "group_count": 0, "retry_group_count": 0},
            }
        if stage or item_id:
            if stage not in {"subject", "prop", "scene", "storyboard", "cover"}:
                raise ValueError("invalid image attempt stage")
            if not item_id or app._clean_run_id(item_id) != item_id:
                raise ValueError("invalid image attempt id")
            attempts = app._run_trace_image_attempts(run_dir, stage=stage, item_id=item_id)
        else:
            attempts = app._run_trace_image_attempts(run_dir)
        attempts = app._redact_trace_value(attempts)
        groups = app._image_attempt_groups(attempts)
        plan = None
        if any(group.get("stage") == "storyboard" for group in groups):
            with contextlib.suppress(OSError, TypeError, ValueError):
                plan = app.StoryPlan.from_dict(app.read_json(run_dir / "plan.json"))
        for group in groups:
            group_stage, group_id = group["stage"], group["id"]
            current_path = run_dir / "image_attempts" / group_stage / group_id / "current_version.json"
            current_attempt = 0
            if current_path.is_file():
                with contextlib.suppress(Exception):
                    current_attempt = int(app.read_json(current_path).get("attempt") or 0)
            if current_attempt > 0:
                current_candidate = next(
                    (
                        candidate
                        for candidate in group.get("attempts", [])
                        if isinstance(candidate, dict) and int(candidate.get("attempt") or 0) == current_attempt
                    ),
                    None,
                )
                matches_current_asset = False
                if current_candidate:
                    with contextlib.suppress(Exception):
                        source = app._resolve_attempt_path(run_dir, current_candidate.get("image_path"))
                        destination = app._current_image_attempt_path(
                            run_dir, plan, group_stage, group_id, current_candidate.get("final_output_path")
                        )
                        matches_current_asset = source.is_file() and destination.is_file() and filecmp.cmp(source, destination, shallow=False)
                if not matches_current_asset:
                    current_attempt = 0
            if current_attempt <= 0:
                for candidate in reversed(group.get("attempts", [])):
                    if not isinstance(candidate, dict) or not candidate.get("image_path") or not candidate.get("final_output_path"):
                        continue
                    with contextlib.suppress(Exception):
                        source = app._resolve_attempt_path(run_dir, candidate.get("image_path"))
                        destination = app._current_image_attempt_path(
                            run_dir, plan, group_stage, group_id, candidate.get("final_output_path")
                        )
                        if source.is_file() and destination.is_file() and filecmp.cmp(source, destination, shallow=False):
                            current_attempt = int(candidate.get("attempt") or 0)
                            app.write_json(
                                current_path,
                                {
                                    "attempt": current_attempt,
                                    "stage": group.get("stage") or "",
                                    "id": group.get("id") or "",
                                    "accepted_at": time.time(),
                                    "inferred": True,
                                },
                            )
                            break
            for attempt in group.get("attempts", []):
                if isinstance(attempt, dict):
                    attempt["is_current"] = int(attempt.get("attempt") or 0) == current_attempt and current_attempt > 0
        return {
            "run_id": run_id,
            "exists": True,
            "attempts": attempts,
            "groups": groups,
            "summary": {
                "attempt_count": len(attempts),
                "group_count": len(groups),
                "retry_group_count": sum(1 for group in groups if int(group.get("attempt_count") or 0) > 1),
                "failed_attempt_count": sum(1 for item in attempts if app._attempt_evaluation_status(item) == "fail"),
                "passed_attempt_count": sum(1 for item in attempts if app._attempt_evaluation_status(item) == "pass"),
            },
        }

    def _run_image_attempts_html(self, run_id: str) -> str:
        app = self.application
        payload = app._run_image_attempts_payload(run_id)
        run_id = str(payload.get("run_id") or "")
        summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
        groups = payload.get("groups") if isinstance(payload.get("groups"), list) else []
        title = f"Image Attempts · {run_id or 'unknown run'}"
        rows = "\n".join(app._image_attempt_group_html(group) for group in groups if isinstance(group, dict))
        if not rows:
            rows = '<section class="empty">No image attempts saved for this run yet.</section>'
        json_url = f"/api/runs/{html.escape(run_id, quote=True)}/image-attempts"
        trace_url = f"/api/runs/{html.escape(run_id, quote=True)}/trace"
        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #111318;
      --panel: #191d24;
      --line: #303642;
      --text: #edf1f7;
      --muted: #a5adbb;
      --bad: #ff8a7a;
      --good: #7fe0a0;
      --accent: #8fc7ff;
    }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font: 13px/1.45 ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    header {{
      position: sticky;
      top: 0;
      z-index: 5;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      padding: 14px 18px;
      border-bottom: 1px solid var(--line);
      background: color-mix(in srgb, var(--bg) 92%, transparent);
      backdrop-filter: blur(10px);
    }}
    h1 {{ margin: 0; font-size: 16px; }}
    .meta {{ color: var(--muted); font-size: 12px; }}
    .links {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    a {{ color: var(--accent); text-decoration: none; }}
    .button {{
      padding: 5px 8px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #1d2430;
      font-weight: 700;
    }}
    main {{ padding: 16px; display: grid; gap: 14px; }}
    .group {{
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
      overflow: hidden;
    }}
    .group-head {{
      display: flex;
      justify-content: space-between;
      gap: 10px;
      padding: 10px 12px;
      border-bottom: 1px solid var(--line);
    }}
    .group-title {{ font-weight: 800; }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
      gap: 10px;
      padding: 10px;
    }}
    .card {{
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #141820;
      overflow: hidden;
    }}
    .card.pass {{ border-color: color-mix(in srgb, var(--good) 45%, var(--line)); }}
    .card.fail {{ border-color: color-mix(in srgb, var(--bad) 55%, var(--line)); }}
    .thumb {{
      display: block;
      width: 100%;
      aspect-ratio: 16 / 9;
      object-fit: contain;
      background: #080a0f;
      border-bottom: 1px solid var(--line);
    }}
    .card-body {{ padding: 8px; display: grid; gap: 6px; }}
    .status {{ display: flex; justify-content: space-between; gap: 8px; font-weight: 800; }}
    .status .pass {{ color: var(--good); }}
    .status .fail {{ color: var(--bad); }}
    .detail {{ color: var(--muted); font-size: 12px; overflow-wrap: anywhere; }}
    .card-links {{ display: flex; flex-wrap: wrap; gap: 8px; font-size: 12px; }}
    .empty {{ padding: 24px; border: 1px solid var(--line); border-radius: 8px; color: var(--muted); }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>{html.escape(title)}</h1>
      <div class="meta">
        attempts {html.escape(str(summary.get("attempt_count", 0)))} ·
        groups {html.escape(str(summary.get("group_count", 0)))} ·
        retries {html.escape(str(summary.get("retry_group_count", 0)))} ·
        failed {html.escape(str(summary.get("failed_attempt_count", 0)))} ·
        passed {html.escape(str(summary.get("passed_attempt_count", 0)))}
      </div>
    </div>
    <nav class="links">
      <a class="button" href="{json_url}">JSON</a>
      <a class="button" href="{trace_url}">Trace</a>
    </nav>
  </header>
  <main>
    {rows}
  </main>
</body>
</html>"""

    def _image_attempt_group_html(self, group: dict[str, Any]) -> str:
        app = self.application
        stage = str(group.get("stage") or "")
        item_id = str(group.get("id") or "")
        name = str(group.get("name") or "")
        attempts = group.get("attempts") if isinstance(group.get("attempts"), list) else []
        cards = "\n".join(app._image_attempt_card_html(item) for item in attempts if isinstance(item, dict))
        latest = str(group.get("latest_status") or "pending")
        latest_score = group.get("latest_score")
        latest_reason = str(group.get("latest_reason") or "")
        score_text = ""
        with contextlib.suppress(TypeError, ValueError):
            if latest_score is not None:
                score_text = f" · score {float(latest_score):.2f}"
        return f"""
    <section class="group">
      <div class="group-head">
        <div>
          <div class="group-title">{html.escape(stage)} / {html.escape(item_id)}{f" · {html.escape(name)}" if name else ""}</div>
          <div class="meta">attempts {html.escape(str(group.get("attempt_count") or len(attempts)))} · latest {html.escape(latest)}{html.escape(score_text)}</div>
        </div>
        <div class="meta">{html.escape(app._clip_text(latest_reason, 160))}</div>
      </div>
      <div class="cards">{cards}</div>
    </section>
    """

    def _image_attempt_card_html(self, item: dict[str, Any]) -> str:
        app = self.application
        status = str(item.get("status") or "pending")
        score = item.get("score")
        score_text = ""
        with contextlib.suppress(TypeError, ValueError):
            if score is not None:
                score_text = f"score {float(score):.2f}"
        image_url = str(item.get("image_url") or "")
        prompt_url = str(item.get("prompt_url") or "")
        meta_url = str(item.get("meta_url") or "")
        reason = app._clip_text(str(item.get("reason") or ""), 260)
        issues = item.get("issues") if isinstance(item.get("issues"), list) else []
        repair = app._clip_text(str(item.get("repair_instruction") or ""), 260)
        issue_text = app._clip_text("; ".join(str(value) for value in issues if str(value).strip()), 260)
        return f"""
    <article class="card {html.escape(status)}">
      <a href="{html.escape(image_url, quote=True)}" target="_blank" rel="noopener noreferrer">
        <img class="thumb" src="{html.escape(image_url, quote=True)}" alt="attempt {html.escape(str(item.get("attempt") or ""))}">
      </a>
      <div class="card-body">
        <div class="status">
          <span>attempt {html.escape(str(item.get("attempt") or ""))}{' · retry' if item.get("retry_attempt") else ''}</span>
          <span class="{html.escape(status)}">{html.escape(status)}{f" · {html.escape(score_text)}" if score_text else ""}</span>
        </div>
        {f'<div class="detail">reason: {html.escape(reason)}</div>' if reason else ''}
        {f'<div class="detail">issues: {html.escape(issue_text)}</div>' if issue_text else ''}
        {f'<div class="detail">repair: {html.escape(repair)}</div>' if repair else ''}
        <div class="card-links">
          {f'<a href="{html.escape(image_url, quote=True)}" target="_blank" rel="noopener noreferrer">image</a>' if image_url else ''}
          {f'<a href="{html.escape(prompt_url, quote=True)}" target="_blank" rel="noopener noreferrer">prompt</a>' if prompt_url else ''}
          {f'<a href="{html.escape(meta_url, quote=True)}" target="_blank" rel="noopener noreferrer">meta</a>' if meta_url else ''}
        </div>
      </div>
    </article>
    """

    def _image_attempt_groups(self, attempts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        app = self.application
        groups: dict[str, dict[str, Any]] = {}
        for item in attempts:
            stage = str(item.get("stage") or item.get("kind") or "")
            item_id = str(item.get("id") or "")
            key = f"{stage}||{item_id}"
            group = groups.setdefault(
                key,
                {
                    "stage": stage,
                    "id": item_id,
                    "name": item.get("name") or "",
                    "attempt_count": 0,
                    "attempts": [],
                    "latest_status": "",
                    "latest_score": None,
                    "latest_reason": "",
                    "latest_image_url": "",
                },
            )
            compact = app._image_attempt_compact(item)
            group["attempts"].append(compact)
            group["attempt_count"] = len(group["attempts"])
            group["latest_status"] = compact.get("status") or ""
            group["latest_score"] = compact.get("score")
            group["latest_reason"] = compact.get("reason") or ""
            group["latest_image_url"] = compact.get("image_url") or ""
        return sorted(groups.values(), key=lambda group: (str(group.get("stage") or ""), str(group.get("id") or "")))

    def _image_attempt_compact(self, item: dict[str, Any]) -> dict[str, Any]:
        evaluation = item.get("evaluation") if isinstance(item.get("evaluation"), dict) else {}
        semantic = evaluation.get("semantic") if isinstance(evaluation.get("semantic"), dict) else {}
        return {
            "attempt": item.get("attempt"),
            "generation_attempt": item.get("generation_attempt"),
            "retry_attempt": item.get("retry_attempt"),
            "created_at": item.get("created_at"),
            "aspect_ratio": item.get("aspect_ratio"),
            "reference_count": len(item.get("reference_manifest") or []) if isinstance(item.get("reference_manifest"), list) else 0,
            "image_url": item.get("image_url"),
            "image_path": item.get("image_path"),
            "final_output_path": item.get("final_output_path"),
            "prompt_path": item.get("prompt_path"),
            "prompt_url": f"/media/{item.get('prompt_path')}" if item.get("prompt_path") else "",
            "meta_path": item.get("meta_path"),
            "meta_url": f"/media/{item.get('meta_path')}" if item.get("meta_path") else "",
            "status": evaluation.get("status") or "",
            "score": semantic.get("score"),
            "reason": semantic.get("reason") or "",
            "issues": evaluation.get("issues") or [],
            "warnings": evaluation.get("warnings") or [],
            "repair_instruction": semantic.get("repair_instruction") or "",
        }

    def _attempt_evaluation_status(self, item: dict[str, Any]) -> str:
        evaluation = item.get("evaluation") if isinstance(item.get("evaluation"), dict) else {}
        return str(evaluation.get("status") or "")

    def _run_trace_summary(self,
        run_payload: dict[str, Any],
        jobs: list[dict[str, Any]],
        usage: dict[str, Any],
        timings: dict[str, Any],
        evaluations: dict[str, Any],
        agent: dict[str, Any],
        image_attempts: list[dict[str, Any]],
    ) -> dict[str, Any]:
        app = self.application
        plan = run_payload.get("plan") if isinstance(run_payload.get("plan"), dict) else {}
        manifest = run_payload.get("manifest") if isinstance(run_payload.get("manifest"), dict) else {}
        assets = run_payload.get("assets") if isinstance(run_payload.get("assets"), dict) else {}
        eval_rows = evaluations.get("evaluations") if isinstance(evaluations, dict) else []
        failed_evals = [row for row in eval_rows if isinstance(row, dict) and str(row.get("status") or "") == "fail"] if isinstance(eval_rows, list) else []
        usage_summary = usage.get("summary") if isinstance(usage, dict) and isinstance(usage.get("summary"), dict) else run_payload.get("api_usage", {})
        timing_rows = timings.get("events") if isinstance(timings, dict) and isinstance(timings.get("events"), list) else []
        return {
            "title": plan.get("title") or manifest.get("title") or "",
            "request": plan.get("request") or manifest.get("request") or "",
            "has_plan": bool(run_payload.get("plan")),
            "final_video": run_payload.get("final_video"),
            "asset_counts": {
                "subjects": len(assets.get("subjects") or []),
                "props": len(assets.get("props") or []),
                "scenes": len(assets.get("scenes") or []),
                "storyboards": len(assets.get("storyboards") or []),
                "clips": len(run_payload.get("clips") or []),
            },
            "job_counts": app._run_trace_job_counts(jobs),
            "api_usage": usage_summary,
            "timing_event_count": len(timing_rows) if isinstance(timing_rows, list) else 0,
            "evaluation_summary": evaluations.get("summary", {}) if isinstance(evaluations, dict) else {},
            "failed_evaluation_count": len(failed_evals),
            "failed_evaluations": [app._run_trace_failed_eval_summary(row) for row in failed_evals[-50:]],
            "image_attempt_count": len(image_attempts),
            "agent_session_count": len(agent.get("sessions") or []),
            "agent_turn_count": len(agent.get("turns") or []),
        }

    def _run_trace_job_counts(self, jobs: list[dict[str, Any]]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for job in jobs:
            status = str(job.get("status") or "unknown")
            counts[status] = counts.get(status, 0) + 1
        counts["total"] = len(jobs)
        return counts

    def _run_trace_failed_eval_summary(self, row: dict[str, Any]) -> dict[str, Any]:
        semantic = row.get("semantic") if isinstance(row.get("semantic"), dict) else {}
        return {
            "stage": row.get("stage") or row.get("kind"),
            "id": row.get("id") or "",
            "name": row.get("name") or "",
            "attempt": row.get("attempt"),
            "created_at": row.get("created_at"),
            "score": semantic.get("score"),
            "reason": semantic.get("reason") or "",
            "issues": row.get("issues") or [],
            "warnings": row.get("warnings") or [],
            "repair_instruction": semantic.get("repair_instruction") or "",
            "reference_consistency": semantic.get("reference_consistency") if isinstance(semantic.get("reference_consistency"), dict) else {},
        }

    def _read_json_file(self, path: Path) -> Any:
        app = self.application
        if not path.exists():
            return None
        with contextlib.suppress(Exception):
            return app.read_json(path)
        return None

    def _read_jsonl_file(self, path: Path, *, limit: int = 2000) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with contextlib.suppress(Exception):
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    value = json.loads(line)
                    if isinstance(value, dict):
                        rows.append(value)
        return rows[-limit:]

    def _run_trace_jobs(self, run_dir: Path) -> list[dict[str, Any]]:
        app = self.application
        jobs_dir = run_dir / "jobs"
        jobs: list[dict[str, Any]] = []
        if jobs_dir.exists():
            for path in sorted(jobs_dir.glob("*.json"), key=lambda item: item.stat().st_mtime):
                payload = app._read_json_file(path)
                if isinstance(payload, dict):
                    jobs.append(payload)
        return jobs

    def _run_trace_image_attempts(self, run_dir: Path, *, stage: str = "", item_id: str = "") -> list[dict[str, Any]]:
        app = self.application
        attempts_dir = run_dir / "image_attempts"
        attempts: list[dict[str, Any]] = []
        if not attempts_dir.exists():
            return attempts
        if stage:
            directory = (attempts_dir / stage / item_id).resolve()
            if not directory.is_relative_to(attempts_dir.resolve()):
                return attempts
            paths = directory.glob("attempt_*.json")
        else:
            paths = attempts_dir.glob("*/*/attempt_*.json")
        for path in sorted(paths, key=lambda item: item.stat().st_mtime):
            payload = app._read_json_file(path)
            if isinstance(payload, dict):
                attempts.append(payload)
        return attempts

    def _run_trace_agent_records(self, run_id: str) -> dict[str, Any]:
        app = self.application
        with app.AGENT_LOCK:
            sessions = [dict(session) for session in app.AGENT_SESSIONS.values() if app._agent_session_matches_run(session, run_id)]
        public_sessions = [app._public_agent_session(session, include_messages=True) for session in sessions]
        turns: list[dict[str, Any]] = []
        turn_details: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        for session in sessions:
            session_id = str(session.get("session_id") or "")
            if not session_id:
                continue
            session_dir = app.AGENT_STATE_DIR / (app._clean_agent_session_id(session_id) or "unknown")
            turns.extend(app._filter_agent_jsonl_by_run(app._read_jsonl_file(session_dir / "turns.jsonl"), run_id))
            turn_details.extend(app._filter_agent_jsonl_by_run(app._read_jsonl_file(session_dir / "turn_details.jsonl"), run_id))
            tool_calls.extend(app._filter_agent_jsonl_by_run(app._read_jsonl_file(session_dir / "tool_calls.jsonl"), run_id))
        return {
            "sessions": public_sessions,
            "turns": turns[-1000:],
            "turn_details": turn_details[-500:],
            "tool_calls": tool_calls[-1000:],
        }

    def _agent_session_matches_run(self, session: dict[str, Any], run_id: str) -> bool:
        if str(session.get("run_id") or "") == run_id:
            return True
        for record in session.get("turn_records") or []:
            if isinstance(record, dict) and str(record.get("run_id") or "") == run_id:
                return True
        for message in session.get("messages") or []:
            if isinstance(message, dict) and run_id and run_id in str(message.get("content") or ""):
                return True
        return False

    def _filter_agent_jsonl_by_run(self, rows: list[dict[str, Any]], run_id: str) -> list[dict[str, Any]]:
        filtered = []
        for row in rows:
            if str(row.get("run_id") or "") == run_id:
                filtered.append(row)
                continue
            text = json.dumps(row, ensure_ascii=False, default=str)
            if run_id and run_id in text:
                filtered.append(row)
        return filtered

    def _run_trace_source_files(self, run_dir: Path, agent: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        files: list[dict[str, Any]] = []
        candidates = [
            run_dir / "manifest.json",
            run_dir / "plan.json",
            run_dir / "plan.md",
            run_dir / "usage.json",
            run_dir / "timings.json",
            run_dir / "evaluations.json",
            run_dir / "artifacts" / "checklist.json",
        ]
        jobs_dir = run_dir / "jobs"
        if jobs_dir.exists():
            candidates.extend(sorted(jobs_dir.glob("*.json")))
        attempts_dir = run_dir / "image_attempts"
        if attempts_dir.exists():
            candidates.extend(sorted(path for path in attempts_dir.glob("*/*/*") if path.is_file()))
        for path in candidates:
            info = app._trace_file_info(path)
            if info:
                files.append(info)
        agent_files: list[dict[str, Any]] = []
        for session in agent.get("sessions") or []:
            session_id = str(session.get("session_id") or "")
            if not session_id:
                continue
            session_dir = app.AGENT_STATE_DIR / (app._clean_agent_session_id(session_id) or "unknown")
            for name in ("turns.jsonl", "turn_details.jsonl", "tool_calls.jsonl"):
                info = app._trace_file_info(session_dir / name)
                if info:
                    agent_files.append(info)
        return {
            "run_files": files,
            "agent_files": agent_files,
            "trace_file": str((run_dir / "run_trace.json").relative_to(app.ROOT)),
        }

    def _trace_file_info(self, path: Path) -> dict[str, Any] | None:
        app = self.application
        if not path.exists() or not path.is_file():
            return None
        stat = path.stat()
        return {
            "path": str(path.relative_to(app.ROOT)),
            "bytes": stat.st_size,
            "mtime": stat.st_mtime,
        }

    def _redact_trace_value(self, value: Any) -> Any:
        app = self.application
        if isinstance(value, dict):
            cleaned: dict[str, Any] = {}
            for key, item in value.items():
                key_text = str(key)
                if app._trace_key_is_secret(key_text):
                    cleaned[key_text] = "[redacted]" if item else item
                else:
                    cleaned[key_text] = app._redact_trace_value(item)
            return cleaned
        if isinstance(value, list):
            return [app._redact_trace_value(item) for item in value]
        if isinstance(value, str):
            return app._redact_secret_text(value)
        return value

    def _trace_key_is_secret(self, key: str) -> bool:
        normalized = re.sub(r"[^a-z0-9]+", "_", str(key or "").strip().lower()).strip("_")
        if normalized in {"api_key", "apikey", "authorization", "auth_header", "password", "passwd", "secret", "token", "access_token", "bearer_token"}:
            return True
        return normalized.endswith("_api_key") or normalized.endswith("_secret") or normalized.endswith("_password")

    def _run_usage_payload(self, run_dir: Path) -> dict[str, Any] | None:
        app = self.application
        usage_path = run_dir / "usage.json"
        if not usage_path.exists():
            return None
        with contextlib.suppress(Exception):
            data = app.read_json(usage_path)
            summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
            raw_calls = data.get("calls") if isinstance(data.get("calls"), list) else []
            calls = [app._public_usage_call(call) for call in raw_calls if isinstance(call, dict)]
            return {
                "summary": summary,
                "calls": calls,
                "call_count": len(calls),
            }
        return None

    def _run_timings_payload(self, run_dir: Path) -> dict[str, Any]:
        app = self.application
        timings_path = run_dir / "timings.json"
        if not timings_path.exists():
            return {"events": []}
        with contextlib.suppress(Exception):
            data = app.read_json(timings_path)
            events = data.get("events") if isinstance(data, dict) else []
            if isinstance(events, list):
                return {"events": [app._public_timing_event(event) for event in events if isinstance(event, dict)][-200:]}
        return {"events": []}

    def _public_timing_event(self, event: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key in ("job_id", "kind", "stage", "status", "created_at", "started_at", "finished_at", "duration_ms", "item_id", "attempt", "activity", "message"):
            if key in event:
                result[key] = event.get(key)
        if event.get("error"):
            result["error"] = str(event.get("error"))[:500]
        return result

    def _record_job_timing(self, job: dict[str, Any]) -> None:
        app = self.application
        run_id = str(job.get("run_id") or "").strip()
        if not run_id:
            return
        app._append_run_timing(run_id, app._job_timing_event(job))

    def _append_run_timing(self, run_id: str, event: dict[str, Any]) -> None:
        app = self.application
        with app.RUN_TIMING_LOCK, contextlib.suppress(Exception):
            run_dir = app._run_dir(run_id)
            app.ensure_dir(run_dir)
            timings_path = run_dir / "timings.json"
            data: dict[str, Any] = {"events": []}
            if timings_path.exists():
                loaded = app.read_json(timings_path)
                if isinstance(loaded, dict) and isinstance(loaded.get("events"), list):
                    data = loaded
            events = [event for event in data.get("events", []) if isinstance(event, dict)]
            replaced = False
            event_key = app._timing_event_key(event)
            for index, existing in enumerate(events):
                if app._timing_event_key(existing) == event_key:
                    events[index] = event
                    replaced = True
                    break
            if not replaced:
                events.append(event)
            data["events"] = events[-5000:]
            app.write_json(timings_path, data)

    def _timing_event_key(self, event: dict[str, Any]) -> str:
        return "||".join(
            [
                str(event.get("job_id") or ""),
                str(event.get("kind") or ""),
                str(event.get("stage") or ""),
                str(event.get("item_id") or ""),
                str(event.get("attempt") or ""),
                str(event.get("activity") or ""),
            ]
        )

    def _job_timing_event(self, job: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        started_at = app._float_or_none(job.get("started_at"))
        finished_at = app._float_or_none(job.get("finished_at"))
        event: dict[str, Any] = {
            "job_id": job.get("job_id"),
            "kind": job.get("kind") or "",
            "stage": app._timing_stage_from_kind(str(job.get("kind") or "")),
            "status": job.get("status") or "",
            "created_at": job.get("created_at"),
            "started_at": started_at,
            "finished_at": finished_at,
        }
        if started_at and finished_at:
            event["duration_ms"] = max(0, int((finished_at - started_at) * 1000))
        if job.get("error"):
            event["error"] = job.get("error")
        return event

    def _timing_stage_from_kind(self, kind: str) -> str:
        if kind.startswith("stage:"):
            return kind.split(":", 1)[1]
        if kind == "generate":
            return "full"
        if kind in {"plan", "asset", "clip", "final"}:
            return kind
        return kind or "unknown"

    def _float_or_none(self, value: Any) -> float | None:
        with contextlib.suppress(TypeError, ValueError):
            return float(value)
        return None

    def _public_usage_call(self, call: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        result: dict[str, Any] = {}
        for key in (
            "stage",
            "provider",
            "model",
            "created_at",
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "reasoning_tokens",
            "image_tokens",
            "text_output_tokens",
            "cached_tokens",
            "estimated_cost_usd",
            "latency_ms",
            "attempts",
            "retry_count",
            "timeout_seconds",
            "last_status",
            "last_error_type",
        ):
            if key in call:
                result[key] = call.get(key)
        metadata = call.get("metadata")
        if isinstance(metadata, dict):
            result["metadata"] = {
                key: metadata.get(key)
                for key in ("kind", "id", "name", "shot_id", "shot_title", "line_index")
                if metadata.get(key) not in (None, "")
            }
        latency_ms = app._usage_latency_ms(call)
        if latency_ms is None:
            latency_ms = app._usage_latency_ms(call.get("usage"))
        if latency_ms is not None:
            result["latency_ms"] = latency_ms
        return result

    def _usage_latency_ms(self, usage: Any) -> int | None:
        if not isinstance(usage, dict):
            return None
        if usage.get("latency_ms") is not None:
            with contextlib.suppress(TypeError, ValueError):
                return int(usage.get("latency_ms"))
        checkpoint = usage.get("latency_checkpoint")
        if not isinstance(checkpoint, dict):
            return None
        for key in ("total_duration_ms", "service_ttlt_ms", "engine_ttlt_ms"):
            value = checkpoint.get(key)
            if value is None:
                continue
            with contextlib.suppress(TypeError, ValueError):
                return int(value)
        return None
