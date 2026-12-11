"""Project listing, copying, plan projections, and generated asset records."""
from __future__ import annotations

import contextlib
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from shortdrama_pipeline.core.io_utils import read_json_with_revision
from shortdrama_pipeline.planning.progress import read_planning_progress

from .intro import intro_keyframe_files
from .media_catalog import current_shot_media
from .reports import profile_chart_media


class ProjectService:
    def __init__(self, application: Any) -> None:
        self.application = application
        self._project_titles: dict[str, str] = {}
        self._title_index_lock = threading.Lock()

    def _optional_run_id(self, value: Any) -> str:
        app = self.application
        raw = str(value or "").strip()
        return app._clean_run_id(raw) if raw else ""

    def _existing_run_id(self, value: Any) -> str:
        app = self.application
        run_id = app._optional_run_id(value)
        if not run_id:
            return ""
        return run_id if (app.ROOT / "outputs" / run_id).is_dir() else ""

    def _existing_run_id_from_agent_message(self, message: str) -> str:
        app = self.application
        text = str(message or "").strip()
        if not text:
            return ""
        candidates: list[str] = []
        exact = text.strip("` \t\r\n")
        if re.fullmatch(r"[A-Za-z0-9_.-]+", exact):
            candidates.append(exact)
        patterns = (
            r"(?i)\brun[_\s-]*id\s*[:：=]?\s*`?([A-Za-z0-9_.-]+)",
            r"(?<![A-Za-z0-9_.-])(20\d{6}_[A-Za-z0-9_.-]+)(?![A-Za-z0-9_.-])",
        )
        for pattern in patterns:
            candidates.extend(match.group(1) for match in re.finditer(pattern, text))
        for candidate in dict.fromkeys(candidates):
            run_id = app._existing_run_id(candidate.rstrip("`"))
            if run_id:
                return run_id
        return ""

    def _existing_run_id_from_agent_history(self, messages: list[dict[str, Any]]) -> str:
        app = self.application
        for message in reversed(messages):
            if not isinstance(message, dict) or str(message.get("role") or "") != "user":
                continue
            run_id = app._existing_run_id_from_agent_message(str(message.get("content") or ""))
            if run_id:
                return run_id
        return ""

    def _run_id_timestamp(self, run_id: str) -> float:
        """Infer creation time from the canonical run-id prefix without metadata I/O."""
        prefix = str(run_id or "")[:15]
        if re.fullmatch(r"20\d{6}_\d{6}", prefix):
            with contextlib.suppress(ValueError, OverflowError):
                return float(time.mktime(time.strptime(prefix, "%Y%m%d_%H%M%S")))
        # Named experiment ids often include the date but intentionally omit the
        # clock. Give them the date's midnight rather than mtime=0 so they stay
        # visible with contemporary projects, without a Lustre stat per directory.
        date_prefix = str(run_id or "")[:9]
        if re.fullmatch(r"20\d{6}_", date_prefix):
            with contextlib.suppress(ValueError, OverflowError):
                return float(time.mktime(time.strptime(date_prefix[:8], "%Y%m%d")))
        return 0.0

    def _fast_run_listing(self,
        run_ids: list[str],
    ) -> list[dict[str, Any]]:
        """Build a useful project index without stat'ing every Lustre directory.

    On the production workspace, a stat storm across hundreds of old projects
    can take minutes and blocks session restoration before the selected project
    is even requested.  Canonical run ids already carry a sortable timestamp;
    return a lightweight row first and let the direct run endpoint load details
    only for the project the user actually opens.
    """
        app = self.application
        effective_mtimes = {
            run_id: app._run_id_timestamp(run_id)
            for run_id in run_ids
        }
        # A frontend/agent supplied run id may contain only a date, for example
        # ``20260921_dialogue-fix``.  Treating every such project as midnight makes
        # a project completed moments ago disappear below all timestamped runs from
        # the same day, and the recent-details pass never gets a chance to enrich
        # it.  Stat only the newest date cohort (normally a few dozen directories),
        # preserving the fast path without reintroducing a 700-project Lustre stat
        # storm.
        newest_date = max(
            (run_id[:8] for run_id in run_ids if re.match(r"^20\d{6}_", run_id)),
            default="",
        )
        if newest_date:
            for run_id in run_ids:
                if not run_id.startswith(f"{newest_date}_"):
                    continue
                if re.match(r"^20\d{6}_\d{6}(?:_|$)", run_id):
                    continue
                with contextlib.suppress(FileNotFoundError, OSError):
                    effective_mtimes[run_id] = (app.ROOT / "outputs" / run_id).stat().st_mtime
        rows = []
        for run_id in sorted(
            run_ids,
            key=lambda value: (effective_mtimes[value], value),
            reverse=True,
        ):
            rows.append(
                {
                    "run_id": run_id,
                    "title": run_id,
                    "request": "",
                    "mtime": effective_mtimes[run_id],
                    "has_plan": False,
                    "has_manifest": False,
                    "final_video": None,
                    "project": {},
                    "details_deferred": True,
                }
            )
        return rows

    def _run_listing_identity(self, run_dir: Path) -> dict[str, Any]:
        """Read the project name and brief without walking generated media."""
        app = self.application
        plan_path = run_dir / "plan.json"
        manifest_path = run_dir / "manifest.json"
        has_plan = plan_path.is_file()
        has_manifest = manifest_path.is_file()
        title = run_dir.name
        request = ""
        if has_plan:
            with contextlib.suppress(OSError, ValueError):
                plan = app.read_json(plan_path)
                if isinstance(plan, dict):
                    title = str(plan.get("title") or title)
                    request = str(plan.get("original_request") or plan.get("request") or "")
        elif has_manifest:
            with contextlib.suppress(OSError, ValueError):
                manifest = app.read_json(manifest_path)
                if isinstance(manifest, dict):
                    request = str(manifest.get("original_request") or manifest.get("request") or "")
                    title = str(manifest.get("title") or request[:60] or title)
        project = app._project_metadata(run_dir)
        title = str(project.get("display_name") or title)
        self._project_titles[run_dir.name] = title
        return {"title": title, "request": request, "has_plan": has_plan,
                "has_manifest": has_manifest, "project": project}

    def _enrich_recent_run_rows(self, rows: list[dict[str, Any]], *, limit: int) -> None:
        """Fill the visible fast-list rows without scanning the entire output tree."""
        app = self.application
        for row in rows[: max(0, limit)]:
            run_dir = app.ROOT / "outputs" / str(row.get("run_id") or "")
            identity = self._run_listing_identity(run_dir)
            final_video = app._default_final_video_path(run_dir)
            row.update(
                {
                    **identity,
                    "final_video": app._media_record(final_video) if final_video else None,
                    "details_deferred": False,
                }
            )

    def _list_runs_with_mode(self,
        *, detailed: bool = False, recent_details: int = 0, search: str = ""
    ) -> tuple[list[dict[str, Any]], str]:
        app = self.application
        output_root = app.ROOT / "outputs"
        if not output_root.exists():
            return [], "complete"
        run_ids: list[str] = []
        with os.scandir(output_root) as entries:
            for entry in entries:
                name = entry.name
                if name.startswith(".") or name in {"agent_state", "agent_logs"}:
                    continue
                with contextlib.suppress(FileNotFoundError, OSError):
                    if entry.is_dir(follow_symlinks=False):
                        run_ids.append(name)
        if search:
            query = search.casefold()
            rows = app._fast_run_listing(run_ids)
            with self._title_index_lock:
                matches = []
                for row in rows:
                    run_id = row["run_id"]
                    title = self._project_titles.get(run_id)
                    if title is None:
                        title = self._run_listing_identity(output_root / run_id)["title"]
                    if query in title.casefold() or query in run_id.casefold():
                        matches.append({**row, "title": title})
            return matches, "search"
        if not detailed and len(run_ids) > app.RUN_LIST_FAST_THRESHOLD:
            rows = app._fast_run_listing(run_ids)
            if recent_details > 0:
                app._enrich_recent_run_rows(rows, limit=recent_details)
            return rows, "deferred_details"

        runs = []
        run_entries: list[tuple[Path, os.stat_result]] = []
        for name in run_ids:
            path = output_root / name
            with contextlib.suppress(FileNotFoundError, OSError):
                run_entries.append((path, path.stat()))
        for run_dir, run_stat in sorted(run_entries, key=lambda item: item[1].st_mtime, reverse=True):
            if not run_dir.is_dir():
                continue
            if run_dir.name.startswith(".") or run_dir.name in {"agent_state", "agent_logs"}:
                continue
            plan_path = run_dir / "plan.json"
            manifest_path = run_dir / "manifest.json"
            title = run_dir.name
            request = ""
            final_video = app._default_final_video_path(run_dir)
            if plan_path.exists():
                with contextlib.suppress(Exception):
                    plan = app.read_json(plan_path)
                    title = str(plan.get("title") or title)
                    request = str(plan.get("original_request") or plan.get("request") or "")
            elif manifest_path.exists():
                with contextlib.suppress(Exception):
                    manifest = app.read_json(manifest_path)
                    request = str(manifest.get("original_request") or manifest.get("request") or "")
                    title = str(manifest.get("title") or request[:60] or title)
            project = app._project_metadata(run_dir)
            if project.get("display_name"):
                title = str(project["display_name"])
            final_video_record = None
            if final_video:
                with contextlib.suppress(FileNotFoundError, OSError, ValueError):
                    final_video_record = app._media_record(final_video)
            runs.append(
                {
                    "run_id": run_dir.name,
                    "title": title,
                    "request": request,
                    "mtime": run_stat.st_mtime,
                    "has_plan": plan_path.exists(),
                    "has_manifest": manifest_path.exists(),
                    "final_video": final_video_record,
                    "project": project,
                }
            )
        return runs, "complete"

    def _list_runs(self) -> list[dict[str, Any]]:
        """Backward-compatible complete-or-fast listing used by local callers."""
        app = self.application
        return app._list_runs_with_mode()[0]

    def _project_metadata(self, run_dir: Path) -> dict[str, Any]:
        app = self.application
        path = run_dir / "project.json"
        if not path.is_file():
            return {}
        with contextlib.suppress(Exception):
            value = app.read_json(path)
            if isinstance(value, dict):
                return value
        return {}

    def _unique_copy_run_id(self, display_name: str) -> str:
        app = self.application
        candidate = app.make_run_id(display_name)
        if not app._run_dir(candidate).exists():
            return candidate
        index = 2
        while app._run_dir(f"{candidate}_{index}").exists():
            index += 1
        return f"{candidate}_{index}"

    def _rewrite_copied_project_references(self,
        copied_dir: Path,
        *,
        source_run_id: str,
        destination_run_id: str,
        source_dir: Path,
        destination_dir: Path,
    ) -> None:
        for path in sorted(copied_dir.rglob("*"), key=lambda item: len(item.parts), reverse=True):
            if source_run_id not in path.name:
                continue
            path.rename(path.with_name(path.name.replace(source_run_id, destination_run_id)))

        text_suffixes = {".json", ".jsonl", ".txt", ".md", ".csv", ".srt", ".ass", ".vtt"}
        replacements = (
            (str(source_dir.resolve()), str(destination_dir.resolve())),
            (f"outputs/{source_run_id}", f"outputs/{destination_run_id}"),
            (source_run_id, destination_run_id),
        )
        for path in copied_dir.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in text_suffixes:
                continue
            with contextlib.suppress(UnicodeDecodeError):
                original = path.read_text(encoding="utf-8")
                rewritten = original
                for old, new in replacements:
                    rewritten = rewritten.replace(old, new)
                if rewritten != original:
                    path.write_text(rewritten, encoding="utf-8")

    def _project_copy_entry_is_ignored(self, path: Path, source_dir: Path) -> bool:
        relative = path.relative_to(source_dir)
        return (
            "jobs" in relative.parts
            or path.name == ".DS_Store"
            or path.name.endswith(".tmp")
            or path.name.endswith(".worker-tmp")
        )

    def _update_project_copy_progress(self,
        job_id: str | None,
        *,
        phase: str,
        percent: float,
        copied_files: int,
        total_files: int,
        copied_bytes: int,
        total_bytes: int,
        current_file: str = "",
    ) -> None:
        app = self.application
        if not job_id:
            return
        with app.JOBS_LOCK:
            job = app.JOBS.get(job_id)
            if not job:
                return
            job["progress"] = {
                "phase": phase,
                "percent": round(max(0.0, min(100.0, percent)), 1),
                "copied_files": copied_files,
                "total_files": total_files,
                "copied_bytes": copied_bytes,
                "total_bytes": total_bytes,
                "current_file": current_file,
                "updated_at": time.time(),
            }

    def _copy_project_tree(self, source_dir: Path, destination_dir: Path, job_id: str | None = None) -> None:
        app = self.application
        app._update_project_copy_progress(
            job_id,
            phase="scanning",
            percent=1,
            copied_files=0,
            total_files=0,
            copied_bytes=0,
            total_bytes=0,
        )
        entries = [
            path
            for path in source_dir.rglob("*")
            if not app._project_copy_entry_is_ignored(path, source_dir)
        ]
        files = [path for path in entries if path.is_file() or path.is_symlink()]
        total_files = len(files)
        total_bytes = sum(
            path.lstat().st_size
            for path in files
            if path.is_file() and not path.is_symlink()
        )
        destination_dir.mkdir(parents=True, exist_ok=False)
        for directory in (path for path in entries if path.is_dir() and not path.is_symlink()):
            (destination_dir / directory.relative_to(source_dir)).mkdir(parents=True, exist_ok=True)

        copied_files = 0
        copied_bytes = 0
        last_progress_at = 0.0
        for source_path in files:
            app._raise_if_job_cancelled(job_id)
            relative = source_path.relative_to(source_dir)
            destination_path = destination_dir / relative
            destination_path.parent.mkdir(parents=True, exist_ok=True)
            if source_path.is_symlink():
                destination_path.symlink_to(os.readlink(source_path), target_is_directory=source_path.is_dir())
            else:
                with source_path.open("rb") as source_handle, destination_path.open("wb") as destination_handle:
                    while True:
                        chunk = source_handle.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        destination_handle.write(chunk)
                        copied_bytes += len(chunk)
                        now = time.monotonic()
                        if now - last_progress_at >= 0.2:
                            byte_fraction = copied_bytes / total_bytes if total_bytes else 0.0
                            file_fraction = copied_files / total_files if total_files else 1.0
                            app._update_project_copy_progress(
                                job_id,
                                phase="copying",
                                percent=3 + 92 * max(byte_fraction, file_fraction),
                                copied_files=copied_files,
                                total_files=total_files,
                                copied_bytes=copied_bytes,
                                total_bytes=total_bytes,
                                current_file=str(relative),
                            )
                            last_progress_at = now
                        app._raise_if_job_cancelled(job_id)
                shutil.copystat(source_path, destination_path)
            copied_files += 1
            byte_fraction = copied_bytes / total_bytes if total_bytes else 0.0
            file_fraction = copied_files / total_files if total_files else 1.0
            app._update_project_copy_progress(
                job_id,
                phase="copying",
                percent=3 + 92 * max(byte_fraction, file_fraction),
                copied_files=copied_files,
                total_files=total_files,
                copied_bytes=copied_bytes,
                total_bytes=total_bytes,
                current_file=str(relative),
            )

    def _active_project_jobs(self, run_id: str, *, excluding_job_id: str = "") -> list[dict[str, Any]]:
        app = self.application
        return [
            job
            for job in app._job_summaries_for_run(run_id)
            if str(job.get("job_id") or "") != excluding_job_id
            and job.get("status") in {"queued", "running", "cancelling"}
        ]

    def _duplicate_run(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        source_run_id = app._clean_run_id(run_id)
        source_dir = app._run_dir(source_run_id)
        if not source_dir.is_dir():
            raise FileNotFoundError(f"project does not exist: {source_run_id}")
        copy_job_id = str(body.get("_copy_job_id") or "")
        active_jobs = app._active_project_jobs(source_run_id, excluding_job_id=copy_job_id)
        if active_jobs:
            raise RuntimeError("项目仍有生成任务运行，任务结束后再复制可获得一致的完整快照。")

        source_project = app._project_metadata(source_dir)
        source_title = str(source_project.get("display_name") or source_run_id)
        plan_path = source_dir / "plan.json"
        if plan_path.is_file() and not source_project.get("display_name"):
            with contextlib.suppress(Exception):
                source_title = str(app.read_json(plan_path).get("title") or source_title)
        display_name = str(body.get("name") or "").strip() or f"{source_title} · 副本"

        with app.PROJECT_COPY_LOCK:
            requested_run_id = str(body.get("run_id") or "").strip()
            destination_run_id = (
                app._clean_run_id(requested_run_id) if requested_run_id else app._unique_copy_run_id(display_name)
            )
            destination_dir = app._run_dir(destination_run_id)
            if destination_dir.exists():
                raise FileExistsError(f"project already exists: {destination_run_id}")
            temporary_dir = destination_dir.with_name(f".{destination_dir.name}.copying-{uuid.uuid4().hex[:8]}")
            try:
                app._copy_project_tree(source_dir, temporary_dir, copy_job_id or None)
                progress = dict((app.JOBS.get(copy_job_id) or {}).get("progress") or {}) if copy_job_id else {}
                app._update_project_copy_progress(
                    copy_job_id or None,
                    phase="rewriting",
                    percent=97,
                    copied_files=int(progress.get("copied_files") or 0),
                    total_files=int(progress.get("total_files") or 0),
                    copied_bytes=int(progress.get("copied_bytes") or 0),
                    total_bytes=int(progress.get("total_bytes") or 0),
                )
                app._rewrite_copied_project_references(
                    temporary_dir,
                    source_run_id=source_run_id,
                    destination_run_id=destination_run_id,
                    source_dir=source_dir,
                    destination_dir=destination_dir,
                )
                app.write_json(
                    temporary_dir / "project.json",
                    {
                        "schema_version": 1,
                        "display_name": display_name,
                        "copied_from": source_run_id,
                        "copied_at": time.time(),
                        "source_display_name": source_title,
                    },
                )
                temporary_dir.rename(destination_dir)
                app._update_project_copy_progress(
                    copy_job_id or None,
                    phase="complete",
                    percent=100,
                    copied_files=int(progress.get("total_files") or 0),
                    total_files=int(progress.get("total_files") or 0),
                    copied_bytes=int(progress.get("total_bytes") or 0),
                    total_bytes=int(progress.get("total_bytes") or 0),
                )
            except Exception:
                if temporary_dir.exists():
                    shutil.rmtree(temporary_dir)
                raise

        return {
            "run_id": destination_run_id,
            "source_run_id": source_run_id,
            "title": display_name,
            "project": app._project_metadata(destination_dir),
        }

    def _start_duplicate_run_job(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        source_run_id = app._clean_run_id(run_id)
        source_dir = app._run_dir(source_run_id)
        if not source_dir.is_dir():
            raise FileNotFoundError(f"project does not exist: {source_run_id}")
        if app._active_project_jobs(source_run_id):
            raise RuntimeError("项目仍有生成任务运行，任务结束后再复制可获得一致的完整快照。")

        source_project = app._project_metadata(source_dir)
        source_title = str(source_project.get("display_name") or source_run_id)
        plan_path = source_dir / "plan.json"
        if plan_path.is_file() and not source_project.get("display_name"):
            with contextlib.suppress(Exception):
                source_title = str(app.read_json(plan_path).get("title") or source_title)
        display_name = str(body.get("name") or "").strip() or f"{source_title} · 副本"
        with app.PROJECT_COPY_LOCK:
            destination_run_id = app._unique_copy_run_id(display_name)

        job_id = app._create_job("duplicate", source_run_id)
        app._update_project_copy_progress(
            job_id,
            phase="queued",
            percent=0,
            copied_files=0,
            total_files=0,
            copied_bytes=0,
            total_bytes=0,
        )
        copy_body = {
            "name": display_name,
            "run_id": destination_run_id,
            "_copy_job_id": job_id,
        }

        def work() -> None:
            app._run_job(job_id, lambda: app._duplicate_run(source_run_id, copy_body))

        threading.Thread(target=work, daemon=True).start()
        return {
            "job_id": job_id,
            "run_id": source_run_id,
            "destination_run_id": destination_run_id,
            "title": display_name,
        }

    def _normalized_plan_data(self, raw_plan: Any) -> Any:
        app = self.application
        if not isinstance(raw_plan, dict):
            return raw_plan
        normalized_plan = dict(raw_plan)
        with contextlib.suppress(Exception):
            normalized = app.StoryPlan.from_dict(raw_plan).to_dict()
            normalized_plan["subjects"] = normalized.get("subjects", raw_plan.get("subjects", []))
            normalized_plan["props"] = normalized.get("props", raw_plan.get("props", []))
            normalized_plan["scenes"] = normalized.get("scenes", raw_plan.get("scenes", []))
            for key in (
                "voice_cast",
                "character_generation_overrides",
                "prop_generation_overrides",
                "scene_generation_overrides",
            ):
                if normalized.get(key):
                    normalized_plan[key] = normalized[key]
                else:
                    normalized_plan.pop(key, None)
        return normalized_plan

    def _run_core_payload(self, run_id: str) -> dict[str, Any]:
        """Return the planning shell without scanning production media and telemetry."""
        app = self.application
        run_dir = app._run_dir(run_id)
        payload: dict[str, Any] = {
            "run_id": run_id,
            "run_dir": str(run_dir.relative_to(app.ROOT)),
            "project": {},
            "exists": run_dir.exists(),
            "partial": True,
            "plan": None,
            "plan_review": None,
            "manifest": None,
            "assets": {"cover": [], "subjects": [], "props": [], "scenes": [], "storyboards": []},
            "intro": {},
            "clips": [],
            "character_voice_references": [],
            "final_video": None,
            "profile_gantt": None,
            "profile_gantt_png": None,
            "background_music": None,
            "planning_artifacts": {},
            "planning_lifecycle": {},
            "planning_state": {},
            "artifact_checklist": {},
            "production_graph": {},
            "runtime_config": {},
        }
        if not run_dir.exists():
            return payload
        payload["project"] = app._project_metadata(run_dir)
        payload["planning_progress"] = read_planning_progress(run_dir)
        payload["series_episode"] = app._series_public_episode(run_id)
        payload["runtime_config"] = app._runtime_config_payload(run_dir)
        plan_path = run_dir / "plan.json"
        if plan_path.exists():
            raw, payload["plan_revision"] = read_json_with_revision(plan_path)
            payload["plan"] = app._core_plan_data(app._normalized_plan_data(raw))
        lifecycle_path = run_dir / "artifacts" / "planning_lifecycle.json"
        if lifecycle_path.exists():
            payload["planning_lifecycle"] = app.read_json(lifecycle_path)
        review_path = run_dir / "plan.review.json"
        if review_path.exists():
            payload["plan_review"] = app.read_json(review_path)
        payload["planning_state"] = app._planning_state_from_payload(payload)
        return payload

    def _core_plan_data(self, plan: Any) -> Any:
        app = self.application
        if not isinstance(plan, dict):
            return plan
        compact = {
            key: plan[key]
            for key in (
                "title", "request", "original_request", "summary", "highlights", "art_style", "intro",
                "subtitle_language", "voiceover_language", "narration_voice", "narration_style",
                "narration_arc", "perspective_plan", "dialogue_strategy", "reference_images", "creative_skills",
                "subjects", "voice_cast", "character_generation_overrides", "props",
                "prop_generation_overrides", "scenes", "scene_generation_overrides",
            )
            if key in plan
        }
        compact["shots"] = [
            app._core_shot_data(shot)
            for shot in plan.get("shots", [])
            if isinstance(shot, dict)
        ]
        return compact

    def _core_shot_data(self, shot: dict[str, Any]) -> dict[str, Any]:
        compact = {
            key: shot[key]
            for key in (
                "id", "act", "scene_id", "title", "description", "narration", "narration_en",
                "perspective", "composition", "camera", "subjects", "props", "duration_seconds", "frame_type",
                "action_duration_seconds", "world_blocking", "blocking_change", "dialogue_continuity", "reference_images",
                "narration_delivery", "montage_beats", "sound_cue",
            )
            if key in shot
        }
        compact["dialogues"] = [
            {
                key: line[key]
                for key in ("speaker", "text", "text_en", "text_zh", "spoken_language", "delivery", "intent",
                            "emotion", "performance", "performance_tags", "voice", "voice_en")
                if key in line
            }
            for line in shot.get("dialogues", [])
            if isinstance(line, dict)
        ]
        # A preview is later editable/savable, not a lossy story summary. Keep
        # the authored continuity fields also preserved by StoryPlan.to_core_dict;
        # dropping them sends resumed generation down the legacy prompt path.
        visual = shot.get("visual_directive")
        if isinstance(visual, dict):
            authored = {key: visual[key] for key in (
                "spatial_state", "opening_frame", "performance_states", "subject_forms",
                "storyboard_derivation", "audio_only_subject_ids",
            ) if key in visual}
            if authored:
                compact["visual_directive"] = authored
        return compact

    def _run_payload(self, run_id: str) -> dict[str, Any]:
        app = self.application
        run_dir = app._run_dir(run_id)
        payload: dict[str, Any] = {
            "run_id": run_id,
            "run_dir": str(run_dir.relative_to(app.ROOT)),
            "project": {},
            "exists": run_dir.exists(),
            "plan": None,
            "manifest": None,
            "assets": {"cover": [], "subjects": [], "props": [], "scenes": [], "storyboards": []},
            "intro": {},
            "clips": [],
            "character_voice_references": [],
            "final_video": None,
            "background_music": None,
            "planning_artifacts": {},
            "planning_lifecycle": {},
            "planning_state": {},
            "artifact_checklist": {},
            "production_graph": {},
            "runtime_config": {},
            "asset_policy": {},
            "pipeline_contract": app.pipeline_contract(),
            "tool_contracts": app.tool_contracts(),
            "decision_log": {"schema_version": 1, "decisions": []},
            "delivery_promise": {},
            "sample_gate": {"recommendations": []},
            "api_usage": {},
            "api_usage_calls": [],
            "api_usage_call_count": 0,
            "timings": {"events": []},
            "evaluations": {"evaluations": [], "summary": {}},
        }
        if not run_dir.exists():
            return payload
        payload["project"] = app._project_metadata(run_dir)
        payload["planning_progress"] = read_planning_progress(run_dir)
        payload["series_episode"] = app._series_public_episode(run_id)
        payload["runtime_config"] = app._runtime_config_payload(run_dir)
        plan_path = run_dir / "plan.json"
        manifest_path = run_dir / "manifest.json"
        if plan_path.exists():
            raw, payload["plan_revision"] = read_json_with_revision(plan_path)
            payload["plan"] = app._normalized_plan_data(raw)
            self._project_titles[run_id] = str(payload["project"].get("display_name")
                                               or (payload["plan"] or {}).get("title") or run_id)
        lifecycle_path = run_dir / "artifacts" / "planning_lifecycle.json"
        if lifecycle_path.exists():
            payload["planning_lifecycle"] = app.read_json(lifecycle_path)
        review_path = run_dir / "plan.review.json"
        payload["plan_review"] = app.read_json(review_path) if review_path.exists() else None
        if manifest_path.exists():
            payload["manifest"] = app.read_json(manifest_path)
            if isinstance(payload["manifest"], dict):
                background_music = payload["manifest"].get("background_music")
                if isinstance(background_music, dict):
                    raw_path = str(background_music.get("path") or background_music.get("file") or "").strip()
                    if raw_path:
                        bgm_path = Path(raw_path)
                        if not bgm_path.is_absolute():
                            root_candidate = (app.ROOT / bgm_path).resolve()
                            run_candidate = (run_dir / bgm_path).resolve()
                            bgm_path = root_candidate if root_candidate.exists() else run_candidate
                        if bgm_path.is_file():
                            bgm_record = {
                                **background_music,
                                **app._media_record(bgm_path, "background_music"),
                            }
                            payload["background_music"] = app._enrich_background_music_record(
                                bgm_record,
                                bgm_path,
                            )
                        else:
                            payload["background_music"] = background_music
                    else:
                        payload["background_music"] = background_music
        usage_payload = app._run_usage_payload(run_dir)
        if usage_payload:
            payload["api_usage"] = usage_payload.get("summary", {})
            payload["api_usage_calls"] = usage_payload.get("calls", [])
            payload["api_usage_call_count"] = usage_payload.get("call_count", 0)
        payload["timings"] = app._run_timings_payload(run_dir)
        payload["evaluations"] = app.evaluation_summary(run_dir)
        if plan_path.exists():
            if app.run_artifacts_need_sync(run_dir, plan_revision=payload.get("plan_revision")):
                config = None
                with contextlib.suppress(Exception):
                    path, _ = app._resolve_config_path(payload["runtime_config"]["config"])
                    config = app.load_config(path)
                with contextlib.suppress(Exception):
                    app.sync_run_artifacts(run_dir, config)
            artifact_payload = app.read_run_artifacts(run_dir)
            payload["planning_artifacts"] = {
                "paths": artifact_payload.get("paths", {}),
                "story": artifact_payload.get("story", {}),
                "subjects": artifact_payload.get("subjects", []),
                "props": artifact_payload.get("props", []),
                "scenes": artifact_payload.get("scenes", []),
                "shots": artifact_payload.get("shots", []),
            }
            payload["artifact_checklist"] = artifact_payload.get("checklist", {})
            payload["production_graph"] = artifact_payload.get("production_graph", {})
            payload["asset_policy"] = artifact_payload.get("asset_policy") or payload["artifact_checklist"].get("asset_policy", {})
            payload["pipeline_contract"] = artifact_payload.get("pipeline_contract") or payload["pipeline_contract"]
            payload["tool_contracts"] = artifact_payload.get("tool_contracts") or payload["tool_contracts"]
            payload["decision_log"] = artifact_payload.get("decision_log") or payload["decision_log"]
        else:
            payload["decision_log"] = app.read_decision_log(run_dir)
        payload["assets"]["subjects"] = app._image_records(run_dir / "assets" / "subjects", "subject")
        payload["assets"]["props"] = app._image_records(run_dir / "assets" / "props", "prop")
        payload["assets"]["scenes"] = app._image_records(run_dir / "assets" / "scenes", "scene")
        payload["assets"]["cover"] = app._image_records(run_dir / "cover", "cover")
        payload["assets"]["storyboards"] = app._image_records(run_dir / "storyboard", "storyboard")
        payload["clips"] = app._video_records(run_dir / "clips", "clip")
        payload["character_voice_references"] = app._character_voice_reference_records(run_dir)
        if isinstance(payload.get("plan"), dict):
            plan_data = payload["plan"]
            allowed_subject_ids = {
                str(item.get("id") or "") for item in plan_data.get("subjects", []) if isinstance(item, dict)
            }
            allowed_prop_ids = {
                str(item.get("id") or "") for item in plan_data.get("props", []) if isinstance(item, dict)
            }
            allowed_scene_ids = {
                str(item.get("id") or "") for item in plan_data.get("scenes", []) if isinstance(item, dict)
            }
            allowed_shot_ids = {
                str(item.get("id") or "") for item in plan_data.get("shots", []) if isinstance(item, dict)
            }
            allowed_subject_names = {
                str(item.get("name") or "") for item in plan_data.get("subjects", []) if isinstance(item, dict)
            }
            payload["assets"]["subjects"] = [
                item for item in payload["assets"]["subjects"] if str(item.get("id") or "") in allowed_subject_ids
            ]
            payload["assets"]["props"] = [
                item for item in payload["assets"]["props"] if str(item.get("id") or "") in allowed_prop_ids
            ]
            payload["assets"]["scenes"] = [
                item for item in payload["assets"]["scenes"] if str(item.get("id") or "") in allowed_scene_ids
            ]
            payload["assets"]["storyboards"] = current_shot_media(
                payload["assets"]["storyboards"], plan_data.get("shots", []))
            payload["clips"] = current_shot_media(payload["clips"], plan_data.get("shots", []))
            payload["character_voice_references"] = [
                item
                for item in payload["character_voice_references"]
                if str(item.get("subject_id") or "") in allowed_subject_ids
                or str(item.get("speaker") or "") in allowed_subject_names
            ]
        payload["intro"] = app._intro_payload(run_dir, payload)
        final_video = app._default_final_video_path(run_dir)
        if final_video:
            payload["final_video"] = app._media_record(final_video)
        if (run_dir / "final_versions").is_dir():
            versions = app._final_versions_payload(run_dir)
            payload["final_versions"] = versions
            selected = next((row for row in versions["previous"]
                             if row["version_id"] == versions["selected_version_id"]), None)
            payload["final_video"] = selected["video"] if selected else versions["latest"]
        payload.update(profile_chart_media(app, run_dir))
        payload["planning_state"] = app._planning_state_from_payload(payload)
        manifest = payload.get('manifest') if isinstance(payload.get('manifest'), dict) else {}
        payload["delivery_promise"] = app.delivery_promise(manifest.get('delivery_promise_type') or 'generated_motion')
        payload["sample_gate"] = {
            "recommendations": app.sample_gate_recommendations(payload.get("artifact_checklist") if isinstance(payload.get("artifact_checklist"), dict) else {})
        }
        return payload

    def _character_voice_reference_records(self, run_dir: Path) -> list[dict[str, Any]]:
        app = self.application
        voice_map_path = app._character_voice_map_path(run_dir)
        voice_map = app.read_json(voice_map_path) if voice_map_path.exists() else {}
        assignments = voice_map.get("assignments") if isinstance(voice_map, dict) else {}
        assignments = assignments if isinstance(assignments, dict) else {}
        subject_id_by_name: dict[str, str] = {}
        subject_name_by_id: dict[str, str] = {}
        plan_path = run_dir / "plan.json"
        if plan_path.is_file():
            with contextlib.suppress(Exception):
                plan_data = app.read_json(plan_path)
                subject_id_by_name = {
                    str(item.get("name") or "").strip(): str(item.get("id") or "").strip()
                    for item in (plan_data.get("subjects") or [])
                    if isinstance(item, dict) and str(item.get("name") or "").strip()
                }
                subject_name_by_id = {
                    subject_id: name
                    for name, subject_id in subject_id_by_name.items()
                    if subject_id
                }
        reference_dir = run_dir / "audio" / "voice_references"
        if not reference_dir.exists():
            return []
        records: list[dict[str, Any]] = []
        for path in sorted(reference_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".mp3", ".wav", ".m4a", ".ogg"}:
                continue
            # Current references use stable subject IDs; older projects used names.
            # Resolve both without guessing from the voice description or re-casting.
            reference_key = path.stem.rsplit("_", 1)[0]
            subject_id = (
                reference_key if reference_key in subject_name_by_id
                else subject_id_by_name.get(reference_key, "")
            )
            speaker = subject_name_by_id.get(subject_id, reference_key)
            assignment = assignments.get(reference_key)
            if not isinstance(assignment, dict):
                assignment = assignments.get(subject_id) or assignments.get(speaker)
            assignment = assignment if isinstance(assignment, dict) else {}
            record = app._media_record(path, "character_voice_reference")
            record.update(
                {
                    "speaker": speaker,
                    "subject_id": subject_id,
                    "voice_id": str(assignment.get("voice_id") or ""),
                    "voice": str(assignment.get("voice") or ""),
                    "model_id": str(assignment.get("model_id") or ""),
                    "language_code": str(assignment.get("language_code") or ""),
                }
            )
            casting_brief = str(assignment.get("voice") or "").strip()
            if casting_brief:
                record["prompt_preview"] = casting_brief
                record["prompt"] = app._voice_design_description(
                    casting_brief,
                    str(record.get("language_code") or ""),
                )
                record["prompt_kind"] = "ElevenLabs Voice Design"
            records.append(record)
        return records

    def _attach_prompt_sidecar(self, record: dict[str, Any], prompt_path: Path) -> dict[str, Any]:
        app = self.application
        if not prompt_path.is_file() or prompt_path.stat().st_size >= 200_000:
            return record
        record["prompt"] = prompt_path.read_text(encoding="utf-8")
        with contextlib.suppress(ValueError):
            rel = prompt_path.resolve().relative_to(app.ROOT)
            record["prompt_url"] = "/media/" + str(rel).replace(os.sep, "/")
        return record

    def _enrich_background_music_record(self, record: dict[str, Any], audio_path: Path) -> dict[str, Any]:
        app = self.application
        metadata_path = Path(str(audio_path) + ".json")
        if not metadata_path.is_file():
            return record
        metadata = app.read_json(metadata_path)
        acts = metadata.get("acts") if isinstance(metadata.get("acts"), list) else []
        actual_prompts: list[str] = []
        prompt_files: list[dict[str, Any]] = []
        music_direction_acts: list[dict[str, Any]] = []
        for index, act in enumerate(acts, start=1):
            if not isinstance(act, dict):
                continue
            prompt = str(act.get("prompt") or "").strip()
            if prompt:
                actual_prompts.append(f"Act {index}\n{prompt}")
            sections = act.get("sections") if isinstance(act.get("sections"), list) else []
            if not sections and prompt:
                sections = [
                    {
                        "start": float(match.group(1)),
                        "end": float(match.group(2)),
                        "mood": match.group(3).strip(),
                        "energy": match.group(4).strip(),
                        "purpose": match.group(5).strip(),
                    }
                    for match in re.finditer(
                        r"(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)s:\s*([^,|;]+),\s*([^;|]+?)\s+energy;\s*([^|.]+)",
                        prompt,
                    )
                ]
            music_direction_acts.append(
                {
                    "index": int(act.get("index") or index),
                    "start": float(act.get("start") or 0.0),
                    "end": float(act.get("end") or 0.0),
                    "direction": str(act.get("direction") or "").strip(),
                    "profile": act.get("profile") if isinstance(act.get("profile"), dict) else {},
                    "sections": sections,
                }
            )
            act_path = Path(str(act.get("file") or ""))
            sidecar = Path(str(act_path) + ".prompt.txt")
            if sidecar.is_file():
                item: dict[str, Any] = {"label": f"Act {index}", "path": str(sidecar)}
                with contextlib.suppress(ValueError):
                    rel = sidecar.resolve().relative_to(app.ROOT)
                    item["url"] = "/media/" + str(rel).replace(os.sep, "/")
                prompt_files.append(item)
        record.update(
            {
                "prompt_preview": (
                    f"{len(music_direction_acts)} 个连续乐章，按剧情时间线调整情绪与能量"
                    if music_direction_acts
                    else str(metadata.get("prompt") or record.get("prompt") or "")
                ),
                "prompt": "\n\n".join(actual_prompts) or str(metadata.get("prompt") or ""),
                "acts": acts,
                "music_direction_acts": music_direction_acts,
                "prompt_files": prompt_files,
                "model_id": str(metadata.get("model_id") or record.get("model_id") or ""),
                "provider": str(metadata.get("provider") or record.get("provider") or ""),
            }
        )
        return record

    def _discover_intro_generated_beats(self, run_dir: Path) -> list[dict[str, Any]]:
        """Recover intro beat records from durable media sidecars for legacy manifests."""
        app = self.application
        keyframe_dir = run_dir / "intro" / "keyframes"
        beat_dir = run_dir / "intro" / "beats"
        if not keyframe_dir.is_dir() and not beat_dir.is_dir():
            return []
        records: dict[tuple[int, str], dict[str, Any]] = {}
        if keyframe_dir.is_dir():
            for path in intro_keyframe_files(keyframe_dir.iterdir()):
                match = re.match(r"^(\d+)_([^/]+)$", path.stem)
                if not match:
                    continue
                index = int(match.group(1))
                beat_id = match.group(2)
                record = records.setdefault((index, beat_id), {"id": beat_id, "index": index})
                record["keyframe"] = str(path)
                record["keyframe_record"] = app._media_record(path, "intro_keyframe")
                record["image_prompt"] = str(record["keyframe_record"].get("prompt") or "")
                record["image_prompt_url"] = str(record["keyframe_record"].get("prompt_url") or "")
        if beat_dir.is_dir():
            for raw_path in sorted(beat_dir.glob("*_raw.mp4")):
                match = re.match(r"^(\d+)_(.+)_raw$", raw_path.stem)
                if not match or match.group(2) == "title":
                    continue
                index = int(match.group(1))
                beat_id = match.group(2)
                record = records.setdefault((index, beat_id), {"id": beat_id, "index": index})
                raw_record = app._media_record(raw_path, "intro_beat_raw")
                video_path = raw_path.with_name(raw_path.name.replace("_raw.mp4", ".mp4"))
                record["raw_video_record"] = raw_record
                record["i2v_prompt"] = str(raw_record.get("prompt") or "")
                record["i2v_prompt_url"] = str(raw_record.get("prompt_url") or "")
                record["pre_context_ir_prompt"] = str(raw_record.get("pre_context_ir_prompt") or "")
                record["context_ir"] = raw_record.get("context_ir") or {}
                record["prompt_compiler"] = raw_record.get("prompt_compiler") or {}
                if video_path.is_file():
                    record["video"] = str(video_path)
                    record["video_record"] = app._media_record(video_path, "intro_beat_video")
        return [records[key] for key in sorted(records)]

    def _intro_payload(self, run_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        plan = payload.get("plan") if isinstance(payload.get("plan"), dict) else {}
        intro_plan = plan.get("intro") if isinstance(plan.get("intro"), dict) else {}
        # Production preparation owns the detailed beats. Keep the compact
        # editable source unchanged, but expose the actual generated sequence.
        cache_path = run_dir / "artifacts" / "production_plan.json"
        if cache_path.is_file():
            with contextlib.suppress(OSError, ValueError, TypeError):
                cached_plan = app.read_json(cache_path).get("plan", {})
                prepared_intro = cached_plan.get("intro", {})
                if isinstance(prepared_intro, dict) and prepared_intro.get("beats"):
                    intro_plan = {**prepared_intro, **intro_plan}
        manifest = payload.get("manifest") if isinstance(payload.get("manifest"), dict) else {}
        intro: dict[str, Any] = {
            "plan": intro_plan,
            "narration": str(intro_plan.get("narration") or ""),
            "hook": str(intro_plan.get("hook") or ""),
            "cover_title": str(intro_plan.get("cover_title") or plan.get("title") or ""),
            "cold_open_shot_id": str(intro_plan.get("cold_open_shot_id") or ""),
            "cold_open_action": str(intro_plan.get("cold_open_action") or ""),
            "cold_open_action_en": str(intro_plan.get("cold_open_action_en") or ""),
            "cold_open_sound": str(intro_plan.get("cold_open_sound") or ""),
            "cold_open_sound_en": str(intro_plan.get("cold_open_sound_en") or ""),
            "beats": intro_plan.get("beats") if isinstance(intro_plan.get("beats"), list) else [],
            "flashback_shot_ids": intro_plan.get("flashback_shot_ids") if isinstance(intro_plan.get("flashback_shot_ids"), list) else [],
            "ending_on_cover": intro_plan.get("ending_on_cover", True),
        }
        cover_records = payload.get("assets", {}).get("cover") if isinstance(payload.get("assets"), dict) else []
        if cover_records:
            intro["cover_image"] = cover_records[0]
        for key, kind in (("cover_image", "cover"), ("intro_clip", "intro_clip"), ("intro_audio", "intro_audio")):
            record = app._manifest_media_record(run_dir, manifest, key, kind)
            if record:
                intro[key] = record
                if key == "intro_clip" and isinstance(record.get("metadata"), dict):
                    stage1_path = Path(str(record["metadata"].get("stage1_master") or ""))
                    if stage1_path.is_file():
                        intro["stage1_intro_clip"] = app._media_record(stage1_path, "intro_stage1")
                    generated_beats = record["metadata"].get("beats")
                    if isinstance(generated_beats, list):
                        intro["generated_beats"] = []
                        for beat in generated_beats:
                            if not isinstance(beat, dict):
                                continue
                            rendered = dict(beat)
                            keyframe = Path(str(beat.get("keyframe") or ""))
                            if intro_keyframe_files([keyframe]):
                                rendered["keyframe_record"] = app._media_record(keyframe, "intro_keyframe")
                                rendered["image_prompt"] = str(rendered["keyframe_record"].get("prompt") or "")
                                rendered["image_prompt_url"] = str(rendered["keyframe_record"].get("prompt_url") or "")
                            video = Path(str(beat.get("video") or ""))
                            if video.is_file():
                                rendered["video_record"] = app._media_record(video, "intro_beat_video")
                                raw_video = video.with_name(f"{video.stem}_raw{video.suffix}")
                                raw_record = app._media_record(raw_video, "intro_beat_raw") if raw_video.is_file() else {}
                                rendered["i2v_prompt"] = str(raw_record.get("prompt") or "")
                                rendered["i2v_prompt_url"] = str(raw_record.get("prompt_url") or "")
                                rendered["pre_context_ir_prompt"] = str(
                                    raw_record.get("pre_context_ir_prompt") or ""
                                )
                                rendered["context_ir"] = raw_record.get("context_ir") or {}
                                rendered["prompt_compiler"] = raw_record.get("prompt_compiler") or {}
                            intro["generated_beats"].append(rendered)
        discovered_beats = app._discover_intro_generated_beats(run_dir)
        generated_beats = intro.get("generated_beats")
        generated_beats = generated_beats if isinstance(generated_beats, list) else []
        rendered_by_id = {
            str(item.get("id") or ""): item
            for item in generated_beats
            if isinstance(item, dict)
        }
        for discovered in discovered_beats:
            beat_id = str(discovered.get("id") or "")
            rendered_by_id[beat_id] = {**discovered, **rendered_by_id.get(beat_id, {})}
        for index, beat in enumerate(intro["beats"], start=1):
            if not isinstance(beat, dict):
                continue
            beat_id = str(beat.get("id") or f"beat_{index:02d}").strip()
            rendered = rendered_by_id.setdefault(beat_id, {"id": beat_id})
            matches = intro_keyframe_files(
                (run_dir / "intro" / "keyframes").glob(f"{index:02d}_{app._safe_filename(beat_id)}.*")
            )
            if matches:
                rendered["keyframe_record"] = app._media_record(matches[0], "intro_keyframe")
                rendered["image_prompt"] = str(rendered["keyframe_record"].get("prompt") or "")
                rendered["image_prompt_url"] = str(rendered["keyframe_record"].get("prompt_url") or "")
            videos = sorted((run_dir / "intro" / "beats").glob(f"{index:02d}_{app._safe_filename(beat_id)}.*"))
            videos = [path for path in videos if "_raw" not in path.stem]
            if videos:
                rendered["video_record"] = app._media_record(videos[0], "intro_beat_video")
                raw_video = videos[0].with_name(f"{videos[0].stem}_raw{videos[0].suffix}")
                raw_record = app._media_record(raw_video, "intro_beat_raw") if raw_video.is_file() else {}
                rendered["i2v_prompt"] = str(raw_record.get("prompt") or "")
                rendered["i2v_prompt_url"] = str(raw_record.get("prompt_url") or "")
        if rendered_by_id:
            intro["generated_beats"] = sorted(
                rendered_by_id.values(),
                key=lambda item: (
                    int(item.get("index") or 10_000),
                    str(item.get("id") or ""),
                ),
            )
        variants_root = run_dir / "intro" / "variants"
        variants_by_beat: dict[str, list[dict[str, Any]]] = {}
        if variants_root.is_dir():
            for metadata_path in sorted(variants_root.glob("*/*/metadata.json"), reverse=True):
                with contextlib.suppress(Exception):
                    metadata = app.read_json(metadata_path)
                    if not isinstance(metadata, dict):
                        continue
                    version_dir = metadata_path.parent
                    record = dict(metadata)
                    keyframes = intro_keyframe_files(version_dir.glob("keyframe.*"))
                    videos = sorted(version_dir.glob("video.*"))
                    if keyframes:
                        record["keyframe_record"] = app._media_record(keyframes[0], "intro_keyframe_variant")
                    if videos:
                        record["video_record"] = app._media_record(videos[0], "intro_video_variant")
                    current_path = metadata_path.parent.parent / "current_version.json"
                    if current_path.is_file():
                        current = app.read_json(current_path)
                        record["is_current"] = str(current.get("version_id") or "") == str(record.get("version_id") or "")
                    variants_by_beat.setdefault(str(record.get("beat_id") or ""), []).append(record)
        if variants_by_beat:
            intro["beat_versions"] = variants_by_beat
        title_raw = next(iter(sorted((run_dir / "intro" / "beats").glob("*_title_raw.mp4"))), None)
        if title_raw:
            title_record = app._media_record(title_raw, "intro_title_raw")
            title_video = title_raw.with_name(title_raw.name.replace("_raw.mp4", ".mp4"))
            intro["title_beat"] = {
                "video_record": app._media_record(title_video, "intro_title") if title_video.is_file() else None,
                "i2v_prompt": str(title_record.get("prompt") or ""),
                "i2v_prompt_url": str(title_record.get("prompt_url") or ""),
            }
        if isinstance(intro.get("intro_audio"), dict):
            intro_audio_metadata = (
                intro["intro_audio"].get("metadata")
                if isinstance(intro["intro_audio"].get("metadata"), dict)
                else {}
            )
            intro["narration_text"] = str(
                intro_audio_metadata.get("text")
                or intro.get("narration")
                or ""
            )
            narration_delivery = intro_audio_metadata.get("narration_delivery") or []
            if isinstance(narration_delivery, str):
                narration_delivery = [narration_delivery]
            intro["narration_delivery"] = [
                str(value) for value in narration_delivery if str(value).strip()
            ] if isinstance(narration_delivery, list) else []
            intro["narration_style"] = dict(
                intro_audio_metadata.get("narration_style") or {}
            )
            intro["narration_voice_id"] = str(intro_audio_metadata.get("voice_id") or "")
            intro["narration_voice_selection"] = str(
                intro_audio_metadata.get("voice_selection") or ""
            )
            intro["narration_voice_brief"] = str(
                intro_audio_metadata.get("voice_design_brief") or ""
            )
            intro["narration_voice_design_prompt"] = str(
                intro_audio_metadata.get("voice_design_prompt") or ""
            )
            intro["narration_voice_design_model"] = str(
                intro_audio_metadata.get("voice_design_model_id") or ""
            )
            intro["narration_request_text"] = str(
                intro_audio_metadata.get("request_text")
                or intro["narration_text"]
            )
            # Backward-compatible field used by older frontend builds.
            intro["narration_prompt"] = intro["narration_request_text"]
            intro["intro_audio"]["prompt_preview"] = "旁白正文与表演方向"
            intro["intro_audio"]["prompt"] = intro["narration_request_text"]
        if isinstance(intro.get("intro_clip"), dict):
            beat_count = len(intro.get("generated_beats") or [])
            intro["intro_clip"]["prompt_preview"] = (
                f"{beat_count} 段动态闪回 + 标题落版"
                if beat_count
                else "动态闪回 + 标题落版"
            )
            # This clip is an edit assembled from separately generated assets. The
            # exact prompt for each beat is exposed beside that beat; concatenating
            # them here creates a mega-prompt that was never sent to any model.
            intro["intro_clip"].pop("prompt", None)
            intro["intro_clip"]["narration_prompt"] = intro.get("narration_prompt", "")
            intro["intro_clip"]["generated_beats"] = intro.get("generated_beats", [])
            intro["intro_clip"]["title_beat"] = intro.get("title_beat", {})
        return intro

    def _manifest_media_record(self, run_dir: Path, manifest: dict[str, Any], key: str, kind: str) -> dict[str, Any] | None:
        app = self.application
        item = manifest.get(key) if isinstance(manifest, dict) else None
        if not isinstance(item, dict):
            return None
        raw_path = str(item.get("path") or "").strip()
        if not raw_path:
            return None
        path = Path(raw_path)
        if not path.is_absolute():
            path = (app.ROOT / path).resolve()
        if not path.exists() and not raw_path.startswith(str(run_dir)):
            candidate = (run_dir / raw_path).resolve()
            if candidate.exists():
                path = candidate
        if not path.exists() or not path.is_file():
            return None
        record = app._media_record(path, kind)
        saved_item: dict[str, Any] = {}
        metadata_path = Path(str(path) + ".metadata.json")
        if metadata_path.is_file():
            with contextlib.suppress(Exception):
                loaded = app.read_json(metadata_path)
                if isinstance(loaded, dict):
                    saved_item = loaded
        saved_metadata = (
            saved_item.get("metadata")
            if isinstance(saved_item.get("metadata"), dict)
            else {}
        )
        item_metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        metadata = {**saved_metadata, **item_metadata}
        if metadata:
            record["metadata"] = metadata
        provider = str(item.get("provider") or "")
        if provider.lower() == "existing":
            provider = str(saved_item.get("provider") or provider)
        if provider:
            record["provider"] = provider
        return record
