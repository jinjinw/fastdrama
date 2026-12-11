"""Publish accepted planning results without changing the planning requests."""
from __future__ import annotations

import copy
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from shortdrama_pipeline.core.io_utils import read_json, write_json

PROGRESS_PATH = "artifacts/planning_progress.json"
PLANNING_STEPS = (
    ("story", "故事梗概"),
    ("screenplay", "剧本与台词"),
    ("assets", "人物、场景与道具设定"),
    ("shots", "分镜安排"),
)


def read_planning_progress(run_dir: Path) -> dict[str, Any]:
    """Read one small snapshot, never crawl planning reports during UI polling."""
    try:
        value = read_json(Path(run_dir) / PROGRESS_PATH)
    except (OSError, ValueError):
        return {}
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        return {}
    if value.get("run_id") != Path(run_dir).name or not isinstance(value.get("steps"), list):
        return {}
    return value


def planning_progress(options: dict[str, Any]) -> PlanningProgress | None:
    value = options.get("_planning_progress")
    return value if isinstance(value, PlanningProgress) else None


class PlanningProgress:
    """A run-local, thread-safe view of real results; not a production plan."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self._lock = threading.RLock()
        self._active = ""
        self._best_screenplay: tuple[tuple[float, int], dict[str, Any], str] | None = None
        self._batches: set[int] = set()
        self.data: dict[str, Any] = {
            "schema_version": 1,
            "run_id": self.run_dir.name,
            "revision": uuid.uuid4().hex,
            "status": "running",
            "started_at": time.time(),
            "steps": [
                {"id": identity, "title": title, "status": "pending", "result": None}
                for identity, title in PLANNING_STEPS
            ],
        }
        self._save()

    def _step(self, identity: str) -> dict[str, Any]:
        return next(step for step in self.data["steps"] if step["id"] == identity)

    def _save(self) -> None:
        self.data["updated_at"] = time.time()
        write_json(self.run_dir / PROGRESS_PATH, self.data)

    def start(self, identity: str, *, message: str = "", total: int | None = None) -> None:
        with self._lock:
            step = self._step(identity)
            self._active = identity
            step.setdefault("started_at", time.time())
            step.update(status="running", message=message)
            step.pop("finished_at", None)
            if total is not None:
                self._batches.clear()
                step.update(completed_batches=0, total_batches=total)
            self._save()

    def publish(self, identity: str, result: dict[str, Any], *, message: str = "") -> None:
        """Expose validated intermediate content, still marked as in progress."""
        with self._lock:
            self._step(identity).update(result=copy.deepcopy(result), message=message)
            self._save()

    def complete(self, identity: str, result: dict[str, Any]) -> None:
        with self._lock:
            step = self._step(identity)
            step.update(status="complete", result=copy.deepcopy(result),
                        message="", finished_at=time.time())
            if self._active == identity:
                self._active = ""
            self._save()

    def retry(self, *, operation: str, attempt: int, maximum: int, step_id: str | None = None) -> None:
        with self._lock:
            identity = step_id or self._active
            if not identity:
                return
            step = self._step(identity)
            if step["status"] != "running":
                return
            step.update(operation=operation, attempt=attempt, max_attempts=maximum,
                        message=f"当前局部步骤正在第 {attempt}/{maximum} 次尝试")
            self._save()

    def batch_complete(self, index: int, shot_ids: list[str]) -> None:
        with self._lock:
            self._batches.add(index)
            step = self._step("shots")
            ids = set((step.get("result") or {}).get("completed_shot_ids") or [])
            ids.update(shot_ids)
            step.update(completed_batches=len(self._batches), message="",
                        result={"completed_shot_ids": sorted(ids)})
            self._save()

    def record_screenplay_review(
        self, screenplay: dict[str, Any], *, score: float, issue_count: int, diagnosis: str,
    ) -> None:
        if not screenplay.get("shots"):
            return
        rank = (score, -issue_count)
        with self._lock:
            if self._best_screenplay is None or rank > self._best_screenplay[0]:
                self._best_screenplay = (rank, copy.deepcopy(screenplay), diagnosis[:800])

    def retain_draft(self, issue: dict[str, str]) -> bool:
        with self._lock:
            if self._best_screenplay is not None and issue["code"] == "planning.request_fidelity_failed":
                _, candidate, diagnosis = self._best_screenplay
                self._step("screenplay")["result"] = candidate
                if diagnosis:
                    issue["message"] = diagnosis
            if not any(step.get("result") for step in self.data["steps"]):
                return False
            finished_at = time.time()
            for step in self.data["steps"]:
                if step["status"] == "running":
                    step.update(status="draft" if step.get("result") else "failed",
                                finished_at=finished_at, message="")
            self.data.update(status="draft", finished_at=finished_at, draft_issue=issue)
            self._active = ""
            self._save()
            return True

    def fail(self, *, cancelled: bool = False) -> None:
        with self._lock:
            status = "cancelled" if cancelled else "failed"
            self.data.update(status=status, finished_at=time.time())
            for step in self.data["steps"]:
                if step["status"] == "running":
                    step.update(status=status, finished_at=time.time(),
                                message="本步骤已停止；已完成的结果仍然保留")
            self._active = ""
            self._save()

    def finish(self, plan: Any) -> None:
        """Refresh previews from the final plan, including accepted local repairs."""
        def rows(items: list[Any], fields: tuple[str, ...]) -> list[dict[str, Any]]:
            return [{key: item[key] for key in fields if key in item} for item in items]

        value = plan.to_core_dict()
        subjects = rows(value.get("subjects", []), ("id", "name", "role", "description"))
        scenes = rows(value.get("scenes", []), ("id", "name", "description"))
        props = rows(value.get("props", []), ("id", "name", "description"))
        screenplay_shots = rows(value.get("shots", []), (
            "id", "title", "description", "action", "duration_seconds", "dialogues", "narration",
        ))
        storyboard_shots = rows(value.get("shots", []), (
            "id", "title", "duration_seconds", "scene_id", "subjects", "props",
        ))
        for preview, shot in zip(storyboard_shots, value.get("shots", [])):
            visual = shot.get("visual_directive") or {}
            for key, fields in (
                ("opening_frame", ("description", "subject_ids", "prop_ids", "composition",
                                   "subject_states", "prop_states", "scene_state")),
                ("spatial_state", ("opening_state", "opening_positions", "station_descriptions")),
            ):
                preview[key] = rows([visual.get(key) or {}], fields)[0]
        with self._lock:
            story = dict(self._step("story").get("result") or {})
            story.update(title=value.get("title", ""), summary=value.get("summary", ""))
            outputs = {
                "story": story,
                "screenplay": {"characters": subjects, "shots": screenplay_shots},
                "assets": {"subjects": subjects, "scenes": scenes, "props": props},
                "shots": {"shots": storyboard_shots},
            }
            for identity, result in outputs.items():
                step = self._step(identity)
                # Single-pass providers expose the same actual outputs together;
                # do not invent separate model-call start times for them.
                step.update(status="complete", result=result, message="")
                step.setdefault("finished_at", time.time())
            self.data.update(status="complete", finished_at=time.time())
            self._active = ""
            self._save()
