"""Submit planning, generation, asset, clip, intro, and finalization jobs."""
from __future__ import annotations

import fcntl
import hashlib
import json
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any
from shortdrama_pipeline.core.workflow_errors import UserInputError


class JobDispatchService:
    def __init__(self, application: Any) -> None:
        self.application = application
        self._generate_submission_lock = threading.Lock()
        self._unwritten_receipts: dict[Path, dict[str, Any]] = {}

    def _submit_project_job(
        self, run_id: str, route: str, body: dict[str, Any], submit: Callable[[], dict[str, Any]]
    ) -> dict[str, Any]:
        """Return the same job for repeated submissions of a browser action."""
        request_id = body.pop("client_request_id", None)
        if request_id is None:
            return submit()
        try:
            receipt_id = uuid.UUID(str(request_id)).hex
        except ValueError as error:
            raise UserInputError("请求标识无效，请刷新项目后重试") from error
        app = self.application
        run_id = app._clean_run_id(run_id)
        if not app._run_dir(run_id).is_dir():
            raise UserInputError("项目不存在", status=404)
        connection_fields = {"_server_base_url", "api_key", "tts_api_key", "bgm_api_key"}
        parameters = {key: value for key, value in body.items() if key not in connection_fields}
        fingerprint = hashlib.sha256(
            json.dumps([route, parameters], sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        directory = app.ensure_dir(app._job_store_dir(run_id) / ".submission-receipts")
        path = directory / f"{receipt_id}.json"
        with (directory / ".lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            receipt = self._unwritten_receipts.get(path)
            if receipt is None:
                try:
                    receipt = app.read_json(path)
                except FileNotFoundError:
                    pass
            if receipt is not None:
                if receipt["fingerprint"] != fingerprint:
                    raise UserInputError("这个请求标识已用于另一项操作，请重新提交", status=409)
                return receipt["result"]
            result = submit()
            receipt = {"fingerprint": fingerprint, "result": result}
            try:
                app.write_json(path, receipt)
            except OSError:
                # The job was already queued. Keep its receipt available if shared storage fails.
                self._unwritten_receipts[path] = receipt
            return result

    def _start_plan_job(self, body: dict[str, Any]) -> dict[str, Any]:
        # Legacy API clients retain their video-workflow default. Agent callers
        # must provide an explicit LLM decision; CLI callers use their command.
        app = self.application
        delivery_type = body.get("delivery_promise_type", "generated_motion")
        if delivery_type not in {"planning_only", "generated_motion"}:
            raise ValueError("unsupported planning delivery_promise_type")
        request = str(body.get("request", "")).strip()
        if not request:
            raise ValueError("request is required")
        run_id = str(body.get("run_id") or app.make_run_id(request)).strip()
        run_id = app._clean_run_id(run_id)
        job_id = app._create_job("plan", run_id)
        body["_job_id"] = job_id

        def work() -> None:
            app._run_job(
                job_id,
                lambda: app._create_plan(request, run_id, body),
            )

        threading.Thread(target=work, daemon=True).start()
        return {"job_id": job_id, "run_id": run_id}

    def _record_video_delivery_goal(self, run_dir: Path) -> None:
        """A video-generation command explicitly advances a previously plan-only goal."""
        app = self.application
        manifest_path = run_dir / "manifest.json"
        manifest = app.read_json(manifest_path) if manifest_path.exists() else {}
        if manifest.get("delivery_promise_type") != "generated_motion":
            manifest["delivery_promise_type"] = "generated_motion"
            app.write_json(manifest_path, manifest)

    def _start_generate_job(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        run_id = app._clean_run_id(run_id)
        run_dir = app._run_dir(run_id)
        if not (run_dir / "plan.json").exists():
            raise FileNotFoundError(f"missing plan.json for run {run_id}")
        app._require_production_ready(run_dir)
        with self._generate_submission_lock:
            active = next((job for job in app._active_project_jobs(run_id) if job["kind"] == "generate"), None)
            if active:
                requested = str(body.get("config") or "").strip()
                current = str(app._runtime_config_payload(run_dir).get("config") or "")
                if (
                    body.get("force_regenerate")
                    or body.get("selected_assets")
                    or (requested and requested != current)
                ):
                    raise UserInputError(
                        "本项目已有完整生成任务，请等它结束后再重新生成、应用参考图或切换模式。",
                        status=409,
                    )
                return {"job_id": active["job_id"], "run_id": run_id, "reused": True}
            body = app._bind_run_config(run_dir, body)
            app._record_video_delivery_goal(run_dir)
            job_id = app._create_job("generate", run_id)
        body["_job_id"] = job_id

        def work() -> None:
            app._run_job(job_id, lambda: app._generate_video(run_id, body))

        threading.Thread(target=work, daemon=True).start()
        return {"job_id": job_id, "run_id": run_id}

    def _start_stage_job(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        run_id = app._clean_run_id(run_id)
        run_dir = app._run_dir(run_id)
        if not (run_dir / "plan.json").exists():
            raise FileNotFoundError(f"missing plan.json for run {run_id}")
        app._require_production_ready(run_dir)
        body = app._bind_run_config(run_dir, body)
        stage = str(body.get("stage", "")).strip()
        if stage not in {"reference_assets", "subjects", "props", "scenes", "storyboards", "clips", "final"}:
            raise ValueError("stage must be subjects, props, scenes, storyboards, clips, or final")
        reference_bindings = app._bind_selected_agent_references_to_plan(
            run_dir,
            body,
            app._config_from_body(body),
        )
        if reference_bindings:
            # An explicitly uploaded reference changes the visual contract.  A
            # non-forced stage would otherwise reuse artifacts created before the
            # binding and make the successful upload appear to have been ignored.
            body["force_regenerate"] = True
            body["_agent_reference_bindings"] = reference_bindings
        job_id = app._create_job(f"stage:{stage}", run_id)
        if stage in {"clips", "final"}:
            app._record_video_delivery_goal(run_dir)
        body["_job_id"] = job_id

        def work() -> None:
            app._run_job(job_id, lambda: app._generate_stage(run_id, body))

        threading.Thread(target=work, daemon=True).start()
        return {"job_id": job_id, "run_id": run_id, "stage": stage}

    def _start_asset_job(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        run_id = app._clean_run_id(run_id)
        run_dir = app._run_dir(run_id)
        if not (run_dir / "plan.json").exists():
            raise FileNotFoundError(f"missing plan.json for run {run_id}")
        app._require_production_ready(run_dir)
        body = app._bind_run_config(run_dir, body)
        job_id = app._create_job("asset", run_id)
        body["_job_id"] = job_id

        def work() -> None:
            app._run_job(job_id, lambda: app._regenerate_asset(run_id, body))

        threading.Thread(target=work, daemon=True).start()
        return {"job_id": job_id, "run_id": run_id}

    def _start_clip_job(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        run_id = app._clean_run_id(run_id)
        run_dir = app._run_dir(run_id)
        if not (run_dir / "plan.json").exists():
            raise FileNotFoundError(f"missing plan.json for run {run_id}")
        app._require_production_ready(run_dir)
        preview = bool(body.get("preview"))
        if preview:
            plan = app.StoryPlan.from_dict(app.read_json(run_dir / "plan.json"))
            app._find_shot(plan, str(body.get("id") or ""))
        body = app._bind_run_config(run_dir, body)
        job_id = app._create_job("preview" if preview else "clip", run_id)
        app._record_video_delivery_goal(run_dir)
        body["_job_id"] = job_id

        def work() -> None:
            generate = app._preview_shot if preview else app._rebuild_clip
            app._run_job(job_id, lambda: generate(run_id, body))

        threading.Thread(target=work, daemon=True).start()
        return {"job_id": job_id, "run_id": run_id}

    def _start_final_job(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        run_id = app._clean_run_id(run_id)
        run_dir = app._run_dir(run_id)
        if not (run_dir / "plan.json").exists():
            raise FileNotFoundError(f"missing plan.json for run {run_id}")
        app._require_production_ready(run_dir)
        body = app._bind_run_config(run_dir, body)
        job_id = app._create_job("final", run_id)
        app._record_video_delivery_goal(run_dir)
        body["_job_id"] = job_id

        def work() -> None:
            app._run_job(job_id, lambda: app._rebuild_final_with_job_events(run_id, body, job_id))

        threading.Thread(target=work, daemon=True).start()
        return {"job_id": job_id, "run_id": run_id}

    def _start_intro_beat_job(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        run_id = app._clean_run_id(run_id)
        run_dir = app._run_dir(run_id)
        if not (run_dir / "plan.json").exists():
            raise FileNotFoundError(f"missing plan.json for run {run_id}")
        app._require_production_ready(run_dir)
        beat_id = str(body.get("beat_id") or "").strip()
        target = str(body.get("target") or "keyframe").strip().lower()
        if not beat_id:
            raise ValueError("beat_id is required")
        if target not in {"keyframe", "video"}:
            raise ValueError("target must be keyframe or video")
        plan = app._intro_regeneration_plan(run_dir)
        index, safe_id = app._intro_beat_identity(plan, beat_id)
        if target == "video":
            version_id = str(body.get("version_id") or "").strip()
            app._require_intro_beat_keyframe(run_dir, index, safe_id, version_id)
        body = app._bind_run_config(run_dir, body)
        body.update({"beat_id": beat_id, "target": target})
        job_id = app._create_job(f"intro_beat:{target}", run_id)
        body["_job_id"] = job_id

        def work() -> None:
            app._run_job(job_id, lambda: app._regenerate_intro_beat(run_id, body))

        threading.Thread(target=work, daemon=True).start()
        return {"job_id": job_id, "run_id": run_id, "beat_id": beat_id, "target": target}
