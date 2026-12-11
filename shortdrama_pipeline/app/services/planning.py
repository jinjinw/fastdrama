"""Plan creation, production preparation, editable plans, and plan invalidation."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any
from shortdrama_pipeline.app.runtime_config import OUTPUT_ASPECT_RATIOS
from shortdrama_pipeline.core.io_utils import read_json_with_revision
from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.core.run_artifacts import LAST_PLAN_CHANGE_PATH
from shortdrama_pipeline.core.workflow_errors import UserInputError
from shortdrama_pipeline.production.pipeline import ShortDramaPipeline
from shortdrama_pipeline.providers.compatible.planning_support import _dialogue_script_hash


class AppPlanningService:
    def __init__(self, application: Any) -> None:
        self.application = application

    def _create_plan(self, request: str, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        body.update(app._requested_shot_duration_overrides(request, body))
        series_context = app._series_context(run_id)
        if body.get("target_aspect_ratio") is None:
            runtime = app._runtime_config_payload(app._run_dir(run_id))
            series_style = series_context.get("art_style") or {}
            inherited_ratio = runtime.get("target_aspect_ratio") or series_style.get("aspect_ratio")
            if inherited_ratio in OUTPUT_ASPECT_RATIOS:
                body["target_aspect_ratio"] = inherited_ratio
        config = app._config_from_body(body)
        planner = config["planner"]
        if planner.get("provider") != "mock" and "model" in planner and not str(planner["model"] or "").strip():
            raise UserInputError(
                "Set SHORTDRAMA_LLM_MODEL in api.env or planner.model in the selected profile."
            )
        if body.get("reply_language") in ("zh", "en"):
            config.setdefault("planner", {})["default_output_language"] = body["reply_language"]
        if series_context:
            config.setdefault("planner", {})["series_context"] = series_context
            from shortdrama_pipeline.core.series import EPISODE_PATH, atomic_json, episode_metadata
            episode = episode_metadata(app._run_dir(run_id))
            episode["binding_status"] = "pending" if episode["catalog"] else "not_required"
            atomic_json(app._run_dir(run_id) / EPISODE_PATH, episode)
        original_user_request = str(body.get("original_request") or "").strip()
        if original_user_request:
            config.setdefault("planner", {})["verbatim_user_request"] = original_user_request
        reference_video_evidence = body.get("reference_video_evidence")
        if isinstance(reference_video_evidence, str) and reference_video_evidence.strip():
            config.setdefault("planner", {})["reference_video_evidence"] = reference_video_evidence.strip()
        app._attach_job_cancel_check(config, body)
        config.setdefault("output", {})["overwrite"] = True
        delivery_type = body.get("delivery_promise_type", "generated_motion")
        if delivery_type not in {"planning_only", "generated_motion"}:
            raise ValueError("unsupported planning delivery_promise_type")
        config["output"]["delivery_promise_type"] = delivery_type
        job_id = str(body.get("_job_id") or "")
        # The H3 runtime choice is already fixed by the request config; it does not
        # depend on the generated story.  Start the cold worker pool while the LLM
        # is planning so model loading is off the later video critical path.
        plan_runtime_executor, plan_runtime_future = (None, None)
        if delivery_type == "generated_motion":
            plan_runtime_executor, plan_runtime_future = app._start_h3_worker_prewarm(
                config,
                job_id=job_id,
                message="已与故事策划并行启动 H3 worker 预热",
            )
        if plan_runtime_executor is not None and plan_runtime_future is not None:
            def finish_plan_prewarm(future: Any) -> None:
                try:
                    error = future.exception()
                    if error is not None:
                        app._append_job_event(
                            job_id,
                            "runtime_prewarm_failed",
                            f"策划阶段模型预热未完成，生成阶段将继续重试：{error}",
                            stage="runtime",
                        )
                finally:
                    plan_runtime_executor.shutdown(wait=False)

            # Keep the executor alive after the planning job finishes; the worker
            # launch commonly takes longer than planning itself.
            plan_runtime_future.add_done_callback(finish_plan_prewarm)
        pipeline = app.ShortDramaPipeline(config)
        manifest = pipeline.plan_only(request, run_id=run_id)
        if series_context and not manifest.get("planning_draft"):
            app._bind_series_plan(run_id, pipeline, config)
            app._append_job_event(job_id, "series_assets_bound", "剧集素材已绑定，沿用已保存的人物、音色、场景与道具", stage="plan")
        requested_shot_count = int(body.get("shot_count") or 0)
        if requested_shot_count and not manifest.get("planning_draft"):
            plan_path = app._run_dir(run_id) / "plan.json"
            with contextlib.suppress(Exception):
                actual_shot_count = len(app.read_json(plan_path).get("shots") or [])
                if actual_shot_count != requested_shot_count:
                    message = (
                        f"你要求 {requested_shot_count} 镜，但该故事按只听台词也能理解的容量需要 "
                    f"{actual_shot_count} 镜；已自动调整为 {actual_shot_count} 镜。"
                    )
                    app.ensure_dir(app._run_dir(run_id) / "reports")
                    app.write_json(
                        app._run_dir(run_id) / "reports" / "shot_count_decision.json",
                        {
                            "requested": requested_shot_count,
                            "actual": actual_shot_count,
                            "strict": bool(body.get("strict_shot_count", False)),
                            "reason": "preserve audible causal clarity",
                            "message": message,
                        },
                    )
                    app._append_job_event(
                        job_id,
                        "shot_count_adjusted",
                        message,
                        stage="plan",
                        metadata={
                            "requested_shot_count": requested_shot_count,
                            "actual_shot_count": actual_shot_count,
                        },
                    )
        app._bind_run_config(app._run_dir(run_id), body)
        original_request = str(body.get("original_request") or "").strip()
        if original_request:
            app._apply_request_metadata_to_run(app._run_dir(run_id), original_request=original_request, planner_request=request)
            manifest_path = app._run_dir(run_id) / "manifest.json"
            if manifest_path.exists():
                with contextlib.suppress(Exception):
                    loaded_manifest = app.read_json(manifest_path)
                    if isinstance(loaded_manifest, dict):
                        manifest = loaded_manifest
        result = {"manifest": manifest, "run": app._run_payload(run_id)}
        if manifest.get("planning_draft"):
            result["planning_draft"] = manifest["planning_draft"]
        return result

    def _apply_request_metadata_to_run(self, run_dir: Path, *, original_request: str, planner_request: str) -> None:
        app = self.application
        original_request = str(original_request or "").strip()
        planner_request = str(planner_request or "").strip()
        if not original_request:
            return
        manifest_path = run_dir / "manifest.json"
        manifest = app.read_json(manifest_path) if manifest_path.exists() else {}
        if not isinstance(manifest, dict):
            manifest = {}
        plan_path = run_dir / "plan.json"
        if plan_path.exists() and not manifest.get("planning_draft"):
            with contextlib.suppress(Exception):
                plan_data = app.read_json(plan_path)
                if isinstance(plan_data, dict):
                    plan_changed = False
                    if str(plan_data.get("original_request") or "") != original_request:
                        plan_data["original_request"] = original_request
                        plan_changed = True
                    if planner_request and "request" not in plan_data:
                        plan_data["request"] = planner_request
                        plan_changed = True
                    # plan_only already writes these exact values for ordinary
                    # frontend requests. Replacing an identical plan.json still
                    # advances its mtime, invalidates the production-graph
                    # sentinel, and makes _run_payload rebuild every derived
                    # artifact on Lustre. Preserve the authoritative mtime unless
                    # metadata actually changed.
                    if plan_changed:
                        app.write_json(plan_path, plan_data)
                        with contextlib.suppress(Exception):
                            app.write_text(
                                run_dir / "plan.md",
                                app.StoryPlan.from_dict(plan_data).to_markdown(),
                            )
        manifest_changed = False
        if str(manifest.get("original_request") or "") != original_request:
            manifest["original_request"] = original_request
            manifest_changed = True
        if planner_request and planner_request != original_request:
            if str(manifest.get("planner_request") or "") != planner_request:
                manifest["planner_request"] = planner_request
                manifest_changed = True
        elif "planner_request" in manifest:
            manifest.pop("planner_request", None)
            manifest_changed = True
        if manifest_changed:
            app.write_json(manifest_path, manifest)

    def _prepare_production_plan(self,
        run_dir: Path,
        plan: StoryPlan,
        pipeline: ShortDramaPipeline,
        config: dict[str, Any],
        *,
        job_id: str = "",
        batch_ready_callback: Any = None,
    ) -> StoryPlan:
        app = self.application
        cache_path = run_dir / "artifacts" / "production_plan.json"
        cache_was_missing = not cache_path.exists()
        if cache_was_missing:
            app._append_job_event(
                job_id,
                "stage_started",
                "正在按当前生产模式准备翻译、音色与表演参数",
                stage="production_prep",
            )
        prepared = pipeline.prepare_plan_for_production(
            plan,
            run_dir,
            batch_ready_callback=batch_ready_callback,
        )
        app.materialize_plan_external_references(prepared, run_dir, config)
        prepared.validate()
        if cache_was_missing:
            app._append_job_event(
                job_id,
                "stage_complete",
                "生产参数已准备完成",
                stage="production_prep",
            )
        return prepared

    def _save_plan(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        run_id = app._clean_run_id(run_id)
        run_dir = app.ensure_dir(app._run_dir(run_id))
        lock_path = run_dir / "artifacts" / ".plan-save.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._save_plan_locked(run_id, run_dir, body)

    def _save_plan_locked(self, run_id: str, run_dir: Path, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        previous_plan: app.StoryPlan | None = None
        revision = None
        with contextlib.suppress(OSError, TypeError, ValueError):
            previous_data, revision = read_json_with_revision(run_dir / "plan.json")
            previous_plan = app.StoryPlan.from_dict(previous_data)
        plan_data = body.get("plan")
        if not isinstance(plan_data, dict):
            raise UserInputError("请提交有效的策划数据")
        try:
            plan = app.StoryPlan.from_dict(plan_data, resolve_asset_aliases=False)
            plan.intro.sync_derived_fields()
            plan.validate()
        except (ValueError, TypeError) as error:
            raise UserInputError(f"策划无法保存，请检查填写内容。{error}") from error
        self._refresh_authored_dialogue_lock(plan)
        if previous_plan is not None and previous_plan.to_core_dict() == plan.to_core_dict():
            # Clicking Continue/Generate saves the current form as well. A
            # no-op save must not invalidate covers, cached production details,
            # or an image the user just uploaded and accepted.
            return {"ok": True, "run": app._run_payload(run_id)}
        if body.get("plan_revision") is not None and body["plan_revision"] != revision:
            raise UserInputError(
                "这份策划已有更新。当前修改仍留在编辑器里。可先保留你的修改，再用「撤回未保存修改」加载最新版。",
                status=409,
            )
        if previous_plan is not None:
            app.sync_run_artifacts(run_dir)
        cover_title_only = bool(
            previous_plan is not None
            and app._cover_title_is_only_plan_change(previous_plan, plan)
        )
        plan_path = run_dir / "plan.json"
        changed_at = time.time()
        app.write_json(plan_path, plan.to_core_dict())
        _, saved_revision = read_json_with_revision(plan_path)
        app.write_json(
            run_dir / LAST_PLAN_CHANGE_PATH,
            {
                "schema_version": 1,
                "changed_at": changed_at,
                "plan_revision": saved_revision,
                "changed_fields": (
                    ["intro.cover_title"] if cover_title_only else ["*"]
                ),
            },
        )
        if previous_plan is not None:
            app._archive_removed_plan_artifacts(run_dir, previous_plan, plan)
        if not (
            cover_title_only
            and previous_plan is not None
            and app._refresh_cached_production_plan_cover_title(
                run_dir,
                previous_plan=previous_plan,
                current_plan=plan,
            )
        ):
            if not self._refresh_local_geometry_cache(run_dir, previous_plan, plan):
                app.ShortDramaPipeline.invalidate_production_plan(run_dir)
        app.write_plan_review(run_dir, plan)
        app.write_text(run_dir / "plan.md", plan.to_markdown())
        return {"ok": True, "run": app._run_payload(run_id)}

    def _cover_title_is_only_plan_change(self, previous: StoryPlan, current: StoryPlan) -> bool:
        """Return true when an edit belongs exclusively to the delivery-title branch."""
        previous_payload = previous.to_core_dict()
        current_payload = current.to_core_dict()
        previous_intro = previous_payload.get("intro")
        current_intro = current_payload.get("intro")
        if not isinstance(previous_intro, dict) or not isinstance(current_intro, dict):
            return False
        previous_title = str(previous_intro.get("cover_title") or "").strip()
        current_title = str(current_intro.get("cover_title") or "").strip()
        if not previous_title or not current_title or previous_title == current_title:
            return False
        previous_intro["cover_title"] = ""
        current_intro["cover_title"] = ""
        return previous_payload == current_payload

    def _last_plan_change_is_cover_title_only(self, run_dir: Path) -> bool:
        app = self.application
        path = run_dir / LAST_PLAN_CHANGE_PATH
        if not path.is_file():
            return False
        try:
            payload = app.read_json(path)
        except (OSError, TypeError, ValueError):
            return False
        return bool(
            isinstance(payload, dict)
            and payload.get("changed_fields") == ["intro.cover_title"]
        )

    def _refresh_cached_production_plan_cover_title(self,
        run_dir: Path,
        *,
        previous_plan: StoryPlan,
        current_plan: StoryPlan,
    ) -> bool:
        """Retarget an enriched production plan without rerunning GPT enrichment."""
        app = self.application
        cache_path = run_dir / "artifacts" / "production_plan.json"
        if not cache_path.is_file():
            return False
        try:
            cache = app.read_json(cache_path)
            cached_payload = cache.get("plan") if isinstance(cache, dict) else None
            if not isinstance(cached_payload, dict):
                return False
            old_title = str(previous_plan.intro.cover_title or "").strip()
            new_title = str(current_plan.intro.cover_title or "").strip()

            def replace_intro_title(value: Any) -> Any:
                if isinstance(value, dict):
                    return {key: replace_intro_title(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [replace_intro_title(item) for item in value]
                if isinstance(value, str) and old_title:
                    return value.replace(old_title, new_title)
                return value

            cached_intro = cached_payload.get("intro")
            if not isinstance(cached_intro, dict):
                return False
            cached_payload["intro"] = replace_intro_title(cached_intro)
            cached_payload["intro"]["cover_title"] = new_title
            prepared = app.StoryPlan.from_dict(cached_payload)
            prepared.validate()
            source_payload = current_plan.to_core_dict()
            cache["source_fingerprint"] = hashlib.sha256(
                json.dumps(source_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()
            cache["plan"] = prepared.to_dict()
            cache["updated_at"] = time.time()
            cache["retargeted_fields"] = ["intro.cover_title"]
            app.write_json(cache_path, cache)
            return True
        except (OSError, TypeError, ValueError, KeyError):
            return False

    def _archive_removed_plan_artifacts(self,
        run_dir: Path,
        previous: StoryPlan,
        current: StoryPlan,
    ) -> None:
        """Remove deleted plan entities from the live asset namespace without data loss."""
        app = self.application
        current_ids = {
            "subject": {item.id for item in current.subjects},
            "prop": {item.id for item in current.props},
            "scene": {item.id for item in current.scenes},
            "shot": {item.id for item in current.shots},
        }
        previous_items = {
            "subject": previous.subjects,
            "prop": previous.props,
            "scene": previous.scenes,
            "shot": previous.shots,
        }
        removed = {
            kind: [item for item in items if item.id not in current_ids[kind]]
            for kind, items in previous_items.items()
        }
        if not any(removed.values()):
            return

        archive_root = app.ensure_dir(
            run_dir / "artifacts" / "deleted" / time.strftime("%Y%m%d_%H%M%S")
        )

        def archive(path: Path) -> None:
            if not path.exists():
                return
            with contextlib.suppress(ValueError):
                relative = path.relative_to(run_dir)
                destination = archive_root / relative
                app.ensure_dir(destination.parent)
                if destination.exists():
                    destination = destination.with_name(f"{destination.name}.{uuid.uuid4().hex[:8]}")
                shutil.move(str(path), str(destination))

        asset_dirs = {
            "subject": run_dir / "assets" / "subjects",
            "prop": run_dir / "assets" / "props",
            "scene": run_dir / "assets" / "scenes",
        }
        for kind in ("subject", "prop", "scene"):
            for item in removed[kind]:
                safe_id = app._safe_filename(item.id)
                for path in asset_dirs[kind].glob(f"{safe_id}.*"):
                    archive(path)
                archive(run_dir / "image_attempts" / kind / safe_id)

        for shot in removed["shot"]:
            safe_id = app._safe_filename(shot.id)
            for directory in (run_dir / "storyboard", run_dir / "clips"):
                for path in directory.glob(f"*_{safe_id}.*"):
                    archive(path)
            archive(run_dir / "image_attempts" / "storyboard" / safe_id)
            for path in (run_dir / "qa" / "clips").glob(f"{safe_id}*"):
                archive(path)

        removed_subject_names = {
            str(item.name or "").strip()
            for item in removed["subject"]
            if str(item.name or "").strip()
        }
        for name in removed_subject_names:
            for path in (run_dir / "audio" / "voice_references").glob(f"{name}_*"):
                archive(path)
        voice_map_path = app._character_voice_map_path(run_dir)
        if removed_subject_names and voice_map_path.is_file():
            with contextlib.suppress(Exception):
                voice_map = app.read_json(voice_map_path)
                assignments = voice_map.get("assignments") if isinstance(voice_map, dict) else None
                if isinstance(assignments, dict):
                    for name in removed_subject_names:
                        assignments.pop(name, None)
                    app.write_json(voice_map_path, voice_map)

    def _update_run_config(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        run_id = app._clean_run_id(run_id)
        run_dir = app._run_dir(run_id)
        if not run_dir.exists():
            raise FileNotFoundError(f"missing run: {run_id}")
        if not str(body.get("config") or "").strip():
            raise ValueError("config is required")
        app._bind_run_config(run_dir, body)
        return {"ok": True, "runtime_config": app._runtime_config_payload(run_dir)}

    def _patch_plan(self, run_id: str, operations: list[Any]) -> dict[str, Any]:
        app = self.application
        run_id = app._clean_run_id(run_id)
        run_dir = app.ensure_dir(app._run_dir(run_id))
        plan_path = run_dir / "plan.json"
        if not plan_path.exists():
            raise FileNotFoundError(f"missing plan.json for run {run_id}; generate a complete plan first")
        data, revision = read_json_with_revision(plan_path)
        if not isinstance(data, dict):
            raise ValueError("plan.json must be a JSON object")
        updated = app.apply_json_patch(data, operations)
        return self._save_plan(run_id, {"plan": updated, "plan_revision": revision})

    @staticmethod
    def _refresh_authored_dialogue_lock(plan: StoryPlan) -> None:
        """An explicit editor/patch save establishes the new spoken contract.

        Production enrichment must still verify this hash, never refresh it.
        Deleting/reordering a shot or editing a line otherwise leaves a hash
        describing the old script and makes legitimate UI edits unrenderable.
        """
        if plan.dialogue_strategy.get("dialogue_locked"):
            plan.dialogue_strategy["dialogue_script_hash"] = _dialogue_script_hash(plan)

    def _refresh_local_geometry_cache(self, run_dir: Path, previous: StoryPlan | None,
                                      current: StoryPlan) -> bool:
        """Local geometry or intro edits preserve unrelated translations and voices."""
        app = self.application
        cache_path = run_dir / 'artifacts' / 'production_plan.json'
        if previous is None or not cache_path.exists():
            return False
        before, after = previous.to_core_dict(), current.to_core_dict()
        old_intro, new_intro = before.pop('intro'), after.pop('intro')
        old_shots, new_shots = before.pop('shots'), after.pop('shots')
        if before != after or len(old_shots) != len(new_shots):
            return False
        allowed = {'visual_directive', 'world_blocking', 'blocking_change'}
        changed = []
        for old, new in zip(old_shots, new_shots):
            if {k: v for k, v in old.items() if k not in allowed} != {
                    k: v for k, v in new.items() if k not in allowed}:
                return False
            if old != new:
                changed.append(new['id'])
        cache = app.read_json(cache_path)
        fingerprint = lambda plan: hashlib.sha256(json.dumps(
            plan.to_core_dict(), ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()
        if cache.get('source_fingerprint') != fingerprint(previous):
            return False
        cached = app.StoryPlan.from_dict(cache['plan'])
        if old_intro != new_intro:
            intro = cached.to_dict()['intro']
            for field in old_intro.keys() | new_intro.keys():
                if old_intro.get(field) != new_intro.get(field):
                    if field in new_intro:
                        intro[field] = new_intro[field]
                    else:
                        intro.pop(field, None)
            cached.intro = type(cached.intro).from_dict(intro)
        for shot in cached.shots:
            if shot.id in changed:
                source = next(s for s in current.shots if s.id == shot.id)
                shot.visual_directive = source.visual_directive.copy()
                shot.i2v_direction_en.pop('composition', None)
        cached.validate()
        cache['plan'] = cached.to_dict()
        cache['source_fingerprint'] = fingerprint(current)
        app.write_json(cache_path, cache)
        return True
