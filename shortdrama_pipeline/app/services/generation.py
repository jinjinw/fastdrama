"""Run production stages, prewarm workers, and manage shared production resources."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.media.intro import preflight_intro_audio
from shortdrama_pipeline.production.pipeline import ShortDramaPipeline
from .delivery import delivered_run_payload


class GenerationService:
    def __init__(self, application: Any) -> None:
        self.application = application

    def _archive_stale_generation_inputs(
        self, run_id: str, *, job_id: str = "", node_ids: set[str] | None = None
    ) -> None:
        """Keep old media recoverable, but do not reuse invalidated DAG outputs.

        Legacy stage workers reuse files by existence. Move only media explicitly
        marked stale by the dependency graph out of those workers' input paths.
        Accepted uploads are current graph outputs and are left untouched. The
        previous final video stays available until the new assembly replaces it.
        """
        app = self.application
        run_dir = app._run_dir(run_id).resolve()
        nodes = app._run_payload(run_id).get("production_graph", {}).get("nodes", [])
        paths: set[Path] = set()
        kinds = {"subject", "prop", "scene", "storyboard", "clip", "intro", "cover"}
        for node in nodes:
            if node_ids is not None and node.get("id") not in node_ids:
                continue
            if node.get("status") != "stale" or node.get("kind") not in kinds:
                continue
            for artifact in node.get("artifacts", []):
                value = artifact.get("path")
                if not value:
                    continue
                path = (run_dir / value).resolve()
                if not path.is_relative_to(run_dir):
                    raise ValueError("Stale media path escapes the selected project")
                if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".mp4"}:
                    paths.add(path)
        if not paths:
            return
        archive = run_dir / "artifacts" / "superseded_media" / str(time.time_ns())
        records = []
        for path in sorted(paths):
            relative = path.relative_to(run_dir)
            destination = archive / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, destination)
            records.append({"path": str(relative), "backup": str(destination.relative_to(run_dir))})
        app.write_json(archive / "manifest.json", {"reason": "stale_dependency", "media": records})
        app._append_job_event(job_id, "stale_media_archived", f"已保留并移开 {len(records)} 个过期产物，按依赖重新制作", stage="reference_assets", metadata={"count": len(records), "manifest": str((archive / "manifest.json").relative_to(run_dir))})

    def _preview_shot(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Render one shot in its production slot so Run All can reuse it."""
        app = self.application
        run_dir = app._run_dir(run_id)
        config = app._config_from_body(body)
        job_id = app._attach_job_cancel_check(config, body)
        if body.get("selected_assets"):
            app._bind_selected_agent_references_to_plan(run_dir, body, config)
        plan = app.StoryPlan.from_dict(app.read_json(run_dir / "plan.json"))
        plan.validate()
        shot, index = app._find_shot(plan, str(body.get("id") or ""))
        board_indices = {index}
        while index > 1 and app._storyboard_depends_on_previous(plan, plan.shots[index - 1], index, config=config):
            index -= 1
            board_indices.add(index)
        board_shots = [plan.shots[position - 1] for position in sorted(board_indices)]
        board_ids = {item.id for item in board_shots}
        scope: dict[str, set[str]] = {"subjects": set(), "props": set(), "scenes": set()}
        for item in board_shots:
            for kind, asset in app._shot_reference_asset_keys(plan, item):
                scope[f"{kind}s"].add(asset)
        tracked = (
            {f"{stage[:-1]}:{asset}" for stage, assets in scope.items() for asset in assets}
            | {f"storyboard:{item}" for item in board_ids}
            | {f"clip:{shot.id}"}
        )
        app.sync_run_artifacts(run_dir, config)
        self._archive_stale_generation_inputs(run_id, job_id=job_id, node_ids=tracked)
        app._materialize_series_assets(run_id, config)
        pipeline = app.ShortDramaPipeline(config)
        prepared_plans: list[StoryPlan] = []
        app._generate_reference_assets_stage(
            run_dir, plan, pipeline, config, False, job_id=job_id,
            prepared_plan_out=prepared_plans, asset_scope=scope, voice_shot_ids={shot.id},
        )
        prepared = prepared_plans[0]
        app._configure_full_voiceover_sync_mode(config, pipeline)
        app._apply_character_voice_map(run_dir, pipeline)
        if app._full_video_voiceover_enabled(config):
            app._prepare_full_voiceover_sync_for_plan(run_dir, prepared, pipeline, config, job_id=job_id)
        app._generate_storyboard_stage(
            run_dir, prepared, pipeline, config, False,
            job_id=job_id, sample_only=True, sample_count=len(board_ids), shot_ids=board_ids,
        )
        app._generate_clip_stage(
            run_dir, prepared, pipeline, config, False,
            job_id=job_id, sample_only=True, shot_ids={shot.id},
        )
        app.sync_run_artifacts(run_dir, config)
        return {"preview_shot_id": shot.id, "run": app._run_payload(run_id)}

    def _start_h3_worker_prewarm(self,
        config: dict[str, Any],
        *,
        job_id: str = "",
        message: str = "已在生产素材准备前启动 H3 worker 预热",
    ) -> tuple[ThreadPoolExecutor | None, Any]:
        """Start the selected H3 pool as soon as a production config is known."""
        app = self.application
        i2v = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
        runtime = config.get("runtime") if isinstance(config.get("runtime"), dict) else {}
        if (
            str(i2v.get("transport") or "").strip().lower() != "filesystem_pool"
            or not bool(runtime.get("auto_start_workers", False))
            or not bool(runtime.get("prewarm_workers", True))
            or os.getenv("SHORTDRAMA_AUTO_START_H3", "1").strip().lower() in {"0", "false", "no"}
        ):
            return None, None

        from shortdrama_pipeline.inference.runtime import ensure_h3_worker_pool

        app._append_job_event(
            job_id,
            "runtime_prewarm_started",
            message,
            stage="runtime",
            metadata={
                "workers": max(1, int(runtime.get("workers") or 1)),
                "launcher": str(runtime.get("worker_launcher") or ""),
            },
        )
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-runtime-prewarm")
        future = executor.submit(
            ensure_h3_worker_pool,
            config,
            renew_expiring=True,
            progress=lambda message: app._append_job_event(
                job_id, "runtime_status", message, stage="runtime"
            ),
        )
        return executor, future

    def _cleanup_pipeline_created_voices(self,
        pipeline: ShortDramaPipeline | None,
        *,
        job_id: str = "",
    ) -> dict[str, Any]:
        app = self.application
        provider = getattr(getattr(pipeline, "providers", None), "tts", None)
        cleanup = getattr(provider, "cleanup_created_voices", None)
        if not callable(cleanup):
            return {"requested": 0, "deleted": 0, "failures": []}
        try:
            result = cleanup()
        except Exception as error:  # pragma: no cover - operational guard
            result = {
                "requested": 0,
                "deleted": 0,
                "failures": [{"error": f"{type(error).__name__}: {error}"}],
            }
        deleted = int(result.get("deleted") or 0) if isinstance(result, dict) else 0
        failures = result.get("failures") if isinstance(result, dict) else []
        if deleted or failures:
            app._append_job_event(
                job_id,
                "voice_cleanup",
                f"已清理本次临时 ElevenLabs 音色：{deleted} 个",
                stage="voice",
                metadata={
                    "deleted": deleted,
                    "failure_count": len(failures) if isinstance(failures, list) else 0,
                },
            )
        return result if isinstance(result, dict) else {}

    def _generate_video(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        pipelines: list[ShortDramaPipeline] = []
        try:
            result = app._generate_video_impl(run_id, body, pipeline_out=pipelines)
            try:
                app._series_auto_publish(run_id)
            except Exception as error:
                app._append_job_event(str(body.get("_job_id") or ""), "series_publish_warning",
                                      f"成片已完成，但剧集素材库更新失败：{error}", stage="final")
                result["series_publish_warning"] = str(error)
            return result
        finally:
            job_id = str(body.get("_job_id") or "")
            for pipeline in pipelines:
                app._cleanup_pipeline_created_voices(pipeline, job_id=job_id)

    def _generate_video_impl(self,
        run_id: str,
        body: dict[str, Any],
        *,
        pipeline_out: list[ShortDramaPipeline],
    ) -> dict[str, Any]:
        app = self.application
        run_dir = app._run_dir(run_id)
        job_id = str(body.get("_job_id") or "")
        app._raise_if_job_cancelled(job_id)
        body = app._bind_run_config(run_dir, body)
        force = bool(body.get("force_regenerate", False))
        config = app._config_from_body(body)
        if body.get("selected_assets"):
            app._bind_selected_agent_references_to_plan(run_dir, body, config)
        plan = app.StoryPlan.from_dict(app.read_json(run_dir / "plan.json"))
        if force:
            app._archive_final_version(run_dir, app._default_final_video_path(run_dir))
            app._clear_generated_assets(run_dir)
            body = app._bind_run_config(run_dir, body)
            config = app._config_from_body(body)
        app.sync_run_artifacts(run_dir, config)
        if not force:
            self._archive_stale_generation_inputs(run_id, job_id=job_id)
        app._materialize_series_assets(run_id, config)
        app._attach_job_cancel_check(config, body)
        config.setdefault("output", {})["overwrite"] = True
        config["output"]["reuse_existing_assets"] = True
        pipeline = app.ShortDramaPipeline(config)
        pipeline_out.append(pipeline)
        if (
            app.intro_enabled(config)
            and app.intro_audio_enabled(config, default=app._speech_audio_enabled(config))
            and not app._full_video_voiceover_enabled(config)
        ):
            preflight_intro_audio(
                run_dir, plan, config, pipeline.providers.tts,
                voice=app._tts_voice_for_config(config, plan.narration_voice), force=force,
            )
        app._preflight_character_voice_service(run_dir, plan, pipeline, config, job_id=job_id, force=force)
        runtime_executor, runtime_future = app._start_h3_worker_prewarm(config, job_id=job_id)
        app._append_job_event(job_id, "stage_started", "开始并行准备生产素材与参数", stage="reference_assets")
        prepared_plans: list[app.StoryPlan] = []
        reference_branch_events = {
            stage: threading.Event()
            for stage in ("production_prep", "voice", "subjects", "props", "scenes")
        }
        reference_asset_condition = threading.Condition()
        reference_asset_events: dict[tuple[str, str], threading.Event] = {
            **{("subject", item.id): threading.Event() for item in plan.subjects if app.should_promote_asset(plan, "subject", item.id)},
            **{("prop", item.id): threading.Event() for item in plan.props if app.should_promote_asset(plan, "prop", item.id)},
            **{("scene", item.id): threading.Event() for item in plan.scenes if app.should_promote_asset(plan, "scene", item.id)},
        }
        production_shot_events: dict[str, threading.Event] = {
            str(shot.id): threading.Event() for shot in plan.shots
        }

        def reference_branch_complete(stage: str, _result: Any) -> None:
            event = reference_branch_events.get(stage)
            if event is not None:
                event.set()

        def reference_asset_ready(kind: str, asset_id: str) -> None:
            event = reference_asset_events.get((str(kind), str(asset_id)))
            if event is not None:
                event.set()
            with reference_asset_condition:
                reference_asset_condition.notify_all()
            app._append_job_event(
                job_id,
                "dependency_ready",
                f"DAG 依赖已就绪：{kind}:{asset_id}",
                stage="reference_assets",
                metadata={"kind": kind, "id": asset_id},
            )

        def production_shots_ready(_prepared: StoryPlan, shot_ids: list[str]) -> None:
            released: list[str] = []
            for shot_id in shot_ids:
                event = production_shot_events.get(str(shot_id))
                if event is not None and not event.is_set():
                    event.set()
                    released.append(str(shot_id))
            with reference_asset_condition:
                reference_asset_condition.notify_all()
            if released:
                app._append_job_event(
                    job_id,
                    "production_batch_ready",
                    f"细粒度策划批次已就绪，放行 {len(released)} 个 Shot",
                    stage="production_prep",
                    metadata={"shot_ids": released, "shot_count": len(released)},
                )

        reference_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="reference-assets-wave",
        )
        reference_future = reference_executor.submit(
            app._generate_reference_assets_stage,
            run_dir,
            plan,
            pipeline,
            config,
            False,  # Force already cleared generated assets; the files restored above are pinned series inputs.
            job_id=job_id,
            prepared_plan_out=prepared_plans,
            branch_complete_callback=reference_branch_complete,
            asset_ready_callback=reference_asset_ready,
            production_shot_ready_callback=production_shots_ready,
        )
        def wait_for_reference_branch(stage: str) -> None:
            event = reference_branch_events[stage]
            while not event.wait(timeout=0.1):
                app._raise_if_job_cancelled(job_id)
                if reference_future.done():
                    reference_future.result()

        wait_for_reference_branch("production_prep")
        summaries: list[dict[str, Any]] = []
        # Reuse the exact object prepared by the concurrent branch. Calling the
        # planner wrapper again here used to put cache correctness on the critical
        # path and could repeat the entire model-side production expansion.
        if prepared_plans:
            plan = prepared_plans[0]
            app._append_job_event(
                job_id,
                "production_plan_reused",
                "直接复用并行准备完成的生产参数",
                stage="production_prep",
            )
        else:
            # Defensive fallback for alternate/custom stage implementations.
            plan = app._prepare_production_plan(run_dir, plan, pipeline, config, job_id=job_id)
        plan.validate()
        app._configure_full_voiceover_sync_mode(config, pipeline)
        full_voiceover_prepared = False
        storyboard_streamed_clips = False
        delivery_prefetch: dict[str, Any] = {}
        if (
            app.intro_enabled(config)
            and app.intro_audio_enabled(config, default=app._speech_audio_enabled(config))
            and not app._full_video_voiceover_enabled(config)
        ):
            audio_ext = app._audio_extension(config)
            intro_audio_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="intro-audio-prefetch",
            )
            delivery_prefetch["intro_audio_executor"] = intro_audio_executor
            delivery_prefetch["intro_audio_future"] = intro_audio_executor.submit(
                app.build_intro_audio,
                run_dir,
                plan,
                tts_provider=pipeline.providers.tts,
                config=config,
                audio_ext=audio_ext,
                voice=app._tts_voice_for_config(config, plan.narration_voice),
                force=force,
            )
            app._append_job_event(
                job_id,
                "parallel_started",
                "片头旁白已提前生成，与分镜阶段并行",
                stage="intro",
            )
        for stage, fn in (
            ("storyboards", app._generate_storyboard_stage),
            ("clips", app._generate_clip_stage),
        ):
            app._raise_if_job_cancelled(job_id)
            if not full_voiceover_prepared and (
                stage == "clips"
                or (stage == "storyboards" and app._storyboard_clip_streaming_enabled(config))
            ) and app._full_video_voiceover_enabled(config):
                wait_for_reference_branch("voice")
                app._apply_character_voice_map(run_dir, pipeline)
                app._prepare_full_voiceover_sync_for_plan(run_dir, plan, pipeline, config, job_id=job_id)
                full_voiceover_prepared = True
            if stage == "clips" and not storyboard_streamed_clips:
                wait_for_reference_branch("voice")
                app._apply_character_voice_map(run_dir, pipeline)
            app._append_job_event(job_id, "stage_started", f"开始{app.stage_label(stage)}", stage=stage)
            stage_force = force
            if stage == "clips" and storyboard_streamed_clips:
                stage_force = False
            stage_kwargs: dict[str, Any] = {}
            if stage in {"storyboards", "clips"}:
                stage_kwargs["runtime_future"] = runtime_future
            if stage == "storyboards":
                stage_kwargs["delivery_prefetch_out"] = delivery_prefetch
                stage_kwargs["reference_assets_future"] = reference_future
                stage_kwargs["reference_branch_events"] = reference_branch_events
                stage_kwargs["reference_asset_events"] = reference_asset_events
                stage_kwargs["reference_asset_condition"] = reference_asset_condition
                stage_kwargs["production_shot_events"] = production_shot_events
            summary = fn(
                run_dir,
                plan,
                pipeline,
                config,
                stage_force,
                job_id=job_id,
                **stage_kwargs,
            )
            if stage == "storyboards" and int(summary.get("streamed_clips") or 0) > 0:
                storyboard_streamed_clips = True
            if stage == "storyboards" and bool(summary.get("intro_prefetched")):
                body["_intro_prefetched"] = True
            if stage == "storyboards" and summary.get("prefetched_transition_groups"):
                body["_prefetched_transition_groups"] = list(
                    summary["prefetched_transition_groups"]
                )
            if stage == "storyboards" and delivery_prefetch.get("bgm_future") is not None:
                body["_prefetched_bgm_future"] = delivery_prefetch["bgm_future"]
                body["_prefetched_bgm_executor"] = delivery_prefetch["bgm_executor"]
            summaries.append(summary)
            app._append_job_event(
                job_id,
                "stage_complete",
                f"完成{app.stage_label(stage)}",
                stage=stage,
                metadata={key: summary.get(key) for key in ("generated", "skipped") if key in summary},
            )
        reference_summary = reference_future.result()
        reference_executor.shutdown(wait=True, cancel_futures=True)
        summaries.insert(0, reference_summary)
        app._append_job_event(
            job_id,
            "stage_complete",
            "生产素材与参数按需放行并全部完成",
            stage="reference_assets",
            metadata={key: reference_summary.get(key) for key in ("generated", "skipped")},
        )
        intro_audio_executor = delivery_prefetch.get("intro_audio_executor")
        if intro_audio_executor is not None:
            intro_audio_executor.shutdown(wait=True, cancel_futures=True)
        # Subtitle burn and visual QA share one persistent Slurm allocation.  It
        # must be released before final packaging because this HPC QOS permits only
        # one CPU node per user and the joiner may request a differently sized job.
        from shortdrama_pipeline.media.cpu_command_pool import shutdown_persistent_cpu_pools

        shutdown_persistent_cpu_pools()
        app._append_job_event(
            job_id,
            "parallel_complete",
            "Shot CPU 后处理资源池已释放，最终封装可立即申请资源",
            stage="final",
        )
        app._raise_if_job_cancelled(job_id)
        app._append_job_event(job_id, "stage_started", "开始最终拼接", stage="final")
        final = app._rebuild_final(run_id, body, prepared_plan=plan)
        summaries.append({"stage": "final", "generated": 1, "skipped": 0, "final_video": final["final_video"]})
        app._append_job_event(
            job_id,
            "stage_complete",
            "完成最终拼接",
            stage="final",
            metadata={"final_video": final.get("final_video")},
        )
        if runtime_executor is not None:
            runtime_executor.shutdown(wait=True, cancel_futures=True)
        return {"summary": {"stages": summaries},
                "run": final.get("run") or delivered_run_payload(run_id, run_dir, app.ROOT, final["final_video"])}

    def _rebuild_final_with_job_events(self, run_id: str, body: dict[str, Any], job_id: str | None) -> dict[str, Any]:
        app = self.application
        app._initialize_job_phase_progress(
            job_id,
            stage="final",
            label="最终拼接",
            message="正在检查片段、片头和音频素材",
        )
        app._append_job_event(job_id, "stage_started", "开始最终拼接", stage="final")
        final = app._rebuild_final(run_id, body)
        app._update_job_phase_progress(
            job_id,
            stage="final",
            phase="complete",
            percent=100,
            message="最终视频已完成",
        )
        app._append_job_event(
            job_id,
            "stage_complete",
            "完成最终拼接",
            stage="final",
            metadata={"final_video": final.get("final_video")},
        )
        return final

    def _generate_stage(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        pipelines: list[ShortDramaPipeline] = []
        try:
            return app._generate_stage_impl(run_id, body, pipeline_out=pipelines)
        finally:
            job_id = str(body.get("_job_id") or "")
            # Reference/asset stages reserve character voices for downstream H3
            # clips.  Deleting them at the end of an intermediate stage leaves a
            # valid-looking character_voices.json that points to removed voices.
            # The full generate job, or an explicit final stage, owns cleanup.
            if str(body.get("stage") or "").strip() == "final":
                for pipeline in pipelines:
                    app._cleanup_pipeline_created_voices(pipeline, job_id=job_id)

    def _generate_stage_impl(self,
        run_id: str,
        body: dict[str, Any],
        *,
        pipeline_out: list[ShortDramaPipeline],
    ) -> dict[str, Any]:
        app = self.application
        run_dir = app._run_dir(run_id)
        plan = app.StoryPlan.from_dict(app.read_json(run_dir / "plan.json"))
        plan.validate()
        config = app._config_from_body(body)
        app.sync_run_artifacts(run_dir, config)
        job_id = app._attach_job_cancel_check(config, body)
        pipeline = app.ShortDramaPipeline(config)
        pipeline_out.append(pipeline)
        stage = str(body.get("stage", "")).strip()
        force = bool(body.get("force_regenerate", False))
        sample_only = bool(body.get("sample_only", False))
        sample_count = max(1, int(body.get("sample_count") or 1))
        needs_production_plan = stage in {"clips", "final"} or (
            stage == "storyboards"
            and app._storyboard_clip_streaming_enabled(config, sample_only=sample_only)
        )
        if needs_production_plan:
            plan = app._prepare_production_plan(run_dir, plan, pipeline, config, job_id=job_id)
        app._configure_full_voiceover_sync_mode(config, pipeline)
        app._apply_character_voice_map(run_dir, pipeline)
        if (
            stage in {"clips", "final"}
            or (stage == "storyboards" and app._storyboard_clip_streaming_enabled(config, sample_only=sample_only))
        ) and app._full_video_voiceover_enabled(config):
            app._prepare_full_voiceover_sync_for_plan(run_dir, plan, pipeline, config, job_id=job_id)

        if stage == "reference_assets":
            summary = app._generate_reference_assets_stage(
                run_dir,
                plan,
                pipeline,
                config,
                force,
                job_id=job_id,
                sample_only=sample_only,
                sample_count=sample_count,
            )
        elif stage == "subjects":
            summary = app._generate_subject_stage(run_dir, plan, pipeline, config, force, job_id=job_id, sample_only=sample_only, sample_count=sample_count)
        elif stage == "props":
            summary = app._generate_prop_stage(run_dir, plan, pipeline, config, force, job_id=job_id, sample_only=sample_only, sample_count=sample_count)
        elif stage == "scenes":
            summary = app._generate_scene_stage(run_dir, plan, pipeline, config, force, job_id=job_id, sample_only=sample_only, sample_count=sample_count)
        elif stage == "storyboards":
            summary = app._generate_storyboard_stage(run_dir, plan, pipeline, config, force, job_id=job_id, sample_only=sample_only, sample_count=sample_count)
        elif stage == "clips":
            summary = app._generate_clip_stage(run_dir, plan, pipeline, config, force, job_id=job_id, sample_only=sample_only, sample_count=sample_count)
        elif stage == "final":
            # The generic stage endpoint exposes ``force_regenerate`` for every
            # stage, while the final composer historically used the more specific
            # ``regenerate_delivery_assets`` flag.  Preserve the default reuse
            # behavior, but make an explicit force request regenerate cover,
            # dynamic intro, and BGM as the endpoint contract promises.
            final_body = dict(body)
            if force:
                final_body["regenerate_delivery_assets"] = True
            final = app._rebuild_final_with_job_events(run_id, final_body, job_id)
            summary = {"stage": stage, "generated": 1, "skipped": 0, "final_video": final["final_video"]}
        else:
            raise ValueError("stage must be reference_assets, subjects, props, scenes, storyboards, clips, or final")
        if sample_only:
            summary["sample_only"] = True
            summary["sample_count"] = sample_count
        run = (final.get("run") or delivered_run_payload(run_id, run_dir, app.ROOT, final["final_video"])
               if stage == "final" else app._run_payload(run_id))
        return {"stage": stage, "summary": summary, "run": run}

    def _apply_stage_sample_gate(self,
        pending: list[Any],
        *,
        stage: str,
        job_id: str,
        sample_only: bool,
        sample_count: int,
    ) -> list[Any]:
        app = self.application
        if not sample_only:
            return pending
        limit = max(1, int(sample_count or 1))
        selected = pending[:limit]
        app._append_job_event(
            job_id,
            "sample_gate",
            f"抽样生成：{stage}，本轮 {len(selected)}/{len(pending)} 个 pending 项",
            stage=stage,
            metadata={"sample_only": True, "sample_count": limit, "pending_count": len(pending)},
        )
        return selected
