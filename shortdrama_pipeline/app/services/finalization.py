"""Assemble intro and Shot clips, voiceover, music, and the final video."""
from __future__ import annotations

import hashlib
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from shortdrama_pipeline.core.io_utils import mark_media_complete
from shortdrama_pipeline.production.clip_continuity import observed_reply_gap
from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.core.workflow_errors import UserInputError
from shortdrama_pipeline.production.pipeline import ShortDramaPipeline
from .delivery import delivered_run_payload


class FinalizationService:
    def __init__(self, application: Any) -> None:
        self.application = application

    def _archive_final_version(self, run_dir: Path, source: Path | None) -> None:
        if source is None or not source.is_file():
            return
        app = self.application
        source = source.resolve()
        if not any(source.is_relative_to(path.resolve())
                   for path in (run_dir, app.FINAL_SPOOL_ROOT, app.RECOVERY_SPOOL_ROOT)):
            raise ValueError("无法归档项目外的成片")
        info = source.stat()
        identity = f"{source}:{info.st_ino}:{info.st_mtime_ns}:{info.st_size}"
        version_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
        store = app.ensure_dir(run_dir / "final_versions")
        version_dir = store / version_id
        if version_dir.is_dir():
            return
        with TemporaryDirectory(prefix=".archiving-", dir=store) as directory:
            pending = Path(directory)
            filename = source.name
            try:
                os.link(source, pending / filename)
            except OSError:
                shutil.copy2(source, pending / filename)
            app.write_json(pending / "version.json", {
                "version_id": version_id, "file": filename,
                "archived_at": time.time(), "created_at": info.st_mtime,
            })
            pending.rename(version_dir)

    def _final_versions_payload(self, run_dir: Path) -> dict[str, Any]:
        app = self.application
        store = run_dir / "final_versions"
        previous = []
        for path in store.glob("*/version.json"):
            record = app._read_json_file(path)
            if not isinstance(record, dict) or record.get("version_id") != path.parent.name:
                continue
            filename = str(record.get("file") or "")
            media = path.parent / filename
            if Path(filename).name != filename or not media.is_file() or not app._is_video_file(media):
                continue
            previous.append({
                "version_id": record["version_id"],
                "created_at": record.get("created_at"),
                "archived_at": record.get("archived_at", 0),
                "video": app._media_record(media),
            })
        previous.sort(key=lambda row: row["archived_at"], reverse=True)
        latest = app._default_final_video_path(run_dir)
        stored = app._read_json_file(store / "selection.json")
        selected = str(stored.get("version_id") or "latest") if isinstance(stored, dict) else "latest"
        selected_record = next((row for row in previous if row["version_id"] == selected), None)
        if selected_record is None and latest is None and previous:
            selected_record = previous[0]
        latest_record = app._media_record(latest) if latest else None
        if latest_record:
            latest_info = latest.stat()
            latest_record["media_revision"] = f"{latest_info.st_ino}-{latest_info.st_mtime_ns}"
        return {
            "selected_version_id": selected_record["version_id"] if selected_record else "latest",
            "latest": latest_record,
            "previous": previous,
        }

    def _select_final_version(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        run_id = app._clean_run_id(run_id)
        run_dir = app._run_dir(run_id)
        if app._active_project_jobs(run_id):
            raise UserInputError("请等当前生成任务结束再切换成片版本", status=409)
        version_id = str(body.get("version_id") or "")
        data = self._final_versions_payload(run_dir)
        if version_id == "latest":
            found = bool(data["latest"])
        else:
            found = any(row["version_id"] == version_id for row in data["previous"])
        if not found:
            raise UserInputError("所选成片版本不存在")
        app.write_json(run_dir / "final_versions" / "selection.json", {"version_id": version_id})
        return {"ok": True, "run": app._run_payload(run_id)}

    def _prepare_full_voiceover_sync_for_plan(self,
        run_dir: Path,
        plan: StoryPlan,
        pipeline: ShortDramaPipeline,
        config: dict[str, Any],
        *,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        app = self.application
        app._append_job_event(
            job_id,
            "item_started",
            "开始准备 ElevenLabs 全片旁白 timing",
            stage="tts",
            metadata={
                "provider": str(config.get("tts", {}).get("provider", "")) if isinstance(config.get("tts"), dict) else "",
                "reason": "片段视频时长需要先对齐整条旁白",
            },
        )
        context = pipeline._prepare_full_video_voiceover_context(plan, run_dir)
        app._apply_full_video_sync_durations(plan, config, context["timing"])
        production_cache_path = run_dir / "artifacts" / "production_plan.json"
        if production_cache_path.exists():
            production_cache = app.read_json(production_cache_path)
            if isinstance(production_cache, dict):
                production_cache["plan"] = plan.to_dict()
                production_cache["updated_at"] = time.time()
                app.write_json(production_cache_path, production_cache)
        audio_result = context.get("audio_result")
        app._append_job_event(
            job_id,
            "item_complete",
            "完成 ElevenLabs 全片旁白 timing",
            stage="tts",
            metadata={
                "audio_path": str(context.get("voiceover_path") or ""),
                "alignment_path": str(context.get("alignment_path") or ""),
                "timing_source": str(context.get("timing", {}).get("source", "")) if isinstance(context.get("timing"), dict) else "",
                "segment_count": len(context.get("segments") or []),
                "provider": getattr(audio_result, "provider", "") if audio_result is not None else "",
            },
        )
        return context

    def _configure_full_voiceover_sync_mode(self, config: dict[str, Any], pipeline: ShortDramaPipeline | None = None) -> None:
        app = self.application
        if not app._full_video_voiceover_enabled(config):
            return
        i2v_cfg = config.setdefault("i2v", {})
        if isinstance(i2v_cfg, dict):
            i2v_cfg["subtitle_mode"] = "none"
        if pipeline is not None and hasattr(pipeline.providers.i2v, "subtitle_mode"):
            setattr(pipeline.providers.i2v, "subtitle_mode", "none")

        joiner_cfg = config.setdefault("joiner", {})
        if isinstance(joiner_cfg, dict):
            transition_cfg = joiner_cfg.setdefault("transition", {})
            if isinstance(transition_cfg, dict):
                transition_cfg["enabled"] = False
        if pipeline is not None and hasattr(pipeline.providers.joiner, "transition_enabled"):
            setattr(pipeline.providers.joiner, "transition_enabled", False)

    def _rebuild_final(self,
        run_id: str,
        body: dict[str, Any],
        *,
        prepared_plan: StoryPlan | None = None,
    ) -> dict[str, Any]:
        app = self.application
        pipelines: list[ShortDramaPipeline] = []
        try:
            with ExitStack() as cleanup:
                run_dir = app._run_dir(run_id)
                pending_dir = None
                if app._default_final_video_path(run_dir) is not None:
                    staging = cleanup.enter_context(TemporaryDirectory(prefix=".final-", dir=run_dir))
                    pending_dir = Path(staging) / "final"
                return app._rebuild_final_impl(
                    run_id,
                    body,
                    prepared_plan=prepared_plan,
                    pipeline_out=pipelines,
                    pending_dir=pending_dir,
                )
        finally:
            job_id = str(body.get("_job_id") or "")
            for pipeline in pipelines:
                app._cleanup_pipeline_created_voices(pipeline, job_id=job_id)

    def _rebuild_final_impl(self,
        run_id: str,
        body: dict[str, Any],
        *,
        prepared_plan: StoryPlan | None = None,
        pipeline_out: list[ShortDramaPipeline],
        pending_dir: Path | None = None,
    ) -> dict[str, Any]:
        app = self.application
        run_dir = app._run_dir(run_id)
        assemble_only = bool(body.get("assemble_only", False))
        if prepared_plan is not None:
            plan = prepared_plan
        elif assemble_only:
            # Assembly-only rebuilds must be deterministic and offline with respect
            # to planning.  In particular, accepting an intro beat invalidates the
            # composite/final files but does not invalidate the already enriched
            # production plan.  Re-running planner enrichment here can change
            # prompts, waste minutes, or fail on an unrelated structured response.
            plan = app._intro_regeneration_plan(run_dir)
        else:
            plan = app.StoryPlan.from_dict(app.read_json(run_dir / "plan.json"))
        plan.validate()
        config = app._config_from_body(body)
        job_id = app._attach_job_cancel_check(config, body)
        app._raise_if_job_cancelled(job_id)
        pipeline = app.ShortDramaPipeline(config)
        pipeline_out.append(pipeline)
        if prepared_plan is None and not assemble_only:
            plan = app._prepare_production_plan(run_dir, plan, pipeline, config, job_id=job_id)
        else:
            app._append_job_event(
                job_id,
                "production_plan_reused",
                "最终制作直接复用本次生成已准备的生产参数",
                stage="production_prep",
            )
        app._update_job_phase_progress(
            job_id,
            stage="final",
            phase="checking",
            percent=5,
            message="正在核对片段和交付素材",
        )
        app._configure_full_voiceover_sync_mode(config, pipeline)
        app._apply_character_voice_map(run_dir, pipeline)
        full_video_voiceover = app._full_video_voiceover_enabled(config)
        delivery_graph = app.sync_run_artifacts(run_dir, config).get("production_graph", {})
        delivery_nodes = {
            str(node.get("id") or ""): node
            for node in delivery_graph.get("nodes", [])
            if isinstance(node, dict)
        }
        force_delivery_assets = bool(body.get("regenerate_delivery_assets", False))
        regenerate_intro_narration = bool(body.get("regenerate_intro_narration", False))
        cover_title_only_change = app._last_plan_change_is_cover_title_only(run_dir)
        intro_prefetched = bool(body.get("_intro_prefetched"))
        regenerate_intro_assets = not assemble_only and (
            force_delivery_assets
            or (not intro_prefetched and any(
                str((delivery_nodes.get(node_id) or {}).get("status") or "")
                in {"stale", "failed"}
                for node_id in ("cover", "intro")
            ))
        )
        regenerate_bgm = not assemble_only and (
            force_delivery_assets
            or (
                not cover_title_only_change
                and str((delivery_nodes.get("bgm") or {}).get("status") or "")
                in {"stale", "failed"}
            )
        )
        full_video_voiceover_context = None
        if full_video_voiceover:
            full_video_voiceover_context = app._prepare_full_voiceover_sync_for_plan(run_dir, plan, pipeline, config, job_id=job_id)
        video_ext = app._video_extension(config)
        clip_paths = []
        for index, shot in enumerate(plan.shots, start=1):
            app._raise_if_job_cancelled(job_id)
            base_path = run_dir / "clips" / f"{index:03d}_{app._safe_filename(shot.id)}{video_ext}"
            path = app._expected_clip_path(config, base_path, plan=plan, shot=shot)
            if not path.exists() or path.stat().st_size <= 0:
                raise FileNotFoundError(f"missing clip: {path}")
            if (
                not full_video_voiceover
                and bool(shot.dialogues)
                and str(config.get("i2v", {}).get("subtitle_mode") or "").strip().lower() == "burn"
                and not app._clip_output_reusable(
                    path, artifact_status="", force=False, subtitle_sidecar_required=True,
                )
            ):
                raise ValueError(
                    f"片段 {shot.id} 尚未完成中英字幕烧录或后处理；"
                "请先继续片段视频阶段（clips），完成后再合成成片。"
                )
            if full_video_voiceover:
                duration_ok, actual_duration, expected_duration = app._media_duration_status(
                    path,
                    shot.duration_seconds,
                )
                if not duration_ok:
                    app._append_job_event(
                        job_id,
                        "item_stale",
                        f"片段视频时长不匹配，重新生成：{shot.id}",
                        stage="clip",
                        metadata={
                            "id": shot.id,
                            "name": shot.title,
                            "index": index,
                            "actual_duration_seconds": actual_duration,
                            "expected_duration_seconds": expected_duration,
                        },
                    )
                    result = app._generate_clip_for_shot(
                        run_dir,
                        plan,
                        pipeline,
                        config,
                        shot,
                        index,
                        force_audio=bool(body.get("force_audio", True)),
                    )
                    path = result.path
            clip_paths.append(path)
        app._update_job_phase_progress(
            job_id,
            stage="final",
            phase="clips_ready",
            percent=12,
            message=f"已确认 {len(clip_paths)}/{len(plan.shots)} 个片段",
        )
        transition_specs = app.build_final_transition_specs(plan)
        joiner = pipeline.providers.joiner
        source_clip_paths = list(clip_paths)
        precomposed_dir: Path | None = None
        intro_assets: dict[str, Any] = {}
        if app.intro_enabled(config):
            app._update_job_phase_progress(
                job_id,
                stage="final",
                phase="intro",
                percent=15,
                message="正在准备动态片头",
            )
            if full_video_voiceover and full_video_voiceover_context is None:
                app._prepare_full_voiceover_intro_duration(plan, config)

            def generate_intro_assets() -> dict[str, Any]:
                intro_config = {**config, '_intro_quality_event': lambda event: app._append_job_event(
                    job_id, event['type'], event['message'], stage='intro', metadata=event['metadata'])}
                return app.build_intro_assets(
                    run_dir,
                    plan,
                    config=intro_config,
                    image_provider=pipeline.providers.image,
                    tts_provider=pipeline.providers.tts,
                    i2v_provider=pipeline.providers.i2v,
                    voice=app._tts_voice_for_config(config, plan.narration_voice),
                    force=regenerate_intro_assets,
                    force_audio=regenerate_intro_narration,
                    reuse_audio_when_forcing_visuals=(
                        cover_title_only_change and not force_delivery_assets
                    ),
                    reuse_unchanged_intro_beats_when_forcing_visuals=(
                        cover_title_only_change and not force_delivery_assets
                    ),
                    include_audio=app.intro_audio_enabled(
                        config,
                        default=app._speech_audio_enabled(config),
                    ) and not full_video_voiceover,
                )

            batch_size = max(2, int(getattr(joiner, "transition_batch_size", 3)))
            prefix_count = min(batch_size - 1, len(clip_paths))
            remainder = clip_paths[prefix_count:]
            precompose_groups = [
                remainder[offset : offset + batch_size]
                for offset in range(0, len(remainder), batch_size)
            ]
            can_precompose = bool(
                getattr(joiner, "transition_enabled", False)
                and hasattr(joiner, "prepare_transition_groups")
                and precompose_groups
            )
            precomposed_paths: list[Path] = []
            if can_precompose:
                precomposed_dir = run_dir / "final" / ".intro_parallel_transition_groups"
                prefetched_paths = [
                    Path(str(path))
                    for path in body.get("_prefetched_transition_groups", [])
                ]
                prefetched_valid = (
                    len(prefetched_paths) == len(precompose_groups)
                    and all(path.is_file() and path.stat().st_size > 0 for path in prefetched_paths)
                )
                if prefetched_valid:
                    precomposed_paths = prefetched_paths
                    intro_assets = generate_intro_assets()
                    app._append_job_event(
                        job_id,
                        "parallel_reused",
                        "直接复用正文视频阶段完成的片头与转场组",
                        stage="final",
                        metadata={"transition_groups": len(precomposed_paths)},
                    )
                else:
                    shutil.rmtree(precomposed_dir, ignore_errors=True)
                    app._append_job_event(
                        job_id,
                        "parallel_started",
                        "片头与独立正片转场组并行制作",
                        stage="final",
                        metadata={
                            "transition_groups": len(precompose_groups),
                            "precompose_workers": min(
                                len(precompose_groups),
                                int(getattr(joiner, "transition_precompose_workers", 6)),
                            ),
                        },
                    )
                    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="intro-assets") as executor:
                        intro_future = executor.submit(generate_intro_assets)
                        try:
                            transition_clip_timeline = [
                                {
                                    "kind": "shot",
                                    "path": str(path),
                                    "has_dialogue": not app.is_nonverbal_insert_shot(shot),
                                }
                                for path, shot in zip(clip_paths, plan.shots)
                            ]
                            precomposed_paths = joiner.prepare_transition_groups(
                                precompose_groups,
                                precomposed_dir,
                                transition_specs=transition_specs[prefix_count:],
                                metadata={
                                    "title": plan.title,
                                    "request": plan.request,
                                    "clip_timeline": transition_clip_timeline,
                                },
                            )
                        except Exception as error:
                            app._append_job_event(
                                job_id,
                                "parallel_fallback",
                                "正片转场预计算失败，回退到原始转场树",
                                stage="final",
                                metadata={"error": f"{type(error).__name__}: {error}"},
                            )
                            precomposed_paths = []
                        intro_assets = intro_future.result()
            else:
                intro_assets = generate_intro_assets()
            app._raise_if_job_cancelled(job_id)
            if intro_assets:
                usage_calls = app.usage_calls_from_asset_results(list(intro_assets.values()))
                if usage_calls:
                    usage_report = app.append_run_usage_calls(run_dir, usage_calls, config)
                    app._print_usage_progress(usage_report)
                source_clip_paths = [intro_assets["intro_clip"].path, *clip_paths]
                transition_specs = [app.intro_transition_spec(plan), *transition_specs]
                if precomposed_paths and len(precomposed_paths) == len(precompose_groups):
                    unit_lengths = [1, *([1] * prefix_count), *map(len, precompose_groups)]
                    unit_ends: list[int] = []
                    cursor = 0
                    for unit_length in unit_lengths:
                        cursor += unit_length
                        unit_ends.append(cursor)
                    clip_paths = [
                        source_clip_paths[0],
                        *source_clip_paths[1 : 1 + prefix_count],
                        *precomposed_paths,
                    ]
                    transition_specs = [
                        transition_specs[end - 1]
                        for end in unit_ends[:-1]
                    ]
                    app._append_job_event(
                        job_id,
                        "parallel_complete",
                        "片头和独立正片转场组均已完成",
                        stage="final",
                        metadata={
                            "source_clips": len(source_clip_paths),
                            "assembly_units": len(clip_paths),
                        },
                    )
                else:
                    clip_paths = list(source_clip_paths)
        app._update_job_phase_progress(
            job_id,
            stage="final",
            phase="intro_ready",
            percent=22,
            message="动态片头与片段时间线已就绪",
        )
        final_ext = str(config.get("joiner", {}).get("extension", ".mp4") or ".mp4")
        if not final_ext.startswith("."):
            final_ext = f".{final_ext}"
        final_path = run_dir / "final" / f"{app._safe_filename(run_id)}{final_ext}"
        assembly_path = pending_dir / final_path.name if pending_dir is not None else final_path
        app._raise_if_job_cancelled(job_id)
        clip_timeline: list[dict[str, Any]] = []
        timeline_cursor = 0.0
        has_intro_clip = len(source_clip_paths) == len(plan.shots) + 1
        probe_workers = max(1, min(8, len(source_clip_paths)))
        with ThreadPoolExecutor(max_workers=probe_workers, thread_name_prefix="final-ffprobe") as executor:
            clip_durations = list(
                executor.map(
                    lambda path: app._cached_clip_duration(run_dir, Path(path)),
                    source_clip_paths,
                )
            )
        for clip_index, (clip_path, probed_duration) in enumerate(zip(source_clip_paths, clip_durations)):
            clip_duration = max(0.0, float(probed_duration or 0.0))
            is_intro = has_intro_clip and clip_index == 0
            shot_index = 0 if is_intro else clip_index + (0 if has_intro_clip else 1)
            clip_timeline.append(
                {
                    "kind": "intro" if is_intro else "shot",
                    "shot_index": shot_index,
                    "has_dialogue": (
                        True
                        if is_intro
                        else not app.is_nonverbal_insert_shot(plan.shots[shot_index - 1])
                    ),
                    "start": round(timeline_cursor, 3),
                    "end": round(timeline_cursor + clip_duration, 3),
                    "duration_seconds": clip_duration,
                    "path": str(clip_path),
                }
            )
            if shot_index > 1:
                previous, shot = plan.shots[shot_index - 2:shot_index]
                entry = (shot.visual_directive.get("performance_states") or {}).get("dialogue_entry")
                if entry in {"direct_reply", "after_beat"} and previous.scene_id == shot.scene_id:
                    gap = observed_reply_gap(Path(source_clip_paths[clip_index - 1]),
                                             Path(clip_path), clip_durations[clip_index - 1])
                    if gap is not None:
                        clip_timeline[-1]["dialogue_entry"] = entry
                        clip_timeline[-1]["source_reply_gap_seconds"] = gap
            timeline_cursor += clip_duration
        def report_join_progress(event: dict[str, Any]) -> None:
            event_name = str(event.get("event") or "")
            total_batches = max(1, int(event.get("total_batches") or 1))
            completed_batches = max(0, int(event.get("completed_batches") or 0))
            level = max(0, int(event.get("level") or 0))
            level_count = max(0, int(event.get("level_count") or 0))
            percent = 25 + round(50 * min(completed_batches, total_batches) / total_batches)
            if event_name == "transition_level_started":
                message = f"正在合并转场层级 {level}/{level_count}"
            elif event_name == "transition_level_complete":
                message = f"完成转场层级 {level}/{level_count}，批次 {completed_batches}/{total_batches}"
            elif event_name == "transition_complete":
                message = "片段转场合并完成"
                percent = 75
            else:
                message = f"已规划 {total_batches} 个转场批次"
            app._update_job_phase_progress(
                job_id,
                stage="final",
                phase="transitions",
                percent=percent,
                message=message,
                metadata=event,
            )

        if hasattr(joiner, "progress_callback"):
            joiner.progress_callback = report_join_progress
        bgm_cfg = config.get("background_music") if isinstance(config.get("background_music"), dict) else {}
        bgm_enabled = bool(bgm_cfg.get("enabled", False))
        bgm_executor: ThreadPoolExecutor | None = None
        bgm_future = None
        used_prefetched_bgm = False
        if bgm_enabled:
            app._append_job_event(
                job_id,
                "item_started",
                "开始并行准备 ElevenLabs BGM",
                stage="bgm",
                metadata={
                    "provider": str(bgm_cfg.get("provider") or ""),
                    "model_id": str(bgm_cfg.get("model_id") or ""),
                    "reason": "与视频转场并行生成，最终统一混音",
                },
            )
            prefetched_bgm_future = body.get("_prefetched_bgm_future")
            prefetched_bgm_executor = body.get("_prefetched_bgm_executor")
            if prefetched_bgm_future is not None:
                bgm_future = prefetched_bgm_future
                bgm_executor = prefetched_bgm_executor
                used_prefetched_bgm = True
                app._append_job_event(
                    job_id,
                    "parallel_reused",
                    "复用正文视频阶段提前生成的 BGM",
                    stage="bgm",
                )
            else:
                bgm_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="final-bgm")
                bgm_future = bgm_executor.submit(
                    pipeline.prepare_background_music,
                    final_path,
                    plan,
                    plan.request or plan.title,
                    duration_seconds=timeline_cursor,
                    video_metadata={"clip_timeline": clip_timeline},
                    force_regenerate=regenerate_bgm,
                )
        app._update_job_phase_progress(
            job_id,
            stage="final",
            phase="transitions",
            percent=25,
            message=f"开始合并 {len(clip_paths)} 个视频片段",
        )
        assembly_metadata = {
            "title": plan.title,
            "request": plan.request,
            "shot_transitions": transition_specs,
            "clip_timeline": clip_timeline,
        }
        one_pass_music = None
        one_pass_music_error: Exception | None = None
        one_pass_eligible = bool(
            bgm_enabled
            and not full_video_voiceover
            and getattr(joiner, "hard_cut_enabled", False)
            and hasattr(joiner, "concat_with_background_music")
        )
        if one_pass_eligible:
            try:
                one_pass_music = bgm_future.result() if bgm_future is not None else None
            except Exception as error:
                one_pass_music_error = error
            finally:
                if bgm_executor is not None:
                    bgm_executor.shutdown(wait=True, cancel_futures=True)
            if one_pass_music_error is not None and used_prefetched_bgm:
                app._append_job_event(
                    job_id,
                    "parallel_fallback",
                    "提前 BGM 任务失败，按最终真实时间线重试",
                    stage="bgm",
                    metadata={"error": f"{type(one_pass_music_error).__name__}: {one_pass_music_error}"},
                )
                try:
                    one_pass_music = pipeline.prepare_background_music(
                        final_path,
                        plan,
                        plan.request or plan.title,
                        duration_seconds=timeline_cursor,
                        video_metadata={"clip_timeline": clip_timeline},
                        force_regenerate=True,
                    )
                    one_pass_music_error = None
                except Exception as error:
                    one_pass_music_error = error
            if one_pass_music_error is not None and bool(bgm_cfg.get("fail_on_error", False)):
                raise one_pass_music_error
        one_pass_complete = bool(one_pass_eligible and one_pass_music is not None)
        try:
            if one_pass_complete:
                one_pass_path = assembly_path.with_name(f"{assembly_path.stem}_bgm{assembly_path.suffix}")
                raw_result = joiner.concat_with_background_music(
                    clip_paths,
                    one_pass_path,
                    prepared_music=one_pass_music,
                    music_config=bgm_cfg,
                    metadata=assembly_metadata,
                )
            else:
                raw_result = joiner.concat(
                    clip_paths,
                    assembly_path,
                    metadata=assembly_metadata,
                )
        except BaseException:
            if bgm_future is not None:
                bgm_future.cancel()
            if bgm_executor is not None:
                bgm_executor.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            if precomposed_dir is not None:
                shutil.rmtree(precomposed_dir, ignore_errors=True)
        app._raise_if_job_cancelled(job_id)
        app._update_job_phase_progress(
            job_id,
            stage="final",
            phase="timeline_ready",
            percent=78,
            message="视频时间线已合并，正在处理最终音轨",
        )
        if full_video_voiceover:
            raw_result = pipeline._apply_full_video_voiceover(
                raw_result,
                plan,
                run_dir,
                prepared=full_video_voiceover_context,
            )
            app._raise_if_job_cancelled(job_id)
        prepared_music = one_pass_music
        bgm_prepare_error: Exception | None = one_pass_music_error
        if bgm_enabled and not one_pass_eligible:
            app._update_job_phase_progress(
                job_id,
                stage="final",
                phase="bgm",
                percent=82,
                message="背景音乐已并行准备，正在混入最终音轨",
            )
            try:
                prepared_music = bgm_future.result() if bgm_future is not None else None
            except Exception as error:
                bgm_prepare_error = error
            finally:
                if bgm_executor is not None:
                    bgm_executor.shutdown(wait=True, cancel_futures=True)
            if bgm_prepare_error is not None and used_prefetched_bgm:
                app._append_job_event(
                    job_id,
                    "parallel_fallback",
                    "提前 BGM 任务失败，按最终真实时间线重试",
                    stage="bgm",
                    metadata={"error": f"{type(bgm_prepare_error).__name__}: {bgm_prepare_error}"},
                )
                try:
                    prepared_music = pipeline.prepare_background_music(
                        final_path,
                        plan,
                        plan.request or plan.title,
                        duration_seconds=timeline_cursor,
                        video_metadata={"clip_timeline": clip_timeline},
                        force_regenerate=True,
                    )
                    bgm_prepare_error = None
                except Exception as error:
                    bgm_prepare_error = error
        if one_pass_complete:
            result = raw_result
        elif bgm_prepare_error is not None:
            if bool(bgm_cfg.get("fail_on_error", False)):
                raise bgm_prepare_error
            raw_result.metadata = {
                **raw_result.metadata,
                "background_music_error": f"{type(bgm_prepare_error).__name__}: {bgm_prepare_error}",
            }
            result = raw_result
        else:
            result = pipeline.apply_background_music(
                raw_result,
                plan,
                plan.request or plan.title,
                force_regenerate=regenerate_bgm,
                prepared_music=prepared_music,
            )
        if bgm_enabled:
            bgm_meta = result.metadata.get("background_music") if isinstance(result.metadata.get("background_music"), dict) else {}
            bgm_error = str(result.metadata.get("background_music_error") or "")
            if bgm_error:
                app._append_job_event(
                    job_id,
                    "item_complete",
                    "BGM 生成/混音失败，保留无 BGM 成片",
                    stage="bgm",
                    metadata={
                        "provider": str(bgm_cfg.get("provider") or ""),
                        "error": bgm_error,
                        "final_video": str(result.path),
                    },
                )
            else:
                app._append_job_event(
                    job_id,
                    "item_complete",
                    "完成 BGM 生成和混音",
                    stage="bgm",
                    metadata={
                        "provider": str(bgm_meta.get("provider") or bgm_cfg.get("provider") or ""),
                        "model_id": str(bgm_meta.get("model_id") or bgm_cfg.get("model_id") or ""),
                        "music_file": str(bgm_meta.get("file") or ""),
                        "final_video": str(result.path),
                    },
                )
        app._raise_if_job_cancelled(job_id)
        app._update_job_phase_progress(
            job_id,
            stage="final",
            phase="packaging",
            percent=96,
            message="音轨处理完成，正在写入最终视频",
        )
        if pending_dir is not None:
            self._archive_final_version(run_dir, app._default_final_video_path(run_dir))
            self._publish_final_rebuild(pending_dir, final_path.parent, raw_result, result)
        mark_media_complete(result.path)
        selection = run_dir / "final_versions" / "selection.json"
        if selection.exists():
            app.write_json(selection, {"version_id": "latest"})
        manifest_path = run_dir / "manifest.json"
        manifest = app.read_json(manifest_path) if manifest_path.exists() else {
            "request": plan.request,
            "run_id": run_id,
            "run_dir": str(run_dir),
            "plan_json": str(run_dir / "plan.json"),
            "plan_markdown": str(run_dir / "plan.md"),
        }
        if result.path != raw_result.path:
            manifest["final_video_without_bgm"] = raw_result.to_dict()
            manifest["final_video_with_bgm"] = result.to_dict()
            manifest["background_music"] = result.metadata.get("background_music", {})
        elif isinstance(result.metadata.get("background_music"), dict):
            manifest["final_video_with_bgm"] = result.to_dict()
            manifest["background_music"] = result.metadata.get("background_music", {})
        if intro_assets:
            manifest["cover_image"] = intro_assets["cover_image"].to_dict()
            if "intro_audio" in intro_assets:
                manifest["intro_audio"] = intro_assets["intro_audio"].to_dict()
            else:
                manifest.pop("intro_audio", None)
            manifest["intro_clip"] = intro_assets["intro_clip"].to_dict()
        if full_video_voiceover:
            manifest["full_video_voiceover"] = raw_result.metadata.get("full_video_voiceover", {})
        manifest["final_video"] = result.to_dict()
        try:
            app.write_json(manifest_path, manifest)
        except OSError as error:
            if getattr(error, "errno", None) not in {28, 122}:
                raise
            # The final media may have been safely spooled to local disk while the
            # shared filesystem is full. Do not turn a verified finished film into
            # a failed job solely because its small manifest update cannot land;
            # _run_payload also discovers the final file from the final directory.
            app._append_job_event(
                job_id,
                "metadata_deferred",
                "共享存储已满；成片已完成，manifest 更新暂缓",
                stage="final",
                metadata={"final_video": str(result.path)},
            )
        return {
            "final_video": result.to_dict(),
            "final_video_with_bgm": result.to_dict() if result.path != raw_result.path else None,
            "run": delivered_run_payload(run_id, run_dir, app.ROOT, result.to_dict()),
        }

    @staticmethod
    def _publish_final_rebuild(pending_dir: Path, final_dir: Path, raw_result: Any, result: Any) -> None:
        """Leave the previous playable video in place until its replacement is ready."""
        final_dir.mkdir(parents=True, exist_ok=True)
        delivery = result.path
        outputs = {path: final_dir / path.name for path in pending_dir.iterdir()
                   if path.is_file() and not path.name.startswith(".")}
        if delivery not in outputs or not delivery.stat().st_size:
            raise RuntimeError("rebuild did not produce a playable final file")
        # Move the primary delivery last, after its sidecars and audio variants.
        for path in sorted(outputs, key=lambda path: path == delivery):
            path.replace(outputs[path])
        published = {str(source): str(target) for source, target in outputs.items()}
        for asset in (raw_result, result):
            asset.path = outputs.get(asset.path, asset.path)
            source = str(asset.metadata.get("source_video") or "")
            if source in published:
                asset.metadata["source_video"] = published[source]
            music = asset.metadata.get("background_music")
            if isinstance(music, dict) and str(music.get("file") or "") in published:
                music["file"] = published[str(music["file"])]
