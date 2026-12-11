"""Schedule storyboard images and release dependent video work."""
from __future__ import annotations

import shutil
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Any
from shortdrama_pipeline.core.io_utils import mark_media_complete
from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.core.workflow_errors import RecoverableWorkflowError
from shortdrama_pipeline.production.clip_continuity import (
    ClipContinuationQueue, clip_tail_input_is_current, previous_clip_tail_index,
)
from shortdrama_pipeline.production.pipeline import ShortDramaPipeline
from shortdrama_pipeline.production.image_reuse import storyboard_image_reusable
from shortdrama_pipeline.production.reference_selector import (
    storyboard_layout_anchor_index, storyboard_can_add_layout_reference,
    storyboard_derivation_source_index,
)
from shortdrama_pipeline.production.storyboard_dependencies import StoryboardPrerequisites
from shortdrama_pipeline.production.references import video_entering_prop_ids


class StoryboardService:
    def __init__(self, application: Any) -> None:
        self.application = application

    def _generate_storyboard_stage(self,
        run_dir: Path,
        plan: StoryPlan,
        pipeline: ShortDramaPipeline,
        config: dict[str, Any],
        force: bool,
        job_id: str = "",
        sample_only: bool = False,
        sample_count: int = 1,
        runtime_future: Any = None,
        delivery_prefetch_out: dict[str, Any] | None = None,
        reference_assets_future: Any = None,
        reference_branch_events: dict[str, threading.Event] | None = None,
        reference_asset_events: dict[tuple[str, str], threading.Event] | None = None,
        reference_asset_condition: threading.Condition | None = None,
        production_shot_events: dict[str, threading.Event] | None = None,
        shot_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        app = self.application
        image_ext = app._image_extension(config)
        output_dir = app.ensure_dir(run_dir / "storyboard")
        generated = 0
        skipped = 0
        usage_report = None
        reusable_storyboard_ids = {
            str(shot.id) for index, shot in enumerate(plan.shots, start=1)
            if not force and storyboard_image_reusable(
                app._storyboard_path(run_dir, shot, index, image_ext),
                run_dir=run_dir, shot_id=shot.id,
                evaluation_enabled=app.image_evaluation_enabled(config),
                allow_quality_warning=not app._image_fail_on_exhausted_retries(config),
                allow_review_unavailable=not (config.get('evaluation') or {}).get('semantic_fail_on_error', False),
                spatial_required=bool((shot.visual_directive or {}).get("spatial_state"))
                and bool((config.get("evaluation") or {}).get("semantic_enabled", False)),
            )
        }
        stream_clips = app._storyboard_clip_streaming_enabled(config, sample_only=sample_only)
        if stream_clips and not force:
            video_ext = app._video_extension(config)
            stream_clips = any(
                not app._expected_clip_path(
                    config,
                    run_dir / "clips" / f"{index:03d}_{app._safe_filename(shot.id)}{video_ext}",
                    plan=plan,
                    shot=shot,
                ).exists() or str(shot.id) not in reusable_storyboard_ids
                for index, shot in enumerate(plan.shots, start=1)
            )
        clip_executor: ThreadPoolExecutor | None = None
        clip_queue: ClipContinuationQueue | None = None
        clip_inference_executor: ThreadPoolExecutor | None = None
        prompt_prefetch_executor: ThreadPoolExecutor | None = None
        prompt_prefetch_futures: dict[str, Any] = {}
        prompt_prefetch_lock = threading.Lock()
        runtime_executor: ThreadPoolExecutor | None = None
        clip_futures: dict[Any, tuple[int, Any]] = {}
        submitted_clip_ids: set[str] = set()
        streamed_clip_failures: list[dict[str, Any]] = []
        clips_finished_event = threading.Event()
        ready_clip_paths: set[Path] = set()
        ready_clip_paths_lock = threading.Lock()
        delivery_executor: ThreadPoolExecutor | None = None
        intro_prefetch_future = None
        intro_keyframe_executor: ThreadPoolExecutor | None = None
        intro_keyframe_futures: dict[str, Any] = {}
        intro_keyframe_specs = app.intro_keyframe_prefetch_specs(plan, config)
        transition_prefetch_future = None
        bgm_prefetch_executor: ThreadPoolExecutor | None = None
        bgm_prefetch_future = None
        accepted_clip_paths: dict[int, Path] = {}
        accepted_clip_paths_lock = threading.Lock()
        dialogue_audio_executor: ThreadPoolExecutor | None = None
        dialogue_audio_futures: dict[str, Any] = {}
        ready_storyboard_ids: set[str] = set()
        required_intro_storyboard_ids = set(app.intro_required_storyboard_ids(plan, config))
        runtime_validation_lock = threading.Lock()
        runtime_validated_at = 0.0
        voice_map_lock = threading.Lock()
        voice_map_applied = False

        def wait_for_entering_props(shot: Any) -> None:
            # An absent-at-time-zero prop must not delay the opening image,
            # but video/prompt work does require its completed design asset.
            if reference_asset_events is None:
                return
            for prop_id in video_entering_prop_ids(shot):
                event = reference_asset_events.get(("prop", prop_id))
                if event is None:
                    continue
                while not event.wait(timeout=0.1):
                    app._raise_if_job_cancelled(job_id)
                    if reference_assets_future is not None and reference_assets_future.done():
                        reference_assets_future.result()
                        if not event.is_set():
                            raise RuntimeError(f"{shot.id}: entering prop design was not produced: {prop_id}")

        def wait_for_character_voice() -> None:
            """Gate only dialogue/video work, never unrelated storyboard images."""
            nonlocal voice_map_applied
            i2v_cfg = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
            if app._i2v_dialogue_reference_mode(i2v_cfg) != "character_voice":
                return
            if reference_assets_future is not None and reference_branch_events:
                event = reference_branch_events.get("voice")
                if event is not None:
                    while not event.wait(timeout=0.1):
                        app._raise_if_job_cancelled(job_id)
                        if reference_assets_future.done():
                            reference_assets_future.result()
            with voice_map_lock:
                if not voice_map_applied:
                    app._apply_character_voice_map(run_dir, pipeline)
                    voice_map_applied = True

        def shot_reference_keys(shot: Any) -> list[tuple[str, str]]:
            return app._shot_reference_asset_keys(plan, shot)

        def shot_references_ready(shot: Any) -> bool:
            production_event = (
                production_shot_events.get(str(shot.id))
                if production_shot_events is not None
                else None
            )
            return (production_event is None or production_event.is_set()) and (
                reference_asset_events is None or all(
                    reference_asset_events.get(key) is None or reference_asset_events[key].is_set()
                    for key in shot_reference_keys(shot)))

        def wait_for_shot_reference_branches(shot: Any) -> None:
            if reference_assets_future is None or not reference_branch_events:
                return
            production_event = (
                production_shot_events.get(str(shot.id))
                if production_shot_events is not None
                else None
            )
            while production_event is not None and not production_event.wait(timeout=0.1):
                app._raise_if_job_cancelled(job_id)
                if reference_assets_future.done():
                    reference_assets_future.result()
            if reference_asset_events is not None:
                while not shot_references_ready(shot):
                    app._raise_if_job_cancelled(job_id)
                    if reference_assets_future.done():
                        reference_assets_future.result()
                    if reference_asset_condition is not None:
                        with reference_asset_condition:
                            reference_asset_condition.wait(timeout=0.1)
                    else:
                        time.sleep(0.1)
                return
            required_stages: list[str] = []
            if any(
                app.should_promote_asset(plan, "subject", subject_id)
                for subject_id in shot.subjects
            ):
                required_stages.append("subjects")
            if any(
                app.should_promote_asset(plan, "prop", prop_id)
                for prop_id in shot.props
            ):
                required_stages.append("props")
            if app.should_promote_asset(plan, "scene", shot.scene_id):
                required_stages.append("scenes")
            for stage in required_stages:
                event = reference_branch_events.get(stage)
                if event is None:
                    continue
                while not event.wait(timeout=0.1):
                    app._raise_if_job_cancelled(job_id)
                    if reference_assets_future.done():
                        reference_assets_future.result()

        def delivery_pool() -> ThreadPoolExecutor:
            nonlocal delivery_executor
            if delivery_executor is None:
                delivery_executor = ThreadPoolExecutor(
                    max_workers=2,
                    thread_name_prefix="streaming-delivery",
                )
            return delivery_executor

        def start_ready_intro_keyframes() -> None:
            """Submit each intro image as soon as its own DAG inputs are ready."""
            nonlocal intro_keyframe_executor
            if not stream_clips or sample_only or not app.intro_enabled(config):
                return
            if reference_assets_future is not None:
                subjects_event = (
                    reference_branch_events.get("subjects")
                    if reference_branch_events
                    else None
                )
                if subjects_event is not None:
                    if not subjects_event.is_set():
                        return
                elif not reference_assets_future.done():
                    return
            ready_specs = [
                spec
                for spec in intro_keyframe_specs
                if str(spec["key"]) not in intro_keyframe_futures
                and (
                    not str(spec.get("anchor_shot_id") or "")
                    or str(spec["anchor_shot_id"]) in ready_storyboard_ids
                )
            ]
            if not ready_specs:
                return
            if intro_keyframe_executor is None:
                intro_cfg = config.get("intro") if isinstance(config.get("intro"), dict) else {}
                workers = max(
                    1,
                    min(
                        len(intro_keyframe_specs),
                        int(intro_cfg.get("keyframe_parallel_workers") or 3),
                    ),
                )
                intro_keyframe_executor = ThreadPoolExecutor(
                    max_workers=workers,
                    thread_name_prefix="intro-keyframe-dag",
                )
            for spec in ready_specs:
                key = str(spec["key"])
                intro_keyframe_futures[key] = intro_keyframe_executor.submit(
                    app.prefetch_intro_keyframe,
                    run_dir,
                    plan,
                    config=config,
                    image_provider=pipeline.providers.image,
                    spec=spec,
                    force=force,
                )
                app._append_job_event(
                    job_id,
                    "parallel_started",
                    f"片头关键帧开始提前生成：{key}",
                    stage="intro",
                    metadata={
                        "keyframe": key,
                        "anchor_shot_id": str(spec.get("anchor_shot_id") or ""),
                    },
                )

        def start_intro_prefetch() -> None:
            nonlocal intro_prefetch_future
            start_ready_intro_keyframes()
            if (
                intro_prefetch_future is not None
                or not stream_clips
                or sample_only
                or not app.intro_enabled(config)
                or not required_intro_storyboard_ids.issubset(ready_storyboard_ids)
            ):
                return
            app._append_job_event(
                job_id,
                "parallel_started",
                "片头所需分镜锚点已就绪，片头开始与其余分镜及正文视频并行制作",
                stage="intro",
                metadata={"required_storyboard_ids": sorted(required_intro_storyboard_ids)},
            )
            intro_prefetch_future = delivery_pool().submit(
                app.build_intro_assets,
                run_dir,
                plan,
                config=config,
                image_provider=pipeline.providers.image,
                tts_provider=pipeline.providers.tts,
                i2v_provider=pipeline.providers.i2v,
                voice=app._tts_voice_for_config(config, plan.narration_voice),
                force=force,
                include_audio=app.intro_audio_enabled(
                    config,
                    default=app._speech_audio_enabled(config),
                ) and not app._full_video_voiceover_enabled(config),
                prefetched_audio_future=(
                    delivery_prefetch_out.get("intro_audio_future")
                    if delivery_prefetch_out is not None
                    else None
                ),
                prefetched_keyframe_futures=dict(intro_keyframe_futures),
            )

        def start_transition_prefetch() -> None:
            nonlocal transition_prefetch_future
            if transition_prefetch_future is not None or not stream_clips or not app.intro_enabled(config):
                return
            joiner = pipeline.providers.joiner
            batch_size = max(2, int(getattr(joiner, "transition_batch_size", 3)))
            prefix_count = min(batch_size - 1, len(plan.shots))
            all_clip_paths = [
                app._expected_clip_path(
                    config,
                    run_dir / "clips" / f"{index:03d}_{app._safe_filename(shot.id)}{app._video_extension(config)}",
                    plan=plan,
                    shot=shot,
                )
                for index, shot in enumerate(plan.shots, start=1)
            ]
            remainder = all_clip_paths[prefix_count:]
            groups = [
                remainder[offset : offset + batch_size]
                for offset in range(0, len(remainder), batch_size)
            ]
            if not (
                getattr(joiner, "transition_enabled", False)
                and hasattr(joiner, "prepare_transition_groups")
                and groups
            ):
                return
            output_dir = run_dir / "final" / ".intro_parallel_transition_groups"
            shutil.rmtree(output_dir, ignore_errors=True)
            app._append_job_event(
                job_id,
                "parallel_started",
                "相邻正文片段就绪后按组流式预合并转场",
                stage="final",
                metadata={"transition_groups": len(groups)},
            )
            all_specs = app.build_final_transition_specs(plan)

            def render_ready_groups() -> list[Path]:
                outputs: list[Path | None] = [None] * len(groups)
                pending = set(range(len(groups)))
                group_futures: dict[Any, int] = {}
                workers = min(
                    len(groups),
                    max(1, int(getattr(joiner, "transition_precompose_workers", 6))),
                )
                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="transition-group") as executor:
                    while pending:
                        submitted = False
                        for group_index in list(pending):
                            group = groups[group_index]
                            with ready_clip_paths_lock:
                                group_ready = all(path in ready_clip_paths for path in group)
                            if not group_ready:
                                continue
                            source_start = prefix_count + group_index * batch_size
                            group_dir = output_dir / f"group_{group_index:04d}_work"
                            future = executor.submit(
                                joiner.prepare_transition_groups,
                                [group],
                                group_dir,
                                transition_specs=all_specs[
                                    source_start : source_start + len(group) - 1
                                ],
                                metadata={"title": plan.title, "request": plan.request},
                            )
                            group_futures[future] = group_index
                            pending.remove(group_index)
                            submitted = True
                        if pending and clips_finished_event.is_set() and not submitted:
                            missing = [
                                str(path)
                                for group_index in sorted(pending)
                                for path in groups[group_index]
                                if not path.is_file() or path.stat().st_size <= 0
                            ]
                            raise RuntimeError(
                                "cannot precompose transitions; clip outputs are missing: "
                                + ", ".join(missing)
                            )
                        if pending and not submitted:
                            clips_finished_event.wait(timeout=0.25)
                    for future in as_completed(group_futures):
                        group_index = group_futures[future]
                        rendered = future.result()
                        if len(rendered) != 1:
                            raise RuntimeError("transition group precomposition returned an invalid output")
                        outputs[group_index] = Path(rendered[0])
                return [path for path in outputs if path is not None]

            transition_prefetch_future = delivery_pool().submit(render_ready_groups)

        def start_bgm_prefetch() -> None:
            nonlocal bgm_prefetch_executor, bgm_prefetch_future
            bgm_cfg = config.get("background_music") if isinstance(config.get("background_music"), dict) else {}
            if (
                bgm_prefetch_future is not None
                or delivery_prefetch_out is None
                or not stream_clips
                or sample_only
                or not bool(bgm_cfg.get("enabled", False))
                or not bool(bgm_cfg.get("prefetch_from_accepted_clips", True))
            ):
                return
            with accepted_clip_paths_lock:
                if len(accepted_clip_paths) != len(plan.shots):
                    return
                shot_paths = [accepted_clip_paths[index] for index in range(1, len(plan.shots) + 1)]
            final_ext = str(config.get("joiner", {}).get("extension", ".mp4") or ".mp4")
            if not final_ext.startswith("."):
                final_ext = f".{final_ext}"
            final_path = run_dir / "final" / f"{app._safe_filename(run_dir.name)}{final_ext}"
            app._append_job_event(
                job_id,
                "parallel_started",
                "全部正文片段已验收，按真实时长提前生成 BGM",
                stage="bgm",
                metadata={"accepted_clip_count": len(shot_paths)},
            )

            def prepare_from_accepted_clips():
                source_paths = list(shot_paths)
                has_intro = False
                if app.intro_enabled(config):
                    if intro_prefetch_future is None:
                        raise RuntimeError("intro prefetch was not started before exact BGM prefetch")
                    intro_assets = intro_prefetch_future.result()
                    intro_clip = intro_assets.get("intro_clip") if isinstance(intro_assets, dict) else None
                    if intro_clip is None:
                        raise RuntimeError("intro prefetch returned no intro clip")
                    source_paths.insert(0, Path(intro_clip.path))
                    has_intro = True
                probe_workers = max(1, min(8, len(source_paths)))
                with ThreadPoolExecutor(max_workers=probe_workers, thread_name_prefix="bgm-ffprobe") as probe_pool:
                    durations = list(
                        probe_pool.map(
                            lambda path: app._cached_clip_duration(run_dir, Path(path)),
                            source_paths,
                        )
                    )
                timeline: list[dict[str, Any]] = []
                cursor = 0.0
                for source_index, (source_path, duration) in enumerate(zip(source_paths, durations)):
                    is_intro = has_intro and source_index == 0
                    shot_index = 0 if is_intro else source_index + (0 if has_intro else 1)
                    next_cursor = cursor + max(0.0, float(duration or 0.0))
                    timeline.append(
                        {
                            "kind": "intro" if is_intro else "shot",
                            "shot_index": shot_index,
                            "start": round(cursor, 3),
                            "end": round(next_cursor, 3),
                            "duration_seconds": float(duration),
                            "path": str(source_path),
                        }
                    )
                    cursor = next_cursor
                return pipeline.prepare_background_music(
                    final_path,
                    plan,
                    plan.request or plan.title,
                    duration_seconds=cursor,
                    video_metadata={"clip_timeline": timeline},
                    force_regenerate=force,
                )

            bgm_prefetch_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="streaming-bgm")
            bgm_prefetch_future = bgm_prefetch_executor.submit(
                prepare_from_accepted_clips,
            )
            delivery_prefetch_out["bgm_future"] = bgm_prefetch_future
            delivery_prefetch_out["bgm_executor"] = bgm_prefetch_executor

        def record_accepted_clip(index: int, path: Path) -> None:
            app._cached_clip_duration(run_dir, Path(path))
            with accepted_clip_paths_lock:
                accepted_clip_paths[index] = Path(path)
                all_accepted = len(accepted_clip_paths) == len(plan.shots)
            if all_accepted:
                start_bgm_prefetch()

        def start_dialogue_audio_prefetch() -> None:
            nonlocal dialogue_audio_executor
            if dialogue_audio_executor is not None or not stream_clips:
                return
            i2v_cfg = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
            if app._i2v_dialogue_reference_mode(i2v_cfg) != "character_voice":
                return
            candidates = []
            video_ext = app._video_extension(config)
            for index, shot in enumerate(plan.shots, start=1):
                expected_path = app._expected_clip_path(
                    config,
                    run_dir / "clips" / f"{index:03d}_{app._safe_filename(shot.id)}{video_ext}",
                    plan=plan,
                    shot=shot,
                )
                if force or not expected_path.exists() or expected_path.stat().st_size <= 0:
                    candidates.append((index, shot))
            if not candidates:
                return
            parallel_cfg = config.get("parallel") if isinstance(config.get("parallel"), dict) else {}
            workers = max(1, min(len(candidates), int(parallel_cfg.get("dialogue_audio_workers") or 4)))
            dialogue_audio_executor = ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="dialogue-audio-prefetch",
            )

            def prefetch_after_voice_ready(index: int, shot: Any) -> dict[str, Any]:
                wait_for_character_voice()
                return app._prefetch_character_dialogue_audio_for_shot(
                    run_dir,
                    plan,
                    pipeline,
                    config,
                    shot,
                    index,
                    job_id=job_id,
                )

            for index, shot in candidates:
                dialogue_audio_futures[str(shot.id)] = dialogue_audio_executor.submit(
                    prefetch_after_voice_ready,
                    index,
                    shot,
                )
            app._append_job_event(
                job_id,
                "parallel_started",
                "全部 Shot 对白音频开始与分镜图并行预取",
                stage="tts",
                metadata={"shot_count": len(candidates), "workers": workers},
            )

        def finish_delivery_prefetch() -> tuple[bool, list[str]]:
            intro_ready = False
            transition_paths: list[str] = []
            if intro_prefetch_future is not None:
                try:
                    assets = intro_prefetch_future.result()
                    intro_ready = bool(assets and assets.get("intro_clip"))
                    app._append_job_event(
                        job_id,
                        "parallel_complete",
                        "片头已在正文视频阶段提前完成",
                        stage="intro",
                    )
                except Exception as error:
                    app._append_job_event(
                        job_id,
                        "parallel_fallback",
                        "片头提前制作失败，将在最终阶段回退重建",
                        stage="intro",
                        metadata={"error": f"{type(error).__name__}: {error}"},
                    )
            if transition_prefetch_future is not None:
                try:
                    transition_paths = [str(path) for path in transition_prefetch_future.result()]
                    app._append_job_event(
                        job_id,
                        "parallel_complete",
                        "正文转场组已提前完成",
                        stage="final",
                        metadata={"transition_groups": len(transition_paths)},
                    )
                except Exception as error:
                    app._append_job_event(
                        job_id,
                        "parallel_fallback",
                        "转场提前制作失败，将在最终阶段回退重建",
                        stage="final",
                        metadata={"error": f"{type(error).__name__}: {error}"},
                    )
            if intro_keyframe_executor is not None:
                intro_keyframe_executor.shutdown(wait=True, cancel_futures=True)
            if delivery_executor is not None:
                delivery_executor.shutdown(wait=True, cancel_futures=True)
            return intro_ready, transition_paths

        if stream_clips:
            from shortdrama_pipeline.inference.runtime import ensure_h3_worker_pool

            gpu_workers = app._storyboard_clip_streaming_workers(config, len(plan.shots))
            inference_workers = app._clip_pipeline_workers(
                config,
                len(plan.shots),
                gpu_workers=gpu_workers,
            )
            postprocess_workers = app._clip_postprocess_workers(config, len(plan.shots))
            # Prompt compilation and raw H3 generation live in their own pool. A
            # completed render therefore releases inference capacity immediately,
            # even while Dialogue QA, subtitle burn and visual QA are still busy.
            clip_inference_executor = ThreadPoolExecutor(
                max_workers=inference_workers,
                thread_name_prefix="storyboard-clip-inference",
            )
            clip_executor = ThreadPoolExecutor(
                max_workers=postprocess_workers,
                thread_name_prefix="storyboard-clip-postprocess",
            )
            clip_queue = ClipContinuationQueue(clip_executor)
            if pipeline.providers.i2v.supports_prompt_prefetch:
                prompt_prefetch_executor = ThreadPoolExecutor(
                    max_workers=min(
                        len(plan.shots),
                        max(1, int(getattr(pipeline.providers.i2v, "prompt_compile_workers", 1))),
                    ),
                    thread_name_prefix="storyboard-h3-prompt-prefetch",
                )
            if runtime_future is None:
                runtime_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clip-runtime")
                runtime_future = runtime_executor.submit(
                    ensure_h3_worker_pool,
                    config,
                    progress=lambda message: app._append_job_event(
                        job_id, "runtime_status", message, stage="clip"
                    ),
                )
            app._append_job_event(
                job_id,
                "pipeline_started",
                "已启用分镜图到片段视频的流水线生成",
                stage="storyboard",
                metadata={"storyboard_clip_streaming": True},
            )
            app._append_job_event(
                job_id,
                "parallel_started",
                (
                    f"视频生成与后处理使用独立队列：generation={inference_workers}，"
                    f"postprocess={postprocess_workers}"
                ),
                stage="clip",
                metadata={
                    "inference_workers": inference_workers,
                    "postprocess_workers": postprocess_workers,
                    "gpu_workers": gpu_workers,
                    "context_ir_workers": int(
                        getattr(pipeline.providers.i2v, "prompt_compile_workers", 1)
                    ),
                },
            )

        start_dialogue_audio_prefetch()
        start_transition_prefetch()

        def submit_clip(index: int, shot: Any, *, force_video: bool) -> None:
            if clip_queue is None or runtime_future is None or shot.id in submitted_clip_ids:
                return
            submitted_clip_ids.add(shot.id)
            source = previous_clip_tail_index(plan, shot, index)
            clip_path = run_dir / "clips" / f"{index:03d}_{app._safe_filename(shot.id)}{app._video_extension(config)}"
            expected_path = app._expected_clip_path(config, clip_path, plan=plan, shot=shot)
            if source is None and expected_path.exists() and expected_path.stat().st_size > 0 and not force_video:
                with ready_clip_paths_lock:
                    ready_clip_paths.add(expected_path)
                record_accepted_clip(index, expected_path)
                clip_queue.register_existing(index)
                return
            app._append_job_event(
                job_id,
                "item_queued",
                (f"分镜图已就绪，等待上一镜尾帧：{shot.id}" if source is not None
                 else f"分镜图已就绪，排队生成片段视频：{shot.id}"),
                stage="clip",
                metadata={"id": shot.id, "name": shot.title, "index": index},
            )

            def generate_ready_clip():
                regenerate = force_video
                if source is not None and expected_path.is_file() and expected_path.stat().st_size > 0 and not force_video:
                    previous = plan.shots[source - 1]
                    original = run_dir / "clips" / f"{source:03d}_{app._safe_filename(previous.id)}{app._video_extension(config)}"
                    previous_path = app._expected_clip_path(config, original, plan=plan, shot=previous)
                    if clip_tail_input_is_current(expected_path, previous_path):
                        with ready_clip_paths_lock:
                            ready_clip_paths.add(expected_path)
                        record_accepted_clip(index, expected_path)
                        return None
                    regenerate = True
                wait_for_entering_props(shot)
                nonlocal runtime_validated_at
                wait_for_character_voice()
                runtime_future.result()
                # A completed prewarm future only proves that workers were live at
                # that earlier instant. Revalidate near submission so a pool
                # cancelled/replaced by another run cannot leave a stale "ready"
                # future blocking every streamed clip.
                with runtime_validation_lock:
                    if time.monotonic() - runtime_validated_at >= 30.0:
                        ensure_h3_worker_pool(
                            config,
                            progress=lambda message: app._append_job_event(
                                job_id, "runtime_status", message, stage="clip"
                            ),
                        )
                        runtime_validated_at = time.monotonic()
                app._raise_if_job_cancelled(job_id)
                app._append_job_event(
                    job_id,
                    "item_started",
                    f"开始生成片段视频：{shot.id}",
                    stage="clip",
                    metadata={"id": shot.id, "name": shot.title, "index": index},
                )
                result = app._generate_clip_for_shot(
                    run_dir,
                    plan,
                    pipeline,
                    config,
                    shot,
                    index,
                    force_audio=bool(config.get("clip_force_audio", True)),
                    force_video=regenerate,
                    dialogue_audio_prefetch_future=dialogue_audio_futures.get(str(shot.id)),
                    inference_executor=clip_inference_executor,
                    accepted_clip_callback=lambda path: record_accepted_clip(index, path),
                    prompt_prefetch_future=(
                        prompt_prefetch_futures.get(str(shot.id))
                        if prompt_prefetch_executor is not None
                        else None
                    ),
                )
                completed_path = app._expected_clip_path(
                    config,
                    run_dir / "clips" / f"{index:03d}_{app._safe_filename(shot.id)}{app._video_extension(config)}",
                    plan=plan,
                    shot=shot,
                )
                mark_media_complete(result.path)
                with ready_clip_paths_lock:
                    ready_clip_paths.add(completed_path)
                return result

            clip_futures[clip_queue.submit(index, source, generate_ready_clip)] = (index, shot)

        def prepare_and_submit_clip(index: int, shot: Any, *, force_video: bool) -> None:
            nonlocal generated, skipped, usage_report
            if not stream_clips:
                return
            montage_generated, montage_skipped, montage_usage = app._generate_montage_storyboards(
                run_dir,
                plan,
                pipeline,
                config,
                force=force_video,
                job_id=job_id,
                shot_entries=[(index, shot)],
            )
            generated += montage_generated
            skipped += montage_skipped
            usage_report = montage_usage or usage_report
            submit_clip(index, shot, force_video=force_video)

        def finish_streamed_clips() -> int:
            completed = 0
            try:
                if clip_queue is not None:
                    clip_queue.finish_inputs()
                for future in as_completed(clip_futures):
                    app._raise_if_job_cancelled(job_id)
                    index, shot = clip_futures[future]
                    try:
                        future.result()
                    except Exception as error:
                        failure = {
                            "id": shot.id,
                            "name": shot.title,
                            "index": index,
                            "error": f"{type(error).__name__}: {error}",
                        }
                        streamed_clip_failures.append(failure)
                        app._append_job_event(
                            job_id,
                            "item_failed",
                            f"片段视频失败，流水线继续：{shot.id}",
                            stage="clip",
                            metadata=failure,
                        )
                        print(
                            f"[streaming-warning] clip {shot.id} failed; continuing: {failure['error']}",
                            flush=True,
                        )
                        continue
                    completed += 1
                    completed_path = app._expected_clip_path(
                        config,
                        run_dir / "clips" / f"{index:03d}_{app._safe_filename(shot.id)}{app._video_extension(config)}",
                        plan=plan,
                        shot=shot,
                    )
                    with ready_clip_paths_lock:
                        ready_clip_paths.add(completed_path)
                    app._append_job_event(
                        job_id,
                        "item_complete",
                        f"完成片段视频：{shot.id}",
                        stage="clip",
                        metadata={"id": shot.id, "name": shot.title, "index": index},
                    )
            finally:
                clips_finished_event.set()
                if clip_executor is not None:
                    clip_executor.shutdown(wait=True, cancel_futures=True)
                if clip_inference_executor is not None:
                    clip_inference_executor.shutdown(wait=True, cancel_futures=True)
                if prompt_prefetch_executor is not None:
                    prompt_prefetch_executor.shutdown(wait=True, cancel_futures=True)
                if runtime_executor is not None:
                    runtime_executor.shutdown(wait=True, cancel_futures=True)
                if dialogue_audio_executor is not None:
                    dialogue_audio_executor.shutdown(wait=True, cancel_futures=True)
            if completed:
                app._run_clip_postprocessor(run_dir, config, force=force, job_id=job_id)
            return completed

        pending = []
        for index, shot in enumerate(plan.shots, start=1):
            if shot_ids is not None and shot.id not in shot_ids:
                continue
            app._raise_if_job_cancelled(job_id)
            output_path = app._storyboard_path(run_dir, shot, index, image_ext)
            if str(shot.id) in reusable_storyboard_ids:
                print(f"[skip] storyboard {shot.id}: {output_path}", flush=True)
                app._append_job_event(job_id, "item_skipped", f"跳过分镜图：{shot.id}", stage="storyboard", metadata={"id": shot.id, "name": shot.title, "index": index})
                skipped += 1
                ready_storyboard_ids.add(str(shot.id))
                prepare_and_submit_clip(index, shot, force_video=False)
                start_intro_prefetch()
                continue
            if output_path.exists() and not force:
                app._append_job_event(
                    job_id, "image_reuse_rejected", f"分镜尚未验收通过，重新制作：{shot.id}",
                    stage="storyboard", metadata={"id": shot.id, "index": index},
                )
            pending.append((index, shot, output_path))
        pending = app._apply_stage_sample_gate(pending, stage="storyboards", job_id=job_id, sample_only=sample_only, sample_count=sample_count)
        pending.sort(
            key=lambda item: (
                str(item[1].id) not in required_intro_storyboard_ids,
                item[0],
            )
        )
        generation_workers = app.parallel_workers(config, "storyboards", len(pending))
        parallel_config = config.get("parallel") if isinstance(config.get("parallel"), dict) else {}
        try:
            qa_workers = max(
                1,
                min(
                    int(parallel_config.get("storyboard_qa_workers") or generation_workers),
                    len(pending),
                ),
            )
        except (TypeError, ValueError):
            qa_workers = generation_workers
        # Keep serial image+QA admission for a one-slot provider. Otherwise a
        # queued slow request can occupy its only slot before a retry returns.
        inflight_workers = min(len(pending), generation_workers + (qa_workers if generation_workers > 1 else 0))
        entries_by_index = {index: (index, shot, output_path) for index, shot, output_path in pending}
        hard_prerequisites: dict[int, set[int]] = {}
        preferred_prerequisites: dict[int, set[int]] = {}
        derivation_prerequisites: dict[int, set[int]] = {}

        def storyboard_predecessors(index: int, shot: Any) -> tuple[set[int], set[int]]:
            event = production_shot_events.get(str(shot.id)) if production_shot_events else None
            if event is not None and not event.is_set():
                return set(), set()
            hard, preferred = set(), set()
            if app._storyboard_depends_on_previous(plan, shot, index, config=config):
                hard = {index-1}
            if storyboard_can_add_layout_reference(plan, shot, config):
                source_index = storyboard_derivation_source_index(plan, shot, index)
                if source_index is not None:
                    derivation_prerequisites[index] = {source_index}
                else:
                    source_index = storyboard_layout_anchor_index(plan, shot, index)
                if source_index is not None:
                    preferred = {source_index}
            return hard, preferred

        for index, shot, _output_path in pending:
            hard_prerequisites[index], preferred_prerequisites[index] = storyboard_predecessors(index, shot)
        prerequisites = StoryboardPrerequisites(
            entries_by_index, hard=hard_prerequisites, preferred=preferred_prerequisites,
        )
        if pending:
            provider_semaphore = threading.BoundedSemaphore(generation_workers)
            app._append_job_event(
                job_id,
                "parallel_started",
                (
                    f"流水线生成分镜图：{len(pending)} 个，"
                f"generation_workers={generation_workers}，qa_workers={qa_workers}，"
                f"inflight={inflight_workers}"
                ),
                stage="storyboard",
                metadata={
                    "generation_workers": generation_workers,
                    "qa_workers": qa_workers,
                    "inflight_workers": inflight_workers,
                },
            )
            executor = ThreadPoolExecutor(max_workers=inflight_workers)
            try:
                futures: dict[Any, tuple[int, Any]] = {}

                def submit_storyboard(index: int) -> None:
                    _entry_index, shot, output_path = entries_by_index[index]

                    def generate_ready_storyboard():
                        wait_for_shot_reference_branches(shot)
                        use_previous = app._storyboard_depends_on_previous(
                            plan, shot, index, config=config
                        )
                        prompt, reference_images, reference_manifest = app._storyboard_prompt_and_references(
                            run_dir,
                            plan,
                            shot,
                            index,
                            image_ext,
                            config=config,
                            allow_previous_storyboard=use_previous,
                        )
                        metadata = {
                            **app._storyboard_metadata(plan, shot, index),
                            "reference_count": len(reference_manifest),
                            "reference_ids": app._reference_ids(reference_manifest),
                        }
                        route = (shot.visual_directive or {}).get('storyboard_derivation') or {}
                        if route.get('source_shot_id') and not any(
                            row.get('reference_role') == 'storyboard_edit_base' for row in reference_manifest
                        ):
                            metadata['storyboard_derivation'] = {
                                'source_shot_id': route['source_shot_id'], 'applied': False,
                                'fallback_reason': 'no_accepted_compatible_base_in_reference_budget',
                            }
                            app._append_job_event(
                                job_id, 'quality_warning', f"编辑基准不可用，使用独立首帧：{shot.id}",
                                stage='storyboard', metadata={'id': shot.id, **metadata['storyboard_derivation']})
                        candidate_prefetches: dict[str, tuple[Future, Path]] = {}

                        def prefetch_candidate_prompt(_attempt: int, _candidate_path: Path) -> None:
                            if prompt_prefetch_executor is None or previous_clip_tail_index(plan, shot, index) is not None:
                                return
                            shot_id = str(shot.id)
                            candidate_path = Path(_candidate_path).resolve()
                            prefetch_output = (
                                app.ensure_dir(run_dir / "clips" / ".prompt_prefetch")
                                / (
                                    f"{index:03d}_{app._safe_filename(shot.id)}."
                                f"{candidate_path.stem}{app._video_extension(config)}"
                                )
                            )
                            def compile_ready_candidate():
                                wait_for_entering_props(shot)
                                return app._generate_clip_for_shot(
                                    run_dir, plan, pipeline, config, shot, index,
                                    force_audio=bool(config.get("clip_force_audio", True)),
                                    force_video=True,
                                    dialogue_audio_prefetch_future=dialogue_audio_futures.get(shot_id),
                                    prompt_prefetch_only=True,
                                    prompt_prefetch_output_path=prefetch_output,
                                    storyboard_path_override=candidate_path,
                                )
                            future = prompt_prefetch_executor.submit(compile_ready_candidate)
                            with prompt_prefetch_lock:
                                candidate_prefetches[str(candidate_path)] = (future, prefetch_output)

                        harness_result = app._generate_image_with_harness(
                            run_dir=run_dir,
                            pipeline=pipeline,
                            config=config,
                            prompt=prompt,
                            output_path=output_path,
                            aspect_ratio=plan.art_style.aspect_ratio,
                            negative_prompt=plan.art_style.negative_prompt,
                            reference_images=reference_images,
                            metadata=metadata,
                            job_id=job_id,
                            event_stage="storyboard",
                            event_label=f"分镜图：{shot.id}",
                            reference_manifest=reference_manifest,
                            provider_semaphore=provider_semaphore,
                            candidate_ready_callback=prefetch_candidate_prompt,
                            input_conflict_repair=pipeline.storyboard_input_repair_handler(
                                plan, shot, run_dir, index, reference_manifest),
                        )
                        # Only the accepted immutable candidate may populate the
                        # final clip's cache. Rejected candidates keep isolated
                        # sidecars and therefore cannot block or overwrite it.
                        attempt_dir = run_dir / "image_attempts" / "storyboard" / str(shot.id)
                        current_version_path = attempt_dir / "current_version.json"
                        selected_prefetch: tuple[Future, Path] | None = None
                        if current_version_path.is_file():
                            current_version = int(
                                app.read_json(current_version_path).get("attempt") or 0
                            )
                            current_meta_path = attempt_dir / f"attempt_{current_version:03d}.json"
                            if current_meta_path.is_file():
                                current_meta = app.read_json(current_meta_path)
                                current_image_path = Path(
                                    str(current_meta.get("image_path") or "")
                                ).resolve()
                                with prompt_prefetch_lock:
                                    selected_prefetch = candidate_prefetches.get(
                                        str(current_image_path)
                                    )
                        if selected_prefetch is not None:
                            selected_future, selected_output = selected_prefetch
                            for candidate_future, _candidate_output in candidate_prefetches.values():
                                if candidate_future is not selected_future:
                                    candidate_future.cancel()
                            promoted_future: Future = Future()
                            final_clip_path = (
                                run_dir
                                / "clips"
                                / f"{index:03d}_{app._safe_filename(shot.id)}{app._video_extension(config)}"
                            )

                            def promote_selected_prefetch(completed_future: Future) -> None:
                                # The accepted clip may cancel this hand-off when a
                                # rare network prefetch exceeds its bounded wait.
                                # In that case the stale request must not overwrite
                                # accepted sidecars when it eventually returns.
                                if not promoted_future.set_running_or_notify_cancel():
                                    return
                                try:
                                    value = completed_future.result()
                                    app._promote_h3_prompt_prefetch_artifacts(
                                        selected_output,
                                        final_clip_path,
                                    )
                                except BaseException as error:
                                    promoted_future.set_exception(error)
                                else:
                                    promoted_future.set_result(value)

                            selected_future.add_done_callback(promote_selected_prefetch)
                            with prompt_prefetch_lock:
                                prompt_prefetch_futures[str(shot.id)] = promoted_future
                        return harness_result

                    future = executor.submit(generate_ready_storyboard)
                    futures[future] = (index, shot)

                waiting_for_inputs: set[int] = set()
                waiting_reasons: dict[int, tuple[str, ...]] = {}
                submitted_storyboard_indices: set[int] = set()

                def h3_feed_priority(index: int) -> tuple[bool, int, int]:
                    """Start reference-heavy stragglers early so they cannot own the tail."""
                    _entry_index, candidate, _output_path = entries_by_index[index]
                    return (
                        str(candidate.id) not in required_intro_storyboard_ids,
                        -len(shot_reference_keys(candidate)),
                        index,
                    )

                def release_or_wait(index: int) -> None:
                    if index in submitted_storyboard_indices:
                        return
                    _entry_index, shot, _output_path = entries_by_index[index]
                    ready = shot_references_ready(shot)
                    if ready:
                        # Later production batches publish into this same plan.
                        # Read the authored route only after its event is set.
                        hard, preferred = storyboard_predecessors(index, shot)
                        hard_prerequisites[index], preferred_prerequisites[index] = hard, preferred
                        ready = prerequisites.refresh(index, hard=hard, preferred=preferred)
                    if ready:
                        waiting_for_inputs.discard(index)
                        waiting_reasons.pop(index, None)
                        submitted_storyboard_indices.add(index)
                        submit_storyboard(index)
                        app._append_job_event(
                            job_id,
                            "dependency_released",
                            f"依赖满足，立即放行分镜：{shot.id}",
                            stage="storyboard",
                            metadata={
                                "id": shot.id,
                                "index": index,
                                "dependencies": [
                                    f"production:{shot.id}",
                                    *[f"{kind}:{asset_id}" for kind, asset_id in shot_reference_keys(shot)],
                                    *[f"storyboard:{plan.shots[parent-1].id}" for parent in sorted(
                                        hard_prerequisites.get(index, set())
                                        | preferred_prerequisites.get(index, set()))],
                                ],
                            },
                        )
                    else:
                        waiting_for_inputs.add(index)
                        missing_dependencies = [
                            f"{kind}:{asset_id}"
                            for kind, asset_id in shot_reference_keys(shot)
                            if reference_asset_events is not None
                            and reference_asset_events.get((kind, asset_id)) is not None
                            and not reference_asset_events[(kind, asset_id)].is_set()
                        ]
                        production_event = (
                            production_shot_events.get(str(shot.id))
                            if production_shot_events is not None
                            else None
                        )
                        if production_event is not None and not production_event.is_set():
                            missing_dependencies.insert(0, f"production:{shot.id}")
                        missing_dependencies.extend(f"storyboard:{plan.shots[parent-1].id}"
                                                    for parent in sorted(prerequisites.pending[index]))
                        signature = tuple(missing_dependencies)
                        if waiting_reasons.get(index) == signature:
                            return
                        waiting_reasons[index] = signature
                        app._append_job_event(
                            job_id,
                            "dependency_waiting",
                            f"分镜等待局部依赖：{shot.id}",
                            stage="storyboard",
                            metadata={
                                "id": shot.id,
                                "index": index,
                                "missing_dependencies": missing_dependencies,
                            },
                        )

                def release_newly_ready_inputs() -> None:
                    for waiting_index in sorted(
                        tuple(waiting_for_inputs),
                        key=h3_feed_priority,
                    ):
                        _entry_index, waiting_shot, _output_path = entries_by_index[waiting_index]
                        if shot_references_ready(waiting_shot):
                            release_or_wait(waiting_index)

                ready_indices = sorted(
                    prerequisites.initial_ready(),
                    key=h3_feed_priority,
                )
                app._append_job_event(
                    job_id,
                    "dependency_schedule_started",
                    f"分镜依赖调度：{len(ready_indices)} 个并发起点，{sum(bool(values) for values in prerequisites.pending.values())} 个基准/空间参照/连续动作依赖",
                    stage="storyboard",
                    metadata={
                        "parallel_roots": len(ready_indices),
                        "continuity_dependencies": sum(bool(values) for values in prerequisites.pending.values()),
                        "required_continuity": sum(bool(values) for values in prerequisites.hard.values()),
                        "preferred_layout": sum(bool(values) for values in prerequisites.preferred.values()),
                        "edit_base_dependencies": len(derivation_prerequisites),
                    },
                )
                for index, parents in sorted(prerequisites.pending.items()):
                    if parents:
                        app._append_job_event(
                            job_id, "dependency_waiting", f"分镜等待基准或连续动作参照：{plan.shots[index-1].id}",
                            stage="storyboard", metadata={
                                "id": plan.shots[index-1].id, "index": index,
                                "missing_dependencies": [f"storyboard:{plan.shots[parent-1].id}"
                                                         for parent in sorted(parents)],
                            },
                        )
                for index in ready_indices:
                    release_or_wait(index)

                while futures or waiting_for_inputs:
                    release_newly_ready_inputs()
                    if not futures:
                        if reference_assets_future is not None and reference_assets_future.done():
                            reference_assets_future.result()
                            release_newly_ready_inputs()
                            if waiting_for_inputs:
                                missing = ", ".join(entries_by_index[index][1].id for index in sorted(waiting_for_inputs))
                                raise RuntimeError(f"reference preparation completed without releasing dependent storyboards: {missing}")
                        if reference_asset_condition is not None:
                            with reference_asset_condition:
                                reference_asset_condition.wait(timeout=0.1)
                        else:
                            time.sleep(0.1)
                        continue
                    completed_futures, _pending_futures = wait(
                        tuple(futures), timeout=0.1, return_when=FIRST_COMPLETED
                    )
                    if not completed_futures:
                        continue
                    for future in completed_futures:
                        app._raise_if_job_cancelled(job_id)
                        index, shot = futures.pop(future)
                        try:
                            _, report = future.result()
                        except Exception as error:
                            failure = {
                                "id": shot.id,
                                "name": shot.title,
                                "index": index,
                                "error": f"{type(error).__name__}: {error}",
                                "recoverable": isinstance(error, RecoverableWorkflowError),
                                "code": getattr(error, 'code', ''),
                                "recovery": getattr(error, 'recovery_details', {}),
                            }
                            app._stop_job_on_failure(job_id, error)
                            app._append_job_event(
                                job_id,
                                "item_failed",
                                f"分镜图失败，已停止后续派发：{shot.id}",
                                stage="storyboard",
                                metadata=failure,
                            )
                            # The image operation already owns its retry budget.
                            # Do not reset that budget, release dependents or
                            # let the Agent silently repair and resume the run.
                            raise
                        usage_report = report or usage_report
                        mark_media_complete(entries_by_index[index][2])
                        generated += 1
                        ready_storyboard_ids.add(str(shot.id))
                        # Release image consumers as soon as the base task
                        # finishes; they do not need its video or introduction.
                        for dependent_index in prerequisites.resolve(index, succeeded=True):
                            release_or_wait(dependent_index)
                        prepare_and_submit_clip(index, shot, force_video=True)
                        start_intro_prefetch()
            except BaseException:
                clips_finished_event.set()
                for pool in (clip_executor, clip_inference_executor, prompt_prefetch_executor,
                             runtime_executor, dialogue_audio_executor, delivery_executor,
                             intro_keyframe_executor, bgm_prefetch_executor):
                    if pool is not None:
                        pool.shutdown(wait=False, cancel_futures=True)
                raise
            finally:
                # In-flight remote requests cannot be recalled. Cancel queued
                # work and report promptly; their admission checks prevent any
                # subsequent request or retry after the first terminal failure.
                executor.shutdown(wait=False, cancel_futures=True)
            if not stream_clips:
                montage_generated, montage_skipped, montage_usage = app._generate_montage_storyboards(
                    run_dir, plan, pipeline, config, force=force, job_id=job_id
                )
                generated += montage_generated
                skipped += montage_skipped
                usage_report = montage_usage or usage_report
            start_intro_prefetch()
            start_transition_prefetch()
            streamed_clips = finish_streamed_clips()
            intro_prefetched, transition_prefetched = finish_delivery_prefetch()
            summary = {
                "stage": "storyboards",
                "generated": generated,
                "skipped": skipped,
                "output_dir": str(output_dir),
                "streamed_clips": streamed_clips,
                "streamed_clip_failures": list(streamed_clip_failures),
                "intro_prefetched": intro_prefetched,
                "prefetched_transition_groups": transition_prefetched,
            }
            if usage_report:
                summary["api_usage"] = usage_report.get("summary", {})
            return summary

        # All images were reusable (or the sample was empty). Image generation
        # above uses the same dependency loop even with one provider slot.
        if not stream_clips:
            montage_generated, montage_skipped, montage_usage = app._generate_montage_storyboards(
                run_dir, plan, pipeline, config, force=force, job_id=job_id
            )
            generated += montage_generated
            skipped += montage_skipped
            usage_report = montage_usage or usage_report
        start_intro_prefetch()
        start_transition_prefetch()
        start_bgm_prefetch()
        streamed_clips = finish_streamed_clips()
        intro_prefetched, transition_prefetched = finish_delivery_prefetch()
        summary = {
            "stage": "storyboards",
            "generated": generated,
            "skipped": skipped,
            "output_dir": str(output_dir),
            "streamed_clips": streamed_clips,
            "streamed_clip_failures": list(streamed_clip_failures),
            "intro_prefetched": intro_prefetched,
            "prefetched_transition_groups": transition_prefetched,
        }
        if usage_report:
            summary["api_usage"] = usage_report.get("summary", {})
        return summary

    def _generate_montage_storyboards(self,
        run_dir: Path,
        plan: StoryPlan,
        pipeline: ShortDramaPipeline,
        config: dict[str, Any],
        *,
        force: bool,
        job_id: str,
        shot_entries: list[tuple[int, Any]] | None = None,
    ) -> tuple[int, int, dict[str, Any] | None]:
        app = self.application
        if not app._narrated_montage_enabled(config):
            return 0, 0, None
        image_ext = app._image_extension(config)
        montage_dir = app.ensure_dir(run_dir / "storyboard" / "montage")
        generated = 0
        skipped = 0
        usage_report = None
        entries = shot_entries or list(enumerate(plan.shots, start=1))
        for shot_index, shot in entries:
            if len(shot.montage_beats) < 2:
                raise ValueError(
                    f"narrated_montage requires at least two montage_beats for {shot.id}"
                )
            primary_path = app._storyboard_path(run_dir, shot, shot_index, image_ext)
            if not primary_path.exists():
                raise FileNotFoundError(f"missing primary storyboard for montage {shot.id}: {primary_path}")
            _prompt, references, reference_manifest = app._storyboard_prompt_and_references(
                run_dir,
                plan,
                shot,
                shot_index,
                image_ext,
                config=config,
                allow_previous_storyboard=app._storyboard_depends_on_previous(
                    plan, shot, shot_index, config=config
                ),
            )
            continuity_references = [primary_path, *references]
            shot_name = f"{shot_index:03d}_{app._safe_filename(shot.id)}"
            for beat_index, beat in enumerate(shot.montage_beats[1:], start=2):
                app._raise_if_job_cancelled(job_id)
                beat_id = beat.id or f"beat_{beat_index:02d}"
                output_path = montage_dir / f"{shot_name}_{app._safe_filename(beat_id)}{image_ext}"
                if output_path.exists() and not force:
                    skipped += 1
                    continue
                metadata = {
                    **app._storyboard_metadata(plan, shot, shot_index),
                    "kind": "montage_keyframe",
                    "id": f"{shot.id}:{beat_id}",
                    "shot_id": shot.id,
                    "beat_id": beat_id,
                    "beat_index": beat_index,
                    "beat_description": beat.description,
                    "beat_emphasis": beat.emphasis,
                    "reference_count": len(reference_manifest),
                    "reference_ids": app._reference_ids(reference_manifest),
                }
                _, report = app._generate_image_with_harness(
                    run_dir=run_dir,
                    pipeline=pipeline,
                    config=config,
                    prompt=app.append_reference_image_binding(
                        app.build_montage_beat_prompt(plan, shot, beat), reference_manifest
                    ),
                    output_path=output_path,
                    aspect_ratio=plan.art_style.aspect_ratio,
                    negative_prompt=plan.art_style.negative_prompt,
                    reference_images=continuity_references,
                    metadata=metadata,
                    job_id=job_id,
                    event_stage="storyboard",
                    event_label=f"蒙太奇关键帧：{shot.id}:{beat_id}",
                    reference_manifest=reference_manifest,
                )
                usage_report = report or usage_report
                generated += 1
        return generated, skipped, usage_report
