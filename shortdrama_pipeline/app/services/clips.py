"""Schedule Shot inference, postprocessing, reuse, and single-Shot rebuilds."""
from __future__ import annotations

import glob
import os
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

from shortdrama_pipeline.core.io_utils import mark_media_complete
from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.core.workflow_errors import UserInputError
from shortdrama_pipeline.production.clip_continuity import (
    ClipContinuationQueue, accepted_clip_tail, capture_clip_tail, match_opening_exposure, previous_clip_tail_index,
    publish_clip_tail, record_clip_tail_input, record_dialogue_span, shot_boundary_metadata,
)
from shortdrama_pipeline.production.pipeline import ShortDramaPipeline
from shortdrama_pipeline.core.retry_policy import attempt_limit
from shortdrama_pipeline.production.dialogue import reject_native_clip
from shortdrama_pipeline.production.dialogue_candidates import NativeDialogueCandidates
from shortdrama_pipeline.media.dialogue_transcript_review import review_asr_substitutions
from shortdrama_pipeline.media.video_identity_review import VideoContinuityReview


class ClipService:
    def __init__(self, application: Any) -> None:
        self.application = application

    def _generate_clip_stage(self,
        run_dir: Path,
        plan: StoryPlan,
        pipeline: ShortDramaPipeline,
        config: dict[str, Any],
        force: bool,
        job_id: str = "",
        sample_only: bool = False,
        sample_count: int = 1,
        runtime_future: Any = None,
        shot_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        app = self.application
        from shortdrama_pipeline.inference.runtime import ensure_h3_worker_pool

        app._apply_character_voice_map(run_dir, pipeline)
        artifact_payload = app.sync_run_artifacts(run_dir, config)
        clip_status_by_id = {
            str(item.get("id") or ""): str(item.get("clip_status") or "")
            for item in artifact_payload.get("shots", [])
            if isinstance(item, dict)
        }
        video_ext = app._video_extension(config)
        force_audio = bool(config.get("clip_force_audio", True))
        generated = 0
        skipped = 0
        failures: list[dict[str, Any]] = []
        pending = []
        for index, shot in enumerate(plan.shots, start=1):
            if shot_ids is not None and shot.id not in shot_ids:
                continue
            app._raise_if_job_cancelled(job_id)
            clip_path = run_dir / "clips" / f"{index:03d}_{app._safe_filename(shot.id)}{video_ext}"
            expected_clip_path = app._expected_clip_path(
                config, clip_path, plan=plan, shot=shot
            )
            clip_status = clip_status_by_id.get(shot.id, "")
            source = previous_clip_tail_index(plan, shot, index)
            source_pending = source is not None and bool(pending and pending[-1][0] == source)
            force_this_clip = force or clip_status == "stale" or source_pending
            if app._clip_output_reusable(
                expected_clip_path,
                artifact_status=clip_status,
                force=force_this_clip,
                subtitle_sidecar_required=(
                    str(
                        (
                            config.get("i2v")
                            if isinstance(config.get("i2v"), dict)
                            else {}
                        ).get("subtitle_mode")
                        or ""
                    ).strip().lower()
                    == "burn"
                    and bool(getattr(shot, "dialogues", None))
                ),
            ):
                if app._full_video_voiceover_enabled(config):
                    duration_ok, actual_duration, expected_duration = app._media_duration_status(
                        expected_clip_path,
                        shot.duration_seconds,
                    )
                    if not duration_ok:
                        print(
                            "[regenerate] clip "
                        f"{shot.id}: existing duration {actual_duration:.3f}s "
                        f"!= full-voiceover sync {expected_duration:.3f}s",
                            flush=True,
                        )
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
                        pending.append((index, shot, True))
                        continue
                print(f"[skip] clip {shot.id}: {expected_clip_path}", flush=True)
                app._append_job_event(job_id, "item_skipped", f"跳过片段视频：{shot.id}", stage="clip", metadata={"id": shot.id, "name": shot.title, "index": index})
                skipped += 1
                continue
            if force_this_clip and not force:
                app._append_job_event(
                    job_id,
                    "item_stale",
                    f"片段视频依赖已更新，重新生成：{shot.id}",
                    stage="clip",
                    metadata={"id": shot.id, "name": shot.title, "index": index},
                )
            # An existing file rejected above is an interrupted/stale render, not
            # a completed clip. Re-enter rendering + QA; otherwise the renderer's
            # file-exists branch skips QA/subtitles and has no accepted result.
            force_this_clip = force_this_clip or expected_clip_path.exists()
            pending.append((index, shot, force_this_clip))

        pending = app._apply_stage_sample_gate(pending, stage="clips", job_id=job_id, sample_only=sample_only, sample_count=sample_count)
        if not pending:
            return {"stage": "clips", "generated": 0, "skipped": skipped, "failures": []}
        app._initialize_job_item_progress(
            job_id,
            stage="clip",
            label="片段视频",
            total=len(pending),
        )
        if runtime_future is not None:
            runtime_future.result()
        # Revalidate even after a prewarm future completed: the originating Slurm
        # allocation may have disappeared while reference assets were rendering.
        ensure_h3_worker_pool(
            config,
            progress=lambda message: app._append_job_event(
                job_id,
                "runtime_status",
                message,
                stage="clip",
            ),
        )
        postprocess_force = force or any(force_video for _, _, force_video in pending)
        gpu_workers = app._clip_parallel_workers(config, len(pending))
        pipeline_workers = app._clip_pipeline_workers(
            config,
            len(pending),
            gpu_workers=gpu_workers,
        )
        postprocess_workers = app._clip_postprocess_workers(config, len(pending))
        if pipeline_workers > 1:
            print(
                f"[parallel] preparing {len(pending)} clips with {pipeline_workers} inference "
            f"tasks and {postprocess_workers} postprocess tasks for "
            f"{gpu_workers} GPU workers",
                flush=True,
            )
            app._append_job_event(
                job_id,
                "parallel_started",
                (
                    f"视频推理与后处理独立排队：inference={pipeline_workers}，"
                f"postprocess={postprocess_workers}，gpu_workers={gpu_workers}"
                ),
                stage="clip",
                metadata={
                    "inference_workers": pipeline_workers,
                    "postprocess_workers": postprocess_workers,
                    "gpu_workers": gpu_workers,
                    "prompt_prepare_workers": max(0, pipeline_workers - gpu_workers),
                },
            )

            def generate_pending_clip(
                index: int,
                shot,
                force_video: bool,
                inference_executor: ThreadPoolExecutor,
            ) -> None:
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
                    force_audio=force_audio,
                    force_video=force_video,
                    inference_executor=inference_executor,
                )
                mark_media_complete(result.path)

            with ThreadPoolExecutor(
                max_workers=pipeline_workers,
                thread_name_prefix="clip-inference",
            ) as inference_executor:
                with ThreadPoolExecutor(
                    max_workers=postprocess_workers,
                    thread_name_prefix="clip-postprocess",
                ) as postprocess_executor:
                    queue = ClipContinuationQueue(postprocess_executor)
                    futures = {}
                    for index, shot, force_video in pending:
                        app._raise_if_job_cancelled(job_id)
                        futures[
                            queue.submit(
                                index, previous_clip_tail_index(plan, shot, index),
                                generate_pending_clip, index, shot, force_video, inference_executor,
                            )
                        ] = (index, shot)
                    queue.finish_inputs()
                    for future in as_completed(futures):
                        app._raise_if_job_cancelled(job_id)
                        index, shot = futures[future]
                        try:
                            future.result()
                        except Exception as error:
                            failure = {
                                "id": shot.id,
                                "name": shot.title,
                                "index": index,
                                "error": f"{type(error).__name__}: {error}",
                            }
                            app._stop_job_on_failure(job_id, error)
                            for pending_future in futures:
                                pending_future.cancel()
                            app._append_job_event(
                                job_id,
                                "item_failed",
                                f"片段视频失败，生产已停止：{shot.id}",
                                stage="clip",
                                metadata=failure,
                            )
                            raise
                        print(f"[complete] clip {shot.id}: {index}/{len(plan.shots)}", flush=True)
                        app._append_job_event(job_id, "item_complete", f"完成片段视频：{shot.id}", stage="clip", metadata={"id": shot.id, "name": shot.title, "index": index})
                        generated += 1
            app._run_clip_postprocessor(run_dir, config, force=postprocess_force, job_id=job_id)
            return {"stage": "clips", "generated": generated, "skipped": skipped, "failures": failures}

        for index, shot, force_video in pending:
            app._raise_if_job_cancelled(job_id)
            clip_path = run_dir / "clips" / f"{index:03d}_{app._safe_filename(shot.id)}{video_ext}"
            print(f"[generate] clip {shot.id}: {clip_path}", flush=True)
            app._append_job_event(job_id, "item_started", f"开始生成片段视频：{shot.id}", stage="clip", metadata={"id": shot.id, "name": shot.title, "index": index})
            try:
                result = app._generate_clip_for_shot(
                    run_dir,
                    plan,
                    pipeline,
                    config,
                    shot,
                    index,
                    force_audio=force_audio,
                    force_video=force_video,
                )
                mark_media_complete(result.path)
            except Exception as error:
                failure = {
                    "id": shot.id,
                    "name": shot.title,
                    "index": index,
                    "error": f"{type(error).__name__}: {error}",
                }
                app._stop_job_on_failure(job_id, error)
                app._append_job_event(
                    job_id,
                    "item_failed",
                    f"片段视频失败，生产已停止：{shot.id}",
                    stage="clip",
                    metadata=failure,
                )
                raise
            print(f"[complete] clip {shot.id}: {clip_path}", flush=True)
            app._append_job_event(job_id, "item_complete", f"完成片段视频：{shot.id}", stage="clip", metadata={"id": shot.id, "name": shot.title, "index": index})
            generated += 1
        app._run_clip_postprocessor(run_dir, config, force=postprocess_force, job_id=job_id)
        return {"stage": "clips", "generated": generated, "skipped": skipped, "failures": failures}

    def _run_clip_postprocessor(self,
        run_dir: Path,
        config: dict[str, Any],
        *,
        force: bool,
        job_id: str,
    ) -> None:
        app = self.application
        refiner = config.get("ltx_refiner")
        refiner = refiner if isinstance(refiner, dict) else {}
        if not bool(refiner.get("enabled", False)):
            return
        if str(refiner.get("integration_status") or "") != "frontend_enabled":
            return
        app._append_job_event(
            job_id,
            "stage_started",
            "开始 LTX 2.5 视频增强",
            stage="clip",
        )
        app.run_ltx_refiner(run_dir, config, force=force)
        app._append_job_event(
            job_id,
            "stage_complete",
            "LTX 2.5 视频增强完成",
            stage="clip",
        )

    def _rebuild_clip(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        pipelines: list[ShortDramaPipeline] = []
        try:
            return app._rebuild_clip_impl(run_id, body, pipeline_out=pipelines)
        finally:
            # A rebuilt clip is still an intermediate artifact; keep any newly
            # designed character voice alive for subsequent clip repairs/final
            # assembly.  Final/full generation performs the project cleanup.
            pass

    def _rebuild_clip_impl(self,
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
        job_id = app._attach_job_cancel_check(config, body)
        app._raise_if_job_cancelled(job_id)
        shot_id = str(body.get("id", "")).strip()
        shot, index = app._find_shot(plan, shot_id)
        if not app._storyboard_path(run_dir, shot, index, app._image_extension(config)).is_file():
            raise UserInputError("请先生成本镜头的分镜图，再生成片段视频。", status=409)
        artifacts = app.sync_run_artifacts(run_dir, config) or {}
        graph = artifacts.get("production_graph") or {}
        storyboard = next(
            (node for node in graph.get("nodes", []) if node.get("id") == f"storyboard:{shot.id}"),
            None,
        )
        if storyboard is not None and storyboard.get("status") != "complete":
            raise UserInputError("本镜头的分镜图已过期或依赖尚未就绪，请先更新分镜图或试做本镜。", status=409)
        source = previous_clip_tail_index(plan, shot, index)
        if source is not None:
            source_id = plan.shots[source - 1].id
            source_node = next((node for node in graph.get("nodes", []) if node.get("id") == f"clip:{source_id}"), None)
            if source_node is not None and source_node.get("status") != "complete":
                raise UserInputError(f"本镜头要接上一镜的尾帧，请先生成片段 {source_id}。", status=409)
        pipeline = app.ShortDramaPipeline(config)
        pipeline_out.append(pipeline)
        # A node-level rebuild must use the same enriched production plan as the
        # full clip stage. The compact editable plan intentionally omits delivery,
        # bilingual text, and other generated performance fields.
        plan = app._prepare_production_plan(run_dir, plan, pipeline, config, job_id=job_id)
        app._configure_full_voiceover_sync_mode(config, pipeline)
        app._apply_character_voice_map(run_dir, pipeline)
        if app._full_video_voiceover_enabled(config):
            app._prepare_full_voiceover_sync_for_plan(run_dir, plan, pipeline, config, job_id=job_id)
        shot, index = app._find_shot(plan, shot_id)
        result = app._generate_clip_for_shot(
            run_dir,
            plan,
            pipeline,
            config,
            shot,
            index,
            force_audio=bool(body.get("force_audio", True)),
            prompt_override=str(body.get("prompt_override", "")).strip(),
        )
        app._raise_if_job_cancelled(job_id)
        mark_media_complete(result.path)
        return {"clip": result.to_dict(), "run": app._run_payload(run_id)}

    def _promote_h3_prompt_prefetch_artifacts(self,
        source_output_path: Path,
        target_output_path: Path,
    ) -> None:
        """Atomically promote sidecars compiled for the accepted storyboard candidate."""

        app = self.application
        source_output_path = Path(source_output_path)
        target_output_path = Path(target_output_path)
        app.ensure_dir(target_output_path.parent)
        for suffix in app._H3_PROMPT_PREFETCH_SIDECAR_SUFFIXES:
            source = source_output_path.with_suffix(source_output_path.suffix + suffix)
            if not source.is_file():
                continue
            target = target_output_path.with_suffix(target_output_path.suffix + suffix)
            temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
            try:
                shutil.copy2(source, temporary)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)

    def _storyboard_visual_qa_verified(self, run_dir: Path, shot_id: str) -> bool:
        """Reuse accepted storyboard QA instead of asking a second vision model."""
        app = self.application
        attempt_dir = run_dir / "image_attempts" / "storyboard" / str(shot_id)
        current_path = attempt_dir / "current_version.json"
        if not current_path.is_file():
            return False
        try:
            attempt = int(app.read_json(current_path).get("attempt") or 0)
            record = app.read_json(attempt_dir / f"attempt_{attempt:03d}.json")
        except (OSError, TypeError, ValueError):
            return False
        evaluation = record.get("evaluation") if isinstance(record, dict) else None
        if not isinstance(evaluation, dict) or str(evaluation.get("status") or "") != "pass":
            return False
        semantic = evaluation.get("semantic")
        if not isinstance(semantic, dict) or str(semantic.get("status") or "") != "pass":
            return False
        if semantic.get("hard_fail"):
            return False
        consistency = semantic.get("reference_consistency")
        if isinstance(consistency, dict):
            if str(consistency.get("status") or "") not in {"", "pass"}:
                return False
            if consistency.get("missing_or_wrong_ids") or consistency.get("swapped_or_confused_ids"):
                return False
        return True

    def _generate_clip_for_shot(self,
        run_dir: Path,
        plan: StoryPlan,
        pipeline: ShortDramaPipeline,
        config: dict[str, Any],
        shot,
        index: int,
        *,
        force_audio: bool,
        force_video: bool = True,
        prompt_override: str = "",
        dialogue_audio_prefetch_future: Any = None,
        inference_executor: ThreadPoolExecutor | None = None,
        accepted_clip_callback: Any = None,
        prompt_prefetch_only: bool = False,
        prompt_prefetch_future: Any = None,
        prompt_prefetch_output_path: Path | None = None,
        storyboard_path_override: Path | None = None,
    ):
        app = self.application
        app._raise_if_config_cancelled(config)
        image_ext = app._image_extension(config)
        audio_ext = app._audio_extension(config)
        video_ext = app._video_extension(config)
        shot_name = f"{index:03d}_{app._safe_filename(shot.id)}"
        storyboard_path = (
            Path(storyboard_path_override)
            if storyboard_path_override is not None
            else app._storyboard_path(run_dir, shot, index, image_ext)
        )
        if not storyboard_path.exists():
            raise FileNotFoundError(f"missing storyboard image for {shot.id}: {storyboard_path}")
        audio_path = run_dir / "audio" / f"{shot_name}_subtitle{audio_ext}"
        clip_path = run_dir / "clips" / f"{shot_name}{video_ext}"
        if prompt_prefetch_only and prompt_prefetch_output_path is not None:
            clip_path = Path(prompt_prefetch_output_path)
        i2v_cfg = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
        source = previous_clip_tail_index(plan, shot, index)
        cut_reference = None
        previous_clip: Path | None = None
        if source is not None and not prompt_prefetch_only and storyboard_path_override is None:
            previous = plan.shots[source - 1]
            previous_clip = run_dir / "clips" / f"{source:03d}_{app._safe_filename(previous.id)}{video_ext}"
            previous_clip = app._expected_clip_path(config, previous_clip, plan=plan, shot=previous)
            cut_reference = accepted_clip_tail(previous_clip)
            if cut_reference is not None:
                storyboard_path = cut_reference.path
                print(f"[clip-continuity] {shot.id} opens from {previous.id}'s video tail", flush=True)
            else:
                print(f"[clip-continuity] {shot.id}: no clean tail from {previous.id}; using {shot.id}'s storyboard", flush=True)
        saves_cut_tail = (
            not prompt_prefetch_only and index < len(plan.shots)
            and previous_clip_tail_index(plan, plan.shots[index], index + 1) == index
        )
        clean_cut_tail: Path | None = None
        attempted_cut_tail = False

        def save_clean_cut_tail(path: Path, *, before_subtitles: bool = False) -> None:
            nonlocal clean_cut_tail, attempted_cut_tail
            if not saves_cut_tail or attempted_cut_tail:
                return
            attempted_cut_tail = True
            if not before_subtitles and path.with_suffix(path.suffix + ".subtitle-burned.json").is_file():
                return
            try:
                clean_cut_tail = capture_clip_tail(path, clip_path, i2v_cfg)
            except (OSError, RuntimeError) as error:
                print(f"[clip-continuity] {shot.id} clean tail unavailable: {error}", flush=True)

        external_offscreen_dialogue = app._i2v_external_offscreen_dialogue_enabled(
            i2v_cfg, plan, shot
        )
        i2v_reference_records = app._i2v_reference_records_for_shot(
            run_dir, plan, shot, image_ext, config=config
        )
        if external_offscreen_dialogue:
            # The opening frame already anchors the listener. A separate front
            # portrait encourages H3 to turn toward and animate a readable mouth.
            i2v_reference_records = [
                record
                for record in i2v_reference_records
                if str(record.get("kind") or "") != "subject"
            ]
        references = [Path(str(record["path"])) for record in i2v_reference_records]
        app.ensure_dir(audio_path.parent)
        app.ensure_dir(clip_path.parent)

        subtitle = app.build_shot_subtitle(shot)
        usage_calls: list[dict[str, Any]] = []
        if dialogue_audio_prefetch_future is not None:
            prefetched_audio = dialogue_audio_prefetch_future.result()
            if isinstance(prefetched_audio, dict):
                usage_calls.extend(prefetched_audio.get("usage_calls") or [])
                if prefetched_audio.get("error"):
                    print(
                        f"[prefetch-warning] dialogue audio {shot.id}: "
                    f"{prefetched_audio['error']}; retrying on the normal path",
                        flush=True,
                    )
        resolved_duration = app.resolve_i2v_shot_duration(plan, shot, config=config)
        montage_keyframes: list[dict[str, Any]] = []
        if app._narrated_montage_enabled(config):
            if len(shot.montage_beats) < 2:
                raise ValueError(
                    f"narrated_montage requires at least two montage_beats for {shot.id}"
                )
            for beat_index, beat in enumerate(shot.montage_beats, start=1):
                beat_id = beat.id or f"beat_{beat_index:02d}"
                beat_path = (
                    storyboard_path
                    if beat_index == 1
                    else run_dir
                    / "storyboard"
                    / "montage"
                    / f"{shot_name}_{app._safe_filename(beat_id)}{image_ext}"
                )
                if not beat_path.exists():
                    raise FileNotFoundError(
                        f"missing montage keyframe for {shot.id}:{beat_id}: {beat_path}"
                    )
                montage_keyframes.append(
                    {
                        "path": str(beat_path),
                        "id": beat_id,
                        "description": beat.description,
                        "emphasis": beat.emphasis,
                        "duration_weight": beat.duration_weight,
                        "motion_style": beat.motion_style,
                        "transition": beat.transition,
                    }
                )
        (
            dialogue_audio_enabled,
            dialogue_override_enabled,
            dialogue_override_cfg,
        ) = app._i2v_dialogue_audio_modes(i2v_cfg)
        if external_offscreen_dialogue:
            dialogue_override_cfg = app._external_offscreen_dialogue_override_config(
                dialogue_override_cfg
            )
        dialogue_audio_enabled = dialogue_audio_enabled or external_offscreen_dialogue
        dialogue_override_enabled = dialogue_override_enabled or external_offscreen_dialogue
        dialogue_cues = (
            app.build_native_dialogue_cues(plan, shot, config=config)
            if bool(i2v_cfg.get("native_dialogue", False))
            else []
        )
        if app.is_nonverbal_insert_shot(shot):
            # A deliberate silent beat still uses H3 native ambience/effects, but
            # it has no speaker cue and therefore must not request a dialogue voice
            # reference or override track.
            dialogue_audio_enabled = False
            dialogue_override_enabled = False
        if dialogue_audio_enabled:
            language = str(plan.voiceover_language or "zh").strip().lower()
            spoken_lines = [
                line
                for line in shot.dialogues
                if app._localized_dialogue_text(line, language).strip()
            ]
            if len(spoken_lines) != len(dialogue_cues) or not spoken_lines:
                raise ValueError(
                    f"I2V dialogue audio for {shot.id} requires one spoken line per cue"
                )
            reference_mode = app._i2v_dialogue_reference_mode(i2v_cfg)
            reference_specs = app._i2v_audio_reference_specs(
                spoken_lines,
                audio_dir=run_dir / "audio",
                audio_ext=audio_ext,
                language=language,
                i2v_config=i2v_cfg,
                shot_name=shot_name,
                dialogue_override_enabled=dialogue_override_enabled,
                voice_ids=getattr(pipeline.providers.tts, "voice_ids", None),
            )
            audio_paths = []
            for line_index, spec in enumerate(reference_specs, start=1):
                app._raise_if_config_cancelled(config)
                line = spec["line"]
                text = str(spec["text"])
                dialogue_audio_path = Path(spec["path"])
                voice = ""
                voice_reserved = False
                if reference_mode == "character_voice":
                    voice = app._tts_voice_for_config(
                        config, app._dialogue_voice_description(line, plan)
                    )
                    # Validate casting without discarding an exact local sample
                    # solely because its temporary remote voice was cleaned up.
                    voice_reserved = app._reserve_character_voice(
                        run_dir,
                        pipeline,
                        speaker=line.speaker,
                        voice=voice,
                        language=language,
                        config=config,
                    )
                    # Reservation can select a new voice ID. Build its immutable
                    # waveform path only after that selection has completed.
                    spec = app._i2v_audio_reference_specs(
                        [line], audio_dir=run_dir / "audio", audio_ext=audio_ext,
                        language=language, i2v_config=i2v_cfg, shot_name=shot_name,
                        dialogue_override_enabled=dialogue_override_enabled,
                        voice_ids=getattr(pipeline.providers.tts, "voice_ids", None),
                    )[0]
                    dialogue_audio_path = Path(spec["path"])
                reference_ready = (
                    app._character_voice_reference_file_valid(dialogue_audio_path)
                    if reference_mode == "character_voice" else dialogue_audio_path.exists()
                )
                should_generate_reference = not reference_ready or (
                    force_audio and reference_mode != "character_voice"
                )
                if should_generate_reference:
                    metadata = {
                        "shot_id": shot.id,
                        "line_index": line_index,
                        "kind": str(spec["kind"]),
                        "delivery": str(spec["delivery"]),
                        "language": language,
                        "reference_mode": reference_mode,
                    }
                    if reference_mode == "character_voice":
                        metadata.update(
                            app._character_voice_reference_tts_metadata(i2v_cfg)
                        )
                    if reference_mode != "character_voice":
                        metadata.update(app.dialogue_tts_metadata(config, shot, line))
                    if reference_mode == "character_voice":
                        if voice_reserved:
                            # Voice identity is now stable in the provider map, so the
                            # slow HTTP synthesis can run concurrently across shots.
                            if not app._character_voice_reference_file_valid(dialogue_audio_path):
                                audio_result = pipeline.providers.tts.synthesize(
                                    text,
                                    dialogue_audio_path,
                                    speaker=line.speaker,
                                    voice=voice,
                                    metadata=metadata,
                                )
                                app._raise_if_config_cancelled(config)
                                app._record_character_voice_assignment(run_dir, audio_result)
                                usage_calls.extend(app.usage_calls_from_asset_results(audio_result))
                        else:
                            # Unknown providers may not expose a reservable voice-ID
                            # operation. Preserve the old atomic fallback for them.
                            with app.CHARACTER_VOICE_MAP_LOCK:
                                if not app._character_voice_reference_file_valid(dialogue_audio_path):
                                    app._apply_character_voice_map(run_dir, pipeline)
                                    audio_result = pipeline.providers.tts.synthesize(
                                        text,
                                        dialogue_audio_path,
                                        speaker=line.speaker,
                                        voice=voice,
                                        metadata=metadata,
                                    )
                                    app._raise_if_config_cancelled(config)
                                    app._record_character_voice_assignment(run_dir, audio_result)
                                    usage_calls.extend(app.usage_calls_from_asset_results(audio_result))
                    else:
                        audio_result = pipeline.providers.tts.synthesize(
                            text,
                            dialogue_audio_path,
                            speaker=line.speaker,
                            voice=app._tts_voice_for_config(
                                config, app._dialogue_voice_description(line, plan)
                            ),
                            metadata=metadata,
                        )
                        app._raise_if_config_cancelled(config)
                        app._record_character_voice_assignment(run_dir, audio_result)
                        usage_calls.extend(app.usage_calls_from_asset_results(audio_result))
                audio_paths.append(dialogue_audio_path)
        elif (
            app._speech_audio_enabled(config)
            and bool(config.get("tts", {}).get("synthesize_subtitles", False))
            and not app._full_video_voiceover_enabled(config)
        ):
            app._raise_if_config_cancelled(config)
            if force_audio or not audio_path.exists():
                speaker = "旁白"
                voice = app._tts_voice_for_config(config, plan.narration_voice)
                tts_metadata = {
                    "shot_id": shot.id,
                    "kind": "subtitle_narration",
                    **app.narration_tts_metadata(plan, shot),
                }
                audio_result = pipeline.providers.tts.synthesize(
                    subtitle,
                    audio_path,
                    speaker=speaker,
                    voice=voice,
                    metadata=tts_metadata,
                )
                app._raise_if_config_cancelled(config)
                audio_paths = [audio_result.path]
                usage_calls.extend(app.usage_calls_from_asset_results(audio_result))
            else:
                audio_paths = [audio_path]
        else:
            audio_paths = []

        app._raise_if_config_cancelled(config)
        clip_metadata = {
            **shot_boundary_metadata(plan, shot, index, config=config),
            "shot_id": shot.id,
            "shot_title": shot.title,
            "subtitle": subtitle,
            "description": shot.description,
            "composition": shot.composition,
            "camera": shot.camera,
            "video_prompt": shot.video_prompt,
            # Identity references cover the entire video, including later arrivals.
            # opening_frame separately controls who may appear at time zero.
            "subject_ids": app.video_reference_subject_ids(plan, shot),
            "speaking_subject_bindings": app._speaking_subject_bindings(plan, shot),
            "prop_ids": list(shot.props),
            "voiceover_language": str(plan.voiceover_language or "zh"),
            "style_description": " ".join(
                value
                for value in (
                    plan.art_style.base_style,
                    plan.art_style.visual_description,
                    plan.art_style.prompt_prefix,
                )
                if str(value or "").strip()
            ),
            "style_description_en": str(plan.art_style.i2v_description_en or "").strip(),
            "dialogues": [asdict(line) for line in shot.dialogues],
            "dialogue_continuity": dict(shot.dialogue_continuity or {}),
            "editorial_beat": dict(shot.editorial_beat or {}),
            "sound_cue": dict(shot.sound_cue or {}),
            "sound_cue_en": dict(shot.sound_cue_en or {}),
            "music_cue": dict(shot.music_cue or {}),
            "native_dialogue": bool(i2v_cfg.get("native_dialogue", False)),
            "subtitle_cues": dialogue_cues,
            "visual_directive": shot.visual_directive,
            "i2v_direction_en": shot.i2v_direction_en,
            "transition_to_next": shot.transition_to_next,
            "planned_duration_seconds": float(shot.duration_seconds),
            "resolved_duration_seconds": resolved_duration,
            "minimum_output_duration_seconds": app.minimum_native_output_duration(
                resolved_duration,
                dialogue_cues,
                i2v_cfg,
            ),
            "reference_bindings": [
                {
                    "kind": str(record.get("kind") or ""),
                    "id": str(record.get("id") or ""),
                    "name": str(record.get("name") or ""),
                    "role": str(record.get("role") or ""),
                    "view": str(record.get("view") or "front"),
                    "required_for_speaker_identity": bool(
                        record.get("required_for_speaker_identity", False)
                    ),
                    "required_for_visible_identity": bool(
                        record.get("required_for_visible_identity", False)
                    ),
                    "appears_after_opening": bool(record.get("appears_after_opening", False)),
                    "required_for_prop_identity": bool(record.get("required_for_prop_identity", False)),
                    "speaker": str(record.get("speaker") or ""),
                }
                for record in i2v_reference_records
            ],
            "montage_keyframes": montage_keyframes,
            "montage_beat_count": len(montage_keyframes),
            "internal_coverage_cuts": bool(i2v_cfg.get("internal_coverage_cuts", False)),
            "allow_cross_subject_dialogue_coverage": bool(
                i2v_cfg.get("allow_cross_subject_dialogue_coverage", False)
            ),
            "internal_coverage_cut_roles": (
                list(i2v_cfg.get("internal_coverage_cut_roles") or [])
                if isinstance(i2v_cfg.get("internal_coverage_cut_roles"), (list, tuple, set))
                else []
            ),
            "strict_speaker_reference_binding": app._requires_dedicated_speaker_identity_references(
                plan, shot
            ),
            "strict_visible_reference_binding": True,
            "storyboard_visual_qa_verified": app._storyboard_visual_qa_verified(
                run_dir,
                str(shot.id),
            ),
        }
        if cut_reference is not None:
            clip_metadata["uses_previous_clip_tail"] = True
        if dialogue_audio_enabled:
            clip_metadata["audio_reference_mode"] = reference_mode
            clip_metadata["audio_reference_speakers"] = [
                str(spec["speaker"]) for spec in reference_specs
            ]
        app._apply_full_video_clip_sync_metadata(clip_metadata, config, shot.duration_seconds)
        generation_metadata = dict(clip_metadata)
        if prompt_prefetch_only:
            # Each candidate compiles into isolated sidecars and only the accepted
            # candidate is promoted. Keep automatic visual grounding enabled here:
            # suppressing image payloads made the fast compiler blind to the exact
            # body placement and later reaction framing it was supposed to ground.
            # The network work still overlaps storyboard QA and rejected candidate
            # sidecars are never promoted to the final clip.
            generation_metadata["prompt_prefetch_candidate"] = True
        qa_cfg = i2v_cfg.get("dialogue_quality_assurance")
        qa_cfg = qa_cfg if isinstance(qa_cfg, dict) else {}
        qa_enabled = bool(qa_cfg.get("enabled", False)) and bool(dialogue_cues)
        camera_continuity_cfg = i2v_cfg.get("camera_continuity_qa")
        camera_continuity_cfg = (
            camera_continuity_cfg
            if isinstance(camera_continuity_cfg, dict)
            else {}
        )
        camera_continuity_enabled = bool(
            camera_continuity_cfg.get("enabled", True)
        ) and bool(dialogue_cues)
        zoom_guard_cfg = i2v_cfg.get("unintended_dialogue_zoom_guard")
        zoom_guard_cfg = zoom_guard_cfg if isinstance(zoom_guard_cfg, dict) else {}
        # Smooth camera motion is valid dramatic language. The legacy zoom guard
        # remains opt-in for specialized locked-camera projects; normal dialogue
        # uses the abrupt continuity check above instead.
        zoom_guard_enabled = bool(zoom_guard_cfg.get("enabled", False)) and bool(
            dialogue_cues
        )
        defer_native_subtitles = bool(
            (pipeline.providers.i2v.postprocess_native_subtitles
             or qa_enabled or app.ltx_refiner_enabled(config) or zoom_guard_enabled
             or ((saves_cut_tail or cut_reference is not None) and dialogue_cues))
            and not dialogue_override_enabled
            and str(i2v_cfg.get("subtitle_mode") or "").strip().lower() == "burn"
        )
        if defer_native_subtitles:
            generation_metadata["defer_subtitle_burn"] = True
        if dialogue_override_enabled:
            # The final subtitle timing depends on the synthesized ElevenLabs audio.
            generation_metadata["subtitle_cues"] = []
        if force_video or not clip_path.exists():
            if prompt_prefetch_future is not None:
                # The future was started only after this exact candidate passed
                # basic image validation.  Semantic QA has now accepted it, so its
                # Context-IR cache is safe to consume. Do not let one dead HTTP
                # connection own the pipeline tail: normal compiles finish in
                # roughly 20-40 seconds, so after the bounded hand-off wait the
                # regular provider path below launches the same required GPT
                # compiler again. This is a quality-preserving speculative retry,
                # not a local-prompt fallback.
                context_ir_cfg = (
                    i2v_cfg.get("context_ir")
                    if isinstance(i2v_cfg.get("context_ir"), dict)
                    else {}
                )
                try:
                    prefetch_wait_seconds = max(
                        1.0,
                        float(
                            context_ir_cfg.get("prefetch_handoff_timeout_seconds", 60)
                        ),
                    )
                except (TypeError, ValueError):
                    prefetch_wait_seconds = 60.0
                try:
                    prompt_prefetch_future.result(timeout=prefetch_wait_seconds)
                except FutureTimeoutError:
                    prompt_prefetch_future.cancel()
                    print(
                        f"[prompt-prefetch-warning] {shot.id}: prefetch exceeded "
                    f"{prefetch_wait_seconds:g}s; retrying the required GPT "
                    "compiler on the accepted frame",
                        flush=True,
                    )
                except Exception as error:
                    print(
                        f"[prompt-prefetch-warning] {shot.id}: prefetch failed "
                    f"({type(error).__name__}); retrying the required GPT "
                    "compiler on the accepted frame",
                        flush=True,
                    )
            prompt_config = config
            if external_offscreen_dialogue:
                prompt_config = {
                    **config,
                    "i2v": {
                        **i2v_cfg,
                        "native_dialogue": False,
                        "external_dialogue_postproduction": True,
                    },
                }
            manual_prompt = str(prompt_override or "").strip()
            if manual_prompt:
                base_i2v_prompt = manual_prompt
            else:
                director_prompt = app.build_i2v_prompt(plan, shot, config=prompt_config)
                if external_offscreen_dialogue:
                    director_prompt += (
                        "\nAudio contract: generate physical action sounds and natural room ambience "
                    "only. Generate no human speech, muttering, vocal lead-in, narration, or "
                    "off-screen voice. Every visible character keeps their mouth closed and does "
                    "not lip-sync; exact dialogue will be added in post-production."
                    )
                base_i2v_prompt = app.append_i2v_reference_binding(
                    director_prompt,
                    i2v_reference_records,
                    config=config,
                )
            if external_offscreen_dialogue:
                generation_metadata.update(
                    {
                        "native_dialogue": False,
                        "dialogues": [],
                        "speaking_subject_bindings": [],
                        "audio_reference_speakers": [],
                        "external_offscreen_dialogue": True,
                    }
                )
            qa_retries = (
                max(0, int(qa_cfg.get("max_retries", 1)))
                if qa_enabled
                else 0
            )
            content_qa_retries = (
                app._dialogue_qa_retry_limit([], qa_cfg) if qa_enabled else 0
            )
            camera_continuity_retries = (
                max(0, int(camera_continuity_cfg.get("max_retries", 2)))
                if camera_continuity_enabled
                else 0
            )
            previous_qa_issues: list[str] = []
            dialogue_candidates = NativeDialogueCandidates(run_dir, clip_path, config=i2v_cfg)
            visual_review = VideoContinuityReview(run_dir, storyboard_path,
                metadata=generation_metadata, config=config)
            aligned_cues = [dict(cue) for cue in dialogue_cues]
            accepted_audio_dynamics: dict[str, Any] = {}
            generation_attempts = attempt_limit(max(content_qa_retries + camera_continuity_retries + 1,
                                                     visual_review.max_attempts))
            camera_retries_used = 0
            content_retries_used = 0
            for generation_attempt in range(generation_attempts):
                i2v_prompt = app._i2v_dialogue_qa_retry_prompt(
                    base_i2v_prompt,
                    previous_qa_issues,
                )
                # Keep the exact model input beside the generated clip for inspection.
                app.write_text(clip_path.with_suffix(clip_path.suffix + ".prompt.txt"), i2v_prompt)
                attempt_metadata = {
                    **generation_metadata,
                    "generation_attempt": generation_attempt,
                    "seed_offset": generation_attempt * 100_003,
                    "dialogue_qa_retry_issues": list(previous_qa_issues),
                    "video_qa_retry": visual_review.retry_metadata,
                }
                if prompt_prefetch_only:
                    attempt_metadata["_prompt_prefetch_only"] = True
                generation_kwargs = {
                    "prompt": i2v_prompt,
                    "duration_seconds": resolved_duration,
                    "audio_paths": [] if external_offscreen_dialogue else audio_paths,
                    "reference_images": references,
                    "metadata": attempt_metadata,
                }
                if inference_executor is None:
                    result = pipeline.providers.i2v.generate(
                        storyboard_path,
                        clip_path,
                        **generation_kwargs,
                    )
                else:
                    # The caller owns a queue dedicated to prompt compilation and
                    # raw H3 generation. Once this future resolves, that capacity
                    # can feed the next GPU job while QA/subtitles continue here.
                    result = inference_executor.submit(
                        pipeline.providers.i2v.generate,
                        storyboard_path,
                        clip_path,
                        **generation_kwargs,
                    ).result()
                app._raise_if_config_cancelled(config)
                usage_calls.extend(app.usage_calls_from_asset_results(result))
                if prompt_prefetch_only:
                    return result
                from shortdrama_pipeline.media.raw_video import archive_raw_video
                result.metadata['raw_video_archive'] = archive_raw_video(
                    result.path, run_dir, shot.id, generation_attempt=generation_attempt,
                    seed_offset=attempt_metadata['seed_offset'])
                dialogue_cues = app.resolve_native_output_cues(dialogue_cues, result.metadata)
                aligned_cues = [dict(cue) for cue in dialogue_cues]
                if visual_review.check(result, attempt=generation_attempt + 1, maximum=generation_attempts):
                    clip_path.unlink(missing_ok=True)
                    continue
                if camera_continuity_enabled:
                    rendered_prompt_path = clip_path.with_suffix(
                        clip_path.suffix + ".prompt.txt"
                    )
                    rendered_prompt = (
                        rendered_prompt_path.read_text(encoding="utf-8")
                        if rendered_prompt_path.is_file()
                        else i2v_prompt
                    )
                    # Explicit H3 coverage sequences are allowed to cut. A prompt
                    # that requests only one continuous shot must not jump to a
                    # new framing in the middle of a line.
                    # The provider may atomically replace the rendered-prompt
                    # sidecar just after returning.  The director prompt is the
                    # authoritative edit contract, so consult both representations.
                    # Only separately generated legacy speech segments can have
                    # assembly boundaries. A prompt cannot authorize an H3 cut.
                    intentional_internal_cut = int(result.metadata.get("h3_speech_segment_count") or 0) > 1
                    if intentional_internal_cut:
                        print(
                            f"[camera-continuity] {shot.id}: explicit internal edit; "
                        "skipping unbroken-take QA",
                            flush=True,
                        )
                    if not intentional_internal_cut:
                        camera_continuity = app.analyze_camera_continuity(
                            result.path,
                            run_dir,
                            shot.id,
                            ffmpeg_binary=str(
                                i2v_cfg.get("ffmpeg_binary")
                                or i2v_cfg.get("ffmpeg_path")
                                or ""
                            ),
                            duration_seconds=resolved_duration,
                            threshold=float(
                                camera_continuity_cfg.get("threshold", 0.12)
                            ),
                            scale_step_threshold=float(
                                camera_continuity_cfg.get(
                                    "scale_step_threshold", 0.025
                                )
                            ),
                            attempt=generation_attempt + 1,
                        )
                        from shortdrama_pipeline.media.camera_continuity_review import confirm_scale_transition
                        camera_continuity, review_usage = confirm_scale_transition(
                            result.path, camera_continuity, run_dir=run_dir, config=config,
                            duration_seconds=resolved_duration,
                            ffmpeg_binary=str(i2v_cfg.get('ffmpeg_binary') or i2v_cfg.get('ffmpeg_path') or ''))
                        usage_calls.extend(review_usage)
                        result.metadata["camera_continuity"] = camera_continuity
                        if camera_continuity.get("abrupt_reframe"):
                            transition_time = float(
                                camera_continuity.get("transition_time_seconds") or 0.0
                            )
                            if (camera_retries_used < camera_continuity_retries
                                    and generation_attempt + 1 < generation_attempts):
                                camera_retries_used += 1
                                previous_qa_issues = ["sudden_camera_reframe"]
                                clip_path.unlink(missing_ok=True)
                                print(
                                    f"[camera-continuity-retry] {shot.id}: abrupt "
                                f"reframe at {transition_time:.3f}s; changing seed",
                                    flush=True,
                                )
                                continue
                            else:
                                reject_native_clip(clip_path,
                                    clip_path.with_suffix(clip_path.suffix + f'.camera-qa-{generation_attempt + 1}.json'),
                                    {**camera_continuity, 'status': 'fail', 'issues': ['sudden_camera_reframe']},
                                    run_dir=run_dir, shot_id=shot.id, attempts=generation_attempt + 1,
                                    stage='camera')
                if not qa_enabled or dialogue_override_enabled:
                    break

                try:
                    transcript = app.transcribe_dialogue_clip(
                        result.path,
                        api_key_env=str(
                            qa_cfg.get("api_key_env", "ELEVENLABS_API_KEY")
                        ),
                        model_id=str(qa_cfg.get("model_id", "scribe_v1")),
                        timeout_seconds=float(qa_cfg.get("timeout_seconds", 240)),
                        language_code=qa_cfg.get('language_code') or plan.voiceover_language,
                    )
                except Exception as error:
                    if not app.is_transient_dialogue_qa_error(error):
                        raise
                    qa_path = clip_path.with_suffix(
                        clip_path.suffix
                        + f".dialogue-qa-{generation_attempt + 1}.json"
                    )
                    app.write_json(
                        qa_path,
                        {
                            "status": "unavailable",
                            "issues": ["dialogue_qa_service_unavailable"],
                            "accepted_with_warning": True,
                            "subtitle_timing_fallback": "planned_cues",
                            "error": str(error)[:1000],
                        },
                    )
                    aligned_cues = [dict(cue) for cue in dialogue_cues]
                    print(
                        f"[dialogue-qa-warning] {shot.id}: service unavailable; "
                    "preserving native dialogue and burning planned subtitles",
                        flush=True,
                    )
                    break
                preview_cues = (
                    app.align_dialogue_cues_to_transcript(
                        dialogue_cues,
                        transcript,
                        lead_padding_seconds=float(
                            qa_cfg.get("subtitle_lead_padding_seconds", 0.04)
                        ),
                        tail_padding_seconds=float(
                            qa_cfg.get("subtitle_tail_padding_seconds", 0.10)
                        ),
                    )
                    if defer_native_subtitles
                    else [dict(cue) for cue in dialogue_cues]
                )
                expected_dialogue_lines = [
                    str(cue.get("text") or "") for cue in dialogue_cues
                ]
                minimum_lra_lu = app.minimum_lra_for_dialogue_cues(
                    dialogue_cues,
                    float(qa_cfg.get("minimum_lra_lu", 0.0)),
                )
                qa_result = app.evaluate_dialogue_transcript(
                    expected_dialogue_lines,
                    transcript,
                    audio_dynamics=app.analyze_audio_dynamics(
                        result.path,
                        config=i2v_cfg,
                        dialogue_cues=preview_cues,
                    ),
                    minimum_lra_lu=minimum_lra_lu,
                )
                qa_result = review_asr_substitutions(
                    qa_result, config=config, run_dir=run_dir, shot_id=shot.id)
                qa_path = clip_path.with_suffix(
                    clip_path.suffix + f".dialogue-qa-{generation_attempt + 1}.json"
                )
                app.write_json(qa_path, qa_result)
                if qa_result["status"] != "pass":
                    severe_flat_retry = app._should_retry_severely_flat_dialogue(
                        qa_result,
                        minimum_lra_lu=minimum_lra_lu,
                        config=qa_cfg,
                    )
                    qa_result["minimum_lra_lu"] = minimum_lra_lu
                    qa_result["severe_flat_retry_eligible"] = severe_flat_retry
                    app.write_json(qa_path, qa_result)
                    dialogue_candidates.record(result, attempt=generation_attempt + 1,
                        qa=qa_result, transcript=transcript, cues=dialogue_cues)
                    soft_retry_limit = max(
                        0,
                        int(qa_cfg.get("max_soft_retries", min(1, qa_retries))),
                    )
                    if severe_flat_retry:
                        soft_retry_limit = max(soft_retry_limit, 1)
                    if app._dialogue_qa_soft_failure_only(qa_result["issues"]):
                        measured_lra = (
                            qa_result.get("audio_dynamics", {}).get("lra_lu")
                            if isinstance(qa_result.get("audio_dynamics"), dict)
                            else None
                        )
                        print(
                            f"[dialogue-dynamics] {shot.id}: lra={measured_lra}; "
                        f"minimum={minimum_lra_lu}; retry={severe_flat_retry}",
                            flush=True,
                        )
                    retry_limit = (
                        soft_retry_limit
                        if app._dialogue_qa_soft_failure_only(qa_result["issues"])
                        else app._dialogue_qa_retry_limit(qa_result["issues"], qa_cfg)
                    )
                    if (content_retries_used < retry_limit
                            and generation_attempt + 1 < generation_attempts):
                        content_retries_used += 1
                        previous_qa_issues = [str(issue) for issue in qa_result["issues"]]
                        clip_path.unlink(missing_ok=True)
                        print(
                            f"[dialogue-retry] {shot.id}: "
                        f"{', '.join(previous_qa_issues)}; strengthening prompt and changing seed",
                            flush=True,
                        )
                        continue
                    selection = dialogue_candidates.restore_best(
                        result, attempts=generation_attempt + 1,
                        allow_content_warning=not app._dialogue_qa_fail_on_exhausted_retries(qa_cfg))
                    if selection is None:
                        reject_native_clip(clip_path, qa_path, qa_result,
                            run_dir=run_dir, shot_id=shot.id, attempts=generation_attempt + 1)
                    qa_result, transcript, dialogue_cues = selection
                result.metadata['dialogue_qa'] = qa_result
                accepted_audio_dynamics = dict(
                    qa_result.get("audio_dynamics")
                    if isinstance(qa_result.get("audio_dynamics"), dict)
                    else {}
                )
                if defer_native_subtitles:
                    aligned_cues = app.align_dialogue_cues_to_transcript(
                        dialogue_cues,
                        transcript,
                        lead_padding_seconds=float(
                            qa_cfg.get("subtitle_lead_padding_seconds", 0.04)
                        ),
                        tail_padding_seconds=float(
                            qa_cfg.get("subtitle_tail_padding_seconds", 0.10)
                        ),
                    )
                break
            if zoom_guard_enabled:
                camera_stability = app.stabilize_unintended_dialogue_zoom(
                    result.path,
                    run_dir,
                    shot.id,
                    ffmpeg_binary=str(
                        i2v_cfg.get("ffmpeg_binary") or i2v_cfg.get("ffmpeg_path") or ""
                    ),
                    duration_seconds=resolved_duration,
                    threshold=float(zoom_guard_cfg.get("threshold", 0.035)),
                    maximum_start_crop=float(
                        zoom_guard_cfg.get("maximum_start_crop", 0.12)
                    ),
                )
                result.metadata["camera_stability"] = camera_stability
            if app.ltx_refiner_enabled(config):
                app.preserve_clean_stage1_master(
                    run_dir,
                    result.path,
                    kind="shot",
                )
            if cut_reference is not None:
                offset = match_opening_exposure(Path(result.path), cut_reference.path, i2v_cfg)
                if offset is not None:
                    result.metadata["opening_luma_offset"] = offset
                    print(f"[clip-continuity] {shot.id} matched opening exposure ({offset:+.1f})", flush=True)
            if defer_native_subtitles:
                aligned_cues = (
                    aligned_cues
                    if qa_enabled
                    else [dict(cue) for cue in dialogue_cues]
                )
                if aligned_cues:
                    save_clean_cut_tail(Path(result.path), before_subtitles=True)
                    result.path = app.burn_subtitle_cues(
                        result.path,
                        aligned_cues,
                        config=i2v_cfg,
                        audio_dynamics=accepted_audio_dynamics,
                    )
                    result.metadata["subtitle_cues"] = aligned_cues
                    result.metadata["subtitle_timing"] = (
                        "asr_word_alignment" if qa_enabled else "planned_cues"
                    )
        if dialogue_override_enabled:
            voiced_clip_path = app._expected_clip_path(
                config, clip_path, plan=plan, shot=shot
            )
            result = app.replace_video_audio_with_dialogue(
                clip_path,
                audio_paths,
                dialogue_cues,
                voiced_clip_path,
                config=dialogue_override_cfg,
                metadata={
                    **clip_metadata,
                    "dialogue_audio_paths": [str(path) for path in audio_paths],
                },
            )
            rendered_cues = result.metadata.get("dialogue_cues")
            if (
                str(i2v_cfg.get("subtitle_mode") or "").strip().lower() == "burn"
                and isinstance(rendered_cues, list)
                and rendered_cues
            ):
                if app.ltx_refiner_enabled(config):
                    app.preserve_clean_stage1_master(
                        run_dir,
                        result.path,
                        kind="shot",
                    )
                for cue, line in zip(rendered_cues, spoken_lines):
                    cue["text_zh"] = app.dialogue_chinese_caption(line)
                    cue["text_en"] = str(getattr(line, "text_en", "") or "").strip()
                save_clean_cut_tail(Path(result.path), before_subtitles=True)
                result.path = app.burn_subtitle_cues(
                    result.path,
                    rendered_cues,
                    config=i2v_cfg,
                )
        if camera_continuity_enabled:
            final_prompt_path = clip_path.with_suffix(clip_path.suffix + ".prompt.txt")
            final_prompt = (
                final_prompt_path.read_text(encoding="utf-8")
                if final_prompt_path.is_file()
                else ""
            )
            if int(result.metadata.get("h3_speech_segment_count") or 0) <= 1:
                postproduction_continuity = app.analyze_camera_continuity(
                    result.path,
                    run_dir,
                    shot.id,
                    ffmpeg_binary=str(
                        i2v_cfg.get("ffmpeg_binary") or i2v_cfg.get("ffmpeg_path") or ""
                    ),
                    duration_seconds=resolved_duration,
                    threshold=float(camera_continuity_cfg.get("threshold", 0.12)),
                    scale_step_threshold=float(
                        camera_continuity_cfg.get("scale_step_threshold", 0.025)
                    ),
                    report_label="postproduction",
                )
                from shortdrama_pipeline.media.camera_continuity_review import confirm_scale_transition
                postproduction_continuity, review_usage = confirm_scale_transition(
                    result.path, postproduction_continuity, run_dir=run_dir, config=config,
                    duration_seconds=resolved_duration,
                    ffmpeg_binary=str(i2v_cfg.get('ffmpeg_binary') or i2v_cfg.get('ffmpeg_path') or ''))
                usage_calls.extend(review_usage)
                result.metadata["postproduction_camera_continuity"] = (
                    postproduction_continuity
                )
                if postproduction_continuity.get("abrupt_reframe"):
                    transition_time = float(
                        postproduction_continuity.get("transition_time_seconds") or 0.0
                    )
                    raise RuntimeError(
                        f"postproduction camera continuity QA failed for {shot.id}: "
                    f"abrupt reframe at {transition_time:.3f}s"
                    )
        if cut_reference is not None and previous_clip is not None:
            result.metadata["opening_from_clip_tail"] = str(cut_reference.path)
            try:
                record_clip_tail_input(Path(result.path), previous_clip, cut_reference)
            except OSError as error:
                print(f"[clip-continuity] {shot.id} could not record its opening reference: {error}", flush=True)
        save_clean_cut_tail(Path(result.path))
        if clean_cut_tail is not None:
            try:
                publish_clip_tail(clean_cut_tail, Path(result.path))
            except OSError as error:
                print(f"[clip-continuity] {shot.id} could not publish clean tail: {error}", flush=True)
        record_dialogue_span(Path(result.path), result.metadata.get("dialogue_qa") or {})
        if accepted_clip_callback is not None:
            accepted_clip_callback(Path(result.path))
        visual_qa = app.analyze_clip_visuals(
            result.path,
            run_dir,
            shot.id,
            ffmpeg_binary=str(i2v_cfg.get("ffmpeg_binary") or i2v_cfg.get("ffmpeg_path") or ""),
            frame_count=int(i2v_cfg.get("visual_qa_frame_count", 6)),
            duration_seconds=resolved_duration,
            srun_config=i2v_cfg.get("srun") if isinstance(i2v_cfg.get("srun"), dict) else None,
            identity_review=result.metadata.get("identity_qa"),
        )
        result.metadata["visual_qa"] = visual_qa
        if usage_calls:
            usage_report = app.append_run_usage_calls(run_dir, usage_calls, config)
            app._print_usage_progress(usage_report)
        return result

    def _apply_full_video_clip_sync_metadata(self,
        metadata: dict[str, Any],
        config: dict[str, Any],
        duration_seconds: float,
    ) -> None:
        app = self.application
        if not app._full_video_voiceover_enabled(config):
            return
        metadata["sync_duration_seconds"] = float(duration_seconds)
        metadata["sync_duration_source"] = "full_video_voiceover_timing"

    def _cached_clip_duration(self, run_dir: Path, path: Path) -> float:
        """Cache immutable accepted-media probes and invalidate by file stat."""
        app = self.application
        resolved = Path(path).resolve()
        stat = resolved.stat()
        try:
            cache_key = str(resolved.relative_to(run_dir.resolve()))
        except ValueError:
            cache_key = str(resolved)
        signature = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        cache_path = run_dir / "artifacts" / "accepted_clip_media.json"
        with app.CLIP_MEDIA_CACHE_LOCK:
            cache = app.read_json(cache_path) if cache_path.exists() else {}
            if not isinstance(cache, dict):
                cache = {}
            records = cache.get("records") if isinstance(cache.get("records"), dict) else {}
            record = records.get(cache_key) if isinstance(records, dict) else None
            cached_duration = (
                app._float_or_none(record.get("duration_seconds"))
                if isinstance(record, dict)
                else None
            )
            if (
                isinstance(record, dict)
                and record.get("size") == signature["size"]
                and record.get("mtime_ns") == signature["mtime_ns"]
                and cached_duration is not None
                and cached_duration > 0
            ):
                return cached_duration

        duration = max(0.0, float(app._probe_duration(resolved) or 0.0))
        if duration <= 0:
            raise RuntimeError(f"accepted clip has no measurable duration: {resolved}")
        # Re-stat after probing so a concurrently replaced clip cannot inherit the
        # old file's measurement.
        final_stat = resolved.stat()
        final_record = {
            "path": str(resolved),
            "size": final_stat.st_size,
            "mtime_ns": final_stat.st_mtime_ns,
            "duration_seconds": duration,
            "probed_at": time.time(),
        }
        with app.CLIP_MEDIA_CACHE_LOCK:
            cache = app.read_json(cache_path) if cache_path.exists() else {}
            if not isinstance(cache, dict):
                cache = {}
            records = cache.get("records") if isinstance(cache.get("records"), dict) else {}
            records[cache_key] = final_record
            cache.update({"schema_version": 1, "records": records})
            app.ensure_dir(cache_path.parent)
            app.write_json(cache_path, cache)
        return duration

    def _expected_clip_path(self,
        config: dict[str, Any],
        base_path: Path,
        *,
        plan: StoryPlan | None = None,
        shot: Any | None = None,
    ) -> Path:
        app = self.application
        i2v_cfg = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
        _, replace_native_audio, _ = app._i2v_dialogue_audio_modes(i2v_cfg)
        if plan is not None and shot is not None:
            replace_native_audio = replace_native_audio or app._i2v_external_offscreen_dialogue_enabled(
                i2v_cfg, plan, shot
            )
        if not replace_native_audio:
            return base_path
        return base_path.with_name(f"{base_path.stem}_elevenlabs{base_path.suffix}")

    def _clip_output_reusable(self,
        path: Path,
        *,
        artifact_status: str,
        force: bool,
        subtitle_sidecar_required: bool = False,
    ) -> bool:
        subtitle_marker = path.with_suffix(path.suffix + ".subtitle-burned.json")
        return (
            not force
            and str(artifact_status or "") != "stale"
            and path.is_file()
            and path.stat().st_size > 0
            and (
                not subtitle_sidecar_required
                or (
                    path.with_suffix(".ass").is_file()
                    and subtitle_marker.is_file()
                    and subtitle_marker.stat().st_mtime >= path.stat().st_mtime
                )
            )
        )

    def _clip_parallel_workers(self, config: dict[str, Any], pending_count: int) -> int:
        app = self.application
        if pending_count <= 1:
            return 1
        i2v_config = config.get("i2v", {})
        if isinstance(i2v_config, dict):
            srun_config = i2v_config.get("srun", i2v_config.get("slurm", {}))
            transport = str(i2v_config.get("transport") or "").strip().lower()
            if (
                transport != "filesystem_pool"
                and isinstance(srun_config, dict)
                and bool(srun_config.get("enabled", False))
            ):
                return 1
        raw_workers = i2v_config.get("parallel_workers", 1) if isinstance(i2v_config, dict) else 1
        if str(raw_workers).strip().lower() == "auto":
            workers = max(1, app._ready_h3_filesystem_worker_count(i2v_config))
            try:
                maximum = max(1, int(i2v_config.get("max_parallel_workers", workers)))
            except (TypeError, ValueError):
                maximum = workers
            return min(maximum, workers, pending_count)
        try:
            workers = int(raw_workers)
        except (TypeError, ValueError):
            workers = 1
        if workers <= 1:
            return 1
        return min(workers, pending_count)

    def _clip_pipeline_workers(self,
        config: dict[str, Any],
        pending_count: int,
        *,
        gpu_workers: int,
    ) -> int:
        """Keep every ready Shot able to prepare/queue work ahead of the GPU.

    A filesystem provider call remains alive while the worker asynchronously
    encodes and delivers its MP4.  Capping this pool at ``gpu + prompt`` can
    therefore fill every thread with completed forwards that are merely
    waiting for CPU encoding, preventing the next Shot's Context-IR compile
    from starting and leaving the GPU idle.  The prompt compiler already has
    its own bounded semaphore; this outer pool only needs enough lightweight
    submitters for all ready shots.
    """
        if pending_count <= 1:
            return 1
        i2v_config = config.get("i2v", {})
        if not isinstance(i2v_config, dict):
            return min(max(1, gpu_workers), pending_count)
        if str(i2v_config.get("transport") or "").strip().lower() != "filesystem_pool":
            return min(max(1, gpu_workers), pending_count)
        try:
            submit_workers = max(
                1,
                min(int(i2v_config.get("inference_submit_workers") or 32), 32),
            )
        except (TypeError, ValueError):
            submit_workers = 32
        return min(pending_count, submit_workers)

    def _clip_postprocess_workers(self,
        config: dict[str, Any],
        pending_count: int,
    ) -> int:
        """Keep postprocessing waits from withholding work from the H3 queue."""
        if pending_count <= 1:
            return 1
        i2v_config = config.get("i2v", {})
        if not isinstance(i2v_config, dict):
            i2v_config = {}
        try:
            configured = max(
                1,
                min(int(i2v_config.get("postprocess_workers") or 32), 32),
            )
        except (TypeError, ValueError):
            configured = 32
        return min(pending_count, configured)

    def _storyboard_clip_streaming_enabled(self,
        config: dict[str, Any],
        *,
        sample_only: bool = False,
    ) -> bool:
        if sample_only:
            return True
        pipeline_config = config.get("pipeline", {})
        if not isinstance(pipeline_config, dict):
            return True
        return bool(pipeline_config.get("storyboard_clip_streaming", True))

    def _storyboard_clip_streaming_workers(self,
        config: dict[str, Any],
        pending_count: int,
    ) -> int:
        if pending_count <= 0:
            return 1
        runtime_config = config.get("runtime", {})
        if not isinstance(runtime_config, dict):
            runtime_config = {}
        i2v_config = config.get("i2v", {})
        if not isinstance(i2v_config, dict):
            i2v_config = {}

        declared = i2v_config.get("parallel_workers", "auto")
        try:
            if str(declared).strip().lower() == "auto":
                workers = int(runtime_config.get("workers") or i2v_config.get("max_parallel_workers") or 1)
            else:
                workers = int(declared or 1)
        except (TypeError, ValueError):
            workers = 1
        try:
            maximum = int(i2v_config.get("max_parallel_workers") or workers)
        except (TypeError, ValueError):
            maximum = workers
        return max(1, min(pending_count, workers, maximum))

    def _ready_h3_filesystem_worker_count(self, i2v_config: dict[str, Any]) -> int:
        app = self.application
        raw_dirs = i2v_config.get("service_dirs") or []
        if isinstance(raw_dirs, str):
            raw_dirs = [raw_dirs]
        candidates = [Path(str(value)).expanduser().resolve() for value in raw_dirs]
        raw_globs = i2v_config.get("service_dir_globs") or []
        if isinstance(raw_globs, str):
            raw_globs = [raw_globs]
        for pattern in raw_globs:
            candidates.extend(Path(value).resolve() for value in glob.glob(str(pattern)))
        ready: set[str] = set()
        for worker_dir in candidates:
            try:
                state = app.read_json(worker_dir / "worker.json")
            except (OSError, ValueError, TypeError):
                continue
            if str(state.get("status") or "").lower() in {"ready", "busy"}:
                ready.add(str(worker_dir))
        return len(ready)
