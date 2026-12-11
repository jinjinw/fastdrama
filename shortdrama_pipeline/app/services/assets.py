"""Schedule character, prop, and scene assets by their dependencies."""
from __future__ import annotations

import shutil
import threading
import io
import os
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from shortdrama_pipeline.core.external_references import REFERENCE_IMAGE_DIR, REFERENCE_MANIFEST
from shortdrama_pipeline.core.io_utils import mark_media_complete, write_image_edit_metadata
from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.core.series import EPISODE_PATH
from shortdrama_pipeline.planning.prompts import build_asset_image_contract
from shortdrama_pipeline.production.asset_policy import should_promote_asset, scene_reference_metadata
from shortdrama_pipeline.production.pipeline import ShortDramaPipeline
from shortdrama_pipeline.core.workflow_errors import UserInputError
from shortdrama_pipeline.production.image_repair import _storyboard_repair_prompt


class ReferenceAssetService:
    def __init__(self, application: Any) -> None:
        self.application = application

    def _generate_reference_assets_stage(self,
        run_dir: Path,
        plan: StoryPlan,
        pipeline: ShortDramaPipeline,
        config: dict[str, Any],
        force: bool,
        job_id: str = "",
        sample_only: bool = False,
        sample_count: int = 1,
        prepared_plan_out: list[StoryPlan] | None = None,
        branch_complete_callback: Any = None,
        asset_ready_callback: Any = None,
        production_shot_ready_callback: Any = None,
        asset_scope: dict[str, set[str]] | None = None,
        voice_shot_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """Generate independent reference images alongside production preparation."""
        from shortdrama_pipeline.planning.reference_budget import (
            validate_video_reference_budget, video_reference_limit,
        )
        if not sample_only:
            validate_video_reference_budget(plan, video_reference_limit(config))
        app = self.application
        generators = {
            "subjects": app._generate_subject_stage,
            "props": app._generate_prop_stage,
            "scenes": app._generate_scene_stage,
        }
        summaries: dict[str, dict[str, Any]] = {}
        production_summary: dict[str, Any] = {}
        production_publish_lock = threading.Lock()
        published_plan = False
        published_shot_ids: set[str] = set()
        voice_submit_lock = threading.Lock()
        voice_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="early-character-voice",
        )
        voice_future: Future | None = None
        def submit_character_voice_prep(prepared: StoryPlan) -> Future:
            """Start global voice casting as soon as the first enriched batch lands."""
            nonlocal voice_future
            with voice_submit_lock:
                if voice_future is not None:
                    return voice_future
                # Apply image-derived casting to the authoritative prepared plan,
                # not only to the voice worker's snapshot. Later per-shot audio
                # prefetch must see the same brief or it would invalidate and
                # redesign the already locked voice.
                app._apply_reference_image_voice_casting(
                    run_dir,
                    prepared,
                    pipeline,
                    config,
                    job_id=job_id,
                )
                # The first enrichment batch owns the complete global subject
                # Voice Bible. Snapshot it before later shot-only batches mutate
                # the shared production plan in parallel.
                voice_plan = (
                    app.StoryPlan.from_dict(prepared.to_dict())
                    if callable(getattr(prepared, "to_dict", None))
                    else prepared
                )
                if voice_shot_ids is not None:
                    voice_plan.shots = [shot for shot in voice_plan.shots if shot.id in voice_shot_ids]

                def prepare_voice() -> int:
                    voice_count = app._prepare_character_voice_assignments(
                        run_dir,
                        voice_plan,
                        pipeline,
                        config,
                        job_id=job_id,
                    )
                    if branch_complete_callback is not None:
                        branch_complete_callback("voice", voice_count)
                    return voice_count

                voice_future = voice_executor.submit(prepare_voice)
                return voice_future

        def publish_production_batch(
            prepared: StoryPlan,
            shot_ids: list[str],
        ) -> None:
            nonlocal published_plan
            with production_publish_lock:
                new_ids = [
                    str(shot_id)
                    for shot_id in shot_ids
                    if str(shot_id) and str(shot_id) not in published_shot_ids
                ]
                first_publish = not published_plan
                if first_publish:
                    published_plan = True
                    if prepared_plan_out is not None:
                        prepared_plan_out.append(prepared)
                published_shot_ids.update(new_ids)
            if new_ids and production_shot_ready_callback is not None:
                production_shot_ready_callback(prepared, new_ids)
            if first_publish and branch_complete_callback is not None:
                branch_complete_callback("production_prep", prepared)
            if first_publish:
                submit_character_voice_prep(prepared)

        def run_category(stage: str, generate: Any) -> dict[str, Any]:
            app._append_job_event(job_id, "stage_started", f"开始生成{app.stage_label(stage)}", stage=stage)
            try:
                summary = generate(
                    run_dir,
                    plan,
                    pipeline,
                    config,
                    force,
                    job_id=job_id,
                    sample_only=sample_only,
                    sample_count=sample_count,
                    asset_ready_callback=asset_ready_callback,
                    **({"asset_ids": asset_scope.get(stage, set())} if asset_scope is not None else {}),
                )
            except Exception as exc:
                app._append_job_event(job_id, "stage_failed", f"{app.stage_label(stage)}生成失败：{exc}", stage=stage)
                raise
            app._append_job_event(
                job_id,
                "stage_complete",
                f"{app.stage_label(stage)}生成完成",
                stage=stage,
                metadata=summary,
            )
            return summary

        def run_production_prep() -> tuple[StoryPlan, dict[str, Any]]:
            # The planner enriches its StoryPlan in place, so isolate it from the
            # plan concurrently read by the three reference-image branches.
            production_plan = app.StoryPlan.from_dict(plan.to_dict())
            prepared = app._prepare_production_plan(
                run_dir,
                production_plan,
                pipeline,
                config,
                job_id=job_id,
                batch_ready_callback=publish_production_batch,
            )
            # Cached/custom planners may publish only at return; keep this
            # idempotent fallback so every shot is eventually released.
            publish_production_batch(prepared, [shot.id for shot in prepared.shots])
            voice_count = submit_character_voice_prep(prepared).result()
            return prepared, {
                "shot_count": len(prepared.shots),
                "cache_path": "artifacts/production_plan.json",
                "character_voices_prepared": voice_count,
            }

        app._append_job_event(
            job_id,
            "parallel_started",
            "生产参数与人物、道具、场景参考素材开始并发准备",
            stage="reference_assets",
            metadata={"branches": ["production_prep", *generators]},
        )
        first_failure: Exception | None = None
        try:
            with ThreadPoolExecutor(max_workers=len(generators) + 1) as executor:
                futures = {
                    executor.submit(run_category, stage, generate): stage
                    for stage, generate in generators.items()
                }
                futures[executor.submit(run_production_prep)] = "production_prep"
                for future in as_completed(futures):
                    stage = futures[future]
                    try:
                        result = future.result()
                        if stage == "production_prep":
                            prepared_plan, production_summary = result
                        else:
                            summaries[stage] = result
                        if branch_complete_callback is not None and stage != "production_prep":
                            branch_complete_callback(stage, result)
                    except Exception as exc:
                        if first_failure is None:
                            first_failure = exc
                            app._stop_job_on_failure(job_id, exc)
                            for pending in futures:
                                pending.cancel()
        finally:
            voice_executor.shutdown(wait=True, cancel_futures=False)

        if first_failure is not None:
            # Preserve the typed field/attempt diagnosis and terminal budget
            # instead of replacing it with an internal error.
            raise first_failure

        return {
            "stage": "reference_assets",
            "generated": sum(int(item.get("generated") or 0) for item in summaries.values()),
            "skipped": sum(int(item.get("skipped") or 0) for item in summaries.values()),
            "categories": summaries,
            "production_prep": production_summary,
        }

    def _asset_dag_priority_key(self,
        plan: StoryPlan,
        kind: str,
        asset_id: str,
        config: dict[str, Any] | None = None,
    ) -> tuple[int, int, int, int, int, str]:
        """Prioritize assets that release the current DAG critical path."""
        app = self.application
        intro_shot_ids = set(app.intro_required_storyboard_ids(plan, config or {}))
        explicit_intro_shot_ids = {
            str(getattr(beat, "anchor_shot_id", "") or "").strip()
            for beat in getattr(plan.intro, "beats", []) or []
            if str(getattr(beat, "anchor_shot_id", "") or "").strip()
        }
        dependent_indices: list[int] = []
        intro_dependents = 0
        explicit_intro_dependents = 0
        total_shots = len(plan.shots)
        for index, shot in enumerate(plan.shots):
            required = (
                asset_id in shot.subjects
                if kind == "subject"
                else asset_id in shot.props
                if kind == "prop"
                else shot.scene_id == asset_id
            )
            if not required:
                continue
            dependent_indices.append(index)
            if str(shot.id) in intro_shot_ids:
                intro_dependents += 1
            if str(shot.id) in explicit_intro_shot_ids:
                explicit_intro_dependents += 1
        if not dependent_indices:
            return (1, 1, 0, 0, total_shots, str(asset_id))
        # Earlier shots carry more weight because they are the first production
        # enrichment batch released to the storyboard scheduler. Fan-out then
        # breaks ties in favour of an asset that unlocks several shots at once.
        early_weight = sum(total_shots - index for index in dependent_indices)
        return (
            0 if explicit_intro_dependents else 1,
            0 if intro_dependents else 1,
            -early_weight,
            -len(dependent_indices),
            min(dependent_indices),
            str(asset_id),
        )

    def _generate_subject_stage(self,
        run_dir: Path,
        plan: StoryPlan,
        pipeline: ShortDramaPipeline,
        config: dict[str, Any],
        force: bool,
        job_id: str = "",
        sample_only: bool = False,
        sample_count: int = 1,
        asset_ready_callback: Any = None,
        asset_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        app = self.application
        image_ext = app._image_extension(config)
        output_dir = app.ensure_dir(run_dir / "assets" / "subjects")
        generated = 0
        skipped = 0
        generated_views = 0
        skipped_views = 0
        usage_report = None
        pending = []
        for subject in plan.subjects:
            if asset_ids is not None and subject.id not in asset_ids:
                continue
            app._raise_if_job_cancelled(job_id)
            if not app.should_promote_asset(plan, "subject", subject.id):
                print(f"[inline] subject {subject.id}: one-off context, no saved asset", flush=True)
                app._append_job_event(
                    job_id,
                    "item_inline",
                    f"主体按一次性上下文处理，不保存资产图：{subject.id}",
                    stage="subject",
                    metadata={"id": subject.id, "name": subject.name, "asset_required": False},
                )
                skipped += 1
                continue
            output_path = output_dir / f"{subject.id}{image_ext}"
            if output_path.exists() and not force:
                print(f"[skip] subject {subject.id}: {output_path}", flush=True)
                app._append_job_event(job_id, "item_skipped", f"跳过主体图：{subject.id}", stage="subject", metadata={"id": subject.id, "name": subject.name})
                if asset_ready_callback is not None:
                    asset_ready_callback("subject", subject.id)
                view_generated, view_skipped, view_usage = app._generate_subject_reference_views_stage(
                    run_dir,
                    plan,
                    subject,
                    pipeline,
                    config,
                    output_dir,
                    output_path,
                    image_ext,
                    force=force,
                    job_id=job_id,
                )
                generated_views += view_generated
                skipped_views += view_skipped
                usage_report = view_usage or usage_report
                skipped += 1
                continue
            pending.append((subject, output_path))
        pending = app._apply_stage_sample_gate(pending, stage="subjects", job_id=job_id, sample_only=sample_only, sample_count=sample_count)
        pending.sort(key=lambda item: app._asset_dag_priority_key(plan, "subject", item[0].id, config))
        workers = app.parallel_workers(config, "subjects", len(pending))
        if workers > 1:
            app._append_job_event(job_id, "parallel_started", f"并行生成主体图：{len(pending)} 个，workers={workers}", stage="subject")
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(
                        app._generate_image_with_harness,
                        run_dir=run_dir,
                        pipeline=pipeline,
                        config=config,
                        prompt=app.build_subject_prompt(plan, subject),
                        output_path=output_path,
                        aspect_ratio=plan.art_style.aspect_ratio,
                        negative_prompt="",
                        reference_images=app.external_reference_paths(plan) + app.external_reference_paths(subject),
                        metadata={"kind": "subject", "id": subject.id, "name": subject.name,
                                  **app.subject_reference_metadata(subject),
                                  "asset_generation_contract": build_asset_image_contract(plan, subject, kind="subject")},
                        job_id=job_id,
                        event_stage="subject",
                        event_label=f"主体图：{subject.id}",
                        reference_manifest=app._external_reference_manifest(
                            "subject",
                            subject.id,
                            subject.name,
                            app.external_reference_paths(subject),
                            style_paths=app.external_reference_paths(plan),
                        ),
                    ): (subject, output_path)
                    for subject, output_path in pending
                }
                for future in as_completed(futures):
                    app._raise_if_job_cancelled(job_id)
                    subject, output_path = futures[future]
                    _, report = future.result()
                    usage_report = report or usage_report
                    if asset_ready_callback is not None:
                        asset_ready_callback("subject", subject.id)
                    view_generated, view_skipped, view_usage = app._generate_subject_reference_views_stage(
                        run_dir,
                        plan,
                        subject,
                        pipeline,
                        config,
                        output_dir,
                        output_path,
                        image_ext,
                        force=force,
                        job_id=job_id,
                    )
                    generated_views += view_generated
                    skipped_views += view_skipped
                    usage_report = view_usage or usage_report
                    generated += 1
            summary = {
                "stage": "subjects",
                "generated": generated,
                "skipped": skipped,
                "generated_views": generated_views,
                "skipped_views": skipped_views,
            }
            if usage_report:
                summary["api_usage"] = usage_report.get("summary", {})
            return summary

        for subject, output_path in pending:
            print(f"[generate] subject {subject.id}: {output_path}", flush=True)
            _, usage_report = app._generate_image_with_harness(
                run_dir=run_dir,
                pipeline=pipeline,
                config=config,
                prompt=app.build_subject_prompt(plan, subject),
                output_path=output_path,
                aspect_ratio=plan.art_style.aspect_ratio,
                negative_prompt="",
                reference_images=app.external_reference_paths(plan) + app.external_reference_paths(subject),
                metadata={"kind": "subject", "id": subject.id, "name": subject.name,
                          **app.subject_reference_metadata(subject),
                          "asset_generation_contract": build_asset_image_contract(plan, subject, kind="subject")},
                job_id=job_id,
                event_stage="subject",
                event_label=f"主体图：{subject.id}",
                reference_manifest=app._external_reference_manifest(
                    "subject",
                    subject.id,
                    subject.name,
                    app.external_reference_paths(subject),
                    style_paths=app.external_reference_paths(plan),
                ),
            )
            if asset_ready_callback is not None:
                asset_ready_callback("subject", subject.id)
            view_generated, view_skipped, view_usage = app._generate_subject_reference_views_stage(
                run_dir,
                plan,
                subject,
                pipeline,
                config,
                output_dir,
                output_path,
                image_ext,
                force=force,
                job_id=job_id,
            )
            generated_views += view_generated
            skipped_views += view_skipped
            usage_report = view_usage or usage_report
            generated += 1
        summary = {
            "stage": "subjects",
            "generated": generated,
            "skipped": skipped,
            "generated_views": generated_views,
            "skipped_views": skipped_views,
        }
        if usage_report:
            summary["api_usage"] = usage_report.get("summary", {})
        return summary

    def _generate_prop_stage(self,
        run_dir: Path,
        plan: StoryPlan,
        pipeline: ShortDramaPipeline,
        config: dict[str, Any],
        force: bool,
        job_id: str = "",
        sample_only: bool = False,
        sample_count: int = 1,
        asset_ready_callback: Any = None,
        asset_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        app = self.application
        image_ext = app._image_extension(config)
        output_dir = app.ensure_dir(run_dir / "assets" / "props")
        generated = 0
        skipped = 0
        generated_views = 0
        skipped_views = 0
        usage_report = None
        pending = []
        for prop in plan.props:
            if asset_ids is not None and prop.id not in asset_ids:
                continue
            app._raise_if_job_cancelled(job_id)
            if not app.should_promote_asset(plan, "prop", prop.id):
                print(f"[inline] prop {prop.id}: one-off context, no saved asset", flush=True)
                app._append_job_event(
                    job_id,
                    "item_inline",
                    f"道具按一次性上下文处理，不保存资产图：{prop.id}",
                    stage="prop",
                    metadata={"id": prop.id, "name": prop.name, "asset_required": False},
                )
                skipped += 1
                continue
            output_path = output_dir / f"{prop.id}{image_ext}"
            if output_path.exists() and not force:
                print(f"[skip] prop {prop.id}: {output_path}", flush=True)
                app._append_job_event(job_id, "item_skipped", f"跳过道具图：{prop.id}", stage="prop", metadata={"id": prop.id, "name": prop.name})
                if asset_ready_callback is not None:
                    asset_ready_callback("prop", prop.id)
                view_generated, view_skipped, view_usage = app._generate_prop_reference_views_stage(
                    run_dir,
                    plan,
                    prop,
                    pipeline,
                    config,
                    output_dir,
                    output_path,
                    image_ext,
                    force=force,
                    job_id=job_id,
                )
                generated_views += view_generated
                skipped_views += view_skipped
                usage_report = view_usage or usage_report
                skipped += 1
                continue
            pending.append((prop, output_path))
        pending = app._apply_stage_sample_gate(pending, stage="props", job_id=job_id, sample_only=sample_only, sample_count=sample_count)
        pending.sort(key=lambda item: app._asset_dag_priority_key(plan, "prop", item[0].id, config))
        workers = app.parallel_workers(config, "props", len(pending))
        if workers > 1:
            app._append_job_event(job_id, "parallel_started", f"并行生成道具图：{len(pending)} 个，workers={workers}", stage="prop")
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(
                        app._generate_image_with_harness,
                        run_dir=run_dir,
                        pipeline=pipeline,
                        config=config,
                        prompt=app.build_prop_prompt(plan, prop),
                        output_path=output_path,
                        aspect_ratio=plan.art_style.aspect_ratio,
                        negative_prompt="",
                        reference_images=app.external_reference_paths(plan) + app.external_reference_paths(prop),
                        metadata={
                            "kind": "prop",
                            "id": prop.id,
                            "name": prop.name,
                            "reference_layout": "prop_six_view_board",
                            "included_views": ["front", "back", "left", "right", "top", "bottom"],
                            "asset_generation_contract": build_asset_image_contract(plan, prop, kind="prop"),
                        },
                        job_id=job_id,
                        event_stage="prop",
                        event_label=f"道具图：{prop.id}",
                        reference_manifest=app._external_reference_manifest(
                            "prop",
                            prop.id,
                            prop.name,
                            app.external_reference_paths(prop),
                            style_paths=app.external_reference_paths(plan),
                        ),
                    ): (prop, output_path)
                    for prop, output_path in pending
                }
                for future in as_completed(futures):
                    app._raise_if_job_cancelled(job_id)
                    prop, output_path = futures[future]
                    _, report = future.result()
                    usage_report = report or usage_report
                    if asset_ready_callback is not None:
                        asset_ready_callback("prop", prop.id)
                    view_generated, view_skipped, view_usage = app._generate_prop_reference_views_stage(
                        run_dir,
                        plan,
                        prop,
                        pipeline,
                        config,
                        output_dir,
                        output_path,
                        image_ext,
                        force=force,
                        job_id=job_id,
                    )
                    generated_views += view_generated
                    skipped_views += view_skipped
                    usage_report = view_usage or usage_report
                    generated += 1
            summary = {
                "stage": "props",
                "generated": generated,
                "skipped": skipped,
                "generated_views": generated_views,
                "skipped_views": skipped_views,
            }
            if usage_report:
                summary["api_usage"] = usage_report.get("summary", {})
            return summary

        for prop, output_path in pending:
            print(f"[generate] prop {prop.id}: {output_path}", flush=True)
            _, usage_report = app._generate_image_with_harness(
                run_dir=run_dir,
                pipeline=pipeline,
                config=config,
                prompt=app.build_prop_prompt(plan, prop),
                output_path=output_path,
                aspect_ratio=plan.art_style.aspect_ratio,
                negative_prompt="",
                reference_images=app.external_reference_paths(plan) + app.external_reference_paths(prop),
                metadata={
                    "kind": "prop",
                    "id": prop.id,
                    "name": prop.name,
                    "reference_layout": "prop_six_view_board",
                    "included_views": ["front", "back", "left", "right", "top", "bottom"],
                    "asset_generation_contract": build_asset_image_contract(plan, prop, kind="prop"),
                },
                job_id=job_id,
                event_stage="prop",
                event_label=f"道具图：{prop.id}",
                reference_manifest=app._external_reference_manifest(
                    "prop",
                    prop.id,
                    prop.name,
                    app.external_reference_paths(prop),
                    style_paths=app.external_reference_paths(plan),
                ),
            )
            if asset_ready_callback is not None:
                asset_ready_callback("prop", prop.id)
            view_generated, view_skipped, view_usage = app._generate_prop_reference_views_stage(
                run_dir,
                plan,
                prop,
                pipeline,
                config,
                output_dir,
                output_path,
                image_ext,
                force=force,
                job_id=job_id,
            )
            generated_views += view_generated
            skipped_views += view_skipped
            usage_report = view_usage or usage_report
            generated += 1
        summary = {
            "stage": "props",
            "generated": generated,
            "skipped": skipped,
            "generated_views": generated_views,
            "skipped_views": skipped_views,
        }
        if usage_report:
            summary["api_usage"] = usage_report.get("summary", {})
        return summary

    def _generate_subject_reference_views_stage(self,
        run_dir: Path,
        plan: StoryPlan,
        subject,
        pipeline: ShortDramaPipeline,
        config: dict[str, Any],
        output_dir: Path,
        primary_path: Path,
        image_ext: str,
        *,
        force: bool,
        job_id: str,
    ) -> tuple[int, int, dict[str, Any] | None]:
        app = self.application
        generated = 0
        skipped = 0
        usage_report = None
        if not app._subject_supports_turnaround_views(subject):
            app._append_job_event(
                job_id,
                "item_inline",
                f"群体主体仅使用主参考图，不生成无意义三视图：{subject.id}",
                stage="subject_view",
                metadata={"id": subject.id, "name": subject.name},
            )
            return generated, skipped, usage_report
        for view in app._asset_reference_views(config, "subject"):
            app._raise_if_job_cancelled(job_id)
            output_path = app._asset_view_path(output_dir, subject.id, view, image_ext)
            metadata = {
                "kind": "subject_view",
                "asset_kind": "subject",
                "id": f"{subject.id}__{view}",
                "parent_id": subject.id,
                "view": view,
                "name": f"{subject.name} {view}",
                "asset_generation_contract": build_asset_image_contract(plan, subject, kind="subject", view=view),
            }
            if output_path.exists() and not force:
                print(f"[skip] subject_view {subject.id}:{view}: {output_path}", flush=True)
                app._append_job_event(
                    job_id,
                    "item_skipped",
                    f"跳过主体视角图：{subject.id}:{view}",
                    stage="subject_view",
                    metadata=metadata,
                )
                skipped += 1
                continue
            print(f"[generate] subject_view {subject.id}:{view}: {output_path}", flush=True)
            _, view_usage = app._generate_image_with_harness(
                run_dir=run_dir,
                pipeline=pipeline,
                config=config,
                prompt=app.build_subject_view_prompt(plan, subject, view),
                output_path=output_path,
                aspect_ratio=plan.art_style.aspect_ratio,
                negative_prompt="",
                reference_images=[primary_path],
                metadata=metadata,
                job_id=job_id,
                event_stage="subject_view",
                event_label=f"主体视角图：{subject.id}:{view}",
                reference_manifest=[
                    {
                        "kind": "subject",
                        "id": subject.id,
                        "name": subject.name,
                        "view": "front",
                        "path": str(primary_path),
                        "required": True,
                        "requirement": "identity_source",
                    }
                ],
            )
            usage_report = view_usage or usage_report
            generated += 1
        return generated, skipped, usage_report

    def _generate_prop_reference_views_stage(self,
        run_dir: Path,
        plan: StoryPlan,
        prop,
        pipeline: ShortDramaPipeline,
        config: dict[str, Any],
        output_dir: Path,
        primary_path: Path,
        image_ext: str,
        *,
        force: bool,
        job_id: str,
    ) -> tuple[int, int, dict[str, Any] | None]:
        app = self.application
        generated = 0
        skipped = 0
        usage_report = None
        for view in app._asset_reference_views(config, "prop"):
            app._raise_if_job_cancelled(job_id)
            output_path = app._asset_view_path(output_dir, prop.id, view, image_ext)
            metadata = {
                "kind": "reference_view",
                "asset_kind": "prop",
                "id": f"{prop.id}__{view}",
                "parent_id": prop.id,
                "view": view,
                "name": f"{prop.name} {view}",
                "asset_generation_contract": build_asset_image_contract(plan, prop, kind="prop", view=view),
            }
            if output_path.exists() and not force:
                print(f"[skip] prop_view {prop.id}:{view}: {output_path}", flush=True)
                app._append_job_event(
                    job_id,
                    "item_skipped",
                    f"跳过道具视角图：{prop.id}:{view}",
                    stage="prop_view",
                    metadata=metadata,
                )
                skipped += 1
                continue
            print(f"[generate] prop_view {prop.id}:{view}: {output_path}", flush=True)
            _, view_usage = app._generate_image_with_harness(
                run_dir=run_dir,
                pipeline=pipeline,
                config=config,
                prompt=app.build_prop_view_prompt(plan, prop, view),
                output_path=output_path,
                aspect_ratio=plan.art_style.aspect_ratio,
                negative_prompt="",
                reference_images=[primary_path],
                metadata=metadata,
                job_id=job_id,
                event_stage="prop_view",
                event_label=f"道具视角图：{prop.id}:{view}",
                reference_manifest=[
                    {
                        "kind": "prop",
                        "id": prop.id,
                        "name": prop.name,
                        "view": "front",
                        "path": str(primary_path),
                        "required": False,
                        "requirement": "context_only",
                    }
                ],
            )
            usage_report = view_usage or usage_report
            generated += 1
        return generated, skipped, usage_report

    def _generate_scene_stage(self,
        run_dir: Path,
        plan: StoryPlan,
        pipeline: ShortDramaPipeline,
        config: dict[str, Any],
        force: bool,
        job_id: str = "",
        sample_only: bool = False,
        sample_count: int = 1,
        asset_ready_callback: Any = None,
        asset_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        app = self.application
        image_ext = app._image_extension(config)
        output_dir = app.ensure_dir(run_dir / "assets" / "scenes")
        generated = 0
        skipped = 0
        usage_report = None
        pending = []
        for scene in plan.scenes:
            if asset_ids is not None and scene.id not in asset_ids:
                continue
            app._raise_if_job_cancelled(job_id)
            if not app.should_promote_asset(plan, "scene", scene.id):
                print(f"[inline] scene {scene.id}: one-off context, no saved asset", flush=True)
                app._append_job_event(
                    job_id,
                    "item_inline",
                    f"场景按一次性上下文处理，不保存场景资产图：{scene.id}",
                    stage="scene",
                    metadata={"id": scene.id, "name": scene.name, "asset_required": False},
                )
                skipped += 1
                continue
            output_path = output_dir / f"{scene.id}{image_ext}"
            if output_path.exists() and not force:
                print(f"[skip] scene {scene.id}: {output_path}", flush=True)
                app._append_job_event(job_id, "item_skipped", f"跳过场景图：{scene.id}", stage="scene", metadata={"id": scene.id, "name": scene.name})
                if asset_ready_callback is not None:
                    asset_ready_callback("scene", scene.id)
                skipped += 1
                continue
            pending.append((scene, output_path))
        pending = app._apply_stage_sample_gate(pending, stage="scenes", job_id=job_id, sample_only=sample_only, sample_count=sample_count)
        pending.sort(key=lambda item: app._asset_dag_priority_key(plan, "scene", item[0].id, config))
        workers = app.parallel_workers(config, "scenes", len(pending))
        if workers > 1:
            app._append_job_event(job_id, "parallel_started", f"并行生成场景图：{len(pending)} 个，workers={workers}", stage="scene")
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(
                        app._generate_image_with_harness,
                        run_dir=run_dir,
                        pipeline=pipeline,
                        config=config,
                        prompt=app.build_scene_prompt(plan, scene),
                        output_path=output_path,
                        aspect_ratio=plan.art_style.aspect_ratio,
                        negative_prompt=plan.art_style.negative_prompt,
                        reference_images=app.external_reference_paths(plan) + app.external_reference_paths(scene),
                        metadata={
                            "kind": "scene",
                            "id": scene.id,
                            "name": scene.name,
                            **scene_reference_metadata(),
                            "asset_generation_contract": build_asset_image_contract(plan, scene, kind="scene"),
                        },
                        job_id=job_id,
                        event_stage="scene",
                        event_label=f"场景图：{scene.id}",
                        reference_manifest=app._external_reference_manifest(
                            "scene",
                            scene.id,
                            scene.name,
                            app.external_reference_paths(scene),
                            style_paths=app.external_reference_paths(plan),
                        ),
                    ): scene
                    for scene, output_path in pending
                }
                for future in as_completed(futures):
                    app._raise_if_job_cancelled(job_id)
                    scene = futures[future]
                    _, report = future.result()
                    usage_report = report or usage_report
                    if asset_ready_callback is not None:
                        asset_ready_callback("scene", scene.id)
                    generated += 1
            summary = {"stage": "scenes", "generated": generated, "skipped": skipped}
            if usage_report:
                summary["api_usage"] = usage_report.get("summary", {})
            return summary

        for scene, output_path in pending:
            print(f"[generate] scene {scene.id}: {output_path}", flush=True)
            _, usage_report = app._generate_image_with_harness(
                run_dir=run_dir,
                pipeline=pipeline,
                config=config,
                prompt=app.build_scene_prompt(plan, scene),
                output_path=output_path,
                aspect_ratio=plan.art_style.aspect_ratio,
                negative_prompt=plan.art_style.negative_prompt,
                reference_images=app.external_reference_paths(plan) + app.external_reference_paths(scene),
                metadata={
                    "kind": "scene",
                    "id": scene.id,
                    "name": scene.name,
                    **scene_reference_metadata(),
                    "asset_generation_contract": build_asset_image_contract(plan, scene, kind="scene"),
                },
                job_id=job_id,
                event_stage="scene",
                event_label=f"场景图：{scene.id}",
                reference_manifest=app._external_reference_manifest(
                    "scene",
                    scene.id,
                    scene.name,
                    app.external_reference_paths(scene),
                    style_paths=app.external_reference_paths(plan),
                ),
            )
            if asset_ready_callback is not None:
                asset_ready_callback("scene", scene.id)
            generated += 1
        summary = {"stage": "scenes", "generated": generated, "skipped": skipped}
        if usage_report:
            summary["api_usage"] = usage_report.get("summary", {})
        return summary

    def _shot_reference_asset_keys(self, plan: StoryPlan, shot: Any) -> list[tuple[str, str]]:
        app = self.application
        keys: list[tuple[str, str]] = []
        keys.extend(
            ("subject", subject_id)
            for subject_id in shot.subjects
            if app.should_promote_asset(plan, "subject", subject_id)
        )
        keys.extend(
            ("prop", prop_id)
            for prop_id in shot.props
            if app.should_promote_asset(plan, "prop", prop_id)
        )
        if app.should_promote_asset(plan, "scene", shot.scene_id):
            keys.append(("scene", shot.scene_id))
        return list(dict.fromkeys(keys))

    def _regenerate_asset(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        run_dir = app._run_dir(run_id)
        plan = app.StoryPlan.from_dict(app.read_json(run_dir / "plan.json"))
        plan.validate()
        config = app._config_from_body(body)
        job_id = app._attach_job_cancel_check(config, body)
        app._raise_if_job_cancelled(job_id)
        pipeline = app.ShortDramaPipeline(config)
        kind = str(body.get("kind", "")).strip()
        asset_id = str(body.get("id", "")).strip()
        if kind == "storyboard":
            # Storyboards are driven by the enriched production geometry, not the
            # compact editable plan.  Using the latter here could silently restore
            # an obsolete dialogue-wide composition and reintroduce H3 push-ins.
            plan = app._prepare_production_plan(run_dir, plan, pipeline, config, job_id=job_id)
        prompt_override = str(body.get("prompt_override", "")).strip()
        extra_instruction = str(body.get("instruction", "")).strip()
        use_current = bool(body.get("use_current_as_reference", True))
        uploaded_references = app._materialize_node_reference_uploads(
            run_dir,
            kind,
            asset_id,
            body.get("reference_images"),
        )
        uploaded_references.extend(
            path
            for path in app._selected_agent_reference_paths(body, kind)
            if path not in uploaded_references
        )
        image_ext = app._image_extension(config)
        result = None
        generation_metadata: dict[str, Any] = {}
        reference_manifest: list[dict[str, Any]] = []

        if kind == "subject":
            subject = app._find_by_id(plan.subjects, asset_id, "subject")
            output_path = run_dir / "assets" / "subjects" / f"{subject.id}{image_ext}"
            prompt = app._append_instruction(prompt_override or app.build_subject_prompt(plan, subject), extra_instruction)
            references = list(uploaded_references)
            if use_current and output_path.exists():
                references.append(output_path)
            generation_metadata = {"kind": "subject", "id": subject.id, "name": subject.name, **app.subject_reference_metadata(subject)}
        elif kind == "prop":
            prop = app._find_by_id(plan.props, asset_id, "prop")
            output_path = run_dir / "assets" / "props" / f"{prop.id}{image_ext}"
            prompt = app._append_instruction(prompt_override or app.build_prop_prompt(plan, prop), extra_instruction)
            references = list(uploaded_references)
            if use_current and output_path.exists():
                references.append(output_path)
            generation_metadata = {
                "kind": "prop",
                "id": prop.id,
                "name": prop.name,
                "reference_layout": "prop_six_view_board",
                "included_views": ["front", "back", "left", "right", "top", "bottom"],
            }
        elif kind == "scene":
            scene = app._find_by_id(plan.scenes, asset_id, "scene")
            output_path = run_dir / "assets" / "scenes" / f"{scene.id}{image_ext}"
            prompt = app._append_instruction(prompt_override or app.build_scene_prompt(plan, scene), extra_instruction)
            references = list(uploaded_references)
            if use_current and output_path.exists():
                references.append(output_path)
            generation_metadata = {
                "kind": "scene",
                "id": scene.id,
                "name": scene.name,
                **scene_reference_metadata(),
            }
        elif kind == "storyboard":
            shot, index = app._find_shot(plan, asset_id)
            output_path = app._storyboard_path(run_dir, shot, index, image_ext)
            prompt, references, reference_manifest = app._storyboard_prompt_and_references(
                run_dir,
                plan,
                shot,
                index,
                image_ext,
                config=config,
                allow_previous_storyboard=app._storyboard_depends_on_previous(
                    plan, shot, index, config=config
                ),
            )
            if use_current and output_path.exists():
                references.append(output_path)
            references = [*uploaded_references, *references]
            generation_metadata = {
                **app._storyboard_metadata(plan, shot, index),
                "reference_count": len(reference_manifest),
                "reference_ids": app._reference_ids(reference_manifest),
            }
            if body.get("instruction_origin") == "automatic_repair":
                # The Agent's proposed repair is not a new user requirement.
                # Restore the original shot contract, without adopting a new
                # hand count, pose or exact spacing from that proposal.
                attempt_dir = run_dir / "image_attempts" / "storyboard" / app._clean_run_id(shot.id)
                latest = max(attempt_dir.glob("attempt_*.json"),
                             key=lambda path: path.stat().st_mtime_ns, default=None)
                previous = app.read_json(latest) if latest else {}
                assessment = previous.get("evaluation") or {}
                previous_user_instruction = (previous.get("metadata") or {}).get("user_instruction")
                user_instruction = None if body.get("discard_previous_user_instruction") else previous_user_instruction
                if body.get("discard_previous_user_instruction"):
                    generation_metadata["restored_original_contract"] = True
                    generation_metadata["revoked_user_instruction"] = previous_user_instruction
                if user_instruction:
                    generation_metadata["user_instruction"] = user_instruction
                    generation_metadata["user_instruction_source"] = (previous.get("metadata") or {}).get(
                        "user_instruction_source", "legacy_unverified")
                    prompt = app._append_instruction(prompt, user_instruction)
                prompt = _storyboard_repair_prompt(prompt, assessment, metadata=generation_metadata)
                if use_current and output_path.exists():
                    prompt += (f"\n当前候选底图：{{{{Image {len(references)}}}}}；只纠正其与原首帧要求的矛盾。")
                generation_metadata["instruction_origin"] = "automatic_repair"
                generation_metadata["repair_suggestion_not_requirement"] = extra_instruction
            else:
                # Agent execution prose is not the human's request. Direct UI
                # edits retain their existing instruction field; Agent edits
                # pass the actual user message separately.
                user_instruction = str(body.get("user_instruction") or extra_instruction or prompt_override or "")
                prompt = app._append_instruction(prompt_override or prompt, user_instruction)
                if user_instruction:
                    generation_metadata["user_instruction"] = user_instruction
                    generation_metadata["user_instruction_source"] = "direct_user"
        else:
            raise ValueError("kind must be subject, prop, scene, or storyboard")

        app._ensure_current_image_attempt_snapshot(
            run_dir=run_dir,
            output_path=output_path,
            prompt=prompt,
            negative_prompt=plan.art_style.negative_prompt,
            aspect_ratio=plan.art_style.aspect_ratio,
            stage=kind,
            label=str(generation_metadata.get("name") or generation_metadata.get("shot_title") or asset_id),
            metadata=generation_metadata,
        )
        if kind == "storyboard":
            # A node-level redraw must meet the same release contract as Run
            # All; otherwise resume cannot distinguish it from an unjudged
            # candidate and will redraw it again.
            result, _ = app._generate_image_with_harness(
                run_dir=run_dir, pipeline=pipeline, config=config,
                prompt=prompt, output_path=output_path,
                aspect_ratio=plan.art_style.aspect_ratio,
                negative_prompt=plan.art_style.negative_prompt,
                reference_images=references, metadata=generation_metadata,
                job_id=job_id, event_stage=kind,
                event_label=str(generation_metadata.get("shot_title") or asset_id),
                reference_manifest=reference_manifest,
            )
            app._raise_if_job_cancelled(job_id)
            app.write_text(output_path.with_suffix(output_path.suffix + ".prompt.txt"),
                           str(result.metadata.get('authored_image_prompt') or prompt))
            mark_media_complete(output_path)
            return {"asset": app._media_record(output_path, kind), "run": app._run_payload(run_id)}
        generation_metadata['_image_reference_manifest'] = reference_manifest
        generation_metadata['_run_dir'] = str(run_dir)
        result = pipeline.providers.image.generate(
            prompt,
            output_path,
            aspect_ratio=plan.art_style.aspect_ratio,
            negative_prompt=plan.art_style.negative_prompt,
            reference_images=references,
            metadata=generation_metadata,
        )
        prompt = str(result.metadata.get('authored_image_prompt') or prompt)
        if 'authored_reference_images' in result.metadata:
            references = [Path(value) for value in result.metadata['authored_reference_images']]
            reference_manifest = result.metadata['authored_reference_manifest']
        for key in ('image_prompt_source', 'image_prompt_authoring_seconds', 'image_prompt_authoring_stages'):
            if key in result.metadata:
                generation_metadata[key] = result.metadata[key]
        attempt_asset = app._save_image_attempt_snapshot(
            run_dir=run_dir,
            output_path=output_path,
            prompt=prompt,
            negative_prompt=plan.art_style.negative_prompt,
            aspect_ratio=plan.art_style.aspect_ratio,
            event_stage=kind,
            event_label=str(generation_metadata.get("name") or generation_metadata.get("shot_title") or asset_id),
            metadata=generation_metadata,
            attempt=1,
            reference_manifest=reference_manifest,
        )
        app._mark_current_image_attempt(attempt_asset)

        app._raise_if_job_cancelled(job_id)
        prompt_path = output_path.with_suffix(output_path.suffix + ".prompt.txt")
        # The sidecar is the authoritative record of the prompt used for this
        # regeneration, including prompts rebuilt from a newly edited plan.
        app.write_text(prompt_path, prompt)
        if result is not None:
            usage_calls = app.usage_calls_from_asset_results(result)
            if usage_calls:
                usage_report = app.append_run_usage_calls(run_dir, usage_calls, config)
                app._print_usage_progress(usage_report)

        return {"asset": app._media_record(output_path, kind), "run": app._run_payload(run_id)}

    def _image_change_impact(self, run_id: str, kind: str, asset_id: str) -> dict[str, Any]:
        """Read the existing outputs downstream of an editable image."""
        app = self.application
        graph = app._run_payload(run_id).get("production_graph") or {}
        target = "cover" if kind == "cover" else f"{kind}:{asset_id}"
        edges: dict[str, list[str]] = {}
        for edge in graph.get("edges", []):
            if not edge.get("optional"):
                edges.setdefault(edge["source"], []).append(edge["target"])
        visited = {target}
        pending = [target]
        while pending:
            for downstream in edges.get(pending.pop(), []):
                if downstream not in visited:
                    visited.add(downstream)
                    pending.append(downstream)
        kinds = {"storyboard", "clip", "cover", "intro", "audio", "final_video"}
        return {"affected": [
            {key: node[key] for key in ("id", "kind", "label")}
            for node in graph.get("nodes", [])
            if node["id"] in visited and node["id"] != target
            and node["kind"] in kinds and node.get("artifacts")
        ]}

    def _replace_asset(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        run_id = app._clean_run_id(run_id)
        run_dir = app._run_dir(run_id)
        plan = app.StoryPlan.from_dict(app.read_json(run_dir / "plan.json"))
        config = app._config_from_body(body)
        image_ext = app._image_extension(config)
        kind = str(body.get("kind", "")).strip()
        asset_id = str(body.get("id", "")).strip()
        data_url = str(body.get("data_url", "")).strip()
        if not data_url:
            raise UserInputError("请选择需要上传的图片")
        if kind not in {'subject', 'prop', 'scene', 'storyboard', 'cover'}:
            raise UserInputError('这里只能替换人物、道具、场景、分镜或封面图片')
        if app._active_project_jobs(run_id):
            raise UserInputError('请等待当前项目的生成任务结束，再替换素材', status=409)
        # Decode and validate before touching the accepted asset. Re-encode to
        # the configured format instead of writing JPEG bytes into a PNG path.
        from PIL import Image
        try:
            raw = app._decode_data_url(data_url)
            with Image.open(io.BytesIO(raw)) as check:
                check.verify()
            with Image.open(io.BytesIO(raw)) as source:
                if source.width * source.height > 64_000_000:
                    raise UserInputError('上传图片不能超过 6400 万像素；原素材未修改')
                image = source.copy()
        except UserInputError:
            raise
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
            raise UserInputError('上传文件不是有效的图片；原素材未修改') from error
        output_path = app._asset_path(run_dir, plan, kind, asset_id, image_ext)
        app.ensure_dir(output_path.parent)
        note = str(body.get('note') or 'Manually replaced from web UI.')
        identity = {"kind": kind, "id": asset_id}
        metadata = {**identity, "source": "user_upload"}
        output_metadata = {"provider": "user_upload", "kind": "image", "metadata": metadata}
        temporary = output_path.with_name(f'.{output_path.stem}.upload-{uuid.uuid4().hex}{output_path.suffix}')
        if output_path.suffix.lower() in {'.jpg', '.jpeg'}:
            image = image.convert('RGB')
        try:
            image.save(temporary)
            with app.IMAGE_ATTEMPT_LOCK:
                app._ensure_current_image_attempt_snapshot(
                    run_dir=run_dir, output_path=output_path, prompt='', negative_prompt='',
                    aspect_ratio=plan.art_style.aspect_ratio, stage=kind, label=asset_id, metadata=identity)
                os.replace(temporary, output_path)
                app.write_text(output_path.with_suffix(output_path.suffix + '.prompt.txt'), note)
                write_image_edit_metadata(output_path, output_metadata)
                attempt = app._save_image_attempt_snapshot(
                    run_dir=run_dir, output_path=output_path, prompt=note, negative_prompt='',
                    aspect_ratio=plan.art_style.aspect_ratio, event_stage=kind, event_label=asset_id,
                    metadata=metadata, attempt=1, output_metadata=output_metadata)
                app._mark_current_image_attempt(attempt)
        finally:
            temporary.unlink(missing_ok=True)
        app.sync_run_artifacts(run_dir)
        return {"ok": True, "asset": app._media_record(output_path, kind), "run": app._run_payload(run_id)}

    def _clear_generated_assets(self, run_dir: Path) -> None:
        preserved = {run_dir / REFERENCE_IMAGE_DIR, run_dir / REFERENCE_MANIFEST, run_dir / EPISODE_PATH}
        preserved_parents = {path.parent for path in preserved if path.exists()}
        for name in ("assets", "storyboard", "audio", "clips", "final", "artifacts"):
            path = run_dir / name
            if path in preserved_parents:
                for child in path.iterdir():
                    if child in preserved:
                        continue
                    if child.is_dir() and not child.is_symlink():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
            elif path.exists():
                shutil.rmtree(path)
        manifest = run_dir / "manifest.json"
        if manifest.exists():
            manifest.unlink()
