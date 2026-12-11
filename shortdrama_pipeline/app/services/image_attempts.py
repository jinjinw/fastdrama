"""Generate and evaluate images and manage candidate versions."""
from __future__ import annotations

import contextlib
import filecmp
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any
from shortdrama_pipeline.core.io_utils import read_json, relative_path_for_media, write_image_edit_metadata
from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.core.retry_policy import MAX_RETRIES, attempt_limit, retries_exhausted
from shortdrama_pipeline.core.workflow_errors import ImageQualityError, UserInputError
from shortdrama_pipeline.production.harness import (
    image_candidate_quality_rank,
    image_warning_candidate_usable,
    image_qa_has_no_verdict,
    image_repair_instruction,
    required_storyboard_identity_failure,
    storyboard_repair_plan,
)
from shortdrama_pipeline.production.pipeline import ShortDramaPipeline
from shortdrama_pipeline.production.image_repair import (
    _asset_retry_request, image_edit_metadata, image_review_retry_metadata,
)
from shortdrama_pipeline.production.asset_policy import initial_asset_reference_inputs
from shortdrama_pipeline.production.image_reuse import record_image_warning_selection
from shortdrama_pipeline.providers.image_prompt import image_edit_corrections, resolve_authored_image_request
from shortdrama_pipeline.production.image_review import (
    prepare_image_review, raise_review_unavailable, accept_unreviewed_image,
    review_plan_input_conflict,
)
from shortdrama_pipeline.core.workflow_errors import ImageReviewUnavailableError, ImageReviewInputConflictError


class ImageAttemptService:
    def __init__(self, application: Any) -> None:
        self.application = application

    def _generate_image_with_harness(self,
        **kwargs: Any,
    ) -> tuple[Any, dict[str, Any] | None]:
        # This operation owns its retry budget. A terminal failure must reach
        # the job immediately, not start another stage-level drawing round.
        try:
            return self._generate_image_attempts(**kwargs)
        except Exception as error:
            self.application._stop_job_on_failure(kwargs.get('job_id'), error)
            raise

    def _generate_image_attempts(self,
        *,
        run_dir: Path,
        pipeline: ShortDramaPipeline,
        config: dict[str, Any],
        prompt: str,
        output_path: Path,
        aspect_ratio: str,
        negative_prompt: str,
        reference_images: list[Path] | None,
        metadata: dict[str, Any],
        job_id: str,
        event_stage: str,
        event_label: str,
        reference_manifest: list[dict[str, Any]] | None = None,
        provider_semaphore: threading.BoundedSemaphore | None = None,
        candidate_ready_callback: Any = None,
        input_conflict_repair: Any = None,
    ) -> tuple[Any, dict[str, Any] | None]:
        app = self.application
        retry_limit = app._image_retry_limit_for_stage(config, event_stage)
        base_attempts = 1 + (retry_limit if app.image_evaluation_enabled(config) else 0)
        evaluation_cfg = config.get("evaluation") if isinstance(config.get("evaluation"), dict) else {}
        identity_retry_limit = 0
        if app.image_evaluation_enabled(config) and str(event_stage).strip().lower() == "storyboard":
            try:
                identity_retry_limit = max(
                    0,
                    min(4, int(evaluation_cfg.get("storyboard_required_identity_retry_attempts", 1))),
                )
            except (TypeError, ValueError):
                identity_retry_limit = 1
        # Identity repairs share the bounded image budget, not an extra loop.
        attempts = attempt_limit(base_attempts + identity_retry_limit)
        usage_report = None
        last_evaluation: dict[str, Any] | None = None
        prior_corrections: dict[str, str] = {}
        best_usable_attempt_asset: dict[str, Any] | None = None
        best_usable_result: Any = None
        best_usable_evaluation: dict[str, Any] | None = None
        best_usable_rank: tuple[int, int, int, float] | None = None
        repair_prompt = prompt
        active_reference_images = list(reference_images or [])
        active_reference_manifest = list(reference_manifest or [])
        safety_retry_active = False
        attempt_asset: dict[str, Any] = {}
        input_repairs_used = 0

        def accept_best_with_warning(*, after_provider_error: bool = False) -> Any:
            app._raise_if_job_cancelled(job_id)
            if (app._image_fail_on_exhausted_retries(config)
                    or best_usable_result is None or not best_usable_attempt_asset
                    or not image_warning_candidate_usable(best_usable_evaluation or {}, metadata,
                        allow_failed_checks=True)
                    or not app._restore_attempt_image(best_usable_attempt_asset, output_path)):
                return None
            selected = record_image_warning_selection(output_path, best_usable_attempt_asset,
                best_usable_evaluation or {}, root=app.ROOT)
            reason = app._evaluation_reason_summary(selected)
            event_metadata = app._evaluation_event_metadata(metadata, selected, reason)
            event_metadata.update(acceptance='quality_warning', selected_evaluation=selected,
                restored_attempt_asset=best_usable_attempt_asset, restored_best_candidate=True,
                restored_after_provider_error=after_provider_error)
            app._update_image_attempt_evaluation(best_usable_attempt_asset, selected)
            app._append_job_event(job_id, 'quality_warning',
                f'{event_label}重试耗尽，已选择问题最少的候选图；未通过项保留：{reason}',
                stage=event_stage, metadata=event_metadata)
            app._append_job_event(job_id, 'item_complete', f'完成{event_label}（有质量警告）',
                stage=event_stage, metadata=event_metadata)
            best_usable_result.metadata.update(image_acceptance='quality_warning',
                selected_image_attempt=best_usable_attempt_asset.get('attempt'), image_quality_warning=reason)
            print(f"[commit-warning] {event_label}: selected attempt {best_usable_attempt_asset.get('attempt')}", flush=True)
            return best_usable_result

        for attempt in range(1, attempts + 1):
            app._raise_if_job_cancelled(job_id)
            if attempt == 1:
                app._append_job_event(job_id, "item_started", f"开始生成{event_label}", stage=event_stage, metadata=metadata)
            else:
                app._append_job_event(job_id, "quality_retry", f"重新生成{event_label}：第 {attempt} 次", stage=event_stage, metadata={**metadata, "attempt": attempt})
            provider_prompt, provider_references = repair_prompt, list(active_reference_images)
            provider_base_metadata, provider_manifest = metadata, list(active_reference_manifest)
            if attempt > 1 and event_stage == "storyboard" and not safety_retry_active:
                provider_prompt, provider_references = app._storyboard_retry_inputs(
                    repair_prompt, last_evaluation or {}, active_reference_images,
                    candidate_path=attempt_asset.get("image_path"), run_dir=run_dir,
                    config=config, metadata=metadata)
            elif attempt > 1 and not safety_retry_active:
                provider_prompt, provider_references, provider_base_metadata, provider_manifest = _asset_retry_request(
                    repair_prompt, last_evaluation or {}, active_reference_images,
                    candidate_path=attempt_asset.get("image_path"), run_dir=run_dir,
                    config=config, metadata=metadata, reference_manifest=active_reference_manifest)
            if attempt == 1:
                provider_references, provider_base_metadata, provider_manifest = initial_asset_reference_inputs(
                    provider_references, metadata, provider_manifest, run_dir=run_dir, config=config)
                active_reference_images = list(provider_references)
                metadata = dict(provider_base_metadata)
                active_reference_manifest = list(provider_manifest)
            metadata['_run_dir'] = str(run_dir)
            while app.image_evaluation_enabled(config) and (attempt == 1 or not metadata.get('_llm_review_plan')):
                from shortdrama_pipeline.production.harness import _semantic_reference_records
                records = _semantic_reference_records(active_reference_images, active_reference_manifest,
                    metadata=metadata, kind=str(metadata.get('kind') or event_stage))
                try:
                    review_plan, calls = prepare_image_review(prompt=prompt,
                        kind=str(metadata.get('kind') or event_stage), metadata=metadata,
                        config=config, references=records, run_dir=run_dir)
                except ImageReviewUnavailableError as error:
                    if getattr(error, 'usage_calls', None):
                        app.append_run_usage_calls(run_dir, error.usage_calls, config)
                    raise
                if calls:
                    usage_report = app.append_run_usage_calls(run_dir, calls, config)
                if review_plan is not None:
                    metadata['_llm_review_plan'] = review_plan
                    provider_base_metadata = {**provider_base_metadata, '_llm_review_plan': review_plan, '_run_dir': str(run_dir)}
                    if review_plan['status'] == 'ready':
                        app._append_job_event(job_id, 'image_review_plan_ready', 'LLM已按短剧用途确定图像检查项',
                            stage=event_stage, metadata={'id': metadata.get('id'), 'review_plan': review_plan})
                    if review_plan['status'] == 'input_conflict':
                        if not callable(input_conflict_repair) or input_repairs_used >= MAX_RETRIES:
                            raise ImageReviewInputConflictError(review_plan['reason'])
                        input_repairs_used += 1
                        app._append_job_event(job_id, 'input_conflict_repair',
                            f'绘图前局部修正分镜输入矛盾：{event_label}', stage=event_stage,
                            metadata={'id': metadata.get('id'), 'attempt': input_repairs_used,
                                      'reason': review_plan['reason']})
                        prompt, metadata = input_conflict_repair(
                            {'semantic': review_plan_input_conflict(review_plan)})
                        metadata = {key: value for key, value in metadata.items() if key != '_llm_review_plan'}
                        metadata['_run_dir'] = str(run_dir)
                        if 'reference_manifest' in metadata:
                            active_reference_manifest = metadata['reference_manifest']
                            active_reference_images = [Path(row['path']) for row in active_reference_manifest]
                        repair_prompt = provider_prompt = prompt
                        provider_base_metadata = metadata
                        provider_manifest = list(active_reference_manifest)
                        provider_references = list(active_reference_images)
                        best_usable_attempt_asset = best_usable_result = best_usable_rank = None
                        best_usable_evaluation = last_evaluation = None
                        prior_corrections.clear()
                        attempt_asset, safety_retry_active = {}, False
                        continue
                break
            uses_reference_guides = bool(provider_base_metadata.get('scene_anchor_reference')
                or provider_base_metadata.get('asset_style_edit')
                or provider_base_metadata.get('style_reference_image_paths') != metadata.get('style_reference_image_paths')
                ) and not provider_base_metadata.get('panel_repair')
            provider_metadata = image_edit_metadata(
                provider_base_metadata, provider_references, attempt_asset.get("image_path"))
            try:
                semaphore_acquired = False
                if provider_semaphore is not None:
                    # A worker may be ready while every external-image request
                    # slot is occupied.  Do not label that local queue time as
                    # provider inference in the trace/Gantt chart.
                    provider_semaphore.acquire()
                    semaphore_acquired = True
                try:
                    # Capacity may have been occupied when a sibling failed.
                    # Recheck after admission so a queued task cannot slip in.
                    app._raise_if_job_cancelled(job_id)
                    provider_metadata['_image_reference_manifest'] = provider_manifest
                    provider_metadata['_run_dir'] = str(run_dir)
                    if attempt > 1 and last_evaluation:
                        provider_metadata['_image_retry_evaluation'] = last_evaluation
                        provider_metadata['_image_retry_candidate'] = attempt_asset.get('image_path')
                        provider_metadata['_image_prior_corrections'] = dict(prior_corrections)
                    print(f"[provider-start] {event_stage} {event_label}: attempt {attempt}/{attempts}", flush=True)
                    app._append_job_event(
                        job_id,
                        "provider_started",
                        f"调用图像服务：{event_label}（第 {attempt}/{attempts} 次）",
                        stage=event_stage,
                        metadata={**metadata, "attempt": attempt, "attempts": attempts},
                    )
                    result = pipeline.providers.image.generate(
                        provider_prompt,
                        output_path,
                        aspect_ratio=aspect_ratio,
                        negative_prompt=negative_prompt,
                        reference_images=provider_references,
                        metadata=provider_metadata,
                    )
                finally:
                    if semaphore_acquired:
                        # Release generation capacity as soon as the provider
                        # returns; semantic QA then overlaps the next request.
                        provider_semaphore.release()
                print(f"[provider-complete] {event_stage} {event_label}: attempt {attempt}/{attempts}", flush=True)
                app._append_job_event(
                    job_id,
                    "provider_complete",
                    f"图像服务已返回：{event_label}（第 {attempt}/{attempts} 次）",
                    stage=event_stage,
                    metadata={**metadata, "attempt": attempt, "attempts": attempts},
                )
            except Exception as error:
                app._raise_if_job_cancelled(job_id)
                provider_prompt, provider_references, provider_manifest, provider_metadata = resolve_authored_image_request(
                    getattr(error, '_shortdrama_authored_image_request', {}), provider_prompt,
                    provider_references, provider_manifest, provider_metadata)
                app._append_job_event(
                    job_id,
                    "provider_failed",
                    f"图像服务失败：{event_label}（第 {attempt}/{attempts} 次）",
                    stage=event_stage,
                    metadata={**metadata, "attempt": attempt, "attempts": attempts, "error": app._clip_text(str(error), 600)},
                )
                attempt_asset = app._save_failed_image_attempt_snapshot(
                    run_dir=run_dir,
                    output_path=output_path,
                    prompt=provider_prompt,
                    negative_prompt=negative_prompt,
                    aspect_ratio=aspect_ratio,
                    event_stage=event_stage,
                    event_label=event_label,
                    metadata=provider_metadata,
                    attempt=attempt,
                    reference_manifest=provider_manifest,
                    error=error,
                )
                evaluation = {
                    "kind": str(metadata.get("kind") or event_stage),
                    "path": str(output_path),
                    "created_at": time.time(),
                    "status": "fail",
                    "issues": [f"provider_generation_failed:{type(error).__name__}"],
                    "warnings": [app._clip_text(str(error), 600)],
                    "stage": event_stage,
                    "id": metadata.get("id") or metadata.get("shot_id") or "",
                    "name": metadata.get("name") or metadata.get("shot_title") or "",
                    "attempt": attempt,
                    "retry_attempt": attempt > 1,
                    "attempt_asset": attempt_asset,
                }
                app.append_evaluation(run_dir, evaluation)
                app._update_image_attempt_evaluation(attempt_asset, evaluation)
                last_evaluation = evaluation
                if retries_exhausted(error):
                    fallback = accept_best_with_warning(after_provider_error=True)
                    if fallback is not None:
                        return fallback, usage_report
                    raise
                if attempt < base_attempts:
                    if app._is_image_safety_rejection(error):
                        safety_retry_active = True
                        safety_category = "illicit" if app._is_illicit_image_safety_rejection(error) else "provider_safety"
                        repair_prompt = app._safety_safe_image_retry_prompt(
                            metadata,
                            category=safety_category,
                            original_prompt=prompt,
                        )
                        app._append_job_event(
                            job_id,
                            "safety_retry",
                            f"图像请求触发安全拒绝，改用安全的编辑插画表达：{event_label}",
                            stage=event_stage,
                            metadata={**metadata, "attempt": attempt + 1, "safety_category": safety_category},
                        )
                    else:
                        repair_prompt = (
                            f"{prompt}\n\n"
                        "质量重试：上一轮 API 未返回有效图片。按原始要求重新生成一张完整图片。"
                        )
                    continue
                reason = app._evaluation_reason_summary(evaluation)
                evaluation_metadata = app._evaluation_event_metadata(metadata, evaluation, reason)
                fallback = accept_best_with_warning(after_provider_error=True)
                if fallback is not None:
                    return fallback, usage_report
                app._append_job_event(
                    job_id,
                    "item_failed",
                    f"生成{event_label}失败；原因：{reason or type(error).__name__}",
                    stage=event_stage,
                    metadata=evaluation_metadata,
                )
                output_path.unlink(missing_ok=True)
                raise
            if attempt > 1 and last_evaluation:
                prior_corrections.update(image_edit_corrections(last_evaluation))
            provider_prompt, provider_references, provider_manifest, provider_metadata = resolve_authored_image_request(
                result.metadata, provider_prompt, provider_references, provider_manifest, provider_metadata)
            from shortdrama_pipeline.production.panel_repair import complete_panel_repair
            complete_panel_repair(output_path, provider_metadata)
            attempt_asset = app._save_image_attempt_snapshot(
                run_dir=run_dir,
                output_path=output_path,
                prompt=provider_prompt,
                negative_prompt=negative_prompt,
                aspect_ratio=aspect_ratio,
                event_stage=event_stage,
                event_label=event_label,
                metadata=provider_metadata,
                attempt=attempt,
                reference_manifest=provider_manifest,
            )
            print(f"[attempt-saved] {event_stage} {event_label}: attempt {attempt}/{attempts}", flush=True)
            app._append_job_event(
                job_id,
                "attempt_saved",
                f"已保存候选图：{event_label}（第 {attempt}/{attempts} 次）",
                stage=event_stage,
                metadata={**metadata, "attempt": attempt, "attempts": attempts, "attempt_asset": attempt_asset},
            )
            app._raise_if_job_cancelled(job_id)
            usage_calls = app.usage_calls_from_asset_results(result)
            if usage_calls:
                usage_report = app.append_run_usage_calls(run_dir, usage_calls, config)
                app._print_usage_progress(usage_report)
            if not app.image_evaluation_enabled(config):
                print(f"[commit] {event_stage} {event_label}: {output_path}", flush=True)
                app._append_job_event(job_id, "item_complete", f"完成{event_label}", stage=event_stage, metadata=metadata)
                app._mark_current_image_attempt(attempt_asset)
                return result, usage_report
            app._append_job_event(
                job_id,
                "local_evaluation_started",
                f"开始基础验收：{event_label}（第 {attempt}/{attempts} 次）",
                stage=event_stage,
                metadata={**metadata, "attempt": attempt, "attempts": attempts},
            )
            evaluation = app.evaluate_image_asset(output_path, kind=str(metadata.get("kind") or event_stage), config=config)
            evaluation.update(
                {
                    "stage": event_stage,
                    "id": metadata.get("id") or metadata.get("shot_id") or "",
                    "name": metadata.get("name") or metadata.get("shot_title") or "",
                    "attempt": attempt,
                    "retry_attempt": attempt > 1,
                    "attempt_asset": attempt_asset,
                }
            )
            semantic_evaluation_started = False
            candidate_was_locally_usable = evaluation.get("status") == "pass"
            if evaluation.get("status") == "pass":
                if candidate_ready_callback is not None:
                    # Start downstream prompt preparation while semantic image QA
                    # inspects the same immutable candidate.  Callers must discard
                    # or supersede this speculative result when QA requests a
                    # redraw; only the finally accepted image may reach H3.
                    # Pass the immutable attempt snapshot, not the mutable final
                    # output path. Downstream speculative work can then key its
                    # artifacts to this exact candidate without racing a redraw.
                    candidate_ready_callback(
                        attempt,
                        Path(str(attempt_asset.get("image_path") or output_path)),
                    )
                semantic_evaluation_started = True
                app._append_job_event(
                    job_id,
                    "semantic_evaluation_started",
                    f"开始语义验收：{event_label}（第 {attempt}/{attempts} 次）",
                    stage=event_stage,
                    metadata={**metadata, "attempt": attempt, "attempts": attempts},
                )
                semantic, semantic_usage = app.evaluate_image_semantics(
                    output_path,
                    prompt=repair_prompt if safety_retry_active else prompt,
                    kind=str(metadata.get("kind") or event_stage),
                    metadata=image_review_retry_metadata(
                        provider_metadata if uses_reference_guides else metadata,
                        last_evaluation if attempt > 1 else None),
                    config=config,
                    reference_images=provider_references if uses_reference_guides else active_reference_images,
                    reference_manifest=provider_manifest if uses_reference_guides else active_reference_manifest,
                )
                if semantic is not None:
                    evaluation["semantic"] = semantic
                    if semantic.get("status") in {"fail", "unverified"}:
                        evaluation["status"] = semantic['status']
                        evaluation.setdefault("issues", []).extend(
                            f"semantic:{issue}" for issue in semantic.get("issues", []) if issue
                        )
                    elif semantic.get("status") == "skipped":
                        evaluation.setdefault("warnings", []).append(str(semantic.get("reason") or "semantic_judge_skipped"))
                if semantic_usage:
                    semantic_usage_calls = semantic_usage if isinstance(semantic_usage, list) else [semantic_usage]
                    usage_report = app.append_run_usage_calls(
                        run_dir,
                        [call for call in semantic_usage_calls if isinstance(call, dict)],
                        config,
                    )
                    app._print_usage_progress(usage_report)
            if semantic_evaluation_started:
                app._append_job_event(
                    job_id,
                    "semantic_evaluation_complete",
                    f"完成语义验收：{event_label}（第 {attempt}/{attempts} 次）",
                    stage=event_stage,
                    metadata={**metadata, "attempt": attempt, "attempts": attempts},
                )
            if app.opening_state_is_invalid(evaluation):
                evaluation["status"] = "fail"
            technical_qa_failure = image_qa_has_no_verdict(evaluation)
            if technical_qa_failure:
                evaluation['status'] = 'unverified'
                evaluation.setdefault('warnings', []).append('qa_unverified_no_image_redraw')
            continue_unreviewed = accept_unreviewed_image(
                evaluation, config=config, locally_usable=candidate_was_locally_usable)
            app.append_evaluation(run_dir, evaluation)
            app._update_image_attempt_evaluation(attempt_asset, evaluation)
            last_evaluation = evaluation
            if continue_unreviewed:
                warning = evaluation['warnings'][-1]
                result.metadata.update(image_acceptance=evaluation['acceptance'],
                                       image_review_status='unverified', image_quality_warning=warning)
                app._append_job_event(job_id, 'quality_warning', f'{event_label}：{warning}',
                    stage=event_stage, metadata={**metadata, 'attempt': attempt,
                        'acceptance': evaluation['acceptance'], 'evaluation': evaluation})
                app._append_job_event(job_id, 'item_complete', f'完成{event_label}（质检未完成，带警告继续）',
                    stage=event_stage, metadata={**metadata, 'image_acceptance': evaluation['acceptance']})
                app._mark_current_image_attempt(attempt_asset)
                print(f"[review-warning] {event_label}: {warning}", flush=True)
                return result, usage_report
            if app.input_conflict_reported(evaluation):
                # This invalidates the input, not just this picture. No earlier
                # warning candidate or speculative prompt may stand in for repair.
                best_usable_attempt_asset = best_usable_result = best_usable_rank = None
                best_usable_evaluation = None
                if callable(input_conflict_repair) and input_repairs_used < MAX_RETRIES and attempt < attempts:
                    input_repairs_used += 1
                    app._append_job_event(job_id, 'input_conflict_repair',
                        f'局部修正分镜输入矛盾：{event_label}', stage=event_stage, metadata=metadata)
                    prompt, metadata = input_conflict_repair(evaluation)
                    if 'reference_manifest' in metadata:
                        active_reference_manifest = metadata['reference_manifest']
                        active_reference_images = [Path(record['path']) for record in active_reference_manifest]
                    repair_prompt, last_evaluation, attempt_asset = prompt, None, {}
                    prior_corrections.clear()
                    safety_retry_active = False
                    continue
                output_path.unlink(missing_ok=True)
                raise app.StoryboardInputConflict(f'{event_label}: input conflict unresolved; no usable image fallback')
            if candidate_was_locally_usable and image_warning_candidate_usable(evaluation, metadata,
                    allow_failed_checks=not app._image_fail_on_exhausted_retries(config)):
                candidate_rank = app._image_candidate_quality_rank(evaluation, metadata)
                if best_usable_rank is None or candidate_rank > best_usable_rank:
                    best_usable_rank = candidate_rank
                    best_usable_attempt_asset = attempt_asset
                    best_usable_result = result
                    best_usable_evaluation = evaluation
            if evaluation.get("status") == "pass":
                print(f"[commit] {event_stage} {event_label}: {output_path}", flush=True)
                app._append_job_event(
                    job_id,
                    "quality_pass",
                    f"评测通过：{event_label}",
                    stage=event_stage,
                    metadata={**metadata, "attempt": attempt},
                )
                app._append_job_event(job_id, "item_complete", f"完成{event_label}", stage=event_stage, metadata=metadata)
                app._mark_current_image_attempt(attempt_asset)
                return result, usage_report
            required_identity_failure = app._is_required_storyboard_identity_failure(evaluation, metadata)
            retry_allowed = not technical_qa_failure and (attempt < base_attempts or (
                required_identity_failure and attempt < attempts
            ))
            if retry_allowed:
                # Image numbering is a wire contract. Reordering portraits on
                # identity retries invalidates metadata and repair image maps.
                # Keep canonical inputs stable; target the failed ID in the edit.
                repair_prompt = app._repair_prompt_for_next_attempt(
                    prompt,
                    evaluation,
                    metadata=metadata,
                    event_stage=event_stage,
                )
                continue
            if not (technical_qa_failure and evaluation_cfg.get('semantic_fail_on_error', False)):
                fallback = accept_best_with_warning()
                if fallback is not None:
                    return fallback, usage_report
            # No eligible candidate could be published; explain the final
            # failure rather than a different, previously rejected picture.
            reason = app._evaluation_reason_summary(evaluation)
            failure_message = f"评测未通过：{event_label}"
            if reason:
                failure_message = f"{failure_message}；原因：{reason}"
            evaluation_metadata = app._evaluation_event_metadata(metadata, evaluation, reason)
            output_path.unlink(missing_ok=True)
            app._append_job_event(
                job_id,
                "item_failed",
                failure_message,
                stage=event_stage,
                metadata=evaluation_metadata,
            )
            raise_review_unavailable(evaluation, kind=str(metadata.get('kind') or event_stage),
                                     identity=str(metadata.get('id') or ''), image_attempts=attempt)
            raise ImageQualityError(
                f"image evaluation failed after {attempt} attempts for {event_label}: "
                f"{reason or 'image evaluation did not pass'}", metadata, evaluation
            )
        raise RuntimeError(f"image generation failed without result: {event_label}; last_evaluation={last_evaluation}")

    def _image_candidate_quality_rank(self,
        evaluation: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> tuple[int, int, int, float]:
        return image_candidate_quality_rank(evaluation, metadata)

    def _is_required_storyboard_identity_failure(self,
        evaluation: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        return required_storyboard_identity_failure(evaluation, metadata)

    def _evaluation_event_metadata(self, metadata: dict[str, Any], evaluation: dict[str, Any], reason: str = "") -> dict[str, Any]:
        app = self.application
        semantic = evaluation.get("semantic") if isinstance(evaluation.get("semantic"), dict) else {}
        payload = {
            **metadata,
            "issues": app._compact_string_list(evaluation.get("issues"), limit=8),
            "warnings": app._compact_string_list(evaluation.get("warnings"), limit=6),
        }
        if isinstance(evaluation.get("attempt_asset"), dict):
            payload["attempt_asset"] = evaluation.get("attempt_asset")
        if reason:
            payload["reason"] = reason
        if semantic:
            if semantic.get("reason"):
                payload["semantic_reason"] = app._clip_text(str(semantic.get("reason") or ""), 500)
            if semantic.get("status") == "fail" and semantic.get("repair_instruction"):
                payload["repair_instruction"] = app._clip_text(str(semantic.get("repair_instruction") or ""), 900)
            if semantic.get("score") is not None:
                payload["semantic_score"] = semantic.get("score")
            reference = semantic.get("reference_consistency") if isinstance(semantic.get("reference_consistency"), dict) else {}
            if reference:
                payload["reference_consistency"] = {
                    "status": reference.get("status"),
                    "missing_or_wrong_ids": app._compact_string_list(reference.get("missing_or_wrong_ids"), limit=8),
                    "swapped_or_confused_ids": app._compact_string_list(reference.get("swapped_or_confused_ids"), limit=8),
                    "reason": app._clip_text(str(reference.get("reason") or ""), 300),
                }
        return payload

    def _evaluation_reason_summary(self, evaluation: dict[str, Any], *, limit: int = 420) -> str:
        app = self.application
        semantic = evaluation.get("semantic") if isinstance(evaluation.get("semantic"), dict) else {}
        parts: list[str] = []
        repair = storyboard_repair_plan(evaluation)
        grounded_repair = semantic.get("status") == "fail" and repair and repair.get("requirement_ids")
        if grounded_repair:
            # Keep the final scope ahead of verbose reasons so error clipping
            # cannot hide it behind stale component-level suggestions.
            parts.append(image_repair_instruction(evaluation))
        if semantic.get("reason"):
            parts.append(str(semantic.get("reason") or ""))
        if semantic.get("score") is not None:
            try:
                parts.append(f"score {float(semantic.get('score')):.2f}")
            except (TypeError, ValueError):
                pass
        issues = app._compact_string_list(evaluation.get("issues"), limit=4)
        if issues:
            parts.append("问题：" + "；".join(issues))
        warnings = app._compact_string_list(evaluation.get("warnings"), limit=3)
        if warnings:
            parts.append("警告：" + "；".join(warnings))
        reference = semantic.get("reference_consistency") if isinstance(semantic.get("reference_consistency"), dict) else {}
        if reference and str(reference.get("status") or "").lower() not in {"", "pass", "not_applicable"}:
            ref_bits = app._compact_string_list(reference.get("missing_or_wrong_ids"), limit=4)
            ref_bits += app._compact_string_list(reference.get("swapped_or_confused_ids"), limit=4)
            if ref_bits:
                parts.append("reference ID 不一致：" + "；".join(ref_bits[:6]))
            elif reference.get("reason"):
                parts.append("reference consistency：" + str(reference.get("reason") or ""))
        if not grounded_repair and semantic.get("status") == "fail" and semantic.get("repair_instruction"):
            parts.append("建议：" + str(semantic.get("repair_instruction") or ""))
        return app._clip_text("；".join(part.strip() for part in parts if str(part).strip()), limit)

    def _compact_string_list(self, value: Any, *, limit: int = 6) -> list[str]:
        app = self.application
        if not isinstance(value, list):
            return []
        items: list[str] = []
        for item in value:
            text = app._clip_text(str(item or "").strip(), 180)
            if text:
                items.append(text)
            if len(items) >= limit:
                break
        return items

    def _save_image_attempt_snapshot(self,
        *,
        run_dir: Path,
        output_path: Path,
        prompt: str,
        negative_prompt: str,
        aspect_ratio: str,
        event_stage: str,
        event_label: str,
        metadata: dict[str, Any],
        attempt: int,
        reference_manifest: list[dict[str, Any]] | None = None,
        output_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        app = self.application
        if not output_path.exists():
            return {}
        item_id = str(metadata.get("id") or metadata.get("shot_id") or output_path.stem or "item")
        item_name = str(metadata.get("name") or metadata.get("shot_title") or "")
        stage = app._clean_run_id(event_stage or str(metadata.get("kind") or "image")) or "image"
        safe_id = app._clean_run_id(item_id) or "item"
        attempt_dir = app.ensure_dir(run_dir / "image_attempts" / stage / safe_id)
        version = app._reserve_image_attempt_version(attempt_dir)
        ext = output_path.suffix or ".png"
        stem = f"attempt_{version:03d}"
        image_path = attempt_dir / f"{stem}{ext}"
        prompt_path = attempt_dir / f"{stem}.prompt.txt"
        meta_path = attempt_dir / f"{stem}.json"
        with contextlib.suppress(Exception):
            shutil.copy2(output_path, image_path)
        app.write_text(prompt_path, app._redact_secret_text(prompt))
        meta = {
            "stage": event_stage,
            "label": event_label,
            "id": item_id,
            "name": item_name,
            "kind": metadata.get("kind") or event_stage,
            "attempt": version,
            "generation_attempt": int(attempt),
            "retry_attempt": int(attempt) > 1,
            "created_at": time.time(),
            "image_path": app._path_relative_for_media(image_path),
            "image_url": app._media_url_for_path(image_path),
            "prompt_path": app._path_relative_for_media(prompt_path),
            "meta_path": app._path_relative_for_media(meta_path),
            "final_output_path": app._path_relative_for_media(output_path),
            "aspect_ratio": aspect_ratio,
            "negative_prompt": negative_prompt,
            "metadata": metadata,
            "reference_manifest": reference_manifest or [],
        }
        if output_metadata:
            meta["output_metadata"] = output_metadata
        app.write_json(meta_path, app._redact_trace_value(meta))
        return {
            "stage": event_stage,
            "id": item_id,
            "name": item_name,
            "attempt": version,
            "generation_attempt": int(attempt),
            "retry_attempt": int(attempt) > 1,
            "image_path": app._path_relative_for_media(image_path),
            "image_url": app._media_url_for_path(image_path),
            "prompt_path": app._path_relative_for_media(prompt_path),
            "meta_path": app._path_relative_for_media(meta_path),
        }

    def _save_failed_image_attempt_snapshot(self,
        *,
        run_dir: Path,
        output_path: Path,
        prompt: str,
        negative_prompt: str,
        aspect_ratio: str,
        event_stage: str,
        event_label: str,
        metadata: dict[str, Any],
        attempt: int,
        reference_manifest: list[dict[str, Any]] | None = None,
        error: Exception,
    ) -> dict[str, Any]:
        app = self.application
        item_id = str(metadata.get("id") or metadata.get("shot_id") or output_path.stem or "item")
        item_name = str(metadata.get("name") or metadata.get("shot_title") or "")
        stage = app._clean_run_id(event_stage or str(metadata.get("kind") or "image")) or "image"
        safe_id = app._clean_run_id(item_id) or "item"
        attempt_dir = app.ensure_dir(run_dir / "image_attempts" / stage / safe_id)
        version = app._reserve_image_attempt_version(attempt_dir)
        stem = f"attempt_{version:03d}"
        prompt_path = attempt_dir / f"{stem}.prompt.txt"
        meta_path = attempt_dir / f"{stem}.json"
        app.write_text(prompt_path, app._redact_secret_text(prompt))
        error_text = f"{type(error).__name__}: {error}"
        meta = {
            "stage": event_stage,
            "label": event_label,
            "id": item_id,
            "name": item_name,
            "kind": metadata.get("kind") or event_stage,
            "attempt": version,
            "generation_attempt": int(attempt),
            "retry_attempt": int(attempt) > 1,
            "created_at": time.time(),
            "image_path": "",
            "image_url": "",
            "prompt_path": app._path_relative_for_media(prompt_path),
            "meta_path": app._path_relative_for_media(meta_path),
            "final_output_path": app._path_relative_for_media(output_path),
            "aspect_ratio": aspect_ratio,
            "negative_prompt": negative_prompt,
            "metadata": metadata,
            "reference_manifest": reference_manifest or [],
            "provider_error": app._clip_text(error_text, 1600),
        }
        app.write_json(meta_path, app._redact_trace_value(meta))
        return {
            "stage": event_stage,
            "id": item_id,
            "name": item_name,
            "attempt": version,
            "generation_attempt": int(attempt),
            "retry_attempt": int(attempt) > 1,
            "image_path": "",
            "image_url": "",
            "prompt_path": app._path_relative_for_media(prompt_path),
            "meta_path": app._path_relative_for_media(meta_path),
            "provider_error": app._clip_text(error_text, 800),
        }

    def _path_relative_for_media(self, path: Path) -> str:
        return relative_path_for_media(path, root=self.application.ROOT)

    def _reserve_image_attempt_version(self, attempt_dir: Path) -> int:
        """Reserve a monotonically increasing version across separate generation jobs."""
        app = self.application
        with app.IMAGE_ATTEMPT_LOCK:
            versions: list[int] = []
            for path in attempt_dir.glob("attempt_*.json"):
                with contextlib.suppress(ValueError):
                    versions.append(int(path.stem.removeprefix("attempt_")))
            version = max(versions, default=0) + 1
            app.write_json(
                attempt_dir / f"attempt_{version:03d}.json",
                {"reserved": True, "attempt": version, "created_at": time.time()},
            )
            return version

    def _mark_current_image_attempt(self, attempt_asset: dict[str, Any] | None) -> None:
        app = self.application
        if not isinstance(attempt_asset, dict):
            return
        raw_meta_path = str(attempt_asset.get("meta_path") or "").strip()
        attempt = int(attempt_asset.get("attempt") or 0)
        if not raw_meta_path or attempt <= 0:
            return
        meta_path = Path(raw_meta_path)
        if not meta_path.is_absolute():
            meta_path = app.ROOT / meta_path
        if not meta_path.is_file():
            return
        app.write_json(
            meta_path.parent / "current_version.json",
            {
                "attempt": attempt,
                "stage": attempt_asset.get("stage") or "",
                "id": attempt_asset.get("id") or "",
                "accepted_at": time.time(),
            },
        )

    def _ensure_current_image_attempt_snapshot(self,
        *,
        run_dir: Path,
        output_path: Path,
        prompt: str,
        negative_prompt: str,
        aspect_ratio: str,
        stage: str,
        label: str,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        """Archive the accepted image before an in-place node regeneration."""
        app = self.application
        if not output_path.is_file():
            return {}
        output_metadata = None
        with contextlib.suppress(OSError, ValueError):
            saved = read_json(output_path.with_suffix(output_path.suffix + ".metadata.json"))
            if isinstance(saved, dict):
                output_metadata = {key: value for key, value in saved.items() if key != "manual_edit"}
        item_id = str(metadata.get("id") or metadata.get("shot_id") or output_path.stem or "item")
        attempt_dir = run_dir / "image_attempts" / (app._clean_run_id(stage) or "image") / (app._clean_run_id(item_id) or "item")
        if attempt_dir.is_dir():
            for meta_path in sorted(attempt_dir.glob("attempt_*.json"), reverse=True):
                with contextlib.suppress(Exception):
                    candidate = app.read_json(meta_path)
                    source = app._resolve_attempt_path(run_dir, candidate.get("image_path"))
                    if source.is_file() and filecmp.cmp(source, output_path, shallow=False):
                        if output_metadata and "output_metadata" not in candidate:
                            candidate["output_metadata"] = output_metadata
                            app.write_json(meta_path, app._redact_trace_value(candidate))
                        attempt_asset = {
                            "stage": candidate.get("stage") or stage,
                            "id": candidate.get("id") or item_id,
                            "name": candidate.get("name") or label,
                            "attempt": int(candidate.get("attempt") or 0),
                            "meta_path": app._path_relative_for_media(meta_path),
                        }
                        app._mark_current_image_attempt(attempt_asset)
                        return attempt_asset
        sidecar = output_path.with_suffix(output_path.suffix + ".prompt.txt")
        archived_prompt = sidecar.read_text(encoding="utf-8") if sidecar.is_file() else prompt
        attempt_asset = app._save_image_attempt_snapshot(
            run_dir=run_dir,
            output_path=output_path,
            prompt=archived_prompt,
            negative_prompt=negative_prompt,
            aspect_ratio=aspect_ratio,
            event_stage=stage,
            event_label=label,
            metadata=metadata,
            attempt=1,
            output_metadata=output_metadata,
        )
        app._mark_current_image_attempt(attempt_asset)
        return attempt_asset

    def _media_url_for_path(self, path: Path) -> str:
        app = self.application
        rel = app._path_relative_for_media(path)
        if rel.startswith("/"):
            return ""
        return f"/media/{Path(rel).as_posix()}"

    def _restore_attempt_image(self, attempt_asset: dict[str, Any], output_path: Path) -> bool:
        app = self.application
        image_path = str(attempt_asset.get("image_path") or "") if isinstance(attempt_asset, dict) else ""
        if not image_path:
            return False
        path = (app.ROOT / image_path).resolve()
        try:
            if not path.is_relative_to(app.ROOT) or not path.exists() or not path.is_file():
                return False
            app.ensure_dir(output_path.parent)
            shutil.copy2(path, output_path)
            return True
        except Exception:
            return False

    def _restore_image_attempt_version(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        run_id = app._clean_run_id(run_id)
        run_dir = app._run_dir(run_id)
        if not run_id or not (run_dir / "plan.json").is_file():
            raise FileNotFoundError(f"missing run or plan for {run_id}")
        if app._active_project_jobs(run_id):
            raise UserInputError("请等待当前项目的生成任务结束，再恢复素材版本", status=409)
        stage = str(body.get("stage") or "").strip()
        item_id = str(body.get("id") or "").strip()
        if stage not in {"subject", "prop", "scene", "storyboard", "cover"}:
            raise ValueError("stage must be subject, prop, scene, storyboard, or cover")
        if not item_id or app._clean_run_id(item_id) != item_id:
            raise ValueError("invalid image attempt id")
        try:
            attempt = int(body.get("attempt"))
        except (TypeError, ValueError) as exc:
            raise ValueError("attempt must be an integer") from exc
        if attempt <= 0:
            raise ValueError("attempt must be positive")
        meta_path = run_dir / "image_attempts" / stage / item_id / f"attempt_{attempt:03d}.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"image attempt not found: {stage}/{item_id}/{attempt}")
        with app.IMAGE_ATTEMPT_LOCK:
            restored = app._restore_image_attempt_from_meta(run_dir, meta_path)
            app._mark_current_image_attempt(
                {"meta_path": str(meta_path), "attempt": attempt, "stage": stage, "id": item_id}
            )
        destination = Path(str(restored.pop("destination")))
        restored["image"] = app._media_record(destination, str(restored.get("stage") or "image"))
        app.sync_run_artifacts(run_dir)
        return {
            "ok": True,
            "restored": restored,
            "run": app._run_payload(run_id),
        }

    def _restore_image_attempt_from_meta(self, run_dir: Path, meta_path: Path) -> dict[str, Any]:
        app = self.application
        run_dir = run_dir.resolve()
        meta_path = meta_path.resolve()
        attempts_dir = (run_dir / "image_attempts").resolve()
        if not meta_path.is_relative_to(attempts_dir):
            raise ValueError("attempt metadata is outside the run")
        meta = app.read_json(meta_path)
        if not isinstance(meta, dict):
            raise ValueError("invalid image attempt metadata")

        source = app._resolve_attempt_path(run_dir, meta.get("image_path"))
        stage = str(meta.get("stage") or meta.get("kind") or "")
        item_id = str(meta.get("id") or "")
        plan = StoryPlan.from_dict(app.read_json(run_dir / "plan.json")) if stage == "storyboard" else None
        destination = app._current_image_attempt_path(
            run_dir, plan, stage, item_id, meta.get("final_output_path")
        )
        if not source.is_file() or not source.is_relative_to(run_dir):
            raise FileNotFoundError("attempt image is unavailable")
        if not destination.is_relative_to(run_dir) or destination.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise ValueError("invalid attempt destination")

        app.ensure_dir(destination.parent)
        app._ensure_current_image_attempt_snapshot(
            run_dir=run_dir,
            output_path=destination,
            prompt="",
            negative_prompt="",
            aspect_ratio=str(meta.get("aspect_ratio") or ""),
            stage=stage,
            label=item_id,
            metadata={"kind": stage, "id": item_id},
        )
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.restore")
        try:
            shutil.copyfile(source, temporary)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        prompt_source = app._resolve_attempt_path(run_dir, meta.get("prompt_path"), required=False)
        prompt_destination = destination.with_suffix(destination.suffix + ".prompt.txt")
        if prompt_source and prompt_source.is_file() and prompt_source.is_relative_to(run_dir):
            shutil.copyfile(prompt_source, prompt_destination)
        else:
            prompt_destination.unlink(missing_ok=True)
        output_metadata = meta.get("output_metadata")
        write_image_edit_metadata(destination, output_metadata if isinstance(output_metadata, dict) else {})
        return {
            "stage": stage,
            "id": item_id,
            "attempt": int(meta.get("attempt") or 0),
            "destination": str(destination),
        }

    def _current_image_attempt_path(
        self, run_dir: Path, plan: StoryPlan | None, stage: str, item_id: str, recorded_path: Any,
    ) -> Path:
        app = self.application
        recorded = app._resolve_attempt_path(run_dir, recorded_path)
        if stage == "storyboard" and plan is not None:
            # The shot ID is stable. The storyboard filename includes its current position.
            return app._asset_path(run_dir, plan, stage, item_id, recorded.suffix).resolve()
        return recorded

    def _resolve_attempt_path(self, run_dir: Path, value: Any, *, required: bool = True) -> Path | None:
        app = self.application
        raw = str(value or "").strip()
        if not raw:
            if required:
                raise ValueError("attempt path is missing")
            return None
        path = Path(raw)
        if path.is_absolute():
            return path.resolve()
        root_candidate = (app.ROOT / path).resolve()
        if root_candidate.exists() or str(path).startswith("outputs/"):
            return root_candidate
        return (run_dir / path).resolve()

    def _update_image_attempt_evaluation(self, attempt_asset: dict[str, Any], evaluation: dict[str, Any]) -> None:
        app = self.application
        meta_path = str(attempt_asset.get("meta_path") or "") if isinstance(attempt_asset, dict) else ""
        if not meta_path:
            return
        path = (app.ROOT / meta_path).resolve()
        if not path.is_relative_to(app.ROOT) or not path.exists():
            return
        with contextlib.suppress(Exception):
            meta = app.read_json(path)
            if not isinstance(meta, dict):
                meta = {}
            meta["evaluation"] = evaluation
            app.write_json(path, app._redact_trace_value(meta))
