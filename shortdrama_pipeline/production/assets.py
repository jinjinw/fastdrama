"""Generate character, prop, scene, and reference images with evaluation."""
from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any
from shortdrama_pipeline.core.workflow_errors import ImageQualityError, ImageReviewUnavailableError, ImageReviewInputConflictError
from shortdrama_pipeline.production.image_review import (
    prepare_image_review, story_review_context, raise_review_unavailable, accept_unreviewed_image,
    review_plan_input_conflict,
)
from shortdrama_pipeline.production.asset_policy import (
    initial_asset_reference_inputs,
    should_promote_asset,
    scene_reference_metadata,
    subject_reference_metadata,
)
from shortdrama_pipeline.production.image_reuse import record_image_warning_selection
from shortdrama_pipeline.core.external_references import reference_paths as external_reference_paths
from shortdrama_pipeline.production.harness import (
    image_candidate_quality_rank,
    image_warning_candidate_usable,
    image_qa_has_no_verdict,
    opening_state_is_invalid,
    required_storyboard_identity_failure,
    append_evaluation,
    evaluate_image_asset,
    evaluate_image_semantics,
    image_evaluation_enabled,
)
from shortdrama_pipeline.core.io_utils import (
    ensure_dir,
    normalize_extension,
    read_json,
    write_json,
    write_text,
)
from shortdrama_pipeline.planning.spatial_input_repair import (
    StoryboardInputConflict,
    input_conflict_reported,
)
from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.planning.prompts import (
    build_asset_image_contract,
    build_prop_prompt,
    build_prop_view_prompt,
    build_scene_prompt,
    build_subject_prompt,
    build_subject_view_prompt,
)
from shortdrama_pipeline.providers.base import AssetResult
from shortdrama_pipeline.providers.image_prompt import image_edit_corrections, resolve_authored_image_request
from shortdrama_pipeline.core.usage import append_run_usage_calls
from .image_repair import (
    image_review_retry_metadata,
    _asset_retry_inputs,
    image_edit_metadata,
    _clip_text,
    _evaluation_reason_summary,
    _image_fail_on_exhausted_retries,
    _image_retry_limit_for_stage,
    _is_illicit_image_safety_rejection,
    _is_non_retryable_image_provider_error,
    _repair_prompt_for_next_attempt,
    _safety_safe_image_retry_prompt,
    _storyboard_retry_inputs,
)
from .media_utils import (
    PROJECT_ROOT,
    _existing_asset,
    _media_url_for_path,
    _path_relative_for_media,
    _provider_reference_images,
    _safe_filename,
)
from .references import (
    _asset_reference_views,
    _asset_view_path,
    _external_reference_manifest,
    _subject_supports_turnaround_views,
)


class AssetGenerationMixin:
    def _generate_subject_images(self, plan: StoryPlan, output_dir: Path, *, run_dir: Path | None = None):
        ext = normalize_extension(self.config["image"].get("extension", ".png"), ".png")
        results = {}
        for subject in plan.subjects:
            self._raise_if_cancelled()
            if not should_promote_asset(plan, "subject", subject.id):
                print(f"[inline] subject {subject.id}: one-off context, no saved asset", flush=True)
                continue
            prompt = build_subject_prompt(plan, subject)
            output_path = output_dir / f"{_safe_filename(subject.id)}{ext}"
            if self._reuse_existing_assets() and output_path.exists():
                print(f"[reuse] subject {subject.id}: {output_path}", flush=True)
                result = _existing_asset(
                    output_path,
                    "image",
                    {"kind": "subject", "id": subject.id, "name": subject.name},
                )
                results[subject.id] = result
                self._generate_subject_reference_views(plan, subject, output_dir, result.path, ext, run_dir=run_dir)
                continue
            print(f"[generate] subject {subject.id}: {output_path}", flush=True)
            style_paths = external_reference_paths(plan)
            subject_paths = external_reference_paths(subject)
            external_paths = style_paths + subject_paths
            result = self._generate_image_with_evaluation(
                prompt,
                output_path,
                aspect_ratio=plan.art_style.aspect_ratio,
                negative_prompt="",
                reference_images=external_paths,
                metadata={"kind": "subject", "id": subject.id, "name": subject.name,
                          **subject_reference_metadata(subject),
                          "asset_generation_contract": build_asset_image_contract(plan, subject, kind="subject"),
                          "_image_review_context": story_review_context(plan)},
                run_dir=run_dir,
                event_stage="subject",
                event_label=f"subject:{subject.id}",
                reference_manifest=_external_reference_manifest(
                    "subject", subject.id, subject.name, subject_paths, style_paths=style_paths
                ),
            )
            self._raise_if_cancelled()
            results[subject.id] = result
            self._generate_subject_reference_views(plan, subject, output_dir, result.path, ext, run_dir=run_dir)
        return results


    def _generate_prop_images(self, plan: StoryPlan, output_dir: Path, *, run_dir: Path | None = None):
        ext = normalize_extension(self.config["image"].get("extension", ".png"), ".png")
        results = {}
        for prop in plan.props:
            self._raise_if_cancelled()
            if not should_promote_asset(plan, "prop", prop.id):
                print(f"[inline] prop {prop.id}: one-off context, no saved asset", flush=True)
                continue
            prompt = build_prop_prompt(plan, prop)
            output_path = output_dir / f"{_safe_filename(prop.id)}{ext}"
            if self._reuse_existing_assets() and output_path.exists():
                print(f"[reuse] prop {prop.id}: {output_path}", flush=True)
                result = _existing_asset(
                    output_path,
                    "prop",
                    {"kind": "prop", "id": prop.id, "name": prop.name},
                )
                results[prop.id] = result
                self._generate_prop_reference_views(plan, prop, output_dir, result.path, ext, run_dir=run_dir)
                continue
            print(f"[generate] prop {prop.id}: {output_path}", flush=True)
            style_paths = external_reference_paths(plan)
            prop_paths = external_reference_paths(prop)
            external_paths = style_paths + prop_paths
            result = self._generate_image_with_evaluation(
                prompt,
                output_path,
                aspect_ratio=plan.art_style.aspect_ratio,
                negative_prompt="",
                reference_images=external_paths,
                metadata={
                    "kind": "prop",
                    "_image_review_context": story_review_context(plan),
                    "id": prop.id,
                    "name": prop.name,
                    "reference_layout": "prop_six_view_board",
                    "included_views": ["front", "back", "left", "right", "top", "bottom"],
                    "asset_generation_contract": build_asset_image_contract(plan, prop, kind="prop"),
                },
                run_dir=run_dir,
                event_stage="prop",
                event_label=f"prop:{prop.id}",
                reference_manifest=_external_reference_manifest(
                    "prop", prop.id, prop.name, prop_paths, style_paths=style_paths
                ),
            )
            self._raise_if_cancelled()
            results[prop.id] = result
            self._generate_prop_reference_views(plan, prop, output_dir, result.path, ext, run_dir=run_dir)
        return results


    def _generate_subject_reference_views(
        self,
        plan: StoryPlan,
        subject,
        output_dir: Path,
        primary_path: Path,
        ext: str,
        *,
        run_dir: Path | None = None,
    ) -> None:
        if not _subject_supports_turnaround_views(subject):
            print(f"[inline] subject_view {subject.id}: subject form uses its primary reference board only", flush=True)
            return
        for view in _asset_reference_views(self.config, "subject"):
            self._raise_if_cancelled()
            output_path = _asset_view_path(output_dir, subject.id, view, ext)
            if self._reuse_existing_assets() and output_path.exists():
                print(f"[reuse] subject_view {subject.id}:{view}: {output_path}", flush=True)
                continue
            print(f"[generate] subject_view {subject.id}:{view}: {output_path}", flush=True)
            self._generate_image_with_evaluation(
                build_subject_view_prompt(plan, subject, view),
                output_path,
                aspect_ratio=plan.art_style.aspect_ratio,
                negative_prompt="",
                reference_images=[primary_path],
                metadata={
                    "kind": "subject_view",
                    "_image_review_context": story_review_context(plan),
                    "asset_kind": "subject",
                    "id": f"{subject.id}__{view}",
                    "parent_id": subject.id,
                    "view": view,
                    "name": f"{subject.name} {view}",
                    "asset_generation_contract": build_asset_image_contract(plan, subject, kind="subject", view=view),
                },
                run_dir=run_dir,
                event_stage="subject_view",
                event_label=f"subject_view:{subject.id}:{view}",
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


    def _generate_prop_reference_views(
        self,
        plan: StoryPlan,
        prop,
        output_dir: Path,
        primary_path: Path,
        ext: str,
        *,
        run_dir: Path | None = None,
    ) -> None:
        for view in _asset_reference_views(self.config, "prop"):
            self._raise_if_cancelled()
            output_path = _asset_view_path(output_dir, prop.id, view, ext)
            if self._reuse_existing_assets() and output_path.exists():
                print(f"[reuse] prop_view {prop.id}:{view}: {output_path}", flush=True)
                continue
            print(f"[generate] prop_view {prop.id}:{view}: {output_path}", flush=True)
            self._generate_image_with_evaluation(
                build_prop_view_prompt(plan, prop, view),
                output_path,
                aspect_ratio=plan.art_style.aspect_ratio,
                negative_prompt="",
                reference_images=[primary_path],
                metadata={
                    "kind": "reference_view",
                    "_image_review_context": story_review_context(plan),
                    "asset_kind": "prop",
                    "id": f"{prop.id}__{view}",
                    "parent_id": prop.id,
                    "view": view,
                    "name": f"{prop.name} {view}",
                    "asset_generation_contract": build_asset_image_contract(plan, prop, kind="prop", view=view),
                },
                run_dir=run_dir,
                event_stage="prop_view",
                event_label=f"prop_view:{prop.id}:{view}",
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


    def _generate_scene_images(self, plan: StoryPlan, output_dir: Path, *, run_dir: Path | None = None):
        ext = normalize_extension(self.config["image"].get("extension", ".png"), ".png")
        results = {}
        for scene in plan.scenes:
            self._raise_if_cancelled()
            if not should_promote_asset(plan, "scene", scene.id):
                print(f"[inline] scene {scene.id}: one-off context, no saved asset", flush=True)
                continue
            prompt = build_scene_prompt(plan, scene)
            output_path = output_dir / f"{_safe_filename(scene.id)}{ext}"
            if self._reuse_existing_assets() and output_path.exists():
                print(f"[reuse] scene {scene.id}: {output_path}", flush=True)
                results[scene.id] = _existing_asset(
                    output_path,
                    "image",
                    {"kind": "scene", "id": scene.id, "name": scene.name},
                )
                continue
            print(f"[generate] scene {scene.id}: {output_path}", flush=True)
            style_paths = external_reference_paths(plan)
            scene_paths = external_reference_paths(scene)
            external_paths = style_paths + scene_paths
            result = self._generate_image_with_evaluation(
                prompt,
                output_path,
                aspect_ratio=plan.art_style.aspect_ratio,
                negative_prompt=plan.art_style.negative_prompt,
                reference_images=external_paths,
                metadata={
                    "kind": "scene",
                    "_image_review_context": story_review_context(plan),
                    "id": scene.id,
                    "name": scene.name,
                    **scene_reference_metadata(),
                    "asset_generation_contract": build_asset_image_contract(plan, scene, kind="scene"),
                },
                run_dir=run_dir,
                event_stage="scene",
                event_label=f"scene:{scene.id}",
                reference_manifest=_external_reference_manifest(
                    "scene", scene.id, scene.name, scene_paths, style_paths=style_paths
                ),
            )
            self._raise_if_cancelled()
            results[scene.id] = result
        return results


    def _reuse_existing_assets(self) -> bool:
        return bool(
            self.config.get("reuse_existing_assets")
            or self.config.get("output", {}).get("reuse_existing_assets")
        )


    def _generate_image_with_evaluation(
        self,
        prompt: str,
        output_path: Path,
        *,
        aspect_ratio: str,
        negative_prompt: str = "",
        reference_images: list[Path] | None = None,
        metadata: dict[str, Any] | None = None,
        run_dir: Path | None = None,
        event_stage: str = "image",
        event_label: str = "image",
        reference_manifest: list[dict[str, Any]] | None = None,
        input_conflict_repair: Any = None,
    ) -> AssetResult:
        metadata = dict(metadata or {})
        if run_dir is not None:
            metadata['_run_dir'] = str(run_dir)
        retry_limit = _image_retry_limit_for_stage(self.config, event_stage)
        base_attempts = 1 + (retry_limit if image_evaluation_enabled(self.config) else 0)
        identity_retries = 0
        if event_stage == 'storyboard' and image_evaluation_enabled(self.config):
            try:
                identity_retries = max(0, min(4, int((self.config.get('evaluation') or {}).get(
                    'storyboard_required_identity_retry_attempts', 1))))
            except (TypeError, ValueError):
                identity_retries = 1
        # Ordinary and identity repairs use one shared bounded budget.
        from shortdrama_pipeline.core.retry_policy import MAX_RETRIES, attempt_limit, retries_exhausted
        attempts = attempt_limit(base_attempts + identity_retries)
        repair_prompt = prompt
        last_result: AssetResult | None = None
        last_evaluation: dict[str, Any] | None = None
        prior_corrections: dict[str, str] = {}
        safety_retry_active = False
        attempt_asset: dict[str, Any] = {}
        input_repairs_used = 0
        best_result: AssetResult | None = None
        best_asset: dict[str, Any] = {}
        best_evaluation: dict[str, Any] = {}
        best_rank: tuple[int, int, int, float] | None = None

        def accept_best_with_warning() -> AssetResult | None:
            self._raise_if_cancelled()
            strict_qa_error = bool((self.config.get('evaluation') or {}).get('semantic_fail_on_error', False))
            if (_image_fail_on_exhausted_retries(self.config) or best_result is None
                    or not image_warning_candidate_usable(best_evaluation, metadata,
                        allow_failed_checks=True)
                    or (strict_qa_error and image_qa_has_no_verdict(last_evaluation or {}))):
                return None
            source = PROJECT_ROOT / str(best_asset.get('image_path') or '')
            if not source.is_file():
                return None
            try:
                shutil.copy2(source, output_path)
            except OSError:
                return None
            reason = _evaluation_reason_summary(best_evaluation) or 'image QA unverified'
            selected = record_image_warning_selection(output_path, best_asset, best_evaluation, root=PROJECT_ROOT)
            self._update_image_attempt_evaluation(best_asset, selected)
            best_result.metadata.update({'image_acceptance': 'quality_warning',
                                         'selected_image_attempt': best_asset.get('attempt'),
                                         'image_quality_warning': reason})
            print(f"[quality-warning] {event_label}: selected attempt {best_asset.get('attempt')}; {reason}", flush=True)
            return best_result

        for attempt in range(1, attempts + 1):
            self._raise_if_cancelled()
            if attempt > 1:
                print(f"[quality-retry] {event_label}: attempt {attempt}/{attempts}", flush=True)
            provider_prompt, provider_references = repair_prompt, list(reference_images or [])
            provider_base_metadata, provider_manifest = metadata, list(reference_manifest or [])
            if attempt == 1:
                provider_references, provider_base_metadata, provider_manifest = initial_asset_reference_inputs(
                    provider_references, metadata, provider_manifest, run_dir=run_dir, config=self.config)
                # Automatically supplied style is an input to this operation,
                # not a one-attempt hint. Keep the exact guide and provenance
                # for the sole retry and its QA, just like user references.
                reference_images = list(provider_references)
                metadata = dict(provider_base_metadata)
                reference_manifest = list(provider_manifest)
            elif event_stage == "storyboard" and not safety_retry_active:
                provider_prompt, provider_references = _storyboard_retry_inputs(
                    repair_prompt, last_evaluation or {}, reference_images or [],
                    candidate_path=attempt_asset.get("image_path"), run_dir=run_dir,
                    config=self.config, metadata=metadata)
            elif attempt > 1 and not safety_retry_active:
                from .image_repair import _asset_retry_request
                provider_prompt, provider_references, provider_base_metadata, provider_manifest = _asset_retry_request(
                    repair_prompt, last_evaluation or {}, reference_images or [],
                    candidate_path=attempt_asset.get("image_path"), run_dir=run_dir,
                    config=self.config, metadata=metadata, reference_manifest=reference_manifest)
            while image_evaluation_enabled(self.config) and (attempt == 1 or not metadata.get('_llm_review_plan')):
                from .harness import _semantic_reference_records
                records = _semantic_reference_records(reference_images or [], reference_manifest or [],
                    metadata=metadata, kind=str(metadata.get('kind') or event_stage))
                try:
                    review_plan, review_usage = prepare_image_review(prompt=prompt,
                        kind=str(metadata.get('kind') or event_stage), metadata=metadata,
                        config=self.config, references=records, run_dir=run_dir)
                except ImageReviewUnavailableError as error:
                    if run_dir is not None and getattr(error, 'usage_calls', None):
                        append_run_usage_calls(run_dir, error.usage_calls, self.config)
                    raise
                if review_usage and run_dir is not None:
                    append_run_usage_calls(run_dir, review_usage, self.config)
                if review_plan is not None:
                    metadata['_llm_review_plan'] = review_plan
                    provider_base_metadata = {**provider_base_metadata, '_llm_review_plan': review_plan}
                    if review_plan['status'] == 'input_conflict':
                        if not callable(input_conflict_repair) or input_repairs_used >= MAX_RETRIES:
                            raise ImageReviewInputConflictError(review_plan['reason'])
                        input_repairs_used += 1
                        print(f'[input-conflict-repair] {event_label}: before drawing; '
                              f'attempt {input_repairs_used}/{MAX_RETRIES}', flush=True)
                        prompt, metadata = input_conflict_repair(
                            {'semantic': review_plan_input_conflict(review_plan)})
                        metadata = {key: value for key, value in metadata.items() if key != '_llm_review_plan'}
                        if 'reference_manifest' in metadata:
                            reference_manifest = metadata['reference_manifest']
                            reference_images = [Path(row['path']) for row in reference_manifest]
                        repair_prompt = provider_prompt = prompt
                        provider_base_metadata = metadata
                        provider_manifest = list(reference_manifest or [])
                        provider_references = list(reference_images or [])
                        best_result, best_asset, best_evaluation, best_rank = None, {}, {}, None
                        last_evaluation = None
                        prior_corrections.clear()
                        attempt_asset, safety_retry_active = {}, False
                        continue
                break
            uses_reference_guides = bool(provider_base_metadata.get('scene_anchor_reference')
                or provider_base_metadata.get('asset_style_edit')
                or provider_base_metadata.get('style_reference_image_paths') != metadata.get('style_reference_image_paths')
                ) and not provider_base_metadata.get('panel_repair')
            provider_metadata = image_edit_metadata(
                provider_base_metadata,
                provider_references, attempt_asset.get("image_path"))
            provider_metadata['_image_reference_manifest'] = provider_manifest
            if run_dir is not None:
                provider_metadata['_run_dir'] = str(run_dir)
            if attempt > 1 and last_evaluation:
                provider_metadata['_image_retry_evaluation'] = last_evaluation
                provider_metadata['_image_retry_candidate'] = attempt_asset.get('image_path')
                provider_metadata['_image_prior_corrections'] = dict(prior_corrections)
            self._raise_if_cancelled()
            try:
                result = self.providers.image.generate(
                    provider_prompt,
                    output_path,
                    aspect_ratio=aspect_ratio,
                    negative_prompt=negative_prompt,
                    reference_images=provider_references,
                    metadata=provider_metadata,
                )
            except Exception as error:
                provider_prompt, provider_references, provider_manifest, provider_metadata = resolve_authored_image_request(
                    getattr(error, '_shortdrama_authored_image_request', {}), provider_prompt,
                    provider_references, provider_manifest, provider_metadata)
                attempt_asset = self._save_failed_image_attempt(
                    run_dir=run_dir,
                    output_path=output_path,
                    prompt=provider_prompt,
                    negative_prompt=negative_prompt,
                    aspect_ratio=aspect_ratio,
                    event_stage=event_stage,
                    event_label=event_label,
                    metadata=provider_metadata,
                    attempt=attempt,
                    reference_images=provider_references,
                    reference_manifest=provider_manifest,
                    error=error,
                )
                evaluation = self._image_failure_evaluation(
                    output_path,
                    metadata=metadata,
                    event_stage=event_stage,
                    attempt=attempt,
                    attempt_asset=attempt_asset,
                    error=error,
                )
                self._append_image_evaluation(run_dir, attempt_asset, evaluation)
                last_evaluation = evaluation
                if retries_exhausted(error) or _is_non_retryable_image_provider_error(error):
                    fallback = accept_best_with_warning()
                    if fallback is not None:
                        return fallback
                    raise
                if attempt < base_attempts:
                    if _is_illicit_image_safety_rejection(error):
                        safety_retry_active = True
                        repair_prompt = _safety_safe_image_retry_prompt(
                            metadata,
                            original_prompt=prompt,
                        )
                    else:
                        repair_prompt = (
                            f"{prompt}\n\n"
                            "质量重试：上一轮 API 未返回有效图片。按原始要求重新生成一张完整图片。"
                        )
                    continue
                fallback = accept_best_with_warning()
                if fallback is not None:
                    return fallback
                output_path.unlink(missing_ok=True)
                raise

            self._raise_if_cancelled()
            self._record_api_usage(run_dir, result)
            last_result = result
            if attempt > 1 and last_evaluation:
                prior_corrections.update(image_edit_corrections(last_evaluation))
            provider_prompt, provider_references, provider_manifest, provider_metadata = resolve_authored_image_request(
                result.metadata, provider_prompt, provider_references, provider_manifest, provider_metadata)
            from .panel_repair import complete_panel_repair
            complete_panel_repair(output_path, provider_metadata)

            attempt_asset = self._save_image_attempt(
                # Keep immutable candidates even when this low-level entry is
                # called without a project directory.
                run_dir=run_dir or output_path.parent,
                output_path=output_path,
                prompt=provider_prompt,
                negative_prompt=negative_prompt,
                aspect_ratio=aspect_ratio,
                event_stage=event_stage,
                event_label=event_label,
                metadata=provider_metadata,
                attempt=attempt,
                reference_images=provider_references,
                reference_manifest=provider_manifest,
                result=result,
            )
            if not image_evaluation_enabled(self.config):
                return result

            evaluation = evaluate_image_asset(output_path, kind=str(metadata.get("kind") or event_stage), config=self.config)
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
            candidate_readable = evaluation.get('status') == 'pass'
            if evaluation.get("status") == "pass":
                review_metadata = image_review_retry_metadata(
                    provider_metadata if uses_reference_guides else metadata,
                    last_evaluation if attempt > 1 else None)
                semantic, semantic_usage = evaluate_image_semantics(
                    output_path,
                    prompt=repair_prompt if safety_retry_active else prompt,
                    kind=str(metadata.get("kind") or event_stage),
                    metadata=review_metadata,
                    config=self.config,
                    reference_images=provider_references if uses_reference_guides else reference_images,
                    reference_manifest=provider_manifest if uses_reference_guides else reference_manifest,
                )
                if semantic is not None:
                    evaluation["semantic"] = semantic
                    if semantic.get("status") in {"fail", "unverified"}:
                        evaluation["status"] = semantic['status']
                        evaluation.setdefault("issues", []).extend(
                            f"semantic:{issue}" for issue in semantic.get("issues", []) if issue
                        )
                    elif semantic.get("status") == "skipped":
                        evaluation.setdefault("warnings", []).append(
                            str(semantic.get("reason") or "semantic_judge_skipped")
                        )
                if semantic_usage and run_dir is not None:
                    semantic_usage_calls = semantic_usage if isinstance(semantic_usage, list) else [semantic_usage]
                    append_run_usage_calls(
                        run_dir,
                        [call for call in semantic_usage_calls if isinstance(call, dict)],
                        self.config,
                    )

            if opening_state_is_invalid(evaluation):
                evaluation["status"] = "fail"
            technical_qa_failure = image_qa_has_no_verdict(evaluation)
            if technical_qa_failure:
                evaluation['status'] = 'unverified'
                evaluation.setdefault('warnings', []).append('qa_unverified_no_image_redraw')
            continue_unreviewed = accept_unreviewed_image(
                evaluation, config=self.config, locally_usable=candidate_readable)
            self._append_image_evaluation(run_dir, attempt_asset, evaluation)
            last_evaluation = evaluation
            if continue_unreviewed:
                result.metadata.update(image_acceptance=evaluation['acceptance'],
                                       image_review_status='unverified',
                                       image_quality_warning=evaluation['warnings'][-1])
                print(f"[review-warning] {event_label}: {evaluation['warnings'][-1]}", flush=True)
                return result
            if input_conflict_reported(evaluation):
                best_result, best_asset, best_evaluation, best_rank = None, {}, {}, None
                if callable(input_conflict_repair) and input_repairs_used < MAX_RETRIES and attempt < attempts:
                    input_repairs_used += 1
                    prompt, metadata = input_conflict_repair(evaluation)
                    if 'reference_manifest' in metadata:
                        reference_manifest = metadata['reference_manifest']
                        reference_images = [Path(record['path']) for record in reference_manifest]
                    repair_prompt, last_evaluation, attempt_asset = prompt, None, {}
                    prior_corrections.clear()
                    safety_retry_active = False
                    continue
                output_path.unlink(missing_ok=True)
                raise StoryboardInputConflict(f'{event_label}: input conflict unresolved; no usable image fallback')
            if candidate_readable and image_warning_candidate_usable(evaluation, metadata,
                    allow_failed_checks=not _image_fail_on_exhausted_retries(self.config)):
                rank = image_candidate_quality_rank(evaluation, metadata)
                if best_rank is None or rank > best_rank:
                    best_result, best_asset, best_evaluation, best_rank = result, attempt_asset, evaluation, rank
            if evaluation.get("status") == "pass":
                return result
            retry_allowed = not technical_qa_failure and (attempt < base_attempts or (
                required_storyboard_identity_failure(evaluation, metadata) and attempt < attempts))
            if retry_allowed:
                repair_prompt = _repair_prompt_for_next_attempt(
                    prompt,
                    evaluation,
                    metadata=metadata,
                    event_stage=event_stage,
                )
                continue
            break

        if last_result is not None:
            reason = _evaluation_reason_summary(last_evaluation)
            fallback = accept_best_with_warning()
            if fallback is not None:
                return fallback
            output_path.unlink(missing_ok=True)
            raise_review_unavailable(last_evaluation, kind=str(metadata.get('kind') or event_stage),
                                     identity=str(metadata.get('id') or ''), image_attempts=attempt)
            raise ImageQualityError(
                f"image evaluation failed after {attempt} attempts for {event_label}: "
                f"{reason or 'no readable image candidate'}", metadata, last_evaluation
            )
        raise RuntimeError(f"image generation failed without result: {event_label}; last_evaluation={last_evaluation}")


    def _image_failure_evaluation(
        self,
        output_path: Path,
        *,
        metadata: dict[str, Any],
        event_stage: str,
        attempt: int,
        attempt_asset: dict[str, Any],
        error: Exception,
    ) -> dict[str, Any]:
        return {
            "kind": str(metadata.get("kind") or event_stage),
            "path": str(output_path),
            "created_at": time.time(),
            "status": "fail",
            "issues": [f"provider_generation_failed:{type(error).__name__}"],
            "warnings": [_clip_text(str(error), 600)],
            "stage": event_stage,
            "id": metadata.get("id") or metadata.get("shot_id") or "",
            "name": metadata.get("name") or metadata.get("shot_title") or "",
            "attempt": attempt,
            "retry_attempt": attempt > 1,
            "attempt_asset": attempt_asset,
        }


    def _append_image_evaluation(
        self,
        run_dir: Path | None,
        attempt_asset: dict[str, Any],
        evaluation: dict[str, Any],
    ) -> None:
        if run_dir is not None:
            append_evaluation(run_dir, evaluation)
        self._update_image_attempt_evaluation(attempt_asset, evaluation)


    def _save_image_attempt(
        self,
        *,
        run_dir: Path | None,
        output_path: Path,
        prompt: str,
        negative_prompt: str,
        aspect_ratio: str,
        event_stage: str,
        event_label: str,
        metadata: dict[str, Any],
        attempt: int,
        reference_images: list[Path] | None = None,
        reference_manifest: list[dict[str, Any]] | None = None,
        result: AssetResult | None = None,
    ) -> dict[str, Any]:
        if run_dir is None or not output_path.exists():
            return {}
        item_id = str(metadata.get("id") or metadata.get("shot_id") or output_path.stem or "item")
        item_name = str(metadata.get("name") or metadata.get("shot_title") or "")
        stage = _safe_filename(event_stage or str(metadata.get("kind") or "image"))
        safe_id = _safe_filename(item_id)
        attempt_dir = ensure_dir(run_dir / "image_attempts" / stage / safe_id)
        stem = f"attempt_{int(attempt):03d}"
        image_path = attempt_dir / f"{stem}{output_path.suffix or '.png'}"
        prompt_path = attempt_dir / f"{stem}.prompt.txt"
        meta_path = attempt_dir / f"{stem}.json"
        try:
            shutil.copy2(output_path, image_path)
        except OSError:
            pass
        write_text(prompt_path, prompt)
        meta = {
            "stage": event_stage,
            "label": event_label,
            "id": item_id,
            "name": item_name,
            "kind": metadata.get("kind") or event_stage,
            "attempt": int(attempt),
            "retry_attempt": int(attempt) > 1,
            "created_at": time.time(),
            "image_path": _path_relative_for_media(image_path),
            "image_url": _media_url_for_path(image_path),
            "prompt_path": _path_relative_for_media(prompt_path),
            "meta_path": _path_relative_for_media(meta_path),
            "final_output_path": _path_relative_for_media(output_path),
            "aspect_ratio": aspect_ratio,
            "negative_prompt": negative_prompt,
            "metadata": metadata,
            "reference_manifest": reference_manifest or [],
            "requested_reference_images": [str(path) for path in reference_images or []],
            "provider_reference_images": _provider_reference_images(result),
        }
        write_json(meta_path, meta)
        return {
            "stage": event_stage,
            "id": item_id,
            "name": item_name,
            "attempt": int(attempt),
            "retry_attempt": int(attempt) > 1,
            "image_path": _path_relative_for_media(image_path),
            "image_url": _media_url_for_path(image_path),
            "prompt_path": _path_relative_for_media(prompt_path),
            "meta_path": _path_relative_for_media(meta_path),
            "requested_reference_count": len(reference_images or []),
            "provider_reference_count": len(_provider_reference_images(result)),
        }


    def _save_failed_image_attempt(
        self,
        *,
        run_dir: Path | None,
        output_path: Path,
        prompt: str,
        negative_prompt: str,
        aspect_ratio: str,
        event_stage: str,
        event_label: str,
        metadata: dict[str, Any],
        attempt: int,
        reference_images: list[Path] | None = None,
        reference_manifest: list[dict[str, Any]] | None = None,
        error: Exception,
    ) -> dict[str, Any]:
        if run_dir is None:
            return {}
        item_id = str(metadata.get("id") or metadata.get("shot_id") or output_path.stem or "item")
        item_name = str(metadata.get("name") or metadata.get("shot_title") or "")
        stage = _safe_filename(event_stage or str(metadata.get("kind") or "image"))
        safe_id = _safe_filename(item_id)
        attempt_dir = ensure_dir(run_dir / "image_attempts" / stage / safe_id)
        stem = f"attempt_{int(attempt):03d}"
        prompt_path = attempt_dir / f"{stem}.prompt.txt"
        meta_path = attempt_dir / f"{stem}.json"
        write_text(prompt_path, prompt)
        error_text = f"{type(error).__name__}: {error}"
        meta = {
            "stage": event_stage,
            "label": event_label,
            "id": item_id,
            "name": item_name,
            "kind": metadata.get("kind") or event_stage,
            "attempt": int(attempt),
            "retry_attempt": int(attempt) > 1,
            "created_at": time.time(),
            "image_path": "",
            "image_url": "",
            "prompt_path": _path_relative_for_media(prompt_path),
            "meta_path": _path_relative_for_media(meta_path),
            "final_output_path": _path_relative_for_media(output_path),
            "aspect_ratio": aspect_ratio,
            "negative_prompt": negative_prompt,
            "metadata": metadata,
            "reference_manifest": reference_manifest or [],
            "requested_reference_images": [str(path) for path in reference_images or []],
            "provider_reference_images": [],
            "provider_error": _clip_text(error_text, 1600),
        }
        write_json(meta_path, meta)
        return {
            "stage": event_stage,
            "id": item_id,
            "name": item_name,
            "attempt": int(attempt),
            "retry_attempt": int(attempt) > 1,
            "image_path": "",
            "image_url": "",
            "prompt_path": _path_relative_for_media(prompt_path),
            "meta_path": _path_relative_for_media(meta_path),
            "requested_reference_count": len(reference_images or []),
            "provider_reference_count": 0,
            "provider_error": _clip_text(error_text, 800),
        }


    def _update_image_attempt_evaluation(self, attempt_asset: dict[str, Any], evaluation: dict[str, Any]) -> None:
        meta_path = str(attempt_asset.get("meta_path") or "") if isinstance(attempt_asset, dict) else ""
        if not meta_path:
            return
        path = Path(meta_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.exists():
            return
        try:
            meta = read_json(path)
            if not isinstance(meta, dict):
                meta = {}
            meta["evaluation"] = evaluation
            write_json(path, meta)
        except Exception:
            return
