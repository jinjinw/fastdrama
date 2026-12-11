"""Production entry points, planning preparation, and stage orchestration."""
from __future__ import annotations

import hashlib
import json
import threading
import time
import traceback
from pathlib import Path
from typing import Any
from shortdrama_pipeline.core.external_references import materialize_plan_external_references
from shortdrama_pipeline.core.io_utils import (
    ensure_dir,
    make_run_id,
    normalize_extension,
    read_json,
    write_json,
    write_text,
)
from shortdrama_pipeline.planning.spatial_input_repair import (
    StoryboardInputConflict,
    spatial_repair_context,
    apply_spatial_input_repair,
)
from shortdrama_pipeline.media.intro import (
    build_intro_assets,
    intro_audio_enabled,
    intro_enabled,
    intro_transition_spec,
)
from shortdrama_pipeline.core.models import Shot, StoryPlan, is_nonverbal_insert_shot
from shortdrama_pipeline.planning.review import write_plan_review
from shortdrama_pipeline.planning.progress import PlanningProgress
from shortdrama_pipeline.planning.context import (
    apply_planning_context_to_plan,
    planner_options_from_config,
)
from shortdrama_pipeline.planning.prompts import (
    append_reference_image_binding,
    build_storyboard_prompt,
)
from shortdrama_pipeline.inference.refiner_contract import run_ltx_refiner
from shortdrama_pipeline.providers.local import _probe_duration
from shortdrama_pipeline.providers.compatible.planning_support import (
    stabilize_dialogue_coverage_geometry,
)
from shortdrama_pipeline.core.run_artifacts import sync_run_artifacts
from shortdrama_pipeline.planning.spatial_continuity import apply_storyboard_spatial_continuity
from shortdrama_pipeline.core.usage import (
    append_run_usage_calls,
    extract_api_usage_calls,
    provider_api_usage_calls,
    public_usage_summary,
    read_run_usage_calls,
    usage_calls_from_asset_results,
    write_run_usage,
)

from .configuration import (
    DEFAULT_CONFIG,
    PRODUCTION_PLAN_CACHE_VERSION,
    ProviderBundle,
    _ENV_WITH_DEFAULT,
    _expand_config_environment,
    _load_config_file,
    build_providers,
    deep_merge,
    load_config,
)

from .dialogue import (
    _VOICE_REFERENCE_LOCKS,
    _VOICE_REFERENCE_LOCKS_GUARD,
    _character_voice_reference_tts_metadata,
    _character_voice_retry_sample_text,
    _character_voice_sample_text,
    _dialogue_qa_candidate_rank,
    _dialogue_qa_fail_on_exhausted_retries,
    _dialogue_qa_retry_limit,
    _dialogue_qa_soft_failure_only,
    _dialogue_voice_description,
    _external_offscreen_dialogue_override_config,
    _i2v_audio_reference_specs,
    _i2v_dialogue_audio_modes,
    _i2v_dialogue_qa_retry_prompt,
    _i2v_dialogue_reference_mode,
    _i2v_external_offscreen_dialogue_enabled,
    _localized_dialogue_text,
    _should_retry_severely_flat_dialogue,
    _speech_audio_enabled,
    _synthesize_character_voice_reference,
    _voice_reference_lock,
)

from .image_repair import (
    _asset_repair_prompt,
    _clip_text,
    _complete_prompt_sentence,
    _evaluation_reason_summary,
    _extract_reference_binding,
    _failed_reference_ids_for_repair,
    _image_fail_on_exhausted_retries,
    _image_retry_limit_for_stage,
    _is_i2v_input_image_safety_rejection,
    _is_illicit_image_safety_rejection,
    _is_image_safety_rejection,
    _is_non_retryable_image_provider_error,
    _reference_ids_from_text,
    _repair_prompt_for_next_attempt,
    _safety_safe_image_retry_prompt,
    _storyboard_repair_prompt,
    _storyboard_retry_inputs,
)

from .media_utils import (
    PROJECT_ROOT,
    _existing_asset,
    _looks_like_video_file,
    _media_duration_status,
    _media_url_for_path,
    _path_relative_for_media,
    _positive_float,
    _positive_int,
    _provider_reference_images,
    _safe_filename,
    _safe_filename_token,
    _tts_voice_for_config,
    build_final_transition_specs,
    minimum_native_output_duration,
)

from .music import (
    _fallback_music_cue_for_shot,
    _music_profile_for_plan,
    _music_sections_timeline,
)

from .narration_support import (
    VOICEOVER_SELECTION_CACHE_VERSION,
    _alignment_char_times,
    _alignment_char_times_with_duration,
    _alignment_time_values,
    _alignment_times,
    _apply_full_video_sync_durations,
    _atempo_filter,
    _chunk_narration_delivery,
    _combine_chunk_alignment_payloads,
    _combine_spoken_segment_alignment_payloads,
    _compact_visual_spec,
    _complete_spoken_segment,
    _configured_subtitle_language,
    _dialogue_caption_text,
    _ensure_silence_audio,
    _full_video_chunk_readable_chars,
    _full_video_dialogue_voiceover_enabled,
    _full_video_multivoice_enabled,
    _full_video_narration_segments,
    _full_video_script_lines,
    _full_video_segment_display_durations,
    _full_video_segment_pause_seconds,
    _full_video_segment_voice_fingerprint,
    _full_video_timing,
    _full_video_timing_has_compressed_tail,
    _full_video_tts_chunking_enabled,
    _full_video_tts_chunks,
    _full_video_tts_index_chunks,
    _full_video_voiceover_enabled,
    _full_video_voiceover_speed,
    _localized_intro_narration,
    _localized_shot_narration,
    _monotonic_segments,
    _montage_beat_metadata,
    _narrated_montage_enabled,
    _narration_speaker_and_voice_for_plan,
    _normalize_voiceover_language,
    _plan_uses_first_person,
    _pov_subject_for_plan,
    _prepare_full_voiceover_intro_duration,
    _proportional_char_times,
    _proportional_full_video_timing,
    _scale_alignment_payload,
    _segment_text_spans,
    _select_montage_beat_reference_records,
    _speed_adjust_audio,
    _strip_audio_tags_from_alignment,
    _strip_dialogue_speaker_prefix,
    _voiceover_alignment_text_matches,
    _voiceover_language,
    _voiceover_meta_matches,
    _voiceover_selection_signature,
    _voiceover_speed_meta_matches,
    _voiceover_speed_meta_payload,
    _voiceover_text_fingerprint,
    dialogue_tts_metadata,
)

from .references import (
    _asset_reference_records_with_views,
    _asset_reference_views,
    _asset_view_path,
    _bind_speaker_identity_references,
    _character_board_dividers,
    _dedupe_string_list,
    _external_reference_manifest,
    _previous_storyboard_path,
    _reference_ids,
    _requires_dedicated_speaker_identity_references,
    _select_i2v_reference_records,
    _speaker_identity_reference_path,
    _speaking_subject_bindings,
    _storyboard_metadata,
    _storyboard_reference_records,
    _subject_supports_turnaround_views,
    _write_speaker_identity_crop,
)

from .subtitles import (
    _align_caption_events_to_character_times,
    _bilingual_subtitle_display_events,
    _build_global_ass,
    _build_global_srt,
    _burn_global_subtitles_and_mux_voice,
    _caption_display_events_for_segment,
    _chunk_subtitle_lines,
    _full_video_caption_events,
    _short_video_subtitle_text,
    _subtitle_background_enabled,
    _subtitle_bilingual_enabled,
    _subtitle_english_scale,
    _weighted_caption_page_events,
    _wrap_all_subtitle_lines_for_box,
)

from .voice_profiles import (
    _canonical_character_voice_profile,
)

from .music import BackgroundMusicMixin
from .narration import NarrationMixin
from .assets import AssetGenerationMixin
from .shots import ShotGenerationMixin


__all__ = [
    "ShortDramaPipeline",
    "ProviderBundle",
    "DEFAULT_CONFIG",
    "deep_merge",
    "load_config",
    "build_providers",
    "build_final_transition_specs",
]


class ShortDramaPipeline(
    BackgroundMusicMixin,
    NarrationMixin,
    AssetGenerationMixin,
    ShotGenerationMixin,
):


    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = deep_merge(DEFAULT_CONFIG, config or {})
        self.providers = build_providers(self.config)
        self._spatial_repair_lock = threading.RLock()


    def storyboard_input_repair_handler(self, plan: StoryPlan, shot: Shot, run_dir: Path,
                                       index: int, references: list[dict[str, Any]]):
        """Rebuild all consumers from one atomically validated local geometry patch."""
        def repair(evaluation: dict[str, Any]):
            with self._spatial_repair_lock:
                context = spatial_repair_context(plan, shot, evaluation)
                method = getattr(self.providers.planner, 'repair_storyboard_spatial_input', None)
                if not callable(method):
                    raise StoryboardInputConflict('Planner does not support local spatial input repair')
                audit_path = ensure_dir(run_dir / 'reports') / f'spatial_input_repair_{_safe_filename(shot.id)}.json'
                audit = {'shot_id': shot.id, 'input': context, 'status': 'started'}
                write_json(audit_path, audit)
                try:
                    patch = method(context, {**self.config.get('planner', {}), '_run_dir': str(run_dir)})
                    audit['patch'] = patch
                    corrected = apply_spatial_input_repair(shot, context, patch)
                    # Persist this shot's opening annotations, not concurrent
                    # enrichment or a rewrite of the authored story.
                    source_path = run_dir / 'plan.json'
                    if source_path.exists():
                        source = StoryPlan.from_dict(read_json(source_path))
                        original = next(item for item in source.shots if item.id == shot.id)
                        replacement = apply_spatial_input_repair(original, context, patch)
                        original.visual_directive = replacement.visual_directive
                        source.validate()
                    cache_path = run_dir / 'artifacts' / 'production_plan.json'
                    if cache_path.exists():
                        cache = read_json(cache_path)
                        cached_plan = StoryPlan.from_dict(cache['plan'])
                        cached_shot = next(item for item in cached_plan.shots if item.id == shot.id)
                        cached_shot.visual_directive = corrected.visual_directive
                        cached_shot.i2v_direction_en.pop('composition', None)
                        cached_plan.validate()
                        cache['plan'] = cached_plan.to_dict()
                        if source_path.exists():
                            cache['source_fingerprint'] = hashlib.sha256(json.dumps(
                                source.to_core_dict(), ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()
                        write_json(cache_path, cache)
                    # A crash between these writes leaves a fingerprint-mismatched
                    # cache, never a stale cache that appears valid for the source.
                    if source_path.exists():
                        write_json(source_path, source.to_core_dict())
                    shot.visual_directive = corrected.visual_directive
                    shot.i2v_direction_en.pop('composition', None)
                    # A former layout exemplar may depict a stale station or
                    # wardrobe/prop state. It is optional, unlike canonical
                    # asset references and explicit action continuity.
                    # Drop only incompatible layout-only references; canonical
                    # identities, props and scene inputs are never displaced.
                    spatial = shot.visual_directive['spatial_state']
                    visible = set(shot.visual_directive['opening_frame']['subject_ids'])
                    positions = {sid: station for sid, station in spatial['opening_positions'].items()
                                 if sid in visible}
                    original_opening = context['local_context']['opening_frame']
                    corrected_opening = shot.visual_directive['opening_frame']
                    states_changed = any(original_opening.get(field) != corrected_opening.get(field)
                                         for field in ('subject_states', 'prop_states', 'scene_state'))
                    repaired_references = [record for record in references
                        if not record.get('spatial_anchor') or (not states_changed and all(
                            positions.get(sid) == station
                            for sid, station in (record.get('anchor_positions') or {}).items()))]
                    audit['dropped_layout_reference_ids'] = [record.get('id') for record in references
                        if record not in repaired_references]
                    audit.update(status='repaired', patch=patch)
                    write_json(audit_path, audit)
                    metadata = _storyboard_metadata(plan, shot, index, repaired_references)
                    metadata['reference_manifest'] = repaired_references
                    return (append_reference_image_binding(build_storyboard_prompt(plan, shot), repaired_references),
                            metadata)
                except Exception as error:
                    audit.update(status='failed', error=str(error))
                    write_json(audit_path, audit)
                    raise StoryboardInputConflict(f'{shot.id}: local spatial input repair failed: {error}') from error
        return repair


    def prepare_plan_for_production(
        self,
        plan: StoryPlan,
        run_dir: Path,
        *,
        batch_ready_callback: Any = None,
    ) -> StoryPlan:
        """Resolve translations and model-only direction without bloating plan.json."""
        from shortdrama_pipeline.planning.reference_budget import (
            validate_video_reference_budget, video_reference_limit,
        )
        validate_video_reference_budget(plan, video_reference_limit(self.config))
        # plan can be shared with concurrent voice/reference preparation, which
        # legitimately enriches the in-memory object. Cache identity must be
        # based on the immutable editable source on disk; otherwise those
        # concurrent mutations make every standalone final rebuild miss cache.
        core_payload = plan.to_core_dict()
        source_plan_path = run_dir / "plan.json"
        if source_plan_path.is_file():
            try:
                source_payload = read_json(source_plan_path)
                if isinstance(source_payload, dict):
                    core_payload = StoryPlan.from_dict(source_payload).to_core_dict()
            except (OSError, ValueError, TypeError):
                pass
        fingerprint = hashlib.sha256(
            json.dumps(core_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        cache_path = run_dir / "artifacts" / "production_plan.json"
        if cache_path.exists():
            cached = read_json(cache_path)
            if (
                isinstance(cached, dict)
                and cached.get("cache_version") == PRODUCTION_PLAN_CACHE_VERSION
                and cached.get("source_fingerprint") == fingerprint
                and isinstance(cached.get("plan"), dict)
            ):
                prepared = StoryPlan.from_dict(cached["plan"])
                # Older enrichment inferred cast from composition prose. The
                # editable plan owns these bindings even when enrichment is cached.
                authored_cast = {shot["id"]: shot.get("subjects", []) for shot in core_payload["shots"]}
                cache_changed = False
                for shot in prepared.shots:
                    declared = authored_cast.get(shot.id)
                    if declared is not None and shot.subjects != declared:
                        shot.subjects = list(declared)
                        cache_changed = True
                cache_changed = stabilize_dialogue_coverage_geometry(prepared) or cache_changed
                cache_changed = apply_storyboard_spatial_continuity(prepared) or cache_changed
                prepared.validate()
                if cache_changed:
                    cached["plan"] = prepared.to_dict()
                    cached["created_at"] = time.time()
                    write_json(cache_path, cached)
                if callable(batch_ready_callback):
                    batch_ready_callback(prepared, [shot.id for shot in prepared.shots])
                return prepared

        prepare = getattr(self.providers.planner, "prepare_plan_for_production", None)
        if not callable(prepare):
            stabilize_dialogue_coverage_geometry(plan)
            apply_storyboard_spatial_continuity(plan)
            if callable(batch_ready_callback):
                batch_ready_callback(plan, [shot.id for shot in plan.shots])
            return plan
        planner_options = planner_options_from_config(
            self.config,
            run_dir=str(run_dir),
            append_usage=True,
        )
        # Individual enrichment requests finish in parallel with image QA.
        # Persisting each usage record synchronously makes their completion
        # contend on one process-wide Lustre lock and delays ready-batch DAG
        # publication.  Keep accounting in memory during enrichment, then
        # append the exact new slice once after every ready callback fired.
        planner_options["_defer_usage_write"] = True
        planner_usage_start = len(provider_api_usage_calls(self.providers.planner))
        released_shot_ids: set[str] = set()

        def publish_ready_batch(prepared_plan: StoryPlan, shot_ids: list[str]) -> None:
            if not callable(batch_ready_callback):
                return
            fresh_ids = [
                str(shot_id)
                for shot_id in shot_ids
                if str(shot_id) and str(shot_id) not in released_shot_ids
            ]
            if not fresh_ids:
                return
            released_shot_ids.update(fresh_ids)
            stabilize_dialogue_coverage_geometry(prepared_plan)
            apply_storyboard_spatial_continuity(prepared_plan)
            batch_ready_callback(prepared_plan, fresh_ids)

        if callable(batch_ready_callback):
            planner_options["_production_batch_ready_callback"] = publish_ready_batch
        prepared = prepare(StoryPlan.from_dict(core_payload), planner_options)
        planner_usage_calls = provider_api_usage_calls(self.providers.planner)
        new_planner_usage = planner_usage_calls[planner_usage_start:]
        if new_planner_usage:
            append_run_usage_calls(run_dir, new_planner_usage, self.config)
        stabilize_dialogue_coverage_geometry(prepared)
        apply_storyboard_spatial_continuity(prepared)
        publish_ready_batch(prepared, [shot.id for shot in prepared.shots])
        prepared.validate()
        ensure_dir(cache_path.parent)
        write_json(
            cache_path,
            {
                "cache_version": PRODUCTION_PLAN_CACHE_VERSION,
                "source_fingerprint": fingerprint,
                "created_at": time.time(),
                "plan": prepared.to_dict(),
            },
        )
        return prepared


    @staticmethod
    def invalidate_production_plan(run_dir: Path) -> None:
        (run_dir / "artifacts" / "production_plan.json").unlink(missing_ok=True)


    def run(self, request: str, *, run_id: str | None = None) -> dict[str, Any]:
        try:
            return self._run_impl(request, run_id=run_id)
        finally:
            cleanup = getattr(self.providers.tts, "cleanup_created_voices", None)
            if callable(cleanup):
                try:
                    result = cleanup()
                    if int(result.get("deleted") or 0):
                        print(
                            "[elevenlabs] cleaned temporary voices: "
                            f"{int(result.get('deleted') or 0)}",
                            flush=True,
                        )
                    if result.get("failures"):
                        print(
                            "[elevenlabs] temporary voice cleanup failures: "
                            f"{len(result.get('failures') or [])}",
                            flush=True,
                        )
                except Exception as error:
                    print(
                        f"[elevenlabs] temporary voice cleanup failed: {error}",
                        flush=True,
                    )


    def _run_impl(self, request: str, *, run_id: str | None = None) -> dict[str, Any]:
        self._raise_if_cancelled()
        run_dir = self._prepare_run_dir(request, run_id)
        self._raise_if_cancelled()
        dirs = {
            "subjects": ensure_dir(run_dir / "assets" / "subjects"),
            "props": ensure_dir(run_dir / "assets" / "props"),
            "scenes": ensure_dir(run_dir / "assets" / "scenes"),
            "storyboard": ensure_dir(run_dir / "storyboard"),
            "audio": ensure_dir(run_dir / "audio"),
            "clips": ensure_dir(run_dir / "clips"),
            "final": ensure_dir(run_dir / "final"),
            "subtitles": ensure_dir(run_dir / "subtitles"),
            "narration": ensure_dir(run_dir / "narration"),
        }
        speech_audio_enabled = _speech_audio_enabled(self.config)
        full_video_voiceover = _full_video_voiceover_enabled(self.config)
        full_video_voiceover_context: dict[str, Any] | None = None
        if full_video_voiceover:
            self.config.setdefault("i2v", {})["subtitle_mode"] = "none"
            if hasattr(self.providers.i2v, "subtitle_mode"):
                setattr(self.providers.i2v, "subtitle_mode", "none")
            joiner_cfg = self.config.setdefault("joiner", {})
            if isinstance(joiner_cfg, dict):
                transition_cfg = joiner_cfg.setdefault("transition", {})
                if isinstance(transition_cfg, dict):
                    transition_cfg["enabled"] = False
            if hasattr(self.providers.joiner, "transition_enabled"):
                setattr(self.providers.joiner, "transition_enabled", False)

        plan_path = run_dir / "plan.json"
        planner_usage = None
        if self._reuse_existing_assets() and plan_path.exists():
            plan = StoryPlan.from_dict(read_json(plan_path))
        else:
            planner_options = planner_options_from_config(self.config, run_dir=str(run_dir))
            progress = PlanningProgress(run_dir)
            planner_options["_planning_progress"] = progress
            try:
                plan = self.providers.planner.create_plan(request, planner_options)
            except Exception:
                progress.fail()
                raise
            progress.finish(plan)
            planner_usage_calls = provider_api_usage_calls(self.providers.planner)
        self._raise_if_cancelled()
        apply_planning_context_to_plan(plan, self.config)
        materialize_plan_external_references(plan, run_dir, self.config)
        plan.original_request = request
        plan.request = request
        plan.validate()
        write_json(plan_path, plan.to_core_dict())
        write_plan_review(run_dir, plan)
        write_text(run_dir / "plan.md", plan.to_markdown())
        plan = self.prepare_plan_for_production(plan, run_dir)
        if full_video_voiceover:
            full_video_voiceover_context = self._prepare_full_video_voiceover_context(plan, run_dir)
            _apply_full_video_sync_durations(plan, self.config, full_video_voiceover_context["timing"])

        manifest: dict[str, Any] = {
            "request": request,
            "run_id": run_dir.name,
            "run_dir": str(run_dir),
            "plan_json": str(run_dir / "plan.json"),
            "plan_markdown": str(run_dir / "plan.md"),
            "assets": {
                "subjects": {},
                "props": {},
                "scenes": {},
                "shots": [],
            },
        }
        initial_usage_calls = []
        if "planner_usage_calls" in locals() and planner_usage_calls:
            initial_usage_calls.extend(planner_usage_calls)
        elif self._reuse_existing_assets():
            initial_usage_calls.extend(read_run_usage_calls(run_dir))
        usage_report = write_run_usage(run_dir, initial_usage_calls, self.config)
        manifest["api_usage"] = public_usage_summary(usage_report)
        manifest["api_usage_path"] = str(run_dir / "usage.json")
        self._attach_current_run_artifacts(run_dir, manifest)
        write_json(run_dir / "manifest.json", manifest)

        self._raise_if_cancelled()
        subject_images = self._generate_subject_images(plan, dirs["subjects"], run_dir=run_dir)
        manifest["assets"]["subjects"] = {
            subject_id: result.to_dict() for subject_id, result in subject_images.items()
        }
        self._attach_current_api_usage(run_dir, manifest)
        self._attach_current_run_artifacts(run_dir, manifest)
        write_json(run_dir / "manifest.json", manifest)

        self._raise_if_cancelled()
        prop_images = self._generate_prop_images(plan, dirs["props"], run_dir=run_dir)
        manifest["assets"]["props"] = {
            prop_id: result.to_dict() for prop_id, result in prop_images.items()
        }
        self._attach_current_api_usage(run_dir, manifest)
        self._attach_current_run_artifacts(run_dir, manifest)
        write_json(run_dir / "manifest.json", manifest)

        self._raise_if_cancelled()
        scene_images = self._generate_scene_images(plan, dirs["scenes"], run_dir=run_dir)
        manifest["assets"]["scenes"] = {
            scene_id: result.to_dict() for scene_id, result in scene_images.items()
        }
        self._attach_current_api_usage(run_dir, manifest)
        self._attach_current_run_artifacts(run_dir, manifest)
        write_json(run_dir / "manifest.json", manifest)

        clip_paths: list[Path] = []
        for index, shot in enumerate(plan.shots, start=1):
            self._raise_if_cancelled()
            shot_record = self._generate_shot_assets(
                plan=plan,
                shot=shot,
                index=index,
                storyboard_dir=dirs["storyboard"],
                audio_dir=dirs["audio"],
                clips_dir=dirs["clips"],
                subject_images={key: value.path for key, value in subject_images.items()},
                prop_images={key: value.path for key, value in prop_images.items()},
                scene_images={key: value.path for key, value in scene_images.items()},
                run_dir=run_dir,
            )
            manifest["assets"]["shots"].append(shot_record)
            clip_paths.append(Path(shot_record["video"]["path"]))
            self._attach_current_api_usage(run_dir, manifest)
            self._attach_current_run_artifacts(run_dir, manifest)
            write_json(run_dir / "manifest.json", manifest)

        self._raise_if_cancelled()
        run_ltx_refiner(
            run_dir,
            self.config,
            force=(
                bool(self.config.get("output", {}).get("overwrite", False))
                and not self._reuse_existing_assets()
            ),
        )
        self._raise_if_cancelled()
        final_ext = normalize_extension(self.config["joiner"].get("extension", ".mp4"), ".mp4")
        transition_specs = build_final_transition_specs(plan)
        if intro_enabled(self.config):
            if full_video_voiceover and full_video_voiceover_context is None:
                _prepare_full_voiceover_intro_duration(plan, self.config)
            intro_assets = build_intro_assets(
                run_dir,
                plan,
                config=self.config,
                image_provider=self.providers.image,
                tts_provider=self.providers.tts,
                i2v_provider=self.providers.i2v,
                voice=_tts_voice_for_config(self.config, plan.narration_voice),
                force=(
                    bool(self.config.get("output", {}).get("overwrite", False))
                    and not self._reuse_existing_assets()
                ),
                include_audio=intro_audio_enabled(
                    self.config,
                    default=speech_audio_enabled,
                ) and not full_video_voiceover,
            )
            self._raise_if_cancelled()
            if intro_assets:
                manifest["cover_image"] = intro_assets["cover_image"].to_dict()
                if "intro_audio" in intro_assets:
                    manifest["intro_audio"] = intro_assets["intro_audio"].to_dict()
                manifest["intro_clip"] = intro_assets["intro_clip"].to_dict()
                self._record_api_usage(run_dir, list(intro_assets.values()))
                clip_paths.insert(0, intro_assets["intro_clip"].path)
                transition_specs = [intro_transition_spec(plan), *transition_specs]
                self._attach_current_api_usage(run_dir, manifest)
                self._attach_current_run_artifacts(run_dir, manifest)
                write_json(run_dir / "manifest.json", manifest)
        clip_timeline: list[dict[str, Any]] = []
        timeline_cursor = 0.0
        has_intro_clip = len(clip_paths) == len(plan.shots) + 1
        for clip_index, clip_path in enumerate(clip_paths):
            clip_duration = max(0.0, float(_probe_duration(clip_path) or 0.0))
            is_intro = has_intro_clip and clip_index == 0
            shot_index = 0 if is_intro else clip_index + (0 if has_intro_clip else 1)
            clip_timeline.append(
                {
                    "kind": "intro" if is_intro else "shot",
                    "shot_index": shot_index,
                    "has_dialogue": (
                        True
                        if is_intro
                        else not is_nonverbal_insert_shot(plan.shots[shot_index - 1])
                    ),
                    "start": round(timeline_cursor, 3),
                    "end": round(timeline_cursor + clip_duration, 3),
                    "path": str(clip_path),
                }
            )
            timeline_cursor += clip_duration
        raw_final_video = self.providers.joiner.concat(
            clip_paths,
            dirs["final"] / f"{_safe_filename(run_dir.name)}{final_ext}",
            metadata={
                "title": plan.title,
                "request": request,
                "shot_transitions": transition_specs,
                "clip_timeline": clip_timeline,
            },
        )
        self._raise_if_cancelled()
        if full_video_voiceover:
            raw_final_video = self._apply_full_video_voiceover(
                raw_final_video,
                plan,
                run_dir,
                prepared=full_video_voiceover_context,
            )
            manifest["full_video_voiceover"] = raw_final_video.metadata.get("full_video_voiceover", {})
            self._attach_current_api_usage(run_dir, manifest)
            self._attach_current_run_artifacts(run_dir, manifest)
            write_json(run_dir / "manifest.json", manifest)
            self._raise_if_cancelled()
        final_video = self.apply_background_music(raw_final_video, plan, request)
        self._raise_if_cancelled()
        if final_video.path != raw_final_video.path:
            manifest["final_video_without_bgm"] = raw_final_video.to_dict()
            manifest["final_video_with_bgm"] = final_video.to_dict()
            manifest["background_music"] = final_video.metadata.get("background_music", {})
        manifest["final_video"] = final_video.to_dict()
        usage_calls = read_run_usage_calls(run_dir)
        if not usage_calls:
            if planner_usage:
                usage_calls.append(planner_usage)
            usage_calls.extend(extract_api_usage_calls(manifest))
        usage_report = write_run_usage(run_dir, usage_calls, self.config)
        manifest["api_usage"] = public_usage_summary(usage_report)
        manifest["api_usage_path"] = str(run_dir / "usage.json")
        self._attach_current_run_artifacts(run_dir, manifest)
        write_json(run_dir / "manifest.json", manifest)
        return manifest


    def plan_only(self, request: str, *, run_id: str | None = None) -> dict[str, Any]:
        self._raise_if_cancelled()
        run_dir = self._prepare_run_dir(request, run_id)
        planner_options = planner_options_from_config(self.config, run_dir=str(run_dir))
        progress = PlanningProgress(run_dir)
        planner_options["_planning_progress"] = progress
        draft_written = False

        def publish_canvas_draft(draft: StoryPlan) -> None:
            nonlocal draft_written
            self._raise_if_cancelled()
            apply_planning_context_to_plan(draft, self.config)
            materialize_plan_external_references(draft, run_dir, self.config)
            draft.original_request = request
            draft.request = request
            draft.validate()
            self._write_planning_snapshot(
                run_dir,
                draft,
                request=request,
                phase="ready",
                message="核心策划已就绪；生产字段将在生成素材或视频时按需准备",
            )
            draft_written = True

        if bool(planner_options.get("incremental_canvas_planning", False)):
            planner_options["_canvas_draft_callback"] = publish_canvas_draft
        try:
            plan = self.providers.planner.create_plan(request, planner_options)
        except Exception as error:
            if getattr(error, "_shortdrama_control", False):
                progress.fail(cancelled=True)
                raise
            self._raise_if_cancelled()
            issue = {
                "code": str(getattr(error, "code", "") or "planning.incomplete"),
                "message": str(getattr(error, "public_message", "") or "有策划步骤未通过，已保留可查看的草稿。"),
            }
            details = getattr(error, "recovery_details", {})
            if issue["code"] == "planning.request_fidelity_failed" and details.get("diagnosis"):
                issue["message"] = str(details["diagnosis"])[:800]
            if not progress.retain_draft(issue):
                progress.fail()
                raise

            traceback.print_exc()
            lifecycle = {
                "phase": "draft",
                "ready_for_production": False,
                "message": issue["message"],
                "updated_at": time.time(),
            }
            write_json(run_dir / "artifacts" / "planning_lifecycle.json", lifecycle)
            manifest_path = run_dir / "manifest.json"
            manifest = read_json(manifest_path) if manifest_path.is_file() else {}
            manifest.update(run_id=run_dir.name, run_dir=str(run_dir), request=request,
                            planning_lifecycle=lifecycle, planning_draft=issue)
            usage = write_run_usage(run_dir, provider_api_usage_calls(self.providers.planner), self.config)
            manifest["api_usage"] = public_usage_summary(usage)
            manifest["api_usage_path"] = str(run_dir / "usage.json")
            write_json(manifest_path, manifest)
            return manifest
        planner_usage_calls = provider_api_usage_calls(self.providers.planner)
        self._raise_if_cancelled()
        # Incremental canvas planners invoke ``publish_canvas_draft`` with the
        # final reviewed draft immediately before returning it.  Reapplying
        # context, rematerializing references, and rewriting plan.json/plan.md
        # here used to duplicate four Lustre metadata transactions without
        # changing a byte.  A new 20-shot run spent about 17 seconds in that
        # duplicate path.  Reuse the already-published authoritative snapshot;
        # non-incremental planners still take the complete path below.
        if not draft_written:
            apply_planning_context_to_plan(plan, self.config)
            materialize_plan_external_references(plan, run_dir, self.config)
            plan.original_request = request
            plan.request = request
        plan.validate()
        if not draft_written:
            write_json(run_dir / "plan.json", plan.to_core_dict())
        write_plan_review(run_dir, plan)
        if not draft_written:
            write_text(run_dir / "plan.md", plan.to_markdown())
        manifest = {
            "request": request,
            "delivery_promise_type": self.config.get("output", {}).get("delivery_promise_type", "generated_motion"),
            "run_id": run_dir.name,
            "run_dir": str(run_dir),
            "plan_json": str(run_dir / "plan.json"),
            "plan_markdown": str(run_dir / "plan.md"),
        }
        usage_calls = planner_usage_calls
        usage_report = write_run_usage(run_dir, usage_calls, self.config)
        manifest["api_usage"] = public_usage_summary(usage_report)
        manifest["api_usage_path"] = str(run_dir / "usage.json")
        ensure_dir(run_dir / "artifacts")
        if not draft_written:
            write_json(
                run_dir / "artifacts" / "planning_lifecycle.json",
                {
                    "phase": "ready",
                    "ready_for_production": True,
                    "message": "核心策划已就绪",
                    "updated_at": time.time(),
                },
            )
        progress.finish(plan)
        self._attach_current_run_artifacts(run_dir, manifest)
        write_json(run_dir / "manifest.json", manifest)
        return manifest


    def _write_planning_snapshot(
        self,
        run_dir: Path,
        plan: StoryPlan,
        *,
        request: str,
        phase: str,
        message: str,
    ) -> None:
        """Atomically expose a usable planning graph before final enrichment returns."""
        write_json(run_dir / "plan.json", plan.to_core_dict())
        write_text(run_dir / "plan.md", plan.to_markdown())
        ensure_dir(run_dir / "artifacts")
        lifecycle = {
            "phase": phase,
            "ready_for_production": phase == "ready",
            "message": message,
            "updated_at": time.time(),
        }
        write_json(run_dir / "artifacts" / "planning_lifecycle.json", lifecycle)
        manifest = {
            "request": request,
            "delivery_promise_type": self.config.get("output", {}).get("delivery_promise_type", "generated_motion"),
            "run_id": run_dir.name,
            "run_dir": str(run_dir),
            "plan_json": str(run_dir / "plan.json"),
            "plan_markdown": str(run_dir / "plan.md"),
            "planning_lifecycle": lifecycle,
        }
        # This callback is immediately followed by plan_only's authoritative
        # final write.  Synchronizing the full production graph here used to
        # cold-scan the same Lustre directories twice (roughly 35-40 seconds
        # per pass on a new run).  Provider usage is likewise attached by the
        # final path; writing an empty interim usage.json only adds another
        # metadata transaction. Keep the editable snapshot lightweight; the
        # final path below materializes every artifact exactly once before the
        # planning job is marked complete.
        write_json(run_dir / "manifest.json", manifest)


    def _prepare_run_dir(self, request: str, run_id: str | None) -> Path:
        output_root = Path(self.config["output"].get("root", "outputs"))
        run_name = run_id or make_run_id(request)
        run_dir = output_root / _safe_filename(run_name)
        overwrite = bool(self.config["output"].get("overwrite", False))
        if run_dir.exists() and not overwrite:
            raise FileExistsError(f"run directory already exists: {run_dir}")
        ensure_dir(run_dir)
        return run_dir


    def _record_api_usage(self, run_dir: Path | None, results: Any) -> None:
        if run_dir is None:
            return
        usage_calls = usage_calls_from_asset_results(results)
        if not usage_calls:
            return
        usage_report = append_run_usage_calls(run_dir, usage_calls, self.config)
        summary = usage_report.get("summary")
        if isinstance(summary, dict):
            print(
                "[usage] "
                f"calls={int(summary.get('call_count') or 0)} "
                f"input={int(summary.get('input_tokens') or 0)} "
                f"output={int(summary.get('output_tokens') or 0)} "
                f"total={int(summary.get('total_tokens') or 0)} "
                f"reasoning={int(summary.get('reasoning_tokens') or 0)} "
                f"image={int(summary.get('image_tokens') or 0)}",
                flush=True,
            )


    def _raise_if_cancelled(self) -> None:
        cancel_check = self.config.get("_cancel_check")
        if callable(cancel_check):
            cancel_check()


    def _attach_current_api_usage(self, run_dir: Path, manifest: dict[str, Any]) -> None:
        usage_calls = read_run_usage_calls(run_dir)
        usage_report = write_run_usage(run_dir, usage_calls, self.config)
        manifest["api_usage"] = public_usage_summary(usage_report)
        manifest["api_usage_path"] = str(run_dir / "usage.json")


    def _attach_current_run_artifacts(self, run_dir: Path, manifest: dict[str, Any]) -> None:
        artifacts = sync_run_artifacts(run_dir, self.config)
        manifest["artifact_paths"] = artifacts.get("paths", {})
        manifest["artifact_checklist"] = artifacts.get("checklist", {})
