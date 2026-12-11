"""Generate a shot storyboard, audio, video, and subtitles."""
from __future__ import annotations

import contextlib
from dataclasses import asdict
from pathlib import Path
from typing import Any
from shortdrama_pipeline.media.dialogue_qa import (
    align_dialogue_cues_to_transcript,
    analyze_audio_dynamics,
    evaluate_dialogue_transcript,
    is_transient_dialogue_qa_error,
    minimum_lra_for_dialogue_cues,
    resolve_native_output_cues,
    transcribe_dialogue_clip,
)
from shortdrama_pipeline.media.dialogue_transcript_review import review_asr_substitutions
from shortdrama_pipeline.media.video_identity_review import VideoContinuityReview
from shortdrama_pipeline.core.io_utils import (
    ensure_dir,
    normalize_extension,
    write_json,
    write_text,
)
from shortdrama_pipeline.core.models import (
    Shot,
    StoryPlan,
    is_nonverbal_insert_shot,
    dialogue_chinese_caption,
)
from shortdrama_pipeline.planning.prompts import (
    annotate_storyboard_reference_requirements,
    append_i2v_reference_binding,
    append_reference_image_binding,
    build_i2v_prompt,
    build_native_dialogue_cues,
    resolve_i2v_shot_duration,
    build_shot_subtitle,
    build_montage_beat_prompt,
    montage_beat_visible_reference_ids,
    build_storyboard_prompt,
    video_reference_subject_ids,
)
from shortdrama_pipeline.production.reference_selector import (
    select_storyboard_references,
    storyboard_requires_previous_reference,
    storyboard_layout_anchor_index,
)
from shortdrama_pipeline.inference.refiner_contract import (
    ltx_refiner_enabled,
    preserve_clean_stage1_master,
)
from shortdrama_pipeline.providers.base import AssetResult
from shortdrama_pipeline.providers.local import (
    burn_subtitle_cues,
    replace_video_audio_with_dialogue,
)
from shortdrama_pipeline.media.tts_utils import narration_tts_metadata
from .dialogue import (
    _character_voice_reference_tts_metadata,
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
    reject_native_clip,
)
from .image_repair import _image_fail_on_exhausted_retries, _is_i2v_input_image_safety_rejection, _safety_safe_image_retry_prompt
from .media_utils import (
    _existing_asset,
    _looks_like_video_file,
    _media_duration_status,
    _safe_filename,
    _tts_voice_for_config,
    minimum_native_output_duration,
)
from .narration_support import (
    _full_video_voiceover_enabled,
    _montage_beat_metadata,
    _narrated_montage_enabled,
    _narration_speaker_and_voice_for_plan,
    _select_montage_beat_reference_records,
    dialogue_tts_metadata,
)
from .references import (
    _bind_speaker_identity_references,
    _previous_storyboard_path,
    _requires_dedicated_speaker_identity_references,
    _select_i2v_reference_records,
    _speaking_subject_bindings,
    _storyboard_metadata,
    _storyboard_reference_records,
    with_storyboard_layout_anchor,
    validate_storyboard_reference_inputs,
)
from .image_reuse import storyboard_image_reusable
from .harness import image_evaluation_enabled, semantic_evaluation_enabled
from .dialogue_candidates import NativeDialogueCandidates
from .clip_continuity import record_dialogue_span, shot_boundary_metadata


class ShotGenerationMixin:
    def _generate_shot_assets(
        self,
        *,
        plan: StoryPlan,
        shot: Shot,
        index: int,
        storyboard_dir: Path,
        audio_dir: Path,
        clips_dir: Path,
        subject_images: dict[str, Path],
        prop_images: dict[str, Path],
        scene_images: dict[str, Path],
        run_dir: Path | None = None,
    ) -> dict[str, Any]:
        self._raise_if_cancelled()
        image_ext = normalize_extension(self.config["image"].get("extension", ".png"), ".png")
        audio_ext = normalize_extension(self.config["tts"].get("extension", ".wav"), ".wav")
        video_ext = normalize_extension(self.config["i2v"].get("extension", ".mp4"), ".mp4")
        shot_name = f"{index:03d}_{_safe_filename(shot.id)}"

        video_reference_pool = _storyboard_reference_records(
            plan, shot, subject_images=subject_images,
            prop_images=prop_images, scene_images=scene_images,
        )
        all_reference_records = annotate_storyboard_reference_requirements(
            plan,
            shot,
            video_reference_pool,
        )
        storyboard_reference_pool = all_reference_records
        reference_records = select_storyboard_references(
            with_storyboard_layout_anchor(
                storyboard_reference_pool, plan=plan, shot=shot, index=index,
                run_dir=run_dir, image_ext=image_ext, config=self.config,
            ) if run_dir is not None else storyboard_reference_pool,
            config=self.config,
            shot_id=shot.id,
            previous_storyboard_path=_previous_storyboard_path(plan, shot, index, storyboard_dir, image_ext),
            allow_previous_storyboard=(
                storyboard_requires_previous_reference(
                    plan,
                    shot,
                    index,
                    config=self.config,
                )
            ),
        )
        reference_records = annotate_storyboard_reference_requirements(plan, shot, reference_records)
        validate_storyboard_reference_inputs(plan, shot, reference_records)
        reference_images = [Path(str(record["path"])) for record in reference_records]

        # Storyboard generation benefits from broad scene/prop context. I2V has a
        # much smaller reference budget, so reserve that budget for the visible
        # characters first and pass explicit bindings to the video provider.
        # Select from the complete asset set so I2V receives each character's
        # canonical front identity instead of whichever pose-specific view the
        # storyboard image model needed for composition.
        from shortdrama_pipeline.planning.reference_budget import video_reference_limit

        max_images = video_reference_limit(self.config)
        i2v_reference_records = []
        if max_images is not None:
            i2v_cfg = self.config["i2v"]
            i2v_reference_records = _select_i2v_reference_records(
                video_reference_pool, shot=shot, max_images=max_images,
                allowed_kinds=i2v_cfg.get("reference_image_kinds"),
            )
            if run_dir is not None:
                i2v_reference_records = _bind_speaker_identity_references(
                    run_dir, plan, shot, video_reference_pool, i2v_reference_records,
                    max_images=max_images,
                    include_optional_references=bool(i2v_cfg.get("include_reference_images", True)),
                )
        i2v_reference_images = [
            Path(str(record["path"])) for record in i2v_reference_records
        ]

        storyboard_path = storyboard_dir / f"{shot_name}{image_ext}"
        storyboard_metadata = _storyboard_metadata(plan, shot, index, reference_records)
        storyboard_reused = self._reuse_existing_assets() and (
            storyboard_image_reusable(
                storyboard_path, run_dir=run_dir, shot_id=shot.id,
                evaluation_enabled=image_evaluation_enabled(self.config),
                allow_quality_warning=not _image_fail_on_exhausted_retries(self.config),
                allow_review_unavailable=not (self.config.get('evaluation') or {}).get('semantic_fail_on_error', False),
                spatial_required=semantic_evaluation_enabled(self.config)
                and bool((shot.visual_directive or {}).get("spatial_state")),
            ) if run_dir is not None else storyboard_path.is_file()
        )
        if storyboard_reused:
            print(f"[reuse] storyboard {shot.id}: {storyboard_path}", flush=True)
            storyboard_result = _existing_asset(
                storyboard_path,
                "image",
                {"kind": "storyboard", "id": shot.id, "name": shot.title},
            )
        else:
            print(f"[generate] storyboard {shot.id}: {storyboard_path}", flush=True)
            storyboard_result = self._generate_image_with_evaluation(
                append_reference_image_binding(build_storyboard_prompt(plan, shot), reference_records),
                storyboard_path,
                aspect_ratio=plan.art_style.aspect_ratio,
                negative_prompt=plan.art_style.negative_prompt,
                reference_images=reference_images,
                metadata=storyboard_metadata,
                run_dir=run_dir,
                event_stage="storyboard",
                event_label=f"storyboard:{shot.id}",
                reference_manifest=reference_records,
                input_conflict_repair=self.storyboard_input_repair_handler(
                    plan, shot, run_dir, index, reference_records) if run_dir else None,
            )
            self._raise_if_cancelled()

        montage_results: list[AssetResult] = []
        montage_keyframes: list[dict[str, Any]] = []
        if _narrated_montage_enabled(self.config):
            beats = list(shot.montage_beats)
            if len(beats) < 2:
                raise ValueError(
                    f"narrated_montage requires at least two montage_beats for {shot.id}"
                )
            primary_beat = beats[0]
            montage_keyframes.append(
                {
                    "path": str(storyboard_result.path),
                    "id": primary_beat.id or "beat_01",
                    "description": primary_beat.description,
                    "emphasis": primary_beat.emphasis,
                    "duration_weight": primary_beat.duration_weight,
                    "motion_style": primary_beat.motion_style,
                    "transition": primary_beat.transition,
                }
            )
            montage_dir = ensure_dir(storyboard_dir / "montage")
            # Keep asset bindings and provider input order identical.  Put the
            # shot anchor last so it preserves identity/lighting without
            # overpowering the beat's deliberately different composition.
            shot_anchor_record = {
                "kind": "shot_anchor",
                "id": shot.id,
                "name": f"{shot.title} first frame",
                "path": str(storyboard_result.path),
                "required": False,
                "context": True,
                "requirement": "continuity_only_do_not_copy_composition",
            }
            for beat_index, beat in enumerate(beats[1:], start=2):
                self._raise_if_cancelled()
                beat_id = beat.id or f"beat_{beat_index:02d}"
                beat_required_ids = set(
                    montage_beat_visible_reference_ids(plan, shot, beat)
                )
                beat_reference_records = _select_montage_beat_reference_records(
                    reference_records,
                    beat_required_ids,
                    shot_anchor_record,
                )
                beat_reference_images = [
                    Path(str(record["path"])) for record in beat_reference_records
                ]
                beat_path = montage_dir / f"{shot_name}_{_safe_filename(beat_id)}{image_ext}"
                beat_metadata = {
                    **_montage_beat_metadata(
                        storyboard_metadata,
                        beat,
                        beat_required_ids,
                    ),
                    "kind": "montage_keyframe",
                    "id": f"{shot.id}:{beat_id}",
                    "shot_id": shot.id,
                    "beat_id": beat_id,
                    "beat_index": beat_index,
                    "beat_description": beat.description,
                    "beat_emphasis": beat.emphasis,
                }
                if self._reuse_existing_assets() and beat_path.exists():
                    print(f"[reuse] montage beat {shot.id}:{beat_id}: {beat_path}", flush=True)
                    beat_result = _existing_asset(beat_path, "image", beat_metadata)
                else:
                    print(f"[generate] montage beat {shot.id}:{beat_id}: {beat_path}", flush=True)
                    beat_result = self._generate_image_with_evaluation(
                        append_reference_image_binding(
                            build_montage_beat_prompt(plan, shot, beat),
                            beat_reference_records,
                        ),
                        beat_path,
                        aspect_ratio=plan.art_style.aspect_ratio,
                        negative_prompt=plan.art_style.negative_prompt,
                        reference_images=beat_reference_images,
                        metadata=beat_metadata,
                        run_dir=run_dir,
                        event_stage="storyboard",
                        event_label=f"storyboard:{shot.id}:{beat_id}",
                        reference_manifest=beat_reference_records,
                    )
                    self._raise_if_cancelled()
                montage_results.append(beat_result)
                montage_keyframes.append(
                    {
                        "path": str(beat_result.path),
                        "id": beat_id,
                        "description": beat.description,
                        "emphasis": beat.emphasis,
                        "duration_weight": beat.duration_weight,
                        "motion_style": beat.motion_style,
                        "transition": beat.transition,
                    }
                )

        audio_results = []
        speech_audio_enabled = _speech_audio_enabled(self.config)
        full_video_voiceover = _full_video_voiceover_enabled(self.config)
        i2v_cfg = self.config.get("i2v") if isinstance(self.config.get("i2v"), dict) else {}
        (
            dialogue_audio_enabled,
            dialogue_override_enabled,
            dialogue_override_cfg,
        ) = _i2v_dialogue_audio_modes(i2v_cfg)
        external_offscreen_dialogue = _i2v_external_offscreen_dialogue_enabled(
            i2v_cfg, plan, shot
        )
        if external_offscreen_dialogue:
            dialogue_override_cfg = _external_offscreen_dialogue_override_config(
                dialogue_override_cfg
            )
        dialogue_audio_enabled = dialogue_audio_enabled or external_offscreen_dialogue
        dialogue_override_enabled = dialogue_override_enabled or external_offscreen_dialogue
        dialogue_cues = (
            build_native_dialogue_cues(plan, shot, config=self.config)
            if bool(i2v_cfg.get("native_dialogue", False))
            else []
        )
        if is_nonverbal_insert_shot(shot):
            # Intentional reaction/evidence inserts keep H3 native sound but
            # do not have a speaker cue or need a dialogue voice reference.
            dialogue_audio_enabled = False
            dialogue_override_enabled = False
        resolved_duration = resolve_i2v_shot_duration(plan, shot, config=self.config)
        if dialogue_audio_enabled:
            language = str(plan.voiceover_language or "zh").strip().lower()
            spoken_lines = [
                line
                for line in shot.dialogues
                if _localized_dialogue_text(line, language).strip()
            ]
            if len(spoken_lines) != len(dialogue_cues) or not spoken_lines:
                raise ValueError(
                    f"I2V dialogue audio for {shot.id} requires one spoken line per cue"
                )
            reference_mode = _i2v_dialogue_reference_mode(i2v_cfg)
            reference_specs = _i2v_audio_reference_specs(
                spoken_lines,
                audio_dir=audio_dir,
                audio_ext=audio_ext,
                language=language,
                i2v_config=i2v_cfg,
                shot_name=shot_name,
                dialogue_override_enabled=dialogue_override_enabled,
                voice_ids=getattr(self.providers.tts, "voice_ids", None),
            )
            for line_index, spec in enumerate(reference_specs, start=1):
                self._raise_if_cancelled()
                line = spec["line"]
                text = str(spec["text"])
                audio_path = Path(spec["path"])
                tts_metadata = {
                    "shot_id": shot.id,
                    "line_index": line_index,
                    "kind": str(spec["kind"]),
                    "delivery": str(spec["delivery"]),
                    "language": language,
                    "reference_mode": reference_mode,
                }
                if reference_mode == "character_voice":
                    tts_metadata.update(
                        _character_voice_reference_tts_metadata(i2v_cfg)
                    )
                if reference_mode != "character_voice":
                    tts_metadata.update(dialogue_tts_metadata(self.config, shot, line))
                reference_lock = (
                    _voice_reference_lock(audio_path)
                    if reference_mode == "character_voice"
                    else contextlib.nullcontext()
                )
                # Several ready shots can request the same canonical speaker
                # sample concurrently.  Check-and-create must be atomic: H3
                # must never receive metadata for two speakers while one
                # shared sample is still being written by another shot.
                with reference_lock:
                    reuse_audio = audio_path.exists() and (
                        reference_mode == "character_voice"
                        or self._reuse_existing_assets()
                    )
                    if reuse_audio:
                        print(
                            f"[reuse] I2V audio reference {shot.id}: {audio_path}",
                            flush=True,
                        )
                        audio_result = _existing_asset(
                            audio_path,
                            "audio",
                            {"text": text, **tts_metadata},
                        )
                    else:
                        print(
                            f"[generate] ElevenLabs voice reference {shot.id}: {audio_path}",
                            flush=True,
                        )
                        voice = _tts_voice_for_config(
                            self.config, _dialogue_voice_description(line, plan)
                        )
                        if reference_mode == "character_voice":
                            audio_result, reference_attempts = (
                                _synthesize_character_voice_reference(
                                    self.providers.tts,
                                    text,
                                    audio_path,
                                    speaker=line.speaker,
                                    voice=voice,
                                    metadata=tts_metadata,
                                    config=self.config,
                                    i2v_config=i2v_cfg,
                                )
                            )
                        else:
                            audio_result = self.providers.tts.synthesize(
                                text,
                                audio_path,
                                speaker=line.speaker,
                                voice=voice,
                                metadata=tts_metadata,
                            )
                            reference_attempts = [audio_result]
                        self._raise_if_cancelled()
                        for reference_attempt in reference_attempts:
                            self._record_api_usage(run_dir, reference_attempt)
                audio_results.append(audio_result)
        elif not speech_audio_enabled or full_video_voiceover:
            audio_results = []
        elif bool(self.config["tts"].get("synthesize_subtitles", False)):
            self._raise_if_cancelled()
            subtitle = build_shot_subtitle(shot)
            speaker, voice = _narration_speaker_and_voice_for_plan(self.config, plan)
            audio_path = audio_dir / f"{shot_name}_subtitle{audio_ext}"
            tts_metadata = {
                "shot_id": shot.id,
                "kind": "subtitle_narration",
                **narration_tts_metadata(plan, shot),
            }
            if self._reuse_existing_assets() and audio_path.exists():
                print(f"[reuse] audio {shot.id}: {audio_path}", flush=True)
                audio_result = _existing_asset(
                    audio_path,
                    "audio",
                    {"text": subtitle, **tts_metadata},
                )
            else:
                print(f"[generate] audio {shot.id}: {audio_path}", flush=True)
                audio_result = self.providers.tts.synthesize(
                    subtitle,
                    audio_path,
                    speaker=speaker,
                    voice=voice,
                    metadata=tts_metadata,
                )
                self._raise_if_cancelled()
                self._record_api_usage(run_dir, audio_result)
            audio_results.append(audio_result)
        else:
            for line_index, line in enumerate(shot.dialogues, start=1):
                self._raise_if_cancelled()
                audio_path = audio_dir / f"{shot_name}_{line_index:02d}{audio_ext}"
                if self._reuse_existing_assets() and audio_path.exists():
                    print(f"[reuse] audio {shot.id}: {audio_path}", flush=True)
                    audio_result = _existing_asset(
                        audio_path,
                        "audio",
                        {"shot_id": shot.id, "line_index": line_index, "text": line.text},
                    )
                else:
                    print(f"[generate] audio {shot.id}: {audio_path}", flush=True)
                    audio_result = self.providers.tts.synthesize(
                        line.text,
                        audio_path,
                        speaker=line.speaker,
                        voice=_tts_voice_for_config(
                            self.config, _dialogue_voice_description(line, plan)
                        ),
                        metadata={"shot_id": shot.id, "line_index": line_index},
                    )
                    self._raise_if_cancelled()
                    self._record_api_usage(run_dir, audio_result)
                audio_results.append(audio_result)

        self._raise_if_cancelled()
        clip_path = clips_dir / f"{shot_name}{video_ext}"
        clip_metadata = {
            **shot_boundary_metadata(plan, shot, index, config=self.config),
            "shot_id": shot.id,
            "shot_title": shot.title,
            "subtitle": build_shot_subtitle(shot),
            "description": shot.description,
            "composition": shot.composition,
            "camera": shot.camera,
            "video_prompt": shot.video_prompt,
            "subject_ids": video_reference_subject_ids(plan, shot),
            "speaking_subject_bindings": _speaking_subject_bindings(plan, shot),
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
            "minimum_output_duration_seconds": minimum_native_output_duration(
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
                    "view": str(record.get("view") or ""),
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
            "strict_speaker_reference_binding": _requires_dedicated_speaker_identity_references(
                plan, shot
            ),
            "strict_visible_reference_binding": True,
        }
        if dialogue_audio_enabled:
            clip_metadata["audio_reference_mode"] = _i2v_dialogue_reference_mode(i2v_cfg)
            clip_metadata["audio_reference_speakers"] = [
                str(spec["speaker"]) for spec in reference_specs
            ]
        if full_video_voiceover:
            clip_metadata["sync_duration_seconds"] = float(shot.duration_seconds)
            clip_metadata["sync_duration_source"] = "full_video_voiceover_timing"
        reuse_existing_clips = bool(i2v_cfg.get("reuse_existing_clips", True))
        reuse_clip = storyboard_reused and reuse_existing_clips and clip_path.exists()
        if reuse_clip and not _looks_like_video_file(clip_path):
            print(f"[regenerate] clip {shot.id}: existing file is not valid video media", flush=True)
            reuse_clip = False
        if reuse_clip and full_video_voiceover:
            duration_ok, actual_duration, expected_duration = _media_duration_status(
                clip_path,
                shot.duration_seconds,
            )
            if not duration_ok:
                print(
                    "[regenerate] clip "
                    f"{shot.id}: existing duration {actual_duration:.3f}s "
                    f"!= full-voiceover sync {expected_duration:.3f}s",
                    flush=True,
                )
                reuse_clip = False
        if (
            reuse_clip
            and not dialogue_override_enabled
            and str(i2v_cfg.get("subtitle_mode") or "").strip().lower() == "burn"
            and bool(shot.dialogues)
            and not clip_path.with_suffix(".ass").is_file()
        ):
            print(
                f"[regenerate] clip {shot.id}: burned-subtitle sidecar is missing",
                flush=True,
            )
            reuse_clip = False
        if reuse_clip:
            print(f"[reuse] clip {shot.id}: {clip_path}", flush=True)
            clip_result = _existing_asset(clip_path, "video", clip_metadata)
        else:
            print(f"[generate] clip {shot.id}: {clip_path}", flush=True)
            from shortdrama_pipeline.core.retry_policy import retry_limit, attempt_limit
            i2v_safety_retries = retry_limit(i2v_cfg.get("safety_retry_attempts"))
            prompt_config = self.config
            if external_offscreen_dialogue:
                prompt_config = {
                    **self.config,
                    "i2v": {
                        **i2v_cfg,
                        "native_dialogue": False,
                        "external_dialogue_postproduction": True,
                    },
                }
            director_prompt = build_i2v_prompt(plan, shot, config=prompt_config)
            if external_offscreen_dialogue:
                director_prompt += (
                    "\nAudio contract: generate physical action sounds and natural room ambience "
                    "only. Generate no human speech, muttering, vocal lead-in, narration, or "
                    "off-screen voice. Every visible character keeps their mouth closed and does "
                    "not lip-sync; exact dialogue will be added in post-production."
                )
            i2v_prompt = append_i2v_reference_binding(
                director_prompt,
                i2v_reference_records,
                config=self.config,
            )
            generation_metadata = dict(clip_metadata)
            if dialogue_override_enabled:
                generation_metadata["subtitle_cues"] = []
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
            write_text(
                clip_path.with_suffix(clip_path.suffix + ".director.prompt.txt"),
                director_prompt,
            )
            qa_cfg = i2v_cfg.get("dialogue_quality_assurance")
            qa_cfg = qa_cfg if isinstance(qa_cfg, dict) else {}
            qa_enabled = bool(qa_cfg.get("enabled", False)) and bool(dialogue_cues)
            defer_native_subtitles = bool(
                (self.providers.i2v.postprocess_native_subtitles or qa_enabled or ltx_refiner_enabled(self.config))
                and not dialogue_override_enabled
                and str(i2v_cfg.get("subtitle_mode") or "").strip().lower() == "burn"
            )
            if defer_native_subtitles:
                generation_metadata["defer_subtitle_burn"] = True
            aligned_dialogue_cues = [dict(cue) for cue in dialogue_cues]
            accepted_audio_dynamics: dict[str, Any] = {}
            qa_retries = retry_limit(qa_cfg.get("max_retries")) if qa_enabled else 0
            content_qa_retries = (
                _dialogue_qa_retry_limit([], qa_cfg) if qa_enabled else 0
            )
            visual_review = VideoContinuityReview(run_dir, storyboard_result.path,
                metadata=generation_metadata, config=self.config)
            generation_attempts = attempt_limit(max(max(i2v_safety_retries, content_qa_retries) + 1,
                                                     visual_review.max_attempts))
            previous_qa_issues: list[str] = []
            dialogue_candidates = NativeDialogueCandidates(run_dir, clip_path, config=i2v_cfg)
            for safety_attempt in range(generation_attempts):
                try:
                    attempt_prompt = _i2v_dialogue_qa_retry_prompt(
                        i2v_prompt,
                        previous_qa_issues,
                    )
                    write_text(
                        clip_path.with_suffix(clip_path.suffix + ".prompt.txt"),
                        attempt_prompt,
                    )
                    generation_metadata["generation_attempt"] = safety_attempt
                    generation_metadata["seed_offset"] = safety_attempt * 100_003
                    generation_metadata["dialogue_qa_retry_issues"] = list(
                        previous_qa_issues
                    )
                    generation_metadata["video_qa_retry"] = visual_review.retry_metadata
                    clip_result = self.providers.i2v.generate(
                        storyboard_result.path,
                        clip_path,
                        prompt=attempt_prompt,
                        duration_seconds=resolved_duration,
                        audio_paths=(
                            []
                            if external_offscreen_dialogue
                            else [result.path for result in audio_results]
                        ),
                        reference_images=i2v_reference_images,
                        metadata=generation_metadata,
                    )
                    dialogue_cues = resolve_native_output_cues(dialogue_cues, clip_result.metadata)
                    aligned_dialogue_cues = [dict(cue) for cue in dialogue_cues]
                    if visual_review.check(clip_result, attempt=safety_attempt + 1, maximum=generation_attempts):
                        clip_path.unlink(missing_ok=True)
                        continue
                    if qa_enabled:
                        try:
                            transcript = transcribe_dialogue_clip(
                                clip_result.path,
                                api_key_env=str(
                                    qa_cfg.get("api_key_env", "ELEVENLABS_API_KEY")
                                ),
                                model_id=str(qa_cfg.get("model_id", "scribe_v1")),
                                timeout_seconds=float(qa_cfg.get("timeout_seconds", 240)),
                                language_code=qa_cfg.get('language_code') or plan.voiceover_language,
                            )
                        except Exception as error:
                            if not is_transient_dialogue_qa_error(error):
                                raise
                            qa_path = clip_path.with_suffix(
                                clip_path.suffix
                                + f".dialogue-qa-{safety_attempt + 1}.json"
                            )
                            write_json(
                                qa_path,
                                {
                                    "status": "unavailable",
                                    "issues": ["dialogue_qa_service_unavailable"],
                                    "accepted_with_warning": True,
                                    "subtitle_timing_fallback": "planned_cues",
                                    "error": str(error)[:1000],
                                },
                            )
                            aligned_dialogue_cues = [
                                dict(cue) for cue in dialogue_cues
                            ]
                            print(
                                f"[dialogue-qa-warning] {shot.id}: service unavailable; "
                                "preserving native dialogue and burning planned subtitles",
                                flush=True,
                            )
                            break
                        preview_cues = align_dialogue_cues_to_transcript(
                            dialogue_cues,
                            transcript,
                            lead_padding_seconds=float(
                                qa_cfg.get("subtitle_lead_padding_seconds", 0.04)
                            ),
                            tail_padding_seconds=float(
                                qa_cfg.get("subtitle_tail_padding_seconds", 0.10)
                            ),
                        )
                        expected_dialogue_lines = [
                            str(cue.get("text") or "") for cue in dialogue_cues
                        ]
                        minimum_lra_lu = minimum_lra_for_dialogue_cues(
                            dialogue_cues,
                            float(qa_cfg.get("minimum_lra_lu", 0.0)),
                        )
                        qa_result = evaluate_dialogue_transcript(
                            expected_dialogue_lines,
                            transcript,
                            audio_dynamics=analyze_audio_dynamics(
                                clip_result.path,
                                config=i2v_cfg,
                                dialogue_cues=preview_cues,
                            ),
                            minimum_lra_lu=minimum_lra_lu,
                        )
                        qa_result = review_asr_substitutions(
                            qa_result, config=self.config, run_dir=run_dir, shot_id=shot.id)
                        qa_path = clip_path.with_suffix(
                            clip_path.suffix + f".dialogue-qa-{safety_attempt + 1}.json"
                        )
                        write_json(qa_path, qa_result)
                        if qa_result["status"] != "pass":
                            severe_flat_retry = _should_retry_severely_flat_dialogue(
                                qa_result,
                                minimum_lra_lu=minimum_lra_lu,
                                config=qa_cfg,
                            )
                            qa_result["minimum_lra_lu"] = minimum_lra_lu
                            qa_result["severe_flat_retry_eligible"] = severe_flat_retry
                            write_json(qa_path, qa_result)
                            dialogue_candidates.record(clip_result, attempt=safety_attempt + 1,
                                qa=qa_result, transcript=transcript, cues=dialogue_cues)
                            soft_retry_limit = max(
                                0,
                                int(
                                    qa_cfg.get(
                                        "max_soft_retries",
                                        min(1, qa_retries),
                                    )
                                ),
                            )
                            if severe_flat_retry:
                                soft_retry_limit = max(soft_retry_limit, 1)
                            if _dialogue_qa_soft_failure_only(qa_result["issues"]):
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
                                if _dialogue_qa_soft_failure_only(qa_result["issues"])
                                else _dialogue_qa_retry_limit(qa_result["issues"], qa_cfg)
                            )
                            if safety_attempt >= retry_limit:
                                selection = dialogue_candidates.restore_best(
                                    clip_result, attempts=safety_attempt + 1,
                                    allow_content_warning=not _dialogue_qa_fail_on_exhausted_retries(qa_cfg))
                                if selection is None:
                                    reject_native_clip(clip_path, qa_path, qa_result,
                                        run_dir=run_dir, shot_id=shot.id, attempts=safety_attempt + 1)
                                qa_result, transcript, dialogue_cues = selection
                            else:
                                clip_path.unlink(missing_ok=True)
                                previous_qa_issues = [
                                    str(issue) for issue in qa_result["issues"]
                                ]
                                print(
                                    f"[dialogue-retry] {shot.id}: "
                                    f"{', '.join(qa_result['issues'])}; "
                                    "strengthening prompt and changing seed",
                                    flush=True,
                                )
                                continue
                        clip_result.metadata['dialogue_qa'] = qa_result
                        aligned_dialogue_cues = align_dialogue_cues_to_transcript(
                            dialogue_cues,
                            transcript,
                            lead_padding_seconds=float(
                                qa_cfg.get("subtitle_lead_padding_seconds", 0.04)
                            ),
                            tail_padding_seconds=float(
                                qa_cfg.get("subtitle_tail_padding_seconds", 0.10)
                            ),
                        )
                        accepted_audio_dynamics = dict(
                            qa_result.get("audio_dynamics")
                            if isinstance(qa_result.get("audio_dynamics"), dict)
                            else {}
                        )
                    break
                except Exception as error:
                    if (
                        safety_attempt >= i2v_safety_retries
                        or not _is_i2v_input_image_safety_rejection(error)
                    ):
                        raise
                    retry_number = safety_attempt + 1
                    print(
                        f"[safety-retry] i2v {shot.id}: regenerating a neutral first frame "
                        f"({retry_number}/{i2v_safety_retries})",
                        flush=True,
                    )
                    safe_storyboard_path = storyboard_dir / (
                        f"{shot_name}__veo_safe_{retry_number:02d}{image_ext}"
                    )
                    safe_prompt = "\n\n".join(
                        [
                            _safety_safe_image_retry_prompt(
                                storyboard_metadata,
                                category="provider_safety",
                            ),
                            (
                                "This image will be used as the first frame of a general-audience "
                                "video. Keep all people fully clothed and all actions non-graphic. "
                                "Do not show injury, threats, weapons, illegal acts, or readable "
                                "private information."
                            ),
                        ]
                    )
                    storyboard_result = self._generate_image_with_evaluation(
                        safe_prompt,
                        safe_storyboard_path,
                        aspect_ratio=plan.art_style.aspect_ratio,
                        negative_prompt=plan.art_style.negative_prompt,
                        reference_images=reference_images if safety_attempt == 0 else [],
                        metadata={
                            **storyboard_metadata,
                            "kind": "storyboard",
                            "i2v_safety_retry": retry_number,
                        },
                        run_dir=run_dir,
                        event_stage="storyboard",
                        event_label=f"storyboard:{shot.id}:i2v_safety_retry",
                        reference_manifest=reference_records if safety_attempt == 0 else [],
                    )
                    i2v_prompt = (
                        f"{append_i2v_reference_binding(build_i2v_prompt(plan, shot, config=self.config), i2v_reference_records, config=self.config)} "
                        "Animate this neutral, general-audience first frame without adding "
                        "violence, injury, threats, weapons, illegal activity, or sensitive text."
                    )
            if ltx_refiner_enabled(self.config):
                preserve_clean_stage1_master(
                    run_dir,
                    clip_result.path,
                    kind="shot",
                )
            if defer_native_subtitles and aligned_dialogue_cues:
                clip_result.path = burn_subtitle_cues(
                    clip_result.path,
                    aligned_dialogue_cues,
                    config=i2v_cfg,
                    audio_dynamics=accepted_audio_dynamics,
                )
                clip_result.metadata["subtitle_cues"] = aligned_dialogue_cues
                clip_result.metadata["subtitle_timing"] = (
                    "asr_word_alignment" if qa_enabled else "planned_cues"
                )
            self._raise_if_cancelled()
            self._record_api_usage(run_dir, clip_result)
        if dialogue_override_enabled:
            voiced_clip_path = clips_dir / f"{shot_name}_elevenlabs{video_ext}"
            override_metadata = {
                **clip_metadata,
                "dialogue_audio": [result.to_dict() for result in audio_results],
            }
            if storyboard_reused and voiced_clip_path.exists():
                print(
                    f"[reuse] ElevenLabs dialogue clip {shot.id}: {voiced_clip_path}",
                    flush=True,
                )
                clip_result = _existing_asset(
                    voiced_clip_path,
                    "video",
                    {
                        **override_metadata,
                        "native_audio_replaced": True,
                        "dialogue_provider": "elevenlabs",
                    },
                )
            else:
                print(
                    f"[replace] I2V native dialogue with ElevenLabs {shot.id}: "
                    f"{voiced_clip_path}",
                    flush=True,
                )
                clip_result = replace_video_audio_with_dialogue(
                    clip_path,
                    [result.path for result in audio_results],
                    dialogue_cues,
                    voiced_clip_path,
                    config=dialogue_override_cfg,
                    metadata=override_metadata,
                )
                rendered_cues = clip_result.metadata.get("dialogue_cues")
                if (
                    str(i2v_config.get("subtitle_mode") or "").strip().lower() == "burn"
                    and isinstance(rendered_cues, list)
                    and rendered_cues
                ):
                    if ltx_refiner_enabled(self.config):
                        preserve_clean_stage1_master(
                            run_dir,
                            clip_result.path,
                            kind="shot",
                        )
                    for cue, line in zip(rendered_cues, spoken_lines):
                        cue["text_zh"] = dialogue_chinese_caption(line)
                        cue["text_en"] = str(getattr(line, "text_en", "") or "").strip()
                    clip_result.path = burn_subtitle_cues(
                        clip_result.path,
                        rendered_cues,
                        config=i2v_config,
                    )
        record_dialogue_span(Path(clip_result.path), clip_result.metadata.get("dialogue_qa") or {})
        return {
            "shot_id": shot.id,
            "title": shot.title,
            "storyboard_image": storyboard_result.to_dict(),
            "montage_images": [result.to_dict() for result in montage_results],
            "audio": [result.to_dict() for result in audio_results],
            "video": clip_result.to_dict(),
        }
