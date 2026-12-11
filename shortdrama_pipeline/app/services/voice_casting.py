"""Reserve character voices and prepare reusable dialogue reference audio."""
from __future__ import annotations

import hashlib
import re
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.core.workflow_errors import RecoverableWorkflowError
from shortdrama_pipeline.planning.voice_casting import VoiceCastingContractError
from shortdrama_pipeline.production.pipeline import ShortDramaPipeline


class VoiceCastingService:
    def __init__(self, application: Any) -> None:
        self.application = application

    def _character_voice_map_path(self, run_dir: Path) -> Path:
        return run_dir / "audio" / "character_voices.json"

    def _apply_character_voice_map(self, run_dir: Path, pipeline: ShortDramaPipeline) -> None:
        app = self.application
        path = app._character_voice_map_path(run_dir)
        if not path.exists():
            return
        with app.CHARACTER_VOICE_MAP_LOCK:
            data = app.read_json(path)
        assignments = data.get("assignments") if isinstance(data, dict) else {}
        provider = getattr(getattr(pipeline, "providers", None), "tts", None)
        voice_ids = getattr(provider, "voice_ids", None)
        created_voice_ids = getattr(provider, "_created_voice_ids", None)
        if not isinstance(assignments, dict) or not isinstance(voice_ids, dict):
            return
        for speaker, record in assignments.items():
            if not isinstance(record, dict):
                continue
            voice_id = str(record.get("voice_id") or "").strip()
            if voice_id:
                voice_ids[str(speaker)] = voice_id
                selection = record.get('library_selection')
                if isinstance(selection, dict) and hasattr(provider, '_library_selections'):
                    provider._library_selections[str(speaker)] = selection
                # A voice created during the separately resumable reference-assets
                # stage belongs to this run. Adopt it in the final generation
                # provider so normal cleanup removes it after delivery instead of
                # leaking one saved voice per character/project.
                if bool(record.get("temporary_voice")) and isinstance(created_voice_ids, set):
                    created_voice_ids.add(voice_id)

    def _record_character_voice_assignment(self, run_dir: Path, audio_result: Any) -> None:
        app = self.application
        metadata = (
            audio_result.metadata
            if isinstance(getattr(audio_result, "metadata", None), dict)
            else {}
        )
        speaker = str(metadata.get("speaker") or "").strip()
        voice_id = str(metadata.get("voice_id") or "").strip()
        if not speaker or not voice_id:
            return
        path = app._character_voice_map_path(run_dir)
        with app.CHARACTER_VOICE_MAP_LOCK:
            data = app.read_json(path) if path.exists() else {}
            if not isinstance(data, dict):
                data = {}
            assignments = data.setdefault("assignments", {})
            if not isinstance(assignments, dict):
                assignments = {}
                data["assignments"] = assignments
            existing = assignments.get(speaker)
            if isinstance(existing, dict):
                existing_voice_id = str(existing.get("voice_id") or "").strip()
                if existing_voice_id and existing_voice_id != voice_id:
                    raise RuntimeError(
                        f"character voice changed within run for {speaker}: "
                    f"{existing_voice_id} -> {voice_id}"
                    )
            assignments[speaker] = {
                "voice_id": voice_id,
                "voice": str(metadata.get("voice") or "").strip(),
                "model_id": str(metadata.get("model_id") or "").strip(),
                "language_code": str(metadata.get("language_code") or "").strip(),
                "temporary_voice": bool(
                    isinstance(existing, dict) and existing.get("temporary_voice")
                ),
                **({'library_selection': metadata.get('library_selection') or existing.get('library_selection')}
                   if metadata.get('library_selection') or
                   (isinstance(existing, dict) and existing.get('library_selection')) else {}),
            }
            app.write_json(path, data)

    def _character_voice_reservation_lock(self, run_dir: Path, speaker: str) -> threading.Lock:
        app = self.application
        key = (str(run_dir.resolve()), str(speaker).strip())
        with app.CHARACTER_VOICE_MAP_LOCK:
            return app.CHARACTER_VOICE_RESERVATION_LOCKS.setdefault(key, threading.Lock())

    def _character_voice_is_cached(self,
        run_dir: Path,
        pipeline: ShortDramaPipeline,
        *,
        speaker: str,
        voice: str,
        config: dict[str, Any] | None = None,
        language: str = "zh",
        allow_local_reference: bool = True,
    ) -> bool:
        app = self.application
        shared = ((config or {}).get("i2v", {}).get("series_voice_references") or {}).get(speaker)
        if allow_local_reference and shared and shared.get("language") == language:
            return app._character_voice_reference_file_valid(Path(shared["path"]))
        provider = getattr(getattr(pipeline, "providers", None), "tts", None)
        voice_ids = getattr(provider, "voice_ids", None)
        if not isinstance(voice_ids, dict):
            return False
        with app.CHARACTER_VOICE_MAP_LOCK:
            path = app._character_voice_map_path(run_dir)
            data = app.read_json(path) if path.exists() else {}
            assignments = data.get("assignments") if isinstance(data, dict) else {}
            existing = assignments.get(speaker) if isinstance(assignments, dict) else None
            if isinstance(existing, dict):
                existing_voice = str(existing.get("voice") or "").strip()
                existing_voice_id = str(existing.get("voice_id") or "").strip()
                if existing_voice == str(voice or "").strip() and existing_voice_id:
                    if not app._character_voice_assignment_usable(
                        run_dir, provider, existing, speaker=speaker, voice=voice,
                        config=config, language=language, allow_local_reference=allow_local_reference,
                    ):
                        return False
                    voice_ids[speaker] = existing_voice_id
                    return True
            return not isinstance(existing, dict) and bool(
                str(voice_ids.get(speaker) or "").strip()
            )

    def _character_voice_assignment_usable(self,
        run_dir: Path, provider: Any, assignment: dict[str, Any], *, speaker: str,
        voice: str, config: dict[str, Any] | None, language: str,
        allow_local_reference: bool,
    ) -> bool:
        """A deleted temporary voice can still own its exact local H3 sample.

    This does not make that remote ID synthesizable. Missing/damaged samples,
    changed casting and catalogued voices with contradictory casting still go
    through normal reservation/Voice Design.
    """
        app = self.application
        voice_id = str(assignment.get("voice_id") or "").strip()
        if not voice_id or str(assignment.get("voice") or "").strip() != str(voice or "").strip():
            return False
        validator = getattr(provider, "_voice_id_matches_casting", None)
        casting_matches = not callable(validator) or bool(validator(voice_id, voice))
        catalog = getattr(provider, "_fetch_character_voices", None)
        if not assignment.get("temporary_voice") or not callable(catalog):
            return casting_matches
        # A live (including newly designed) voice must satisfy the existing
        # age/gender validator. The local exception is only for removed temp IDs.
        if any(isinstance(item, dict) and str(item.get("voice_id") or "").strip() == voice_id for item in catalog()):
            return casting_matches
        if not allow_local_reference or not isinstance(config, dict):
            return False
        i2v_cfg = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
        if app._i2v_dialogue_reference_mode(i2v_cfg) != "character_voice":
            return False
        from shortdrama_pipeline.core.models import DialogueLine

        specs = app._i2v_audio_reference_specs(
            [DialogueLine(speaker=speaker, text="", voice=voice)], audio_dir=run_dir / "audio",
            audio_ext=app._audio_extension(config), language=language, i2v_config=i2v_cfg,
            shot_name="", dialogue_override_enabled=False, voice_ids={speaker: voice_id},
        )
        return app._character_voice_reference_file_valid(Path(specs[0]["path"]))

    def _character_voice_reference_file_valid(self, path: Path) -> bool:
        """Bounded local decode only; never synthesize or judge the voice."""
        from shortdrama_pipeline.media.dialogue_qa import _voice_signature

        try:
            if not path.is_file() or path.stat().st_size <= 0:
                return False
            # Existing bounded decoder, cached by path/size/mtime. No ASR, model
            # judge, network synthesis, or audio modification is performed here.
            _voice_signature(path, config={"decode_timeout_seconds": 10})
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            return False
        return True

    def _reserve_character_voice(self,
        run_dir: Path,
        pipeline: ShortDramaPipeline,
        *,
        speaker: str,
        voice: str,
        language: str,
        resolved_voice_id: str = "",
        allow_design: bool = True,
        config: dict[str, Any] | None = None,
        allow_local_reference: bool = True,
    ) -> bool:
        """Resolve one stable voice ID without serializing the later TTS request."""
        app = self.application
        shared = ((config or {}).get("i2v", {}).get("series_voice_references") or {}).get(speaker)
        if allow_local_reference and shared and shared.get("language") == language:
            return app._character_voice_reference_file_valid(Path(shared["path"]))
        provider = getattr(getattr(pipeline, "providers", None), "tts", None)
        voice_ids = getattr(provider, "voice_ids", None)
        resolver = getattr(provider, "_voice_id_for", None)
        speaker = str(speaker or "").strip()
        if not speaker or not isinstance(voice_ids, dict) or not callable(resolver):
            return False
        requested_voice = str(voice or "").strip()
        with app._character_voice_reservation_lock(run_dir, speaker):
            with app.CHARACTER_VOICE_MAP_LOCK:
                path = app._character_voice_map_path(run_dir)
                data = app.read_json(path) if path.exists() else {}
                if not isinstance(data, dict):
                    data = {}
                assignments = data.setdefault("assignments", {})
                if not isinstance(assignments, dict):
                    assignments = {}
                    data["assignments"] = assignments
                existing = assignments.get(speaker)
                existing_voice = (
                    str(existing.get("voice") or "").strip()
                    if isinstance(existing, dict)
                    else ""
                )
                existing_voice_id = (
                    str(existing.get("voice_id") or "").strip()
                    if isinstance(existing, dict)
                    else ""
                )
                existing_casting_matches = not isinstance(existing, dict) or app._character_voice_assignment_usable(
                    run_dir, provider, existing, speaker=speaker, voice=requested_voice,
                    config=config, language=language, allow_local_reference=allow_local_reference,
                )
                if (
                    existing_voice == requested_voice
                    and existing_voice_id
                    and existing_casting_matches
                ):
                    voice_ids[speaker] = existing_voice_id
                    return True
                if isinstance(existing, dict) and (
                    existing_voice != requested_voice or not existing_casting_matches
                ):
                    # A changed casting brief (especially gender/age) invalidates
                    # both the voice ID and its canonical sample waveform. The
                    # same applies to legacy fallback IDs whose catalog metadata
                    # contradicts the unchanged age/gender casting.
                    assignments.pop(speaker, None)
                    invalidate = getattr(provider, "_invalidate_character_voice_assignment", None)
                    if callable(invalidate):
                        invalidate(speaker, existing_voice_id)
                    elif voice_ids.get(speaker) == existing_voice_id:
                        voice_ids.pop(speaker, None)
                    # Submitted H3 requests own these exact paths until they
                    # finish. Never move/unlink their inputs during recasting.
                    # New waveforms are namespaced by the resolved voice ID, so
                    # retaining the previous files cannot reuse a stale voice.
                    app.write_json(path, data)
                elif str(voice_ids.get(speaker) or "").strip():
                    return True

            # Network-backed Voice Design deliberately runs outside the global map
            # lock. The per-speaker lock still prevents duplicate designs.
            voice_id = str(resolved_voice_id or "").strip()
            if not voice_id:
                resolver_kwargs = {"language_code": str(language or "")}
                if not allow_design:
                    resolver_kwargs["_allow_design"] = False
                voice_id = str(
                    resolver(speaker, requested_voice, **resolver_kwargs) or ""
                ).strip()
            if not voice_id:
                return False

            with app.CHARACTER_VOICE_MAP_LOCK:
                data = app.read_json(path) if path.exists() else {}
                if not isinstance(data, dict):
                    data = {}
                assignments = data.setdefault("assignments", {})
                if not isinstance(assignments, dict):
                    assignments = {}
                    data["assignments"] = assignments
                current = assignments.get(speaker)
                current_id = (
                    str(current.get("voice_id") or "").strip()
                    if isinstance(current, dict)
                    else ""
                )
                if current_id and current_id != voice_id:
                    raise RuntimeError(
                        f"character voice changed within run for {speaker}: "
                    f"{current_id} -> {voice_id}"
                    )
                voice_ids[speaker] = current_id or voice_id
                assignments[speaker] = {
                    "voice_id": current_id or voice_id,
                    "voice": requested_voice,
                    "model_id": str(getattr(provider, "model_id", "") or "").strip(),
                    "language_code": str(language or "").strip(),
                    "temporary_voice": bool(
                        (current_id or voice_id)
                        in (getattr(provider, "_created_voice_ids", set()) or set())
                    ),
                    **({'library_selection': provider._library_selections[speaker]}
                       if speaker in getattr(provider, '_library_selections', {}) else {}),
                }
                app.write_json(path, data)
            return True

    def _reference_voice_casting_inputs(
        self, run_dir: Path, plan: StoryPlan,
    ) -> list[tuple[Any, Path, str]]:
        """Resolve the existing image-casting scope without making model calls."""
        app = self.application
        inputs: list[tuple[Any, Path, str]] = []
        for subject in plan.subjects:
            visual = subject.visual_spec if isinstance(subject.visual_spec, dict) else {}
            raw_gender = re.sub(
                r"[\s_-]+", "", str(visual.get("gender") or "").strip()
            ).casefold()
            if raw_gender not in {"", "未指定", "未知", "unspecified", "unknown"}:
                continue
            references: list[Path] = []
            for raw_path in subject.reference_images:
                path = Path(str(raw_path)).expanduser()
                if not path.is_absolute():
                    root_path = (app.ROOT / path).resolve()
                    path = root_path if root_path.exists() else (run_dir / path).resolve()
                if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                    references.append(path)
            if not references:
                continue
            image_path = references[0]
            stat = image_path.stat()
            fingerprint = hashlib.sha1(
                f"{image_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8")
            ).hexdigest()
            inputs.append((subject, image_path, fingerprint))
        return inputs

    def _apply_reference_image_voice_casting(self,
        run_dir: Path,
        plan: StoryPlan,
        pipeline: ShortDramaPipeline,
        config: dict[str, Any],
        *,
        job_id: str = "",
    ) -> dict[str, Any]:
        """Use attached character images when text casting is intentionally unknown.

        This records broad voice presentation and apparent age without changing
        the character's identity or visual metadata.
        """
        app = self.application
        planner = getattr(getattr(pipeline, "providers", None), "planner", None)
        analyzer = getattr(planner, "analyze_reference_voice_casting", None)
        if not callable(analyzer):
            return {"analyzed": 0, "applied": 0, "subjects": {}}

        cache_path = run_dir / "artifacts" / "reference_voice_casting.json"
        cached = app.read_json(cache_path) if cache_path.exists() else {}
        cache_version = int(cached.get("schema_version") or 0) if isinstance(cached, dict) else 0
        cached_subjects = cached.get("subjects") if isinstance(cached, dict) else {}
        if not isinstance(cached_subjects, dict):
            cached_subjects = {}
        records: dict[str, Any] = dict(cached_subjects)
        pending: list[tuple[Any, Path, str]] = []

        for subject, image_path, fingerprint in self._reference_voice_casting_inputs(run_dir, plan):
            record = records.get(subject.id)
            if (
                cache_version >= 2
                and isinstance(record, dict)
                and record.get("fingerprint") == fingerprint
            ):
                result = record
            else:
                pending.append((subject, image_path, fingerprint))
                continue
            profile = subject.voice_profile if isinstance(subject.voice_profile, dict) else {}
            profile["reference_casting"] = {
                key: result.get(key)
                for key in ("gender", "age", "confidence", "reason", "model")
                if result.get(key) not in (None, "")
            }
            subject.voice_profile = profile

        if pending:
            planner_cfg = config.get("planner") if isinstance(config.get("planner"), dict) else {}
            analysis_options = {
                **planner_cfg,
                "_run_dir": str(run_dir),
                "_usage_config": config,
                "_append_usage": True,
            }
            workers = min(4, len(pending))
            with ThreadPoolExecutor(
                max_workers=max(1, workers),
                thread_name_prefix="reference-voice-casting",
            ) as executor:
                futures = {
                    executor.submit(
                        analyzer,
                        image_path,
                        subject_name=subject.name or subject.id,
                        options=analysis_options,
                    ): (subject, image_path, fingerprint)
                    for subject, image_path, fingerprint in pending
                }
                for future in as_completed(futures):
                    subject, image_path, fingerprint = futures[future]
                    try:
                        result = future.result()
                    except Exception as error:
                        result = {
                            "gender": "unknown",
                            "age": "unknown",
                            "confidence": 0.0,
                            "error": f"{type(error).__name__}: {error}",
                        }
                    result = {
                        **result,
                        "fingerprint": fingerprint,
                        "reference_image": str(image_path),
                    }
                    records[subject.id] = result
                    profile = subject.voice_profile if isinstance(subject.voice_profile, dict) else {}
                    profile["reference_casting"] = {
                        key: result.get(key)
                        for key in ("gender", "age", "confidence", "reason", "model")
                        if result.get(key) not in (None, "")
                    }
                    subject.voice_profile = profile

        app.write_json(cache_path, {"schema_version": 2, "subjects": records})
        applied = sum(
            1
            for subject in plan.subjects
            if isinstance(subject.voice_profile, dict)
            and isinstance(subject.voice_profile.get("reference_casting"), dict)
            and str(subject.voice_profile["reference_casting"].get("gender") or "")
            in {"male", "female", "gender-neutral"}
            and float(subject.voice_profile["reference_casting"].get("confidence") or 0.0) >= 0.6
        )
        if records:
            app._append_job_event(
                job_id,
                "reference_voice_casting_complete",
                f"参考图音色匹配完成：{applied}/{len(records)}",
                stage="voice",
                metadata={"analyzed": len(records), "applied": applied},
            )
        return {"analyzed": len(records), "applied": applied, "subjects": records}

    def _character_voice_requests(
        self, plan: StoryPlan, config: dict[str, Any], *, deferred: set[str] | None = None,
    ) -> dict[str, str]:
        app = self.application
        language = str(plan.voiceover_language or 'zh').strip().lower()
        speakers: dict[str, str] = {}
        for shot in plan.shots:
            for line in shot.dialogues:
                if not app._localized_dialogue_text(line, language).strip():
                    continue
                speaker = str(line.speaker or '').strip()
                if speaker and speaker not in speakers and (deferred is None or speaker not in deferred):
                    try:
                        speakers[speaker] = app._tts_voice_for_config(
                            config, app._dialogue_voice_description(line, plan))
                    except VoiceCastingContractError:
                        if deferred is None:
                            raise
                        # Production enrichment has not authored a valid voice
                        # profile yet. Preflight must not validate it prematurely.
                        deferred.add(speaker)
        return speakers

    def _preflight_character_voice_service(
        self, run_dir: Path, plan: StoryPlan, pipeline: ShortDramaPipeline,
        config: dict[str, Any], *, job_id: str = '',
        force: bool = False,
    ) -> dict[str, Any]:
        app = self.application
        if app._i2v_dialogue_reference_mode(config.get('i2v') or {}) != 'character_voice':
            return {'status': 'not_required'}
        provider = getattr(getattr(pipeline, 'providers', None), 'tts', None)
        check = getattr(provider, 'preflight_voice_design', None)
        if not callable(check):
            return {'status': 'not_supported'}
        deferred: set[str] = set()
        speakers = self._character_voice_requests(plan, config, deferred=deferred)
        language = str(plan.voiceover_language or 'zh').strip().lower()
        if getattr(provider, "auto_design_character_voices", False):
            voice_ids = provider.voice_ids
            for subject in plan.subjects:
                # age_en is an authored casting field, not character or dialogue prose.
                age = str(subject.visual_spec.get("age_en") or subject.voice_profile.get("age_en") or "").strip()
                match = re.fullmatch(r"(\d{1,3})(?:[–—-](\d{1,3}))?(?: (?:year|years) old)?\.?", age, flags=re.I)
                if not match or max(int(value) for value in match.groups() if value is not None) >= 18:
                    continue
                for speaker in dict.fromkeys((subject.id, subject.name)):
                    if speaker not in speakers and speaker not in deferred:
                        continue
                    voice = speakers.get(speaker, "")
                    if voice_ids.get(speaker) or voice_ids.get(voice) or app._character_voice_is_cached(
                        run_dir, pipeline, speaker=speaker, voice=voice, config=config, language=language,
                    ):
                        continue
                    raise RecoverableWorkflowError(
                        f"角色 {subject.name} 缺少已授权的儿童音色。请绑定可用的角色音频参考，"
                        "或在 tts.voice_ids 中指定该角色获准使用的音色。",
                        code="audio.minor_voice_reference_required",
                        details={"provider": "elevenlabs", "speaker": speaker, "age_en": age},
                    )
        planner = getattr(getattr(pipeline, 'providers', None), 'planner', None)
        if speakers and callable(getattr(planner, 'analyze_reference_voice_casting', None)):
            # An attached image can still change the voice brief. Do not reject
            # that speaker using a provisional brief or run vision in preflight.
            deferred.update(key for subject, _, _ in self._reference_voice_casting_inputs(run_dir, plan)
                            for key in (subject.id, subject.name) if key in speakers)
        pinned = (config.get('i2v') or {}).get('series_voice_references') or {}
        pending = {
            speaker: voice for speaker, voice in speakers.items()
            if speaker not in deferred and ((force and speaker not in pinned) or not app._character_voice_is_cached(
                run_dir, pipeline, speaker=speaker, voice=voice, config=config, language=language))
        }
        result = check(pending)
        if deferred:
            result = {**result, 'deferred_speakers': sorted(deferred)}
            if result['status'] == 'not_required':
                result['status'] = 'deferred_casting'
        message = ('角色选角尚未完成，音色额度检查延后至音色准备前'
                   if result['status'] == 'deferred_casting' else '已检查角色音色服务额度')
        if result['status'] == 'exhausted_library_fallback':
            message = '定制音色创建额度已耗尽，将从现有音色库选择最接近的音色继续'
        app._append_job_event(job_id, 'dependency_preflight', message, stage='voice', metadata=result)
        return result

    def _prepare_character_voice_assignments(self,
        run_dir: Path,
        plan: StoryPlan,
        pipeline: ShortDramaPipeline,
        config: dict[str, Any],
        *,
        job_id: str = "",
    ) -> int:
        """Lock stable speaker IDs early while reference images render in parallel."""
        app = self.application
        i2v_cfg = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
        if app._i2v_dialogue_reference_mode(i2v_cfg) != "character_voice":
            return 0
        app._apply_reference_image_voice_casting(
            run_dir,
            plan,
            pipeline,
            config,
            job_id=job_id,
        )
        language = str(plan.voiceover_language or "zh").strip().lower()
        speakers = self._character_voice_requests(plan, config)
        if not speakers:
            return 0
        # The early check may defer provisional casting. Check final briefs
        # here, before Voice Design, without changing the enrichment schedule.
        self._preflight_character_voice_service(run_dir, plan, pipeline, config, job_id=job_id)
        app._append_job_event(
            job_id,
            "parallel_started",
            "角色音色开始与参考素材并行预选",
            stage="voice",
            metadata={"speaker_count": len(speakers)},
        )
        provider = getattr(getattr(pipeline, "providers", None), "tts", None)
        if provider is not None and hasattr(provider, "voice_design_seed_salt"):
            # Keep one voice stable inside a run, while preventing the fixed
            # project-wide seed from producing near-identical casts in every drama.
            provider.voice_design_seed_salt = run_dir.name
        # Resolve through the same policy used by synthesis and reservations.
        # Calling the low-level designer here bypasses explicit assignments and
        # its quota-to-library fallback in the frontend's parallel path.
        resolve_voice = getattr(provider, "_voice_id_for", None)
        can_parallel_design = bool(
            callable(resolve_voice)
            and getattr(provider, "auto_design_character_voices", False)
        )
        speaker_items = list(speakers.items())
        prepared = 0
        if can_parallel_design:
            cached = {
                speaker: app._character_voice_is_cached(
                    run_dir,
                    pipeline,
                    speaker=speaker,
                    voice=voice,
                    config=config,
                    language=language,
                )
                for speaker, voice in speaker_items
            }
            pending_designs = [
                (speaker, voice)
                for speaker, voice in speaker_items
                if not cached[speaker]
            ]
            parallel_cfg = config.get("parallel") if isinstance(config.get("parallel"), dict) else {}
            try:
                configured_workers = int(parallel_cfg.get("character_voice_workers") or 4)
            except (TypeError, ValueError):
                configured_workers = 4
            workers = max(1, min(len(pending_designs) or 1, configured_workers, 4))
            designed_ids: dict[str, str] = {}
            if pending_designs:
                with ThreadPoolExecutor(
                    max_workers=workers,
                    thread_name_prefix="character-voice-design",
                ) as executor:
                    futures = {
                        executor.submit(
                            resolve_voice,
                            speaker,
                            voice,
                            language_code=language,
                        ): speaker
                        for speaker, voice in pending_designs
                    }
                    for future in as_completed(futures):
                        designed_ids[futures[future]] = str(future.result() or "").strip()
            # Persist the already resolved IDs in story order. Resolution owns
            # design and fallback policy; committing must not design again.
            for speaker, voice in speaker_items:
                if cached[speaker]:
                    prepared += 1
                    continue
                prepared += bool(
                    app._reserve_character_voice(
                        run_dir,
                        pipeline,
                        speaker=speaker,
                        voice=voice,
                        language=language,
                        resolved_voice_id=designed_ids.get(speaker, ""),
                        allow_design=False,
                        config=config,
                    )
                )
            app._append_job_event(
                job_id,
                "voice_design_parallel_complete",
                f"角色音色并行设计完成：workers={workers}",
                stage="voice",
                metadata={"speaker_count": len(speaker_items), "workers": workers},
            )
        else:
            prepared = sum(
                bool(
                    app._reserve_character_voice(
                        run_dir,
                        pipeline,
                        speaker=speaker,
                        voice=voice,
                        language=language,
                        config=config,
                    )
                )
                for speaker, voice in speaker_items
            )
        app._append_job_event(
            job_id,
            "parallel_complete",
            "角色音色预选完成",
            stage="voice",
            metadata={"speaker_count": prepared},
        )
        return prepared

    def _prefetch_character_dialogue_audio_for_shot(self,
        run_dir: Path,
        plan: StoryPlan,
        pipeline: ShortDramaPipeline,
        config: dict[str, Any],
        shot: Any,
        index: int,
        *,
        job_id: str = "",
    ) -> dict[str, Any]:
        """Generate the same character-voice references consumed by clip rendering."""
        app = self.application
        i2v_cfg = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
        external_offscreen = app._i2v_external_offscreen_dialogue_enabled(i2v_cfg, plan, shot)
        dialogue_enabled, override_enabled, override_cfg = app._i2v_dialogue_audio_modes(i2v_cfg)
        if external_offscreen:
            override_cfg = app._external_offscreen_dialogue_override_config(override_cfg)
        dialogue_enabled = dialogue_enabled or external_offscreen
        override_enabled = override_enabled or external_offscreen
        if not dialogue_enabled or app._i2v_dialogue_reference_mode(i2v_cfg) != "character_voice":
            return {"generated": 0, "usage_calls": []}

        language = str(plan.voiceover_language or "zh").strip().lower()
        dialogue_cues = (
            app.build_native_dialogue_cues(plan, shot, config=config)
            if bool(i2v_cfg.get("native_dialogue", False))
            else []
        )
        spoken_lines = [
            line
            for line in shot.dialogues
            if app._localized_dialogue_text(line, language).strip()
        ]
        if len(spoken_lines) != len(dialogue_cues) or not spoken_lines:
            return {"generated": 0, "usage_calls": []}

        specs = app._i2v_audio_reference_specs(
            spoken_lines,
            audio_dir=run_dir / "audio",
            audio_ext=app._audio_extension(config),
            language=language,
            i2v_config=i2v_cfg,
            shot_name=f"{index:03d}_{app._safe_filename(shot.id)}",
            dialogue_override_enabled=override_enabled,
            voice_ids=getattr(pipeline.providers.tts, "voice_ids", None),
        )
        generated_paths: list[Path] = []
        started_references: list[dict[str, str]] = []
        usage_calls: list[dict[str, Any]] = []
        try:
            for line_index, spec in enumerate(specs, start=1):
                app._raise_if_config_cancelled(config)
                output_path = Path(spec["path"])
                line = spec["line"]
                voice = app._tts_voice_for_config(
                    config, app._dialogue_voice_description(line, plan)
                )
                if not app._reserve_character_voice(
                    run_dir,
                    pipeline,
                    speaker=line.speaker,
                    voice=voice,
                    language=language,
                    config=config,
                ):
                    return {"generated": 0, "usage_calls": []}
                spec = app._i2v_audio_reference_specs(
                    [line], audio_dir=run_dir / "audio", audio_ext=app._audio_extension(config),
                    language=language, i2v_config=i2v_cfg,
                    shot_name=f"{index:03d}_{app._safe_filename(shot.id)}",
                    dialogue_override_enabled=override_enabled,
                    voice_ids=getattr(pipeline.providers.tts, "voice_ids", None),
                )[0]
                output_path = Path(spec["path"])
                # Every Shot for a character resolves to the same canonical path.
                # Serialize only this small TTS/QA section so parallel prefetch does
                # not issue duplicate requests or inspect a partially written MP3.
                with app._character_voice_reservation_lock(run_dir, line.speaker):
                    if app._character_voice_reference_file_valid(output_path):
                        continue
                    metadata = {
                        "shot_id": shot.id,
                        "line_index": line_index,
                        "kind": str(spec["kind"]),
                        "delivery": str(spec["delivery"]),
                        "language": language,
                        "reference_mode": "character_voice",
                        **app._character_voice_reference_tts_metadata(i2v_cfg),
                    }
                    # Track before the provider call: a failed HTTP/download operation
                    # may still leave a partial file which the normal path must not reuse.
                    generated_paths.append(output_path)
                    subject_id = next((subject.id for subject in plan.subjects
                                       if line.speaker in (subject.id, subject.name)), "")
                    event_meta = {"id": subject_id, "shot_id": shot.id}
                    if subject_id and not override_enabled:
                        started_references.append(event_meta)
                        app._append_job_event(job_id, "item_started", "正在生成角色参考音频",
                                              stage="voice", metadata=event_meta)
                    audio_result, reference_attempts = (
                        app._synthesize_character_voice_reference(
                            pipeline.providers.tts,
                            str(spec["text"]),
                            output_path,
                            speaker=line.speaker,
                            voice=voice,
                            metadata=metadata,
                            config=config,
                            i2v_config=i2v_cfg,
                        )
                    )
                    app._record_character_voice_assignment(run_dir, audio_result)
                    for reference_attempt in reference_attempts:
                        usage_calls.extend(
                            app.usage_calls_from_asset_results(reference_attempt)
                        )
            for event_meta in started_references:
                app._append_job_event(job_id, "item_complete", "角色参考音频已就绪",
                                      stage="voice", metadata=event_meta)
            return {"generated": len(generated_paths), "usage_calls": usage_calls}
        except Exception as error:
            # Speculative work must never poison the unchanged authoritative path.
            for output_path in generated_paths:
                output_path.unlink(missing_ok=True)
            for event_meta in started_references:
                app._append_job_event(job_id, "item_deferred", "角色参考音频将在生成片段时准备",
                                      stage="voice", metadata=event_meta)
            return {
                "generated": 0,
                "usage_calls": [],
                "error": f"{type(error).__name__}: {error}",
            }
