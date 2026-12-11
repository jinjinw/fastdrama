from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import threading
import uuid
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from shortdrama_pipeline.production.harness import evaluate_cover_title_text, evaluate_intro_native_captions
from shortdrama_pipeline.planning.cover_title import cover_title_source_presentation
from shortdrama_pipeline.core.io_utils import ensure_dir, read_json, write_json
from shortdrama_pipeline.core.retry_policy import attempt_limit
from shortdrama_pipeline.core.workflow_errors import IntroQualityError
from shortdrama_pipeline.inference.runtime import ensure_h3_worker_pool
from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.media.activity_timing import (
    intro_activity, mark_intro_activity_reused, record_intro_activity,
)
from shortdrama_pipeline.planning.prompts import (
    _static_cover_action_contract,
    append_reference_image_binding,
    build_cover_prompt,
    cover_visual_action_contract,
    cover_visual_support_contract,
    cover_prop_designs,
)
from shortdrama_pipeline.providers.base import AssetResult, I2VProvider, ImageProvider, TTSProvider
from shortdrama_pipeline.providers.local import (
    FFmpegVideoJoiner,
    FlashbackIntroVideoProvider,
    _ffmpeg_env,
    _ffmpeg_executable,
    _ffmpeg_atempo_chain,
    _has_audio_stream,
    _probe_duration,
    _probe_video_duration,
    _run_command,
    _run_command_batch,
    _srun_config,
    _balanced_bilingual_text_parts,
    _balanced_latin_text_parts_by_ratios,
    burn_subtitle_cues,
)
from shortdrama_pipeline.inference.refiner_contract import (
    ltx_refiner_applies_to_intro,
    preserve_clean_stage1_master,
    require_clean_stage1_master,
    run_ltx_refiner,
)
from shortdrama_pipeline.core.usage import append_run_usage_calls


_INTRO_POSTPROCESS_VERSION = 5
_CLEAN_INTRO_VIDEO_KINDS = frozenset({'intro_beat_video', 'intro_beat_video_candidate', 'intro_cold_open'})


def intro_enabled(config: dict[str, Any]) -> bool:
    intro_cfg = config.get("intro")
    if not isinstance(intro_cfg, dict):
        return False
    return bool(intro_cfg.get("enabled", False))


def intro_audio_enabled(config: dict[str, Any], *, default: bool) -> bool:
    intro_cfg = config.get("intro")
    if not isinstance(intro_cfg, dict):
        return default
    if "narration_audio_enabled" not in intro_cfg:
        return default
    return bool(intro_cfg.get("narration_audio_enabled"))


def preflight_intro_audio(
    run_dir: Path,
    plan: StoryPlan,
    config: dict[str, Any],
    tts_provider: TTSProvider,
    *,
    voice: str = "",
    force: bool = False,
) -> None:
    check = getattr(tts_provider, "preflight_narrator", None)
    if not callable(check):
        return
    extension = _extension(config.get("tts", {}).get("extension", ".mp3"), ".mp3")
    if not force and (run_dir / "audio" / f"000_intro{extension}").is_file():
        return
    speaker, voice_name = _intro_voice(plan, config, voice)
    check(speaker, voice_name)


def _intro_voice(plan: StoryPlan, config: dict[str, Any], voice: str) -> tuple[str, str]:
    intro_cfg = _intro_config(config)
    speaker = str(intro_cfg.get("speaker") or ("Narrator" if _intro_language(plan, config) == "en" else "旁白"))
    return speaker, str(intro_cfg.get("voice") or voice)


def _intro_asset_metadata_path(path: Path) -> Path:
    return Path(str(path) + ".metadata.json")


def _saved_intro_asset(path: Path) -> dict[str, Any]:
    metadata_path = _intro_asset_metadata_path(path)
    if not metadata_path.is_file():
        return {}
    try:
        payload = read_json(metadata_path)
    except (OSError, ValueError, TypeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _check_intro_cancelled(config: dict[str, Any]) -> None:
    check = config.get("_cancel_check")
    if callable(check):
        check()


def _intro_mode_family(mode: str) -> str:
    mode = str(mode or "flashback").strip().lower()
    if mode in {"dynamic_sequence_i2v", "animated_intro_i2v", "multi_beat_i2v"}:
        return "dynamic_sequence_i2v"
    if mode in {"cinematic_i2v", "dynamic_i2v", "cold_open_i2v"}:
        return "cinematic_i2v"
    return mode


def _intro_matches_requested_mode(asset: dict[str, Any], intro_cfg: dict[str, Any]) -> bool:
    requested = _intro_mode_family(intro_cfg.get("mode"))
    if requested not in {"dynamic_sequence_i2v", "cinematic_i2v"}:
        return True
    metadata = asset.get("metadata") or {}
    # Playable static fallback files are not valid dynamic-intro cache entries.
    # Missing provenance is also insufficient to reuse a legacy file here.
    return (isinstance(metadata, dict)
            and _intro_mode_family(metadata.get("intro_mode")) == requested
            and not metadata.get("fallback_reason")
            and "flashback_intro" not in str(asset.get("provider") or ""))


def _cover_title_emphasis_from_report(run_dir: Path, cover_title: str) -> str:
    report_path = run_dir / "reports" / "cover_title_polish.json"
    if not report_path.is_file():
        return ""
    try:
        report = read_json(report_path)
    except (OSError, ValueError, TypeError):
        return ""
    if not isinstance(report, dict):
        return ""
    if str(report.get("cover_title") or "").strip() != str(cover_title or "").strip():
        return ""
    emphasis = str(report.get("emphasis") or "").strip()
    compact = re.sub(r"\s+", "", emphasis)
    if emphasis not in cover_title or not 2 <= len(compact) <= 6:
        return ""
    return emphasis


def _cover_title_lines_from_report(run_dir: Path, cover_title: str) -> list[str]:
    report_path = run_dir / "reports" / "cover_title_polish.json"
    if not report_path.is_file():
        return []
    try:
        report = read_json(report_path)
    except (OSError, ValueError, TypeError):
        return []
    if not isinstance(report, dict):
        return []
    if str(report.get("cover_title") or "").strip() != str(cover_title or "").strip():
        return []
    raw_lines = report.get("lines")
    if not isinstance(raw_lines, list) or not 1 <= len(raw_lines) <= 2:
        return []
    lines = [str(line or "") for line in raw_lines]
    if any(not line for line in lines) or "".join(lines) != cover_title:
        return []
    return lines


def build_intro_assets(
    run_dir: Path,
    plan: StoryPlan,
    *,
    config: dict[str, Any],
    image_provider: ImageProvider,
    tts_provider: TTSProvider,
    i2v_provider: I2VProvider | None = None,
    voice: str = "",
    force: bool = False,
    force_audio: bool = False,
    reuse_audio_when_forcing_visuals: bool = False,
    reuse_unchanged_intro_beats_when_forcing_visuals: bool = False,
    include_audio: bool = True,
    prefetched_audio_future: Any = None,
    prefetched_keyframe_futures: dict[str, Any] | None = None,
) -> dict[str, AssetResult]:
    if not intro_enabled(config):
        return {}
    intro_cfg = _intro_config(config)
    image_ext = _extension(config.get("image", {}).get("extension", ".png"), ".png")
    audio_ext = _extension(config.get("tts", {}).get("extension", ".mp3"), ".mp3")
    video_ext = _extension(config.get("i2v", {}).get("extension", ".mp4"), ".mp4")

    audio = None
    if include_audio and prefetched_audio_future is not None and not force_audio:
        # Narration depends only on the plan and may have started before any
        # storyboard existed. Keep cover generation concurrent with the wait.
        with ThreadPoolExecutor(max_workers=1) as executor:
            cover_future = executor.submit(
                build_cover_image,
                run_dir,
                plan,
                image_provider=image_provider,
                config=config,
                image_ext=image_ext,
                force=force,
            )
            audio = prefetched_audio_future.result()
            cover = cover_future.result()
    elif include_audio:
        # These are independent network calls. Their slower branch should set
        # wall time instead of charging image and TTS latency serially.
        with ThreadPoolExecutor(max_workers=2) as executor:
            cover_future = executor.submit(
                build_cover_image,
                run_dir,
                plan,
                image_provider=image_provider,
                config=config,
                image_ext=image_ext,
                force=force,
            )
            audio_future = executor.submit(
                build_intro_audio,
                run_dir,
                plan,
                tts_provider=tts_provider,
                config=config,
                audio_ext=audio_ext,
                voice=voice,
                force=(force_audio or force) and not (
                    force and reuse_audio_when_forcing_visuals and not force_audio
                ),
            )
            cover = cover_future.result()
            audio = audio_future.result()
    else:
        cover = build_cover_image(
            run_dir,
            plan,
            image_provider=image_provider,
            config=config,
            image_ext=image_ext,
            force=force,
        )
    mode = str(intro_cfg.get("mode") or "flashback").strip().lower()
    clip_config = config
    cover_qa = cover.metadata.get("cover_text_qa") or {}
    if (
        isinstance(cover_qa, dict)
        and cover_qa.get("subtitle_alignment") in (2, 8)
        and intro_cfg.get("title_subtitle_alignment") not in (2, 8)
    ):
        clip_config = {
            **config,
            "intro": {**intro_cfg, "title_subtitle_alignment": cover_qa["subtitle_alignment"]},
        }
    clip_force = force
    if force_audio and not force:
        # Narration is independent of the generated imagery. Recompose the
        # intro while preserving its keyframes and raw I2V beat videos.
        expected_clip = run_dir / "intro" / f"000_intro{video_ext}"
        expected_clip.unlink(missing_ok=True)
        expected_clip.with_suffix(".ass").unlink(missing_ok=True)
        expected_clip.with_name(
            f"{expected_clip.stem}.subtitle_tmp{expected_clip.suffix}"
        ).unlink(missing_ok=True)
    clean_master: Path | None = None
    refine_intro = ltx_refiner_applies_to_intro(config) and not (plan.intro.beats_edited and not plan.intro.beats)
    if refine_intro:
        clip_config = copy.deepcopy(clip_config)
        clip_config.setdefault("intro", {})["subtitle_mode"] = "none"
        expected_clip = run_dir / "intro" / f"000_intro{video_ext}"
        try:
            clean_master = require_clean_stage1_master(run_dir, expected_clip)
        except RuntimeError:
            # Existing legacy intros may already contain burned pixels. Rebuild once
            # so the refiner never receives an unverifiable source.
            clip_force = True
    clip = build_intro_clip(
        run_dir,
        plan,
        config=clip_config,
        cover_path=cover.path,
        audio_path=audio.path if audio is not None else None,
        image_ext=image_ext,
        video_ext=video_ext,
        i2v_provider=i2v_provider,
        image_provider=image_provider,
        prefetched_keyframe_futures=prefetched_keyframe_futures,
        force=clip_force,
        force_title_only=(
            clip_force and reuse_unchanged_intro_beats_when_forcing_visuals
        ),
    )
    if refine_intro:
        if clean_master is None or force:
            prompt_path = clip.path.with_suffix(clip.path.suffix + ".prompt.txt")
            prompt_path.write_text(
                "detailed_description:\n"
                "Refine this complete animated short-drama introduction while preserving "
                "its shot order, transitions, character identities, timing, "
                "camera motion, and native sound exactly. Improve only spatial detail and "
                "animation stability. The input is a text-free Stage-1 master. Do not add "
                "text, speech, subtitles, titles, cuts, or "
                "characters.\n",
                encoding="utf-8",
            )
            clean_master = preserve_clean_stage1_master(
                run_dir,
                clip.path,
                kind="intro",
            )
        run_ltx_refiner(
            run_dir,
            config,
            force=force,
            sources=[clip.path],
            kind="intro",
        )
        clip = _finalize_refined_intro(
            AssetResult(
                path=clip.path,
                provider=f"{clip.provider}+ltx_refiner",
                kind=clip.kind,
                metadata={**clip.metadata, "stage1_master": str(clean_master)},
            ),
            audio_path=audio.path if audio is not None else None,
            config=config,
        )
        clip = _burn_intro_subtitles(
            AssetResult(
                path=clip.path,
                provider=clip.provider,
                kind=clip.kind,
                metadata={
                    **clip.metadata,
                    "stage1_master": str(clean_master),
                    "ltx_refined": True,
                    "subtitle_already_burned": False,
                },
            ),
            plan,
            config,
        )
    _check_intro_cancelled(config)
    assets = {"cover_image": cover, "intro_clip": clip}
    if audio is not None:
        assets["intro_audio"] = audio
    for asset in assets.values():
        write_json(
            _intro_asset_metadata_path(asset.path),
            asset.to_dict(),
        )
    return assets


@record_intro_activity("cover_image")
def build_cover_image(
    run_dir: Path,
    plan: StoryPlan,
    *,
    image_provider: ImageProvider,
    config: dict[str, Any],
    image_ext: str,
    force: bool = False,
) -> AssetResult:
    intro_cfg = _intro_config(config)
    output_path = run_dir / "cover" / f"cover{image_ext}"
    if output_path.is_file():
        accepted = _saved_intro_asset(output_path)
        if accepted.get("provider") == "user_upload":
            # Rebuilding an intro is not permission to redraw its user-selected
            # cover. An explicit whole-project reset removes this file first.
            mark_intro_activity_reused()
            return AssetResult(
                path=output_path,
                provider="user_upload",
                kind="cover_image",
                metadata={**(accepted.get("metadata") or {}), "reused": True, "user_accepted": True},
            )
    current_cover_title = str(plan.intro.cover_title or plan.title or "").strip()
    report_title_emphasis = _cover_title_emphasis_from_report(
        run_dir,
        current_cover_title,
    )
    report_title_lines = _cover_title_lines_from_report(
        run_dir,
        current_cover_title,
    )
    title_emphasis = report_title_emphasis
    title_lines = report_title_lines
    if not title_emphasis or not title_lines:
        fallback_lines, fallback_emphasis = cover_title_source_presentation(
            current_cover_title
        )
        if not title_emphasis:
            title_emphasis = fallback_emphasis
        if not title_lines:
            title_lines = fallback_lines
    cover_action_contract = cover_visual_action_contract(plan)
    cover_support_contract = cover_visual_support_contract(plan)
    if output_path.exists() and not force:
        saved = _saved_intro_asset(output_path)
        saved_metadata = (
            saved.get("metadata") if isinstance(saved.get("metadata"), dict) else {}
        )
        saved_qa = (
            saved_metadata.get("cover_text_qa")
            if isinstance(saved_metadata.get("cover_text_qa"), dict)
            else {}
        )
        # Older cover metadata did not always persist ``cover_title``.  A
        # missing value is not evidence that an image still contains the
        # current title: recover it from the passed QA when possible, and
        # otherwise invalidate the legacy image once.
        saved_title = str(
            saved_metadata.get("cover_title")
            or saved_qa.get("expected_title")
            or saved_qa.get("visible_title")
            or ""
        ).strip()
        title_matches = (
            bool(saved_title)
            and saved_title == current_cover_title
            and (
                not report_title_emphasis
                or str(saved_metadata.get("title_emphasis") or "").strip()
                == report_title_emphasis
            )
            and (
                not report_title_lines
                or saved_metadata.get("title_lines") == report_title_lines
            )
        )
        from shortdrama_pipeline.production.image_review import (
            is_llm_review, accept_unreviewed_image, raise_review_unavailable,
        )
        from shortdrama_pipeline.production.harness import evaluate_image_asset
        dynamic_review = is_llm_review(saved_qa)
        action_verdict_missing = bool(cover_action_contract) and (
            saved_qa.get("action_match") is not True
        )
        support_verdict_missing = bool(cover_support_contract) and (
            saved_qa.get("supporting_fact_visible") is not True
        )
        visual_verdict_missing = any(
            saved_qa.get(field) is not True
            for field in (
                "title_visual_impact",
                "visual_hierarchy_clear",
                "critical_visuals_unobscured",
            )
        )
        if dynamic_review:
            action_verdict_missing = saved_qa.get('expected_action') != cover_action_contract
            support_verdict_missing = saved_qa.get('expected_supporting_fact') != cover_support_contract
            visual_verdict_missing = False
        saved_warning_accepted = False
        if saved_qa.get('acceptance') in {'review_unavailable_warning', 'quality_warning'}:
            saved_warning_accepted = accept_unreviewed_image(saved_qa, config=config,
                locally_usable=evaluate_image_asset(output_path, kind='cover', config=config).get('status') == 'pass')
        reviewed_existing_cover = False
        if title_matches and (
            (saved_qa.get("status") != "pass" and not saved_warning_accepted)
            or action_verdict_missing
            or support_verdict_missing
            or visual_verdict_missing
        ):
            reviewed_existing_cover = True
            saved_qa, saved_usage = evaluate_cover_title_text(
                output_path,
                expected_title=current_cover_title,
                expected_action=cover_action_contract,
                expected_supporting_fact=cover_support_contract,
                expected_emphasis=title_emphasis,
                expected_lines=title_lines,
                config=config,
                metadata=saved_metadata,
                reference_images=[Path(path) for path in saved_metadata.get('reference_images') or []],
                reference_manifest=saved_metadata.get('reference_records') or [],
            )
            if saved_usage:
                saved_calls = saved_usage if isinstance(saved_usage, list) else [saved_usage]
                append_run_usage_calls(
                    run_dir,
                    [call for call in saved_calls if isinstance(call, dict)],
                    config,
                )
            if saved_qa.get('status') == 'unverified':
                saved_warning_accepted = accept_unreviewed_image(saved_qa, config=config,
                    locally_usable=evaluate_image_asset(output_path, kind='cover', config=config).get('status') == 'pass')
                if not saved_warning_accepted:
                    raise_review_unavailable(saved_qa, kind='cover', identity='cover', image_attempts=0)
            write_json(
                output_path.parent / "cover_text_qa.json",
                {
                    "expected_title": current_cover_title,
                    "status": saved_qa.get("status"),
                    "acceptance": saved_qa.get("acceptance"),
                    "attempt_count": 1,
                    "reused_cover_checked": True,
                    "attempts": [{**saved_qa, "attempt": 1, "path": str(output_path)}],
                },
            )
        if title_matches and (saved_qa.get('status') not in {'fail', 'unverified'} or saved_warning_accepted):
            if not reviewed_existing_cover:
                mark_intro_activity_reused()
            return AssetResult(
                path=output_path,
                provider=str(saved.get("provider") or "existing"),
                kind="cover_image",
                metadata={
                    **saved_metadata,
                    "title": plan.title,
                    "cover_title": current_cover_title,
                    "request": plan.request,
                    "cover_text_qa": saved_qa,
                    **({'image_acceptance': saved_qa['acceptance'], 'image_review_status': 'unverified'}
                       if saved_warning_accepted else {}),
                    "reused": True,
                },
            )
        # A changed title or a verified text mismatch invalidates the existing
        # cover even when the caller did not request a broad regeneration.
        force = True

    ensure_dir(output_path.parent)
    if force:
        output_path.unlink(missing_ok=True)
        # Remove the obsolete text-free intermediate produced by older runs.
        output_path.with_name(f"cover_art{image_ext}").unlink(missing_ok=True)
    storyboard_references = _storyboard_keyframes(
        run_dir,
        plan,
        image_ext=image_ext,
        max_keyframes=_positive_int(
            intro_cfg.get("cover_storyboard_reference_count", intro_cfg.get("cover_reference_count")),
            default=3,
        ),
    )
    max_cover_subjects = _positive_int(
        intro_cfg.get("cover_subject_reference_count"), default=2
    )
    max_cover_references = _positive_int(
        intro_cfg.get("cover_max_reference_count"), default=5
    )
    qwen_cover = (
        str(getattr(image_provider, "provider_name", ""))
        == "local_qwen_image_2_1"
    )
    select_cover_references = _cover_qwen_reference_records if qwen_cover else _cover_reference_records
    reference_records = select_cover_references(
        run_dir, plan, storyboard_references=storyboard_references,
        image_ext=image_ext, max_subjects=max_cover_subjects,
        max_references=max_cover_references,
    )
    references = [Path(str(record["path"])) for record in reference_records]
    cover_subject_ids: list[str] = []
    for record in reference_records:
        for value in record.get("subject_ids") or []:
            subject_id = str(value or "").strip()
            if subject_id and subject_id not in cover_subject_ids:
                cover_subject_ids.append(subject_id)
        if str(record.get("kind") or "") == "subject":
            subject_id = str(record.get("id") or "").split(":", 1)[-1].strip()
            if subject_id and subject_id not in cover_subject_ids:
                cover_subject_ids.append(subject_id)
    if not cover_subject_ids:
        # A planning-only or partially resumed run may not have materialized
        # subject reference files yet.  Keep the prompt cast aligned with the
        # selected cover action instead of falling back to the first two cast
        # records, which can materialize a person mentioned only in a phone,
        # recording, photograph, or document.
        cover_subject_ids = [
            subject.id for subject in _rank_cover_subjects(plan)[:2]
        ]
    prompt = append_reference_image_binding(
        build_cover_prompt(
            plan,
            subject_ids=cover_subject_ids,
            title_emphasis=title_emphasis,
            title_lines=title_lines,
        ),
        reference_records,
    )
    if qwen_cover and reference_records and str(reference_records[0].get("kind") or "") == "storyboard":
        prompt = "\n".join(
            [
                "Qwen 封面重绘规则：以 {{Image 1}} 为唯一基础剧情画面，在同一时刻重新组织成封面构图。",
                "基础画面中的每个人物只能保留一次；不得因标题、动作描述或其它身份参考图再新增同一角色的身体、头像、背景人物、倒影或插图。",
                prompt,
            ]
        )
    aspect_ratio = str(intro_cfg.get("aspect_ratio") or plan.art_style.aspect_ratio or "4:3")
    metadata = {
        "kind": "cover",
        "authored_image_prompt": plan.intro.cover_image_prompt,
        "_run_dir": str(run_dir),
        "id": "cover",
        "name": plan.title,
        "title": plan.title,
        "cover_title": plan.intro.cover_title or plan.title,
        "title_emphasis": title_emphasis,
        "title_lines": title_lines,
        "hook": plan.intro.hook,
        "cover_action_contract": cover_action_contract,
        "cover_support_contract": cover_support_contract,
        "request": plan.request,
        "reference_images": [str(path) for path in references],
        "reference_ids": [str(record.get("id") or "") for record in reference_records],
        "reference_records": reference_records,
        "subjects": cover_subject_ids,
        "generation_contract": {
            "identity_anchors": {
                f"subject:{subject.id}": {"name": subject.name or subject.id}
                for subject in plan.subjects
                if subject.id in cover_subject_ids
            }
        },
    }
    from shortdrama_pipeline.production.image_review import (
        prepare_image_review, cover_review_metadata, story_review_context, accept_unreviewed_image,
    )
    from shortdrama_pipeline.production.harness import _semantic_reference_records, evaluate_image_asset
    from shortdrama_pipeline.core.workflow_errors import ImageReviewInputConflictError
    metadata['_image_review_context'] = story_review_context(plan)
    metadata['_image_review_local'] = {'available_prop_designs_not_required_presence': cover_prop_designs(plan)}
    metadata = cover_review_metadata(metadata, title=current_cover_title, action=cover_action_contract,
        supporting_fact=cover_support_contract, emphasis=title_emphasis, lines=title_lines)
    review_plan, review_usage = prepare_image_review(prompt=prompt, kind='cover', metadata=metadata,
        config=config, references=_semantic_reference_records(references, reference_records, metadata=metadata, kind='cover'),
        run_dir=run_dir)
    if review_usage:
        append_run_usage_calls(run_dir, review_usage, config)
    if review_plan is not None:
        metadata['_llm_review_plan'] = review_plan
        if review_plan['status'] == 'input_conflict':
            raise ImageReviewInputConflictError(review_plan['reason'])
    try:
        result = image_provider.generate(
            prompt,
            output_path,
            aspect_ratio=aspect_ratio,
            negative_prompt=_cover_negative_prompt(),
            reference_images=references,
            metadata=metadata,
        )
    except CancelledError:
        raise
    except Exception as error:
        _check_intro_cancelled(config)
        if not bool(intro_cfg.get("cover_fallback_enabled", True)):
            raise RuntimeError(
                "cover image generation failed and storyboard fallback is disabled"
            ) from error
        print(f"[intro] cover generation failed; falling back to storyboard cover: {error}", flush=True)
        result = _fallback_cover_image(
            output_path,
            references=storyboard_references,
            plan=plan,
            metadata=metadata,
            error=error,
        )

    evaluation_cfg = (
        config.get("evaluation")
        if isinstance(config.get("evaluation"), dict)
        else {}
    )
    cover_text_qa_attempts: list[dict[str, Any]] = []
    cover_title = current_cover_title

    def check_cover_text(attempt: int) -> dict[str, Any]:
        qa, usage = evaluate_cover_title_text(
            output_path,
            expected_title=cover_title,
            expected_action=cover_action_contract,
            expected_supporting_fact=cover_support_contract,
            expected_emphasis=title_emphasis,
            expected_lines=title_lines,
            config=config,
            metadata=metadata,
            reference_images=references,
            reference_manifest=reference_records,
        )
        recorded = {**qa, "attempt": attempt, "path": str(output_path)}
        cover_text_qa_attempts.append(recorded)
        if usage:
            calls = usage if isinstance(usage, list) else [usage]
            append_run_usage_calls(
                run_dir,
                [call for call in calls if isinstance(call, dict)],
                config,
            )
        return recorded

    cover_text_qa = check_cover_text(1)
    from shortdrama_pipeline.core.retry_policy import retry_limit as bounded_retries
    retry_limit = bounded_retries(evaluation_cfg.get(
        "cover_text_qa_retry_attempts", evaluation_cfg.get("image_retry_attempts")))
    for retry_index in range(1, retry_limit + 1):
        if cover_text_qa.get("status") != "fail" or cover_text_qa.get('decision') == 'input_conflict':
            break
        repair = str(cover_text_qa.get("repair_instruction") or "").strip()
        retry_prompt = repair or prompt
        backup_path = output_path.with_name(
            f"cover_text_qa_attempt_{retry_index:02d}{output_path.suffix}"
        )
        if output_path.is_file():
            shutil.copy2(output_path, backup_path)
        try:
            result = image_provider.generate(
                retry_prompt,
                output_path,
                aspect_ratio=aspect_ratio,
                negative_prompt=_cover_negative_prompt(),
                reference_images=[backup_path],
                metadata={
                    **metadata,
                    "local_edit_base_path": str(backup_path),
                    "_image_retry_evaluation": cover_text_qa,
                    "cover_text_qa_retry": retry_index,
                    "previous_visible_title": str(
                        cover_text_qa.get("visible_title") or ""
                    ),
                },
            )
        except CancelledError:
            raise
        except Exception as error:
            _check_intro_cancelled(config)
            if backup_path.is_file():
                shutil.copy2(backup_path, output_path)
            cover_text_qa["retry_error"] = f"{type(error).__name__}: {error}"
            cover_text_qa.setdefault("warnings", []).append(
                "cover_text_qa_retry_generation_failed"
            )
            break
        cover_text_qa = check_cover_text(retry_index + 1)

    continue_unreviewed = False
    if cover_text_qa.get('status') == 'unverified':
        local_check = evaluate_image_asset(output_path, kind='cover', config=config)
        continue_unreviewed = accept_unreviewed_image(
            cover_text_qa, config=config, locally_usable=local_check.get('status') == 'pass')
    write_json(
        output_path.parent / "cover_text_qa.json",
        {
            "expected_title": cover_title,
            "expected_emphasis": title_emphasis,
            "expected_lines": title_lines,
            "status": cover_text_qa.get("status"),
            "acceptance": cover_text_qa.get("acceptance"),
            "attempt_count": len(cover_text_qa_attempts),
            "attempts": cover_text_qa_attempts,
        },
    )
    if cover_text_qa.get('status') in {'fail', 'unverified'} and not continue_unreviewed:
        from shortdrama_pipeline.core.workflow_errors import ImageQualityError, ImageReviewUnavailableError
        if cover_text_qa['status'] == 'unverified':
            from shortdrama_pipeline.production.image_review import raise_review_unavailable
            raise_review_unavailable(cover_text_qa, kind='cover', identity='cover',
                                     image_attempts=len(cover_text_qa_attempts))
            raise ImageReviewUnavailableError('cover', 'no_valid_cover_verdict',
                diagnostic_path=str(output_path.parent / 'cover_text_qa.json'))
        if cover_text_qa.get('decision') == 'input_conflict':
            raise ImageReviewInputConflictError(cover_text_qa.get('reason') or '')
        raise ImageQualityError('封面经有限修改后仍未通过LLM验收，已停止。', metadata,
                               {'semantic': cover_text_qa, 'attempt': len(cover_text_qa_attempts)})
    return AssetResult(
        path=Path(result.path),
        provider=result.provider,
        kind="cover_image",
        metadata={
            **result.metadata,
            "title": plan.title,
            "cover_title": plan.intro.cover_title or plan.title,
            "hook": plan.intro.hook,
            "request": plan.request,
            "title_rendering": "image_model",
            "cover_text_qa": cover_text_qa,
            **({'image_acceptance': cover_text_qa['acceptance'], 'image_review_status': 'unverified'}
               if continue_unreviewed else {}),
        },
    )


def _fallback_cover_image(
    output_path: Path,
    *,
    references: list[Path],
    plan: StoryPlan,
    metadata: dict[str, Any],
    error: Exception,
) -> AssetResult:
    ensure_dir(output_path.parent)
    source = next((path for path in references if path.exists()), None)
    if source is not None:
        try:
            from PIL import Image

            with Image.open(source) as image:
                image.convert("RGB").save(output_path)
        except Exception:
            shutil.copy2(source, output_path)
    else:
        from PIL import Image

        image = Image.new("RGB", (1440, 1080), color=(20, 20, 24))
        image.save(output_path)
    return AssetResult(
        path=output_path,
        provider="storyboard_cover_fallback",
        kind="cover_image",
        metadata={
            **metadata,
            "title": plan.title,
            "cover_title": plan.intro.cover_title or plan.title,
            "hook": plan.intro.hook,
            "fallback_reason": f"{type(error).__name__}: {error}",
            "fallback_source": str(source or ""),
        },
    )


@record_intro_activity("narration")
def build_intro_audio(
    run_dir: Path,
    plan: StoryPlan,
    *,
    tts_provider: TTSProvider,
    config: dict[str, Any],
    audio_ext: str,
    voice: str = "",
    force: bool = False,
) -> AssetResult:
    intro_cfg = _intro_config(config)
    output_path = run_dir / "audio" / f"000_intro{audio_ext}"
    alignment_path = run_dir / "audio" / "000_intro_alignment.json"
    narration = intro_narration_text(plan, config)
    if output_path.exists() and not force:
        saved = _saved_intro_asset(output_path)
        saved_metadata = saved.get("metadata") if isinstance(saved.get("metadata"), dict) else {}
        provider_name = str(
            saved.get("provider")
            or getattr(tts_provider, "provider_name", "")
            or "existing"
        )
        mark_intro_activity_reused()
        return AssetResult(
            path=output_path,
            provider=provider_name,
            kind="intro_audio",
            metadata={
                **saved_metadata,
                "text": narration,
                "title": plan.title,
                "request": plan.request,
                "alignment_path": str(alignment_path) if alignment_path.exists() else "",
                "voice_id": str(
                    saved_metadata.get("voice_id")
                    or getattr(tts_provider, "default_voice_id", "")
                    or ""
                ),
                "model_id": str(
                    saved_metadata.get("model_id")
                    or getattr(tts_provider, "model_id", "")
                    or ""
                ),
                "language_code": _intro_language(plan, config),
                "reused": True,
            },
        )

    ensure_dir(output_path.parent)
    alignment_path.unlink(missing_ok=True)
    speaker, voice_name = _intro_voice(plan, config, voice)
    language = _intro_language(plan, config)
    metadata = {
        "kind": "intro_narration",
        "shot_id": "intro",
        "title": plan.title,
        "request": plan.request,
        "text": narration,
        "language_code": language,
        "skip_text_prefix": True,
        # Delivery tags are useful for dialogue, but on a cold TTS start they
        # can be rendered as a breath, throat-clear, or other non-speech cue.
        # Intro narration is clean speech by default; projects that explicitly
        # want performative tags can opt back in.
        "skip_audio_tags": not bool(intro_cfg.get("narration_audio_tags_enabled", False)),
        "narration_style": {
            "speed": max(0.7, min(1.2, float(intro_cfg.get("voice_speed", 1.0) or 1.0))),
        },
        "narration_delivery": [
            "storyteller",
            "clear",
            "dramatic",
        ],
    }
    timestamp_synthesizer = getattr(tts_provider, "synthesize_with_timestamps", None)
    if callable(timestamp_synthesizer):
        result, alignment_payload = timestamp_synthesizer(
            narration,
            output_path,
            speaker=speaker,
            voice=voice_name,
            metadata=metadata,
        )
        alignment_path.write_text(
            json.dumps(alignment_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    else:
        result = tts_provider.synthesize(
            narration,
            output_path,
            speaker=speaker,
            voice=voice_name,
            metadata=metadata,
        )
    return AssetResult(
        path=result.path,
        provider=result.provider,
        kind="intro_audio",
        metadata={
            **result.metadata,
            "text": narration,
            "title": plan.title,
            "request": plan.request,
            "alignment_path": str(alignment_path) if alignment_path.exists() else "",
        },
    )


def build_intro_clip(
    run_dir: Path,
    plan: StoryPlan,
    *,
    config: dict[str, Any],
    cover_path: Path,
    audio_path: Path | None,
    image_ext: str,
    video_ext: str,
    i2v_provider: I2VProvider | None = None,
    image_provider: ImageProvider | None = None,
    prefetched_keyframe_futures: dict[str, Any] | None = None,
    force: bool = False,
    force_title_only: bool = False,
) -> AssetResult:
    _check_intro_cancelled(config)
    intro_cfg = _intro_config(config)
    output_path = run_dir / "intro" / f"000_intro{video_ext}"
    if force:
        output_path.unlink(missing_ok=True)
        output_path.with_suffix(".ass").unlink(missing_ok=True)
        output_path.with_name(f"{output_path.stem}.subtitle_tmp{output_path.suffix}").unlink(
            missing_ok=True
        )
    if output_path.exists() and not force and not _valid_intro_video(output_path):
        print(
            f"[intro] existing intro has no valid video stream; regenerating: {output_path}",
            flush=True,
        )
        output_path.unlink(missing_ok=True)
        output_path.with_suffix(".ass").unlink(missing_ok=True)
    saved_intro = _saved_intro_asset(output_path)
    mode_matches = _intro_matches_requested_mode(saved_intro, intro_cfg)
    beat_revision = _edited_intro_revision(plan)
    if beat_revision:
        mode_matches = mode_matches and (saved_intro.get("metadata") or {}).get("edited_beat_revision") == beat_revision
    if (_intro_mode_family(intro_cfg.get('mode')) == 'dynamic_sequence_i2v'
            and any(beat.subject_ids for beat in plan.intro.beats)):
        mode_matches = mode_matches and (saved_intro.get('metadata') or {}).get('intro_contract_version') == 1
    if output_path.exists() and not force and not mode_matches:
        print("[intro] cached intro does not match requested dynamic mode; rebuilding", flush=True)
        force = True
    postprocess_matches = (
        _intro_mode_family(intro_cfg.get("mode")) not in {'dynamic_sequence_i2v', 'cinematic_i2v'}
        or (saved_intro.get("metadata") or {}).get("intro_postprocess_version")
        == _INTRO_POSTPROCESS_VERSION
    )
    if output_path.exists() and not force and mode_matches and not postprocess_matches:
        # Recheck cached H3 outputs before rebuilding delivery; approved raw
        # media can be reused, but old final files cannot bypass new QA.
        print("[intro] rechecking cached animation and rebuilding intro delivery", flush=True)
    if output_path.exists() and not force and mode_matches and postprocess_matches:
        expected_duration = _positive_float(intro_cfg.get("sync_duration_seconds"), default=0.0)
        actual_duration = _probe_duration(output_path) if expected_duration > 0 else 0.0
        tolerance = max(0.25, expected_duration * 0.02)
        if expected_duration <= 0 or (actual_duration > 0 and abs(actual_duration - expected_duration) <= tolerance):
            saved = _saved_intro_asset(output_path)
            saved_metadata = saved.get("metadata") if isinstance(saved.get("metadata"), dict) else {}
            result = AssetResult(
                path=output_path,
                provider=str(saved.get("provider") or "existing"),
                kind="intro_video",
                metadata={
                    **saved_metadata,
                    "title": plan.title,
                    "request": plan.request,
                    "cover_path": str(cover_path),
                    "audio_path": str(audio_path or ""),
                    "sync_duration_seconds": expected_duration,
                    "duration_seconds": actual_duration or expected_duration,
                },
            )
            return _burn_intro_subtitles(result, plan, config)
        print(
            "[intro] existing intro duration "
            f"{actual_duration:.3f}s != sync {expected_duration:.3f}s; regenerating",
            flush=True,
        )

    ensure_dir(output_path.parent)
    if _intro_mode_family(intro_cfg.get("mode")) in {"cinematic_i2v", "dynamic_sequence_i2v"}:
        if i2v_provider is None:
            raise RuntimeError("Dynamic intro requires an I2V provider; static fallback is not allowed")
        # Cancellation and generation errors must propagate to the task owner.
        # Dynamic mode never silently changes the requested artifact to slides.
        result = _build_dynamic_intro_clip(
            run_dir,
            plan,
            config=config,
            intro_cfg=intro_cfg,
            i2v_provider=i2v_provider,
            image_provider=image_provider,
            cover_path=cover_path,
            audio_path=audio_path,
            image_ext=image_ext,
            output_path=output_path,
            prefetched_keyframe_futures=prefetched_keyframe_futures,
            force=force,
            force_title_only=force_title_only,
        )
        _check_intro_cancelled(config)
        if not _valid_intro_video(result.path) or not _intro_matches_requested_mode(result.to_dict(), intro_cfg):
            raise RuntimeError("Dynamic intro returned an invalid or wrong-mode artifact; static fallback is not allowed")
        if bool(result.metadata.get("subtitle_already_burned", False)):
            return result
        return _burn_intro_subtitles(result, plan, config)

    _check_intro_cancelled(config)
    keyframes = _storyboard_keyframes(
        run_dir,
        plan,
        image_ext=image_ext,
        max_keyframes=_positive_int(intro_cfg.get("max_keyframes"), default=4),
    )
    metadata = {
        "title": plan.title,
        "request": plan.request,
        "narration": intro_narration_text(plan, config),
        "job_name": "shortdrama_intro",
    }
    sync_duration = _positive_float(intro_cfg.get("sync_duration_seconds"), default=0.0)
    if sync_duration > 0:
        metadata["sync_duration_seconds"] = sync_duration
    flashback_intro_cfg = _intro_config_with_readable_cover(plan, intro_cfg)
    metadata["title_reading_floor_seconds"] = float(
        flashback_intro_cfg.get("title_reading_floor_seconds") or 0.0
    )
    renderer = FlashbackIntroVideoProvider(flashback_intro_cfg)
    fallback_reason = "invalid_flashback_intro"
    try:
        result = renderer.generate(
            keyframes,
            cover_path,
            output_path,
            audio_path=audio_path,
            metadata=metadata,
        )
        if _valid_intro_video(result.path):
            return _burn_intro_subtitles(result, plan, config)
        print(f"[intro] generated intro is invalid; falling back to cover-only intro: {result.path}", flush=True)
    except CancelledError:
        raise
    except Exception as error:
        _check_intro_cancelled(config)
        fallback_reason = f"flashback_intro_error:{type(error).__name__}"
        print(f"[intro] flashback intro failed; falling back to cover-only intro: {error}", flush=True)
    _check_intro_cancelled(config)
    fallback_cfg = {**flashback_intro_cfg, "max_keyframes": 0}
    fallback_cfg.setdefault("srun", {})["enabled"] = False
    fallback = FlashbackIntroVideoProvider(fallback_cfg).generate(
        [],
        cover_path,
        output_path,
        audio_path=audio_path,
        metadata={
            **metadata,
            "job_name": "shortdrama_intro_fallback",
            "fallback_reason": fallback_reason,
        },
    )
    return _burn_intro_subtitles(fallback, plan, config)


def _build_dynamic_intro_clip(
    run_dir: Path,
    plan: StoryPlan,
    *,
    config: dict[str, Any],
    intro_cfg: dict[str, Any],
    i2v_provider: I2VProvider,
    image_provider: ImageProvider | None,
    cover_path: Path,
    audio_path: Path | None,
    image_ext: str,
    output_path: Path,
    prefetched_keyframe_futures: dict[str, Any] | None = None,
    force: bool,
    force_title_only: bool = False,
) -> AssetResult:
    """Render a real I2V cold open; sequence mode uses several independent animated beats."""
    mode = str(intro_cfg.get("mode") or "cinematic_i2v").strip().lower()
    if mode in {"dynamic_sequence_i2v", "animated_intro_i2v", "multi_beat_i2v"}:
        if image_provider is None:
            raise RuntimeError("dynamic intro sequence requires an image provider")
        return _build_dynamic_intro_sequence(
            run_dir,
            plan,
            config=config,
            intro_cfg=intro_cfg,
            i2v_provider=i2v_provider,
            image_provider=image_provider,
            cover_path=cover_path,
            audio_path=audio_path,
            image_ext=image_ext,
            output_path=output_path,
            prefetched_keyframe_futures=prefetched_keyframe_futures,
            force=force,
            force_title_only=force_title_only,
        )
    anchor = _intro_anchor_keyframe(run_dir, plan, image_ext=image_ext)
    if anchor is None:
        raise RuntimeError("dynamic intro requires at least one generated storyboard keyframe")

    language = _intro_language(plan, config)
    action = (
        plan.intro.cold_open_action_en if language == "en" else plan.intro.cold_open_action
    ) or plan.intro.hook or plan.shots[0].description
    sound = (
        plan.intro.cold_open_sound_en if language == "en" else plan.intro.cold_open_sound
    ) or "one or two clear diegetic sounds synchronized to the visible action"
    audio_duration = _probe_duration(audio_path) if audio_path is not None else 0.0
    lead = max(0.0, float(intro_cfg.get("audio_lead_in_seconds", 0.12)))
    tail = max(0.2, float(intro_cfg.get("audio_tail_silence_seconds", 0.35)))
    requested_duration = max(
        float(intro_cfg.get("dynamic_duration_seconds", 7.0)),
        audio_duration + lead + tail,
    )
    generation_duration = min(
        max(4.0, requested_duration),
        float(intro_cfg.get("dynamic_max_duration_seconds", 12.0)),
    )
    if audio_path is not None and audio_path.is_file():
        audio_duration = _fit_intro_audio_to_visual_duration(
            audio_path,
            target_duration_seconds=max(0.5, generation_duration - lead - tail),
            config=intro_cfg,
        )
    final_dynamic_duration = max(generation_duration, audio_duration + lead + tail)
    prompt = _intro_beat_video_prompt(action, sound)
    video_references, video_metadata = _intro_video_inputs(
        run_dir, plan, config=config, image_ext=image_ext, anchor_path=anchor,
    )
    raw_path = output_path.with_name(f"{output_path.stem}_dynamic_raw{output_path.suffix}")
    if force:
        raw_path.unlink(missing_ok=True)
    job = {'image_path': anchor, 'raw_path': raw_path, 'prompt': prompt,
           'target_seconds': generation_duration, 'metadata': {
               **video_metadata,
               'kind': 'intro_cold_open', 'shot_id': 'intro', 'title': plan.title,
               'duration_seconds': generation_duration, 'native_dialogue': False}}

    def render_cold_open(candidate: dict[str, Any]) -> dict[str, Any]:
        provider = 'existing'
        if not _valid_intro_video(raw_path):
            ensure_h3_worker_pool(config)
            result = i2v_provider.generate(anchor, raw_path, prompt=candidate['prompt'],
                duration_seconds=generation_duration, audio_paths=[],
                reference_images=video_references,
                metadata=candidate['metadata'])
            provider = result.provider
        return {**candidate, 'provider': provider}

    job = _render_intro_video_with_qa(job, render_cold_open, config, run_dir=run_dir)
    prompt = job['prompt']
    dynamic = AssetResult(path=raw_path, provider=job['provider'], kind='intro_cold_open',
                          metadata={'cold_open_prompt': prompt, 'caption_qa': job.get('caption_qa')})
    narrated_path = output_path.with_name(f"{output_path.stem}_dynamic_narrated{output_path.suffix}")
    if audio_path is not None and audio_path.exists():
        _mix_intro_narration(
            dynamic.path,
            audio_path,
            narrated_path,
            duration_seconds=final_dynamic_duration,
            lead_seconds=lead,
            config=intro_cfg,
        )
    else:
        narrated_path = dynamic.path

    narrated_result = _burn_intro_subtitles(
        AssetResult(
            path=narrated_path,
            provider=dynamic.provider,
            kind="intro_video",
            metadata={
                "intro_mode": "cinematic_i2v",
                "title_card_seconds": 0.0,
                "audio_path": str(audio_path or ""),
            },
        ),
        plan,
        config,
    )
    narrated_path = narrated_result.path

    configured_cover_seconds = max(
        0.6,
        float(intro_cfg.get("title_card_seconds", 1.0)),
    )
    cover_seconds = _intro_title_card_reading_seconds(
        plan,
        intro_cfg,
        minimum_seconds=configured_cover_seconds,
    )
    cover_clip = output_path.with_name(f"{output_path.stem}_title_card{output_path.suffix}")
    cover_renderer_cfg = {
        **intro_cfg,
        "max_keyframes": 0,
        "sync_duration_seconds": cover_seconds,
        "cover_min_seconds": cover_seconds,
        "cover_target_seconds": cover_seconds,
    }
    FlashbackIntroVideoProvider(cover_renderer_cfg).generate(
        [],
        cover_path,
        cover_clip,
        audio_path=None,
        metadata={"sync_duration_seconds": cover_seconds, "job_name": "shortdrama_intro_title"},
    )
    join_cfg = {
        **intro_cfg,
        "transition": {"enabled": False},
        "audio_normalization": {"enabled": True, "target_i": -18.0, "target_lra": 11.0, "target_tp": -2.0},
    }
    joined = FFmpegVideoJoiner(join_cfg).concat(
        [narrated_path, cover_clip],
        output_path,
        metadata={"intro_mode": "cinematic_i2v", "cold_open_prompt": prompt},
    )
    return AssetResult(
        path=joined.path,
        provider=f"{dynamic.provider}+ffmpeg_intro",
        kind="intro_video",
        metadata={
            **joined.metadata,
            "intro_mode": "cinematic_i2v",
            "anchor_image": str(anchor),
            "cover_path": str(cover_path),
            "audio_path": str(audio_path or ""),
            "cold_open_prompt": prompt,
            'intro_postprocess_version': _INTRO_POSTPROCESS_VERSION,
            'caption_qa': job.get('caption_qa'),
            "dynamic_generation_duration_seconds": generation_duration,
            "dynamic_duration_seconds": final_dynamic_duration,
            "title_card_seconds": cover_seconds,
            "title_reading_floor_seconds": cover_seconds,
            "subtitle": intro_narration_text(plan, config),
            "subtitle_mode": narrated_result.metadata.get("subtitle_mode", "none"),
            "subtitle_already_burned": True,
        },
    )


def _fit_intro_beat_durations(
    durations: list[float],
    budget_seconds: float,
    *,
    minimum_seconds: float = 1.0,
) -> list[float]:
    """Fit beat display times to a narration-owned timeline."""
    if not durations:
        return []
    normalized = [max(0.05, float(value)) for value in durations]
    budget = max(0.05 * len(normalized), float(budget_seconds))
    if sum(normalized) <= budget:
        return normalized
    floor = min(max(0.05, float(minimum_seconds)), budget / len(normalized))
    distributable = max(0.0, budget - floor * len(normalized))
    weights = [max(0.0, value - floor) for value in normalized]
    weight_total = sum(weights)
    if weight_total <= 1e-9:
        return [budget / len(normalized)] * len(normalized)
    return [floor + distributable * weight / weight_total for weight in weights]


def _intro_title_card_reading_seconds(
    plan: StoryPlan,
    intro_cfg: dict[str, Any],
    *,
    minimum_seconds: float,
) -> float:
    """Return a bounded title landing long enough for a phone-size read."""
    title = str(plan.intro.cover_title or plan.title or "").strip()
    minimum = max(0.6, float(minimum_seconds))
    maximum = max(
        minimum,
        float(intro_cfg.get("title_card_max_reading_seconds", 4.0)),
    )
    settle = max(
        0.0,
        float(intro_cfg.get("title_card_reading_settle_seconds", 0.4)),
    )
    cjk_units = len(re.findall(r"[\u3400-\u9fff]", title))
    if cjk_units:
        other_units = len(re.findall(r"[A-Za-z0-9]", title))
        units = cjk_units + other_units
        rate = max(
            1.0,
            float(intro_cfg.get("title_card_reading_chars_per_second", 6.0)),
        )
    else:
        units = len(re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", title))
        rate = max(
            0.5,
            float(intro_cfg.get("title_card_reading_words_per_second", 3.0)),
        )
    reading_seconds = (units / rate + settle) if units else minimum
    return min(maximum, max(minimum, reading_seconds))


def _intro_config_with_readable_cover(
    plan: StoryPlan,
    intro_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Reserve title-reading time inside a flashback intro's fixed timeline."""
    configured_minimum = max(
        0.6,
        float(intro_cfg.get("cover_min_seconds", 1.4)),
        float(intro_cfg.get("cover_target_seconds", 2.0)),
    )
    reading_seconds = _intro_title_card_reading_seconds(
        plan,
        intro_cfg,
        minimum_seconds=configured_minimum,
    )
    return {
        **intro_cfg,
        "cover_min_seconds": max(
            float(intro_cfg.get("cover_min_seconds", 0.0)),
            reading_seconds,
        ),
        "cover_target_seconds": max(
            float(intro_cfg.get("cover_target_seconds", 0.0)),
            reading_seconds,
        ),
        "title_reading_floor_seconds": reading_seconds,
    }


@record_intro_activity("intro_pipeline")
def _build_dynamic_intro_sequence(
    run_dir: Path,
    plan: StoryPlan,
    *,
    config: dict[str, Any],
    intro_cfg: dict[str, Any],
    i2v_provider: I2VProvider,
    image_provider: ImageProvider,
    cover_path: Path,
    audio_path: Path | None,
    image_ext: str,
    output_path: Path,
    prefetched_keyframe_futures: dict[str, Any] | None = None,
    force: bool,
    force_title_only: bool = False,
) -> AssetResult:
    """Generate a fast multi-shot I2V intro and an animated title landing."""
    beat_specs = intro_keyframe_prefetch_specs(plan, config)
    if len(beat_specs) < 2 and not plan.intro.beats_edited:
        raise RuntimeError("dynamic intro sequence requires at least two beats")

    beat_dir = ensure_dir(run_dir / "intro" / "beats")
    keyframe_dir = ensure_dir(run_dir / "intro" / "keyframes")
    subject_refs = _intro_subject_references(run_dir, plan, image_ext=image_ext)
    rendered: list[Path] = []
    render_jobs: list[dict[str, Any]] = []
    prompts: list[dict[str, Any]] = []
    transitions: list[dict[str, Any]] = []
    min_generation_seconds = max(3.0, float(intro_cfg.get("dynamic_min_generation_seconds", 4.0)))

    def generate_keyframe(spec: dict[str, Any]) -> tuple[Path, str]:
        prefetched = (prefetched_keyframe_futures or {}).get(str(spec["key"]))
        if prefetched is not None:
            return prefetched.result()
        return _generate_intro_beat_keyframe(
            run_dir,
            plan,
            beat=spec["beat"],
            index=int(spec["index"]),
            beat_id=str(spec["beat_id"]),
            intro_cfg=intro_cfg,
            image_provider=image_provider,
            image_ext=image_ext,
            subject_refs=subject_refs,
            force=force and not force_title_only,
        )

    keyframe_workers = max(
        1,
        min(
            len(beat_specs),
            int(intro_cfg.get("keyframe_parallel_workers") or 3),
        ),
    )
    with ThreadPoolExecutor(max_workers=keyframe_workers) as executor:
        keyframe_results = list(executor.map(generate_keyframe, beat_specs))

    for spec, (keyframe_path, image_prompt) in zip(beat_specs, keyframe_results):
        index = int(spec["index"])
        beat = spec["beat"]
        beat_id = str(spec["beat_id"])
        action = str(spec["action"] or "")
        visual = str(spec["visual"] or "")
        sound = str(spec["sound"] or "")

        target_seconds = max(1.5, min(6.0, float(beat.duration_seconds)))
        generation_seconds = max(min_generation_seconds, target_seconds)
        raw_path = beat_dir / f"{index:02d}_{beat_id}_raw{output_path.suffix}"
        trimmed_path = beat_dir / f"{index:02d}_{beat_id}{output_path.suffix}"
        with intro_activity(run_dir, "prompt_preparation"):
            video_prompt = _intro_beat_video_prompt(action or visual, sound, beat=beat, plan=plan)
        video_references, video_metadata = _intro_video_inputs(
            run_dir, plan, config=config, image_ext=image_ext, beat=beat,
        )
        if force and not force_title_only:
            raw_path.unlink(missing_ok=True)
            trimmed_path.unlink(missing_ok=True)
        render_jobs.append(
            {
                "image_path": keyframe_path,
                "raw_path": raw_path,
                "trimmed_path": trimmed_path,
                "prompt": video_prompt,
                "reference_images": video_references,
                "generation_seconds": generation_seconds,
                "target_seconds": target_seconds,
                "metadata": {
                    **video_metadata,
                    "kind": "intro_beat_video",
                    "shot_id": f"intro_{beat_id}",
                    "title": plan.title,
                    "duration_seconds": generation_seconds,
                    "native_dialogue": False,
                },
            }
        )
        prompts.append(
            {
                "id": beat_id,
                "anchor_shot_id": str(beat.anchor_shot_id or ""),
                "keyframe": str(keyframe_path),
                "image_prompt": image_prompt,
                "i2v_prompt": video_prompt,
                "duration_seconds": target_seconds,
            }
        )
        if index < len(beat_specs):
            transitions.append(
                {
                    "type": _intro_transition_name(beat.transition),
                    "reason": f"animated intro beat: {beat.transition or 'fadefast'}",
                }
            )

    title_seconds = 0.0
    title_clip: Path | None = None
    if not beat_specs or (plan.intro.ending_on_cover and intro_cfg.get("animated_title_card", True)):
        # The model-generated cover already contains the title, so animate it
        # directly and preserve the pixels throughout the landing segment.
        title_artwork_path = cover_path
        title_raw = beat_dir / f"{len(beat_specs) + 1:02d}_title_raw{output_path.suffix}"
        title_clip = beat_dir / f"{len(beat_specs) + 1:02d}_title{output_path.suffix}"
        transition_seconds = max(0.0, float(intro_cfg.get("transition_duration_seconds", 0.14)))
        beat_timeline_seconds = max(
            0.0,
            sum(float(job["target_seconds"]) for job in render_jobs)
            - transition_seconds * max(0, len(render_jobs) - 1),
        )
        narration_timeline_seconds = (
            (_probe_duration(audio_path) if audio_path is not None and audio_path.is_file() else 0.0)
            + max(0.0, float(intro_cfg.get("audio_lead_in_seconds", 0.08)))
            + max(0.2, float(intro_cfg.get("audio_tail_silence_seconds", 0.25)))
        )
        configured_title_seconds = max(
            0.8,
            float(intro_cfg.get("title_card_seconds", 1.4)),
        )
        minimum_title_seconds = _intro_title_card_reading_seconds(
            plan,
            intro_cfg,
            minimum_seconds=configured_title_seconds,
        )
        match_narration = bool(intro_cfg.get("match_narration_duration", True))
        if match_narration and narration_timeline_seconds > 0.0:
            # There is one overlap between each beat and the next item,
            # including the final beat-to-title transition.
            beat_budget = max(
                0.2 * len(render_jobs),
                narration_timeline_seconds
                + transition_seconds * len(render_jobs)
                - minimum_title_seconds,
            )
            fitted_durations = _fit_intro_beat_durations(
                [float(job["target_seconds"]) for job in render_jobs],
                beat_budget,
                minimum_seconds=float(intro_cfg.get("dynamic_min_display_seconds", 1.0)),
            )
            for job, prompt_item, fitted in zip(render_jobs, prompts, fitted_durations):
                job["target_seconds"] = fitted
                prompt_item["duration_seconds"] = fitted
            beat_timeline_seconds = max(
                0.0,
                sum(fitted_durations)
                - transition_seconds * max(0, len(fitted_durations) - 1),
            )
        # Keep a readable landing and expand it whenever narration outlasts the
        # animated beats. This also absorbs rounding after proportional fitting.
        title_seconds = max(
            minimum_title_seconds,
            narration_timeline_seconds - beat_timeline_seconds + transition_seconds,
        )
        title_motion_seconds = max(
            0.2,
            min(title_seconds, float(intro_cfg.get("title_card_motion_seconds", 1.2))),
        )
        title_freeze_tail_seconds = max(
            0.0,
            min(
                max(0.0, title_seconds - 0.2),
                max(
                    float(intro_cfg.get("title_card_freeze_tail_seconds", 0.75)),
                    title_seconds - title_motion_seconds,
                ),
            ),
        )
        # The cover already contains model-rendered lettering. A second
        # generative pass cannot preserve those pixels and can invent logos.
        # Only the final title landing uses the source artwork; the narrative
        # beats above remain H3-generated motion with their original QA.
        title_prompt = ""
        if force:
            title_raw.unlink(missing_ok=True)
            title_clip.unlink(missing_ok=True)
        render_jobs.append(
            {
                "image_path": title_artwork_path,
                "raw_path": title_raw,
                "trimmed_path": title_clip,
                "prompt": title_prompt,
                "renderer": "cover_pixels",
                "generation_seconds": max(min_generation_seconds, title_seconds),
                "target_seconds": title_seconds,
                "freeze_tail_seconds": title_freeze_tail_seconds,
                "metadata": {
                    "kind": "intro_animated_title",
                    "shot_id": "intro_title",
                    "native_dialogue": False,
                },
            }
        )
        if beat_specs:
            transitions.append({"type": "fadeblack", "reason": "title landing"})
        prompts.append(
            {
                "id": "title",
                "keyframe": str(title_artwork_path),
                "i2v_prompt": title_prompt,
                "renderer": "cover_pixels",
                "duration_seconds": title_seconds,
                "freeze_tail_seconds": title_freeze_tail_seconds,
            }
        )

    def render_intro_job(job: dict[str, Any]) -> dict[str, Any]:
        if job.get('renderer') == 'cover_pixels':
            with intro_activity(run_dir, "title_composition"):
                return _render_cover_title_landing(job, intro_cfg)
        raw_path = Path(job["raw_path"])
        with intro_activity(run_dir, "video_request", details={"output_path": str(raw_path)}):
            raw_path.with_suffix(raw_path.suffix + ".director.prompt.txt").write_text(
                str(job["prompt"]),
                encoding="utf-8",
            )
            if not _valid_intro_video(raw_path):
                generation_metadata = dict(job["metadata"])
                # The raw H3 result only needs to cover the duration that survives
                # the subsequent trim. This lets the provider skip a fixed native
                # tail that would otherwise be generated and immediately removed.
                generation_metadata["minimum_output_duration_seconds"] = float(
                    job["target_seconds"]
                )
                i2v_provider.generate(
                    Path(job["image_path"]),
                    raw_path,
                    prompt=str(job["prompt"]),
                    duration_seconds=float(job["generation_seconds"]),
                    audio_paths=[],
                    reference_images=job["reference_images"],
                    metadata=generation_metadata,
                )
            else:
                mark_intro_activity_reused("video_request")
        return job

    parallel_workers = _intro_i2v_pipeline_workers(config, intro_cfg, len(render_jobs))
    if any(job.get('renderer') != 'cover_pixels'
           and not _valid_intro_video(Path(job["raw_path"])) for job in render_jobs):
        # Intro rendering happens during final composition rather than the body
        # clip stage, so it establishes workers only when an I2V call is needed.
        with intro_activity(run_dir, "service_readiness"):
            ensure_h3_worker_pool(config)
    completed_render_jobs = _render_intro_jobs_with_qa(
        render_jobs, render_intro_job, config, parallel_workers=parallel_workers, run_dir=run_dir)
    # Keep I2V submission workers available for GPU work, then perform the
    # unchanged trim commands together in one CPU allocation.
    with intro_activity(run_dir, "clip_trim"):
        _trim_intro_media_batch(
            completed_render_jobs,
            intro_cfg,
            script_path=beat_dir / "render_intro_trims.sh",
        )
    rendered = [Path(job["trimmed_path"]) for job in completed_render_jobs]
    for prompt, job in zip(prompts, completed_render_jobs):
        prompt['video'] = str(job['trimmed_path'])
        prompt['i2v_prompt'] = str(job['prompt'])
        if job.get('caption_qa'):
            prompt['caption_qa'] = job['caption_qa']

    defer_postprocessing = bool(beat_specs) and ltx_refiner_applies_to_intro(config)
    sequence_rendered = rendered
    sequence_transitions = transitions
    if defer_postprocessing and title_clip is not None:
        # LTX must receive animation pixels only. The separately generated title
        # landing is appended after refinement so title glyphs cannot be treated
        # as source-video detail or mistaken for burned subtitles.
        sequence_rendered = rendered[:-1]
        sequence_transitions = transitions[:-1]

    sequence_path = output_path.with_name(f"{output_path.stem}_dynamic_sequence{output_path.suffix}")
    join_cfg = {
        **intro_cfg,
        "transition": {
            "enabled": True,
            "model_selected": True,
            "duration_seconds": float(intro_cfg.get("transition_duration_seconds", 0.14)),
            "types": list(intro_cfg.get("transition_types") or ["fadefast", "hblur", "fadewhite", "smoothleft"]),
        },
        "audio_normalization": {"enabled": True, "target_i": -18.0, "target_lra": 11.0, "target_tp": -2.0},
    }
    with intro_activity(run_dir, "composition"):
        joined = FFmpegVideoJoiner(join_cfg).concat(
            sequence_rendered,
            sequence_path,
            metadata={"intro_mode": "dynamic_sequence_i2v", "shot_transitions": sequence_transitions},
        )
    audio_duration = _probe_duration(audio_path) if audio_path is not None else 0.0
    lead = max(0.0, float(intro_cfg.get("audio_lead_in_seconds", 0.08)))
    tail = max(0.2, float(intro_cfg.get("audio_tail_silence_seconds", 0.25)))
    sequence_duration = _probe_video_duration(joined.path)
    planned_visual_duration = sequence_duration
    if defer_postprocessing and title_clip is not None:
        planned_visual_duration += max(
            0.0,
            _probe_video_duration(title_clip)
            - float(intro_cfg.get("transition_duration_seconds", 0.14)),
        )
    if audio_path is not None and audio_path.is_file():
        with intro_activity(run_dir, "composition"):
            audio_duration = _fit_intro_audio_to_visual_duration(
                audio_path,
                target_duration_seconds=max(0.5, planned_visual_duration - lead - tail),
                config=intro_cfg,
            )
    final_duration = max(planned_visual_duration, audio_duration + lead + tail)
    narrated_path = output_path.with_name(f"{output_path.stem}_dynamic_narrated{output_path.suffix}")
    if defer_postprocessing:
        subtitled = AssetResult(
            path=joined.path,
            provider=joined.provider,
            kind="intro_video",
            metadata={
                "intro_mode": "dynamic_sequence_i2v",
                "title_card_seconds": title_seconds,
                "cover_path": str(cover_path),
                "title_subtitle_alignment": _intro_title_subtitle_alignment(cover_path, intro_cfg),
                "post_refiner_title_clip": str(title_clip or ""),
                "post_refiner_audio_path": str(audio_path or ""),
                "subtitle_mode": "none",
                "subtitle_already_burned": False,
            },
        )
    else:
        if audio_path is not None and audio_path.exists():
            with intro_activity(run_dir, "composition"):
                _mix_intro_narration(joined.path, audio_path, narrated_path, duration_seconds=final_duration, lead_seconds=lead, config=intro_cfg)
        else:
            narrated_path = joined.path
        with intro_activity(run_dir, "composition"):
            subtitled = _burn_intro_subtitles(
                AssetResult(
                    path=narrated_path,
                    provider=joined.provider,
                    kind="intro_video",
                    metadata={
                        "intro_mode": "dynamic_sequence_i2v",
                        "title_card_seconds": title_seconds,
                        "cover_path": str(cover_path),
                        "title_subtitle_alignment": _intro_title_subtitle_alignment(cover_path, intro_cfg),
                        "audio_path": str(audio_path or ""),
                    },
                ),
                plan,
                config,
            )
    if subtitled.path != output_path:
        with intro_activity(run_dir, "composition"):
            shutil.copy2(subtitled.path, output_path)
    return AssetResult(
        path=output_path,
        provider=f"{image_provider.__class__.__name__}+{i2v_provider.__class__.__name__}+ffmpeg_intro",
        kind="intro_video",
        metadata={
            "intro_mode": "dynamic_sequence_i2v",
            "intro_contract_version": 1,
            "edited_beat_revision": _edited_intro_revision(plan),
            "intro_postprocess_version": _INTRO_POSTPROCESS_VERSION,
            "beat_count": len(sequence_rendered),
            "beats": prompts,
            "audio_path": str(audio_path or ""),
            "cover_path": str(cover_path),
            "title_subtitle_alignment": _intro_title_subtitle_alignment(cover_path, intro_cfg),
            "duration_seconds": final_duration,
            "title_card_seconds": title_seconds,
            "title_renderer": "cover_pixels" if title_clip is not None else "none",
            "title_reading_floor_seconds": (
                minimum_title_seconds if title_clip is not None else 0.0
            ),
            "subtitle": intro_narration_text(plan, config),
            "subtitle_mode": subtitled.metadata.get("subtitle_mode", "none"),
            "subtitle_already_burned": bool(subtitled.metadata.get("subtitle_already_burned", not defer_postprocessing)),
            "post_refiner_title_clip": str(title_clip or "") if defer_postprocessing else "",
            "post_refiner_audio_path": str(audio_path or "") if defer_postprocessing else "",
        },
    )


def _intro_i2v_pipeline_workers(
    config: dict[str, Any],
    intro_cfg: dict[str, Any],
    pending_count: int,
) -> int:
    """Run prompt preparation ahead of the bounded filesystem GPU pool."""
    if pending_count <= 1:
        return max(1, pending_count)
    runtime_cfg = config.get("runtime") if isinstance(config.get("runtime"), dict) else {}
    i2v_cfg = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
    gpu_workers = max(
        1,
        int(intro_cfg.get("i2v_parallel_workers") or runtime_cfg.get("workers") or 1),
    )
    if str(i2v_cfg.get("transport") or "").strip().lower() != "filesystem_pool":
        return min(pending_count, gpu_workers)
    context_ir = i2v_cfg.get("context_ir") if isinstance(i2v_cfg.get("context_ir"), dict) else {}
    try:
        prepare_workers = max(
            1,
            min(
                int(
                    i2v_cfg.get("prompt_prepare_workers")
                    or context_ir.get("parallel_workers")
                    or 4
                ),
                16,
            ),
        )
    except (TypeError, ValueError):
        prepare_workers = 4
    # Extra orchestration threads prepare Context-IR and enqueue work. The
    # filesystem worker pool still owns and bounds actual GPU concurrency.
    return min(pending_count, gpu_workers + prepare_workers)


def regenerate_intro_beat_keyframe(
    run_dir: Path,
    plan: StoryPlan,
    *,
    config: dict[str, Any],
    image_provider: ImageProvider,
    beat_id: str,
    output_path: Path | None = None,
) -> AssetResult:
    """Regenerate one planned intro keyframe without invoking I2V."""
    intro_cfg = _intro_config(config)
    image_ext = _extension(config.get("image", {}).get("extension", ".png"), ".png")
    beats = _resolved_intro_beats(
        plan,
        max_beats=_positive_int(intro_cfg.get("dynamic_beat_count"), default=4),
    )
    wanted = str(beat_id or "").strip()
    selected = next(
        ((index, beat) for index, beat in enumerate(beats, start=1) if str(beat.id or "").strip() == wanted),
        None,
    )
    if selected is None:
        raise ValueError(f"unknown intro beat: {wanted}")
    index, beat = selected
    safe_id = _safe_filename(beat.id or f"beat_{index:02d}")
    subject_refs = _intro_subject_references(run_dir, plan, image_ext=image_ext)
    keyframe_path, image_prompt = _generate_intro_beat_keyframe(
        run_dir,
        plan,
        beat=beat,
        index=index,
        beat_id=safe_id,
        intro_cfg=intro_cfg,
        image_provider=image_provider,
        image_ext=image_ext,
        subject_refs=subject_refs,
        force=True,
        output_path=output_path,
    )
    return AssetResult(
        path=keyframe_path,
        provider=image_provider.__class__.__name__,
        kind="intro_beat_keyframe",
        metadata={"id": wanted, "index": index, "prompt": image_prompt},
    )


def regenerate_intro_beat_video(
    run_dir: Path,
    plan: StoryPlan,
    *,
    config: dict[str, Any],
    i2v_provider: I2VProvider,
    beat_id: str,
    output_path: Path,
    keyframe_path: Path | None = None,
) -> AssetResult:
    """Render one intro beat as an isolated candidate without rebuilding the final."""
    intro_cfg = _intro_config(config)
    image_ext = _extension(config.get("image", {}).get("extension", ".png"), ".png")
    beats = _resolved_intro_beats(
        plan,
        max_beats=_positive_int(intro_cfg.get("dynamic_beat_count"), default=4),
    )
    wanted = str(beat_id or "").strip()
    selected = next(
        ((index, beat) for index, beat in enumerate(beats, start=1) if str(beat.id or "").strip() == wanted),
        None,
    )
    if selected is None:
        raise ValueError(f"unknown intro beat: {wanted}")
    index, beat = selected
    safe_id = _safe_filename(beat.id or f"beat_{index:02d}")
    if keyframe_path is None:
        keyframe_path = run_dir / "intro" / "keyframes" / f"{index:02d}_{safe_id}{image_ext}"
    if not keyframe_path.is_file():
        raise FileNotFoundError(f"missing intro beat keyframe: {keyframe_path}")

    language = _intro_language(plan, config)
    visual = (beat.visual_en if language == "en" else beat.visual) or beat.visual or beat.visual_en
    action = (beat.action_en if language == "en" else beat.action) or beat.action or beat.action_en
    sound = (beat.sound_en if language == "en" else beat.sound) or beat.sound or beat.sound_en
    prompt = _intro_beat_video_prompt(action or visual, sound, beat=beat, plan=plan)
    target_seconds = max(1.5, min(6.0, float(beat.duration_seconds)))
    generation_seconds = max(
        3.0,
        float(intro_cfg.get("dynamic_min_generation_seconds", 4.0)),
        target_seconds,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = output_path.with_name(f"{output_path.stem}_raw{output_path.suffix}")
    raw_path.unlink(missing_ok=True)
    output_path.unlink(missing_ok=True)
    ensure_h3_worker_pool(config)
    video_references, video_metadata = _intro_video_inputs(
        run_dir, plan, config=config, image_ext=image_ext, beat=beat,
    )
    job = {'image_path': keyframe_path, 'raw_path': raw_path, 'prompt': prompt,
           'target_seconds': target_seconds, 'metadata': {
            **video_metadata,
            "kind": "intro_beat_video_candidate",
            "shot_id": f"intro_{safe_id}",
            "title": plan.title,
            "duration_seconds": generation_seconds,
            "native_dialogue": False,
        }}

    def render_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
        i2v_provider.generate(keyframe_path, raw_path, prompt=candidate['prompt'],
            duration_seconds=generation_seconds, audio_paths=[],
            reference_images=video_references,
            metadata=candidate['metadata'])
        return candidate

    job = _render_intro_video_with_qa(job, render_candidate, config, run_dir=run_dir)
    prompt = job['prompt']
    _trim_intro_media(raw_path, output_path, target_seconds, intro_cfg)
    output_path.with_suffix(output_path.suffix + ".prompt.txt").write_text(prompt, encoding="utf-8")
    return AssetResult(
        path=output_path,
        provider=i2v_provider.__class__.__name__,
        kind="intro_beat_video_candidate",
        metadata={"id": wanted, "index": index, "prompt": prompt, "duration_seconds": target_seconds,
                  'caption_qa': job.get('caption_qa')},
    )


def _check_intro_native_captions(jobs: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    """Observe clean animation before burn-in; the caller owns bounded repair."""
    beats = [job for job in jobs if (job.get("metadata") or {}).get("kind") in _CLEAN_INTRO_VIDEO_KINDS]
    if not beats:
        return {'status': 'skipped', 'reason': 'no_clean_intro_beats'}
    frames, commands = [], []
    for job in beats:
        raw = Path(job["raw_path"])
        duration = float(job["target_seconds"])
        for index, fraction in enumerate((0, 0.5, 0.8)):
            frame = raw.with_name(f"{raw.stem}.caption_check_{index}.jpg")
            frames.append(frame)
            commands.append([_ffmpeg_executable(), "-y", "-ss", str(duration * fraction),
                             "-i", str(raw), "-frames:v", "1", "-vf", "scale=640:-2", str(frame)])
    # Each beat can be checked while another is on the GPU. Never let two
    # concurrent checks overwrite the same report or command script.
    raw = Path(beats[0]['raw_path'])
    report_path = raw.with_suffix(raw.suffix + '.native_caption_check.json')
    signature = [[str(job["raw_path"]), Path(job["raw_path"]).stat().st_size,
                  Path(job["raw_path"]).stat().st_mtime_ns, float(job["target_seconds"])] for job in beats]
    opening = Path(beats[0]['image_path']) if beats[0].get('image_path') else None
    if opening is not None:
        from .video_identity_review import review_facts
        signature.append(["opening_aware_v1", str(opening), opening.stat().st_size,
                          opening.stat().st_mtime_ns, review_facts(beats[0].get('metadata') or {})])
    if report_path.is_file():
        previous = read_json(report_path)
        if previous.get("signature") == signature and previous.get("status") == "pass":
            mark_intro_activity_reused("video_quality")
            return {**previous, 'api_usage': []}
    _run_command_batch(commands, script_path=report_path.with_suffix(".sh"), parallel_workers=3,
                       srun=_srun_config(config.get("intro") or {}))
    report = evaluate_intro_native_captions(frames, config=config, opening_frame=opening,
        metadata=beats[0].get('metadata') or {})
    report = {**report, 'signature': signature}
    write_json(report_path, report)
    return report


def _intro_quality_event(config: dict[str, Any], kind: str, message: str, **metadata: Any) -> None:
    callback = config.get('_intro_quality_event')
    if callable(callback):
        callback({'type': kind, 'message': message, 'metadata': metadata})
    else:
        print(f'[intro-quality] {message}', flush=True)


def _preserve_intro_rejection(raw: Path, folder: Path, attempt: int) -> Path:
    """Keep failed video and its actual prompt before the next request writes."""
    ensure_dir(folder)
    rejected = folder / f'attempt_{attempt:03d}{raw.suffix}'
    if rejected.exists():
        raise FileExistsError('Refuse to overwrite an intro rejection')
    if not raw.is_file():
        raise FileNotFoundError('Rejected intro video is missing')
    # Restrict copying to this exact generated video's sidecars, not its
    # source image, other beats, or another production.
    for sidecar in raw.parent.glob(raw.name + '.*'):
        if sidecar.is_file():
            shutil.copy2(sidecar, folder / (rejected.name + sidecar.name[len(raw.name):]))
    for index in range(3):
        frame = raw.with_name(f'{raw.stem}.caption_check_{index}.jpg')
        if frame.is_file():
            shutil.copy2(frame, folder / f'attempt_{attempt:03d}.frame_{index}.jpg')
    shutil.move(str(raw), str(rejected))
    return rejected


def _render_intro_video_with_qa(
    job: dict[str, Any], render: Callable[[dict[str, Any]], dict[str, Any]],
    config: dict[str, Any], *, stop_event: threading.Event | None = None,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Repair only this beat within the shared operation budget, never the title."""
    is_beat = (job.get('metadata') or {}).get('kind') in _CLEAN_INTRO_VIDEO_KINDS
    raw = Path(job['raw_path'])
    base_prompt = str(job.get('prompt') or '')
    base_metadata = dict(job.get('metadata') or {})
    segment = str(base_metadata.get('shot_id') or raw.stem)
    folder = raw.parent / 'caption_checks' / raw.stem / uuid.uuid4().hex[:12]
    maximum = attempt_limit()
    assessed = []
    previous_review: dict[str, Any] = {}
    for attempt in range(1, maximum + 1):
        _check_intro_cancelled(config)
        if stop_event is not None and stop_event.is_set():
            raise CancelledError('A sibling intro segment failed')
        metadata = {**base_metadata, 'caption_qa_attempt': attempt,
                    'seed_offset': int(base_metadata.get('seed_offset') or 0) + (attempt - 1) * 100_003}
        if previous_review:
            metadata['video_qa_retry'] = {key: previous_review.get(key, '')
                                          for key in ('evidence', 'correction')}
        prompt = base_prompt
        candidate = render({**job, 'prompt': prompt, 'metadata': metadata})
        if not is_beat:
            return candidate
        if stop_event is not None and stop_event.is_set():
            raise CancelledError('A sibling intro segment failed')
        try:
            with intro_activity(run_dir, "video_quality", details={"output_path": str(raw)}):
                report = _check_intro_native_captions([candidate], config)
                usages = report.pop('api_usage', [])
                if usages and run_dir is not None:
                    append_run_usage_calls(run_dir, usages)
        except CancelledError:
            raise
        except Exception as error:
            report = {'status': 'unverified', 'issues': ['intro_caption_check_unverified'],
                      'judge_error_type': type(error).__name__}
        if report.get('status') not in {'pass', 'fail', 'skipped'}:
            report = {**report, 'status': 'unverified', 'issues': ['intro_caption_check_unverified']}
        if report.get('status') in {'pass', 'skipped'}:
            report_path = folder / f'attempt_{attempt:03d}.json'
            write_json(report_path, {**report, 'attempt': attempt, 'seed_offset': metadata['seed_offset']})
            return {**candidate, 'caption_qa': {'status': report['status'], 'attempts': attempt,
                                               'report_path': str(report_path)}}
        rejected = _preserve_intro_rejection(raw, folder, attempt)
        report = {**report, 'attempt': attempt, 'seed_offset': metadata['seed_offset'],
                  'rejected_video_path': str(rejected)}
        report_path = folder / f'attempt_{attempt:03d}.json'
        write_json(report_path, report)
        assessed.append((report, rejected, candidate))
        previous_review = report
        if attempt == maximum and report.get('status') == 'fail':
            # Existing caption failures retain their strict boundary. New visual
            # checks use the same best-native-candidate warning policy as shots.
            eligible = [(review, path, job) for review, path, job in assessed
                        if review.get('review_version') == 1 and not review.get('unwanted_caption')
                        and _valid_intro_video(path)]
            if eligible:
                selected, source, selected_job = max(eligible, key=lambda item: float(item[0].get('score') or 0))
                shutil.copy2(source, raw)
                for sidecar in source.parent.glob(source.name + '.*'):
                    if sidecar.is_file():
                        shutil.copy2(sidecar, raw.parent / (raw.name + sidecar.name[len(source.name):]))
                warning = {**selected, 'accepted_with_warning': True, 'retry_exhausted': True,
                           'selected_attempt': selected['attempt'], 'generation_attempts': attempt,
                           'candidate_count': len(assessed)}
                write_json(folder / 'selection.json', warning)
                _intro_quality_event(config, 'quality_warning',
                    f'片头片段{segment}已选用最佳候选，保留画面检查警告。', id=segment,
                    attempt=selected['attempt'], issues=warning.get('issues') or [])
                return {**selected_job, 'caption_qa': {**warning, 'attempts': attempt,
                                                     'report_path': str(folder / 'selection.json')}}
        if report.get('status') == 'unverified' or attempt == maximum:
            _intro_quality_event(config, 'item_failed', f'片头片段{segment}检查未通过，生产已停止。',
                                 id=segment, attempt=attempt, reason=report.get('evidence') or report.get('status'))
            raise IntroQualityError(segment, attempt, report, report_path=str(report_path))
        _intro_quality_event(config, 'quality_retry',
            f'片头片段{segment}检查未通过，正在第{attempt + 1}/{maximum}次生成。',
            id=segment, attempt=attempt + 1, attempts=maximum, issues=report.get('issues') or [])
    raise AssertionError('Intro retry loop must return or expose its terminal failure')


def _render_intro_jobs_with_qa(
    jobs: list[dict[str, Any]], render: Callable[[dict[str, Any]], dict[str, Any]],
    config: dict[str, Any], *, parallel_workers: int, run_dir: Path | None = None,
) -> list[dict[str, Any]]:
    stop = threading.Event()
    lock = threading.Lock()
    first_error: list[Exception] = []

    def guarded(job: dict[str, Any]) -> dict[str, Any]:
        try:
            return _render_intro_video_with_qa(job, render, config, stop_event=stop, run_dir=run_dir)
        except Exception as error:
            with lock:
                if not first_error:
                    first_error.append(error)
                stop.set()
            raise

    try:
        with ThreadPoolExecutor(max_workers=parallel_workers) as executor:
            return list(executor.map(guarded, jobs))
    except Exception:
        if first_error:
            raise first_error[0]
        raise


def _intro_beat_video_prompt(action: str, sound: str, *, beat: Any = None, plan: Any = None) -> str:
    binding = ''
    if beat is not None and getattr(beat, 'action_subject_id', ''):
        from dataclasses import asdict
        from shortdrama_pipeline.planning.intro_contract import validate_intro_beats
        validate_intro_beats(plan, [asdict(beat)])
        names = {subject.id: subject.name for subject in plan.subjects}
        binding = 'Action actor: ' + names[beat.action_subject_id] + ' (subject:' + beat.action_subject_id + ').'
        if beat.prop_holders:
            binding += ' Starting holders: ' + '; '.join(
                f'prop:{pid}=' + (f'subject:{holder}' if holder else 'unheld')
                for pid, holder in beat.prop_holders.items()) + '.'
    return "\n".join(
        [
            "Single continuous opening shot. Begin exactly from the supplied first frame.",
            binding,
            f"Action intent: {_clip_text(action, 240)}",
            "Perform the visible action naturally from the stated starting holders; no unplanned transfer or duplicate object. Preserve style, composition and identities. Any camera motion stays smooth and restrained.",
            f"Native sound design: {_clip_text(sound or 'one clear synchronized physical sound and matching room ambience', 180)}. The effect must be clearly audible and synchronized with the visible impact.",
            "No human speech, muttering, vocal filler, narration, music, subtitles, title, logo, extra character, duplicated action, frozen opening, or unrelated cutaway.",
            "Name the minimal physical contact and movement that enact the intent through hand/body motion and expression, not floating UI or chat bubbles. The action is not text to print; keep supplied physical text unchanged.",
        ]
    )


def _render_cover_title_landing(job: dict[str, Any], intro_cfg: dict[str, Any]) -> dict[str, Any]:
    """Publish the accepted title artwork without another generative pass."""
    raw = Path(job['raw_path'])
    source = Path(job['image_path'])
    duration = float(job['target_seconds'])
    signature = {'renderer': 'cover_pixels_v1', 'source': str(source.resolve()),
                 'source_mtime_ns': source.stat().st_mtime_ns,
                 'duration_seconds': duration,
                 'width': int(intro_cfg.get('width', 1440)),
                 'height': int(intro_cfg.get('height', 1080)),
                 'fps': int(intro_cfg.get('fps', 30))}
    marker = raw.with_suffix(raw.suffix + '.renderer.json')
    if not (_valid_intro_video(raw) and marker.is_file() and read_json(marker) == signature):
        renderer = FlashbackIntroVideoProvider({**intro_cfg, 'max_keyframes': 0,
            'sync_duration_seconds': duration, 'cover_min_seconds': duration,
            'cover_target_seconds': duration, 'cover_fit_mode': 'contain'})
        renderer.generate([], source, raw, audio_path=None,
            metadata={'sync_duration_seconds': duration, 'job_name': 'shortdrama_intro_title'})
        if not _valid_intro_video(raw):
            raise RuntimeError('Source-artwork title renderer did not produce a valid video')
        write_json(marker, signature)
    return {**job, 'renderer': 'cover_pixels', 'renderer_record': str(marker)}


@record_intro_activity("keyframe_image")
def _generate_intro_beat_keyframe(
    run_dir: Path,
    plan: StoryPlan,
    *,
    beat: Any,
    index: int,
    beat_id: str,
    intro_cfg: dict[str, Any],
    image_provider: ImageProvider,
    image_ext: str,
    subject_refs: list[Path],
    force: bool,
    output_path: Path | None = None,
) -> tuple[Path, str]:
    keyframe_dir = ensure_dir(run_dir / "intro" / "keyframes")
    keyframe_path = output_path or keyframe_dir / f"{index:02d}_{beat_id}{image_ext}"
    keyframe_path.parent.mkdir(parents=True, exist_ok=True)
    anchor = _storyboard_keyframe_for_id(
        run_dir,
        plan,
        beat.anchor_shot_id,
        image_ext=image_ext,
    )
    reference_records = _intro_keyframe_reference_records(
        run_dir, plan, beat=beat, image_ext=image_ext,
        max_references=_positive_int(intro_cfg.get("keyframe_max_reference_count"),
            default=int(getattr(image_provider, 'max_reference_images', 8))))
    references = [Path(str(record["path"])) for record in reference_records]
    visual = (beat.visual_en if plan.voiceover_language == "en" else beat.visual) or beat.visual or beat.visual_en
    image_prompt = "\n".join(
        part
        for part in (
            "Create one finished opening frame; the visible action has not started.",
            f"Visual event: {_clip_text(visual, 260)}",
            f"Composition: {_clip_text(beat.image_prompt, 220)}" if beat.image_prompt else "",
            f"Art direction: {plan.art_style.visual_description or plan.art_style.prompt_prefix or plan.art_style.base_style}",
            '人物名单：' + '、'.join(getattr(beat, 'subject_ids', []) or
                next((shot.subjects for shot in plan.shots if shot.id == beat.anchor_shot_id), [])),
            '起始持有人：' + json.dumps(beat.prop_holders, ensure_ascii=False) if getattr(beat, 'prop_holders', {}) else '',
            "Each listed character appears once, with the bound identity and clothing. Preserve starting object counts and holders. Clear depth and readable action space.",
            "Single full-frame image. No collage, extra body, subtitle, title, logo, border or UI text.",
        )
        if part
    )
    if beat.image_prompt:
        from shortdrama_pipeline.planning.image_prompts import checked_image_prompt
        image_prompt = checked_image_prompt(beat.image_prompt)
    if reference_records:
        image_prompt = append_reference_image_binding(image_prompt, reference_records)
        if not beat.image_prompt and str(reference_records[0].get("kind") or "") == "storyboard":
            image_prompt = "\n".join(
                [
                    "锚定图提供场景和已出现人物；身份图仅补本片段登记但锚定图中尚未出现者，不复制已有身体。",
                    image_prompt,
                ]
            )
    reference_subject_ids: list[str] = []
    for record in reference_records:
        for value in record.get("subject_ids") or []:
            subject_id = str(value or "").strip()
            if subject_id and subject_id not in reference_subject_ids:
                reference_subject_ids.append(subject_id)
        if str(record.get("kind") or "") == "subject":
            subject_id = str(record.get("id") or "").split(":", 1)[-1]
            if subject_id and subject_id not in reference_subject_ids:
                reference_subject_ids.append(subject_id)
    subjects_by_id = {
        str(getattr(subject, "id", "") or ""): subject
        for subject in (getattr(plan, "subjects", []) or [])
    }
    prompt_sidecar = keyframe_path.with_suffix(keyframe_path.suffix + ".prompt.txt")
    input_sidecar = keyframe_path.with_suffix(keyframe_path.suffix + '.inputs.json')
    signature = {'version': 1, 'prompt': image_prompt, 'references': [
        [str(path), path.stat().st_size, path.stat().st_mtime_ns] for path in references]}
    if keyframe_path.is_file() and not force:
        try:
            force = read_json(input_sidecar) != signature
        except (OSError, ValueError, TypeError):
            force = True
    reuse_legacy_anchor = bool(
        intro_cfg.get(
            "reuse_storyboard_keyframes",
            intro_cfg.get("reuse_storyboard_anchor_for_legacy_beats", False),
        )
    )
    if force:
        keyframe_path.unlink(missing_ok=True)
        prompt_sidecar.unlink(missing_ok=True)
    elif keyframe_path.exists() and not reuse_legacy_anchor and not prompt_sidecar.is_file():
        # Older dynamic-intro runs copied the storyboard anchor into every beat
        # when the planner omitted image_prompt.  Those copies have no prompt
        # sidecar, so invalidate them instead of silently presenting one source
        # image as several independently generated keyframes.
        keyframe_path.unlink(missing_ok=True)
    if not keyframe_path.exists():
        if (
            not force
            and
            anchor is not None
            and not beat.image_prompt
            and reuse_legacy_anchor
        ):
            shutil.copy2(anchor, keyframe_path)
        else:
            image_provider.generate(
                image_prompt,
                keyframe_path,
                aspect_ratio=str(
                    intro_cfg.get("aspect_ratio")
                    or plan.art_style.aspect_ratio
                    or "16:9"
                ),
                negative_prompt=plan.art_style.negative_prompt,
                reference_images=references,
                metadata={
                    "kind": "intro_beat_keyframe",
                    "authored_image_prompt": beat.image_prompt,
                    "_image_review_context": {"language": plan.voiceover_language},
                    "_run_dir": str(run_dir),
                    "id": beat_id,
                    "anchor_shot_id": str(beat.anchor_shot_id or ""),
                    "anchor_storyboard": str(anchor or ""),
                    "title": plan.title,
                    "reference_images": [str(path) for path in references],
                    "reference_ids": [
                        str(record.get("id") or "") for record in reference_records
                    ],
                    "reference_records": reference_records,
                    "subjects": list(getattr(beat, 'subject_ids', []) or reference_subject_ids),
                    "generation_contract": {
                        "identity_anchors": {
                            f"subject:{subject_id}": {
                                "name": str(
                                    getattr(subjects_by_id.get(subject_id), "name", "")
                                    or subject_id
                                )
                            }
                            for subject_id in (getattr(beat, 'subject_ids', []) or reference_subject_ids)
                        }
                    },
                },
            )
    else:
        mark_intro_activity_reused()
    if keyframe_path.is_file():
        write_json(input_sidecar, signature)
    return keyframe_path, image_prompt


def _intro_keyframe_reference_records(
    run_dir: Path,
    plan: StoryPlan,
    *,
    beat: Any,
    image_ext: str,
    max_references: int,
) -> list[dict[str, Any]]:
    """Use the anchor's actual opening cast, adding missing beat identities.

    Sending a storyboard plus separate portraits gives the edit model two
    visual occurrences of every character and can make it preserve both.  A
    one-image edit retains identity, count, scene and axis while still drawing
    a genuinely new opening keyframe.  Portraits are added only for a named
    character missing from the selected anchor.
    """
    shots = list(getattr(plan, "shots", []) or [])
    anchor_id = str(getattr(beat, "anchor_shot_id", "") or "").strip()
    anchor_shot = next(
        (shot for shot in shots if str(getattr(shot, "id", "") or "") == anchor_id),
        None,
    )
    subjects_by_id = {
        str(getattr(subject, "id", "") or ""): subject
        for subject in (getattr(plan, "subjects", []) or [])
    }
    subject_ids = list(getattr(beat, 'subject_ids', []) or getattr(anchor_shot, 'subjects', []) or [])
    if len(set(subject_ids)) != len(subject_ids) or any(sid not in subjects_by_id for sid in subject_ids):
        raise ValueError('Intro keyframe contains duplicate or unknown subject IDs')

    records: list[dict[str, Any]] = []
    anchor = _storyboard_keyframe_for_id(
        run_dir,
        plan,
        anchor_id,
        image_ext=image_ext,
    )
    opening = (getattr(anchor_shot, 'visual_directive', {}) or {}).get('opening_frame') or {}
    anchor_subject_ids = list(opening.get('subject_ids', getattr(anchor_shot, 'subjects', []) or []))
    if anchor is not None and anchor.is_file():
        records.append(
            {
                "id": f"storyboard:{anchor_id}",
                "kind": "storyboard",
                "name": anchor_id or "intro_anchor",
                "path": str(anchor),
                "subject_ids": anchor_subject_ids,
            }
        )

    for subject_id in subject_ids:
        if subject_id in anchor_subject_ids:
            continue
        subject = subjects_by_id.get(subject_id)
        path = run_dir / "assets" / "subjects" / f"{_safe_filename(subject_id)}{image_ext}"
        if subject is not None and path.is_file():
            records.append(
                {
                    "id": f"subject:{subject_id}",
                    "kind": "subject",
                    "name": str(getattr(subject, "name", "") or subject_id),
                    "path": str(path),
                }
            )
        else:
            raise ValueError(f'Intro keyframe identity reference is not ready: {subject_id}')
    if len(records) > max_references:
        raise ValueError(f'Intro keyframe needs {len(records)} references, capacity={max_references}; no identities dropped')
    return records


def _edited_intro_revision(plan: StoryPlan) -> str:
    if not plan.intro.beats_edited:
        return ""
    content = json.dumps([asdict(beat) for beat in plan.intro.beats], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _resolved_intro_beats(plan: StoryPlan, *, max_beats: int) -> list[Any]:
    planned = [
        beat for beat in plan.intro.beats if not _intro_beat_is_title_landing(beat)
    ]
    if plan.intro.beats_edited:
        return planned
    planned = planned[:max_beats]
    if len(planned) >= 2:
        return planned
    from shortdrama_pipeline.core.models import IntroBeat

    shot_by_id = {shot.id: shot for shot in plan.shots}
    candidates = [plan.intro.cold_open_shot_id, *plan.intro.flashback_shot_ids]
    for shot_id in candidates:
        shot = shot_by_id.get(str(shot_id or "").strip())
        if shot is None or any(beat.anchor_shot_id == shot.id for beat in planned):
            continue
        planned.append(
            IntroBeat(
                id=f"beat_{len(planned) + 1:02d}",
                visual=shot.description,
                visual_en=str(shot.i2v_direction_en.get("visible_action") or shot.description),
                action=shot.description,
                action_en=str(shot.i2v_direction_en.get("visible_action") or shot.video_prompt or shot.description),
                sound=str(shot.sound_cue.get("description") or "一个清晰同步的现场音效"),
                sound_en=str(shot.sound_cue_en.get("description") or "one clear synchronized diegetic sound"),
                anchor_shot_id=shot.id,
                duration_seconds=3.2,
                transition=("fadewhite", "hblur", "smoothleft")[len(planned) % 3],
            )
        )
        if len(planned) >= max(2, max_beats):
            break
    return planned


def _with_distinct_intro_anchors(plan: StoryPlan, beats: list[Any]) -> list[Any]:
    """Keep planned beats while assigning a different existing shot to each one."""
    if plan.intro.beats_edited:
        return beats
    candidates: list[str] = []
    for value in [*plan.intro.flashback_shot_ids, *(shot.id for shot in plan.shots)]:
        shot_id = str(value or "").strip()
        if shot_id and shot_id not in candidates:
            candidates.append(shot_id)

    used: set[str] = set()
    resolved: list[Any] = []
    for beat in beats:
        item = copy.deepcopy(beat)
        anchor = str(item.anchor_shot_id or "").strip()
        # An explicitly bound beat cannot be reassigned to another shot merely
        # to create visual variety: its cast and prop state belong to this anchor.
        if not getattr(item, 'subject_ids', []) and (not anchor or anchor in used):
            anchor = next((candidate for candidate in candidates if candidate not in used), anchor)
        if anchor:
            item.anchor_shot_id = anchor
            used.add(anchor)
        resolved.append(item)
    return resolved


def intro_keyframe_prefetch_specs(
    plan: StoryPlan,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Describe independently schedulable dynamic-intro keyframes.

    Each returned item has one storyboard anchor.  The web DAG can therefore
    submit it as soon as that anchor and the shared character references are
    ready, without waiting for every cover/storyboard reference.
    """
    intro_cfg = _intro_config(config)
    mode = str(intro_cfg.get("mode") or "flashback").strip().lower()
    if mode not in {
        "dynamic_sequence_i2v",
        "animated_intro_i2v",
        "multi_beat_i2v",
    }:
        return []
    language = _intro_language(plan, config)
    beats = _with_distinct_intro_anchors(
        plan,
        _resolved_intro_beats(
            plan,
            max_beats=_positive_int(intro_cfg.get("dynamic_beat_count"), default=4),
        ),
    )
    specs: list[dict[str, Any]] = []
    for index, beat in enumerate(beats, start=1):
        beat_id = _safe_filename(beat.id or f"beat_{index:02d}")
        visual = (
            (beat.visual_en if language == "en" else beat.visual)
            or beat.visual
            or beat.visual_en
        )
        action = (
            (beat.action_en if language == "en" else beat.action)
            or beat.action
            or beat.action_en
        )
        sound = (
            (beat.sound_en if language == "en" else beat.sound)
            or beat.sound
            or beat.sound_en
        )
        specs.append(
            {
                "key": f"{index:02d}_{beat_id}",
                "index": index,
                "beat": beat,
                "beat_id": beat_id,
                "anchor_shot_id": str(beat.anchor_shot_id or "").strip(),
                "visual": visual,
                "action": action,
                "sound": sound,
            }
        )
    return specs


def prefetch_intro_keyframe(
    run_dir: Path,
    plan: StoryPlan,
    *,
    config: dict[str, Any],
    image_provider: ImageProvider,
    spec: dict[str, Any],
    force: bool = False,
) -> tuple[Path, str]:
    """Generate one intro keyframe for an already-satisfied DAG node."""
    image_ext = _extension(config.get("image", {}).get("extension", ".png"), ".png")
    anchor_shot_id = str(spec.get("anchor_shot_id") or "").strip()
    if anchor_shot_id and _storyboard_keyframe_for_id(
        run_dir,
        plan,
        anchor_shot_id,
        image_ext=image_ext,
    ) is None:
        raise RuntimeError(
            f"intro keyframe dependency is not ready: {anchor_shot_id}"
        )
    return _generate_intro_beat_keyframe(
        run_dir,
        plan,
        beat=spec["beat"],
        index=int(spec["index"]),
        beat_id=str(spec["beat_id"]),
        intro_cfg=_intro_config(config),
        image_provider=image_provider,
        image_ext=image_ext,
        subject_refs=_intro_subject_references(run_dir, plan, image_ext=image_ext),
        force=force,
    )


def _storyboard_keyframe_shot_ids(
    plan: StoryPlan,
    *,
    max_keyframes: int,
) -> list[str]:
    """Select cover storyboard references without depending on file timing."""
    shot_ids = [str(shot.id) for shot in plan.shots]
    planned = [
        str(shot_id)
        for shot_id in plan.intro.flashback_shot_ids
        if str(shot_id) in shot_ids
    ]
    if planned:
        selected = planned[:max_keyframes]
        if len(selected) >= max_keyframes or max_keyframes <= 0:
            return selected
        remaining = [shot_id for shot_id in shot_ids if shot_id not in selected]
        needed = max_keyframes - len(selected)
        if needed >= len(remaining):
            return [*selected, *remaining]
        positions = [
            round(index * (len(remaining) - 1) / max(1, needed - 1))
            for index in range(needed)
        ]
        for position in positions:
            shot_id = remaining[position]
            if shot_id not in selected:
                selected.append(shot_id)
        return selected[:max_keyframes]
    if max_keyframes <= 0 or len(shot_ids) <= max_keyframes:
        return shot_ids
    if max_keyframes == 1:
        return shot_ids[:1]
    positions = [
        round(index * (len(shot_ids) - 1) / (max_keyframes - 1))
        for index in range(max_keyframes)
    ]
    selected: list[str] = []
    for position in positions:
        shot_id = shot_ids[position]
        if shot_id not in selected:
            selected.append(shot_id)
    return selected


def intro_required_storyboard_ids(
    plan: StoryPlan,
    config: dict[str, Any],
) -> list[str]:
    """Return every storyboard that must be complete before intro rendering."""
    intro_cfg = _intro_config(config)
    max_keyframes = _positive_int(
        intro_cfg.get("cover_storyboard_reference_count", intro_cfg.get("cover_reference_count")),
        default=3,
    )
    required = _storyboard_keyframe_shot_ids(plan, max_keyframes=max_keyframes)
    beats = _with_distinct_intro_anchors(
        plan,
        _resolved_intro_beats(
            plan,
            max_beats=_positive_int(intro_cfg.get("dynamic_beat_count"), default=4),
        ),
    )
    for beat in beats:
        shot_id = str(getattr(beat, "anchor_shot_id", "") or "").strip()
        if shot_id and shot_id not in required:
            required.append(shot_id)
    return required


def _intro_beat_is_title_landing(beat: Any) -> bool:
    """Title beats use explicit identifiers, not words found in action descriptions."""
    return str(getattr(beat, "id", "") or "") in {"title_landing", "title", "cover_title"}



def _intro_transition_name(value: Any) -> str:
    name = str(value or "").strip().casefold().replace("-", "_").replace(" ", "_")
    supported = {
        "fade",
        "fadeblack",
        "fadewhite",
        "fadefast",
        "dissolve",
        "hblur",
        "smoothleft",
        "smoothright",
        "wipeleft",
        "wiperight",
    }
    if name in supported:
        return name
    return {
        "hard_cut": "fadefast",
        "smash_cut": "fadefast",
        "match_cut": "dissolve",
        "whip_pan": "hblur",
        "whip_left": "smoothleft",
        "whip_right": "smoothright",
        "push_in": "dissolve",
        "push_out": "dissolve",
    }.get(name, "fadefast")


def _storyboard_keyframe_for_id(run_dir: Path, plan: StoryPlan, shot_id: str, *, image_ext: str) -> Path | None:
    target = str(shot_id or "").strip()
    for index, shot in enumerate(plan.shots, start=1):
        if shot.id == target:
            path = run_dir / "storyboard" / f"{index:03d}_{_safe_filename(shot.id)}{image_ext}"
            return path if path.exists() else None
    return None


def _intro_trim_media_commands(
    source: Path,
    output: Path,
    duration_seconds: float,
    config: dict[str, Any],
    *,
    freeze_tail_seconds: float = 0.0,
) -> tuple[list[list[str]], list[Path]]:
    ffmpeg = _ffmpeg_executable()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for dynamic intro trimming")
    duration_seconds = max(0.05, float(duration_seconds))
    freeze_tail_seconds = max(
        0.0,
        min(max(0.0, duration_seconds - 0.1), float(freeze_tail_seconds)),
    )
    commands: list[list[str]] = []
    cleanup_paths: list[Path] = []
    command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(source)]
    if freeze_tail_seconds > 0.03:
        motion_seconds = duration_seconds - freeze_tail_seconds
        source_seconds = _probe_video_duration(source)
        if source_seconds <= 0:
            raise RuntimeError(f"Cannot determine animated title video duration: {source}")
        freeze_frame = output.with_suffix(output.suffix + ".freeze.png")
        cleanup_paths.append(freeze_frame)
        fps = max(1, int(config.get("fps") or 24))
        # Preserve the complete animation in its allotted motion window. A model
        # can reveal the title late, so freezing at the window's source timestamp
        # may retain an unfinished reveal instead of the completed artwork.
        extract_command = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{max(0.0, source_seconds - 1.0 / fps):.6f}",
            "-i", str(source), "-frames:v", "1", str(freeze_frame),
        ]
        commands.append(extract_command)
        filters = (
            f"[0:v]setpts=(PTS-STARTPTS)*{min(1.0, motion_seconds / source_seconds):.9f},fps={fps},"
            f"tpad=stop_mode=clone:stop_duration={motion_seconds:.3f},"
            f"trim=duration={motion_seconds:.3f}[motion];"
            f"[1:v]trim=duration={freeze_tail_seconds:.3f},setpts=PTS-STARTPTS,fps={fps}[tail];"
            "[motion][tail]concat=n=2:v=1:a=0,"
            f"trim=duration={duration_seconds:.3f}[v]"
        )
        has_audio = _has_audio_stream(source)
        if has_audio:
            filters += (
                ";[0:a]asetpts=PTS-STARTPTS,"
                f"{_ffmpeg_atempo_chain(max(1.0, source_seconds / motion_seconds))},"
                f"atrim=duration={motion_seconds:.3f},apad,"
                f"atrim=duration={duration_seconds:.3f}[a]"
            )
        command = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(source),
            "-loop", "1", "-framerate", str(fps),
            "-t", f"{freeze_tail_seconds:.3f}", "-i", str(freeze_frame),
            "-filter_complex",
            filters,
            "-map", "[v]",
        ]
        if has_audio:
            command.extend(["-map", "[a]"])
    else:
        command.extend(["-map", "0:v:0", "-map", "0:a?"])
    command.extend(
        [
            "-t", f"{duration_seconds:.3f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "aac",
            "-movflags", "+faststart", str(output),
        ]
    )
    commands.append(command)
    return commands, cleanup_paths


def _trim_intro_media_batch(
    jobs: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    script_path: Path,
) -> None:
    parallel_commands: list[list[str]] = []
    ordered_commands: list[list[str]] = []
    cleanup_paths: list[Path] = []
    for job in jobs:
        commands, job_cleanup = _intro_trim_media_commands(
            Path(job["raw_path"]),
            Path(job["trimmed_path"]),
            float(job["target_seconds"]),
            config,
            freeze_tail_seconds=float(job.get("freeze_tail_seconds") or 0.0),
        )
        cleanup_paths.extend(job_cleanup)
        if len(commands) == 1:
            parallel_commands.extend(commands)
        else:
            # Title extraction must finish before its freeze-tail trim.
            ordered_commands.extend(commands)
    workers = max(
        1,
        min(
            len(parallel_commands) or 1,
            int(config.get("trim_parallel_workers") or 4),
        ),
    )
    try:
        _run_command_batch(
            parallel_commands,
            script_path=script_path,
            parallel_workers=workers,
            trailing_commands=ordered_commands,
            env=_ffmpeg_env(),
            srun=_srun_config(config),
            job_name="shortdrama_intro_trim_batch",
        )
    finally:
        for cleanup_path in cleanup_paths:
            cleanup_path.unlink(missing_ok=True)


def _trim_intro_media(
    source: Path,
    output: Path,
    duration_seconds: float,
    config: dict[str, Any],
    *,
    freeze_tail_seconds: float = 0.0,
) -> None:
    commands, cleanup_paths = _intro_trim_media_commands(
        source,
        output,
        duration_seconds,
        config,
        freeze_tail_seconds=freeze_tail_seconds,
    )
    try:
        for index, command in enumerate(commands):
            _run_command(
                command,
                env=_ffmpeg_env(),
                srun=_srun_config(config),
                job_name=(
                    "shortdrama_intro_freeze_frame"
                    if len(commands) > 1 and index == 0
                    else "shortdrama_intro_trim"
                ),
            )
    finally:
        for cleanup_path in cleanup_paths:
            cleanup_path.unlink(missing_ok=True)


def _intro_anchor_keyframe(run_dir: Path, plan: StoryPlan, *, image_ext: str) -> Path | None:
    preferred = str(plan.intro.cold_open_shot_id or "").strip()
    candidates = [preferred, *plan.intro.flashback_shot_ids, *(shot.id for shot in plan.shots)]
    index_by_id = {shot.id: index for index, shot in enumerate(plan.shots, start=1)}
    for shot_id in candidates:
        index = index_by_id.get(shot_id)
        if index is None:
            continue
        path = run_dir / "storyboard" / f"{index:03d}_{_safe_filename(shot_id)}{image_ext}"
        if path.exists():
            return path
    return None


def _intro_video_inputs(
    run_dir: Path, plan: StoryPlan, *, config: dict[str, Any], image_ext: str,
    beat: Any = None, anchor_path: Path | None = None,
) -> tuple[list[Path], dict[str, Any]]:
    """Bind this beat's cast, never the global cover cast, to ordered pictures."""
    from shortdrama_pipeline.production.references import (
        _asset_reference_records_with_views, video_identity_reference,
    )

    anchor_id = str(getattr(beat, "anchor_shot_id", "") or "")
    anchor_shot = next((shot for index, shot in enumerate(plan.shots, 1)
                        if shot.id == anchor_id or (anchor_path is not None and
                            Path(anchor_path) == run_dir / "storyboard" /
                            f"{index:03d}_{_safe_filename(shot.id)}{image_ext}")), None)
    opening = (getattr(anchor_shot, "visual_directive", {}) or {}).get("opening_frame") or {}
    cast = list(getattr(beat, "subject_ids", []) or
                opening.get("subject_ids", getattr(anchor_shot, "subjects", []) or []))
    by_id = {subject.id: subject for subject in plan.subjects}
    if len(set(cast)) != len(cast) or any(sid not in by_id for sid in cast):
        raise ValueError("Intro video contains duplicate or unknown character IDs")
    from shortdrama_pipeline.planning.reference_budget import video_reference_limit

    capacity = video_reference_limit(config)
    if capacity is not None and len(cast) > capacity:
        raise ValueError(f"Intro video needs {len(cast)} character references, capacity={capacity}; no identities dropped")
    records = []
    for sid in cast if capacity is not None else ():
        subject = by_id[sid]
        source = _asset_reference_records_with_views(
            kind="subject", reference_id=sid, name=subject.name, role="visible_identity",
            primary_path=run_dir / "assets" / "subjects" / f"{_safe_filename(sid)}{image_ext}",
            subject=subject,
        )[0]
        records.append({**video_identity_reference(run_dir, source),
                        "required_for_visible_identity": True})
    metadata: dict[str, Any] = {
        "subject_ids": cast, "reference_bindings": records,
        "strict_visible_reference_binding": capacity is not None,
    }
    if beat is not None:
        # These are authored facts, not another hand-written H3 prompt. The
        # existing compiler sees the keyframe for multi-character grounding.
        metadata.update(
            description=beat.action or beat.visual,
            visual_directive={"opening_frame": {
                "subject_ids": cast, "description": beat.visual,
                "prop_holders": dict(getattr(beat, "prop_holders", {}) or {}),
            }},
            sound_cue={"effects": [beat.sound]} if beat.sound else {},
        )
    return [Path(record["path"]) for record in records], metadata


def _intro_subject_references(run_dir: Path, plan: StoryPlan, *, image_ext: str) -> list[Path]:
    references: list[Path] = []
    for subject in _rank_cover_subjects(plan)[:2]:
        path = run_dir / "assets" / "subjects" / f"{_safe_filename(subject.id)}{image_ext}"
        if path.exists():
            references.append(path)
    return references


def _finalize_refined_intro(
    result: AssetResult,
    *,
    audio_path: Path | None,
    config: dict[str, Any],
) -> AssetResult:
    """Append text-bearing title art and narration only after LTX refinement."""
    intro_cfg = _intro_config(config)
    output_path = result.path
    title_value = str(result.metadata.get("post_refiner_title_clip") or "").strip()
    title_clip = Path(title_value) if title_value else None
    working_path = output_path

    if title_clip is not None and _valid_intro_video(title_clip):
        joined_path = output_path.with_name(f"{output_path.stem}.post_refiner_title{output_path.suffix}")
        join_cfg = {
            **intro_cfg,
            "transition": {
                "enabled": True,
                "model_selected": True,
                "duration_seconds": float(intro_cfg.get("transition_duration_seconds", 0.14)),
                "types": ["fadeblack"],
            },
            "audio_normalization": {
                "enabled": True,
                "target_i": -18.0,
                "target_lra": 11.0,
                "target_tp": -2.0,
            },
        }
        FFmpegVideoJoiner(join_cfg).concat(
            [working_path, title_clip],
            joined_path,
            metadata={"intro_mode": "dynamic_sequence_i2v", "post_refiner_title": True},
        )
        shutil.move(str(joined_path), str(output_path))
        working_path = output_path

    narration = audio_path
    if narration is None:
        narration_value = str(result.metadata.get("post_refiner_audio_path") or "").strip()
        narration = Path(narration_value) if narration_value else None
    if narration is not None and narration.is_file():
        lead = max(0.0, float(intro_cfg.get("audio_lead_in_seconds", 0.08)))
        tail = max(0.2, float(intro_cfg.get("audio_tail_silence_seconds", 0.25)))
        duration = max(
            _probe_video_duration(working_path),
            _probe_duration(narration) + lead + tail,
        )
        narrated_path = output_path.with_name(f"{output_path.stem}.post_refiner_narrated{output_path.suffix}")
        _mix_intro_narration(
            working_path,
            narration,
            narrated_path,
            duration_seconds=duration,
            lead_seconds=lead,
            config=intro_cfg,
        )
        shutil.move(str(narrated_path), str(output_path))

    return AssetResult(
        path=output_path,
        provider=f"{result.provider}+post_refiner_intro",
        kind=result.kind,
        metadata={
            **result.metadata,
            "post_refiner_title_applied": bool(title_clip and title_clip.is_file()),
            "post_refiner_narration_applied": bool(narration and narration.is_file()),
            "subtitle_already_burned": False,
            "duration_seconds": _probe_video_duration(output_path),
        },
    )


def _mix_intro_narration(
    video_path: Path,
    audio_path: Path,
    output_path: Path,
    *,
    duration_seconds: float,
    lead_seconds: float,
    config: dict[str, Any],
) -> None:
    ffmpeg = _ffmpeg_executable()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for dynamic intro narration")
    delay_ms = max(0, int(round(lead_seconds * 1000)))
    has_native = _has_audio_stream(video_path)
    source_duration = _probe_video_duration(video_path)
    extension = max(0.0, duration_seconds - source_duration)
    video_filter = (
        f"tpad=stop_mode=clone:stop_duration={extension:.3f},"
        f"trim=duration={duration_seconds:.3f},setpts=PTS-STARTPTS"
        if extension > 0.03
        else f"trim=duration={duration_seconds:.3f},setpts=PTS-STARTPTS"
    )
    preserve_native_audio = bool(config.get("preserve_native_audio_under_narration", False))
    if has_native and preserve_native_audio:
        native_preroll_mute = max(
            0.0,
            min(
                duration_seconds,
                float(config.get("native_audio_preroll_mute_seconds", 0.0) or 0.0),
            ),
        )
        if native_preroll_mute > 0.01:
            fade_end = min(duration_seconds, native_preroll_mute + 0.12)
            native_audio_filter = (
                "volume='if(lt(t\\,"
                f"{native_preroll_mute:.3f}"
                ")\\,0\\,if(lt(t\\,"
                f"{fade_end:.3f}"
                ")\\,0.78*(t-"
                f"{native_preroll_mute:.3f}"
                ")/0.120\\,0.78))':eval=frame"
            )
        else:
            native_audio_filter = "volume=0.78"
        native_source = (
            f"[0:a]{native_audio_filter},apad,atrim=duration={duration_seconds:.3f}[a0];"
        )
        narration_source = (
            f"[1:a]adelay={delay_ms}|{delay_ms},volume=1.0,apad,"
            f"atrim=duration={duration_seconds:.3f}"
        )
        if bool(config.get("native_audio_sidechain_ducking", False)):
            graph = (
                native_source
                + narration_source
                + ",asplit=2[a1sc][a1];"
                "[a0][a1sc]sidechaincompress="
                "threshold=0.012:ratio=20:attack=5:release=220:makeup=1[a0duck];"
                "[a0duck][a1]amix=inputs=2:duration=longest:"
                "dropout_transition=0:normalize=0,"
                f"atrim=duration={duration_seconds:.3f},alimiter=limit=0.95[a]"
            )
        else:
            graph = (
                native_source
                + narration_source
                + "[a1];[a0][a1]amix=inputs=2:duration=longest:"
                "dropout_transition=0:normalize=0,"
                f"atrim=duration={duration_seconds:.3f},alimiter=limit=0.95[a]"
            )
    else:
        graph = (
            f"[1:a]adelay={delay_ms}|{delay_ms},apad,atrim=duration={duration_seconds:.3f},"
            "alimiter=limit=0.95[a]"
        )
    # Replacing the video invalidates any sidecar left by an earlier subtitle burn.
    # Remove it so the following burn cannot mistake stale metadata for rendered text.
    output_path.with_suffix(".ass").unlink(missing_ok=True)
    _run_command(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video_path), "-i", str(audio_path),
            "-filter_complex", f"[0:v]{video_filter}[v];{graph}",
            "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "aac",
            "-t", f"{duration_seconds:.3f}", "-movflags", "+faststart", str(output_path),
        ],
        env=_ffmpeg_env(),
        srun=_srun_config(config),
        job_name="shortdrama_intro_audio",
    )


def _fit_intro_audio_to_visual_duration(
    audio_path: Path,
    *,
    target_duration_seconds: float,
    config: dict[str, Any],
) -> float:
    """Compress a modest TTS overrun and keep character timestamps in lockstep."""
    duration = _probe_duration(audio_path)
    target = max(0.5, float(target_duration_seconds or 0.0))
    if not bool(config.get("fit_audio_to_visual_duration", True)) or duration <= target + 0.04:
        return duration
    tempo = duration / target
    maximum = max(1.0, min(2.0, float(config.get("max_audio_fit_speed", 1.25) or 1.25)))
    if tempo > maximum:
        return duration
    ffmpeg = _ffmpeg_executable()
    if ffmpeg is None:
        return duration
    temp_path = audio_path.with_name(f"{audio_path.stem}.fit_tmp{audio_path.suffix}")
    temp_path.unlink(missing_ok=True)
    _run_command(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(audio_path),
            "-filter:a",
            f"atempo={tempo:.6f}",
            str(temp_path),
        ],
        env=_ffmpeg_env(),
        srun=_srun_config(config),
        job_name="shortdrama_intro_audio_fit",
    )
    if not temp_path.is_file() or temp_path.stat().st_size <= 0:
        temp_path.unlink(missing_ok=True)
        return duration
    temp_path.replace(audio_path)
    alignment_path = audio_path.with_name("000_intro_alignment.json")
    if alignment_path.is_file():
        try:
            payload = json.loads(alignment_path.read_text(encoding="utf-8"))
            _scale_intro_alignment_times(payload, tempo)
            payload["audio_fit"] = {
                "source_duration_seconds": duration,
                "target_duration_seconds": target,
                "tempo": tempo,
            }
            alignment_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    return _probe_duration(audio_path) or target


def _scale_intro_alignment_times(payload: Any, tempo: float) -> None:
    if tempo <= 0:
        return
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in {"character_start_times_seconds", "character_end_times_seconds"} and isinstance(value, list):
                payload[key] = [float(item) / tempo for item in value]
            elif key != "audio_fit":
                _scale_intro_alignment_times(value, tempo)
    elif isinstance(payload, list):
        for item in payload:
            _scale_intro_alignment_times(item, tempo)


def intro_narration_text(
    plan: StoryPlan,
    config: dict[str, Any],
    *,
    language: str | None = None,
) -> str:
    narration_zh, narration_en = _intro_narration_pair_without_cover_title(plan)
    if (language or _intro_language(plan, config)).strip().lower().startswith("en"):
        planned = narration_en
    else:
        planned = narration_zh
    if planned:
        return planned
    intro_cfg = _intro_config(config)
    template = str(
        intro_cfg.get("narration_template")
        or "{hook}"
    )
    brief_source = str(plan.summary or plan.request or plan.title).strip()
    brief = _clip_text(
        brief_source,
        _positive_int(intro_cfg.get("narration_summary_max_chars"), default=36),
    )
    hook = _intro_hook(plan, intro_cfg, brief)
    rendered = template.format(
        title=plan.title,
        request=plan.request,
        summary=plan.summary,
        brief=brief,
        hook=hook,
    ).strip()
    return _strip_spoken_title_phrases(
        rendered,
        [
            str(getattr(plan.intro, "cover_title", "") or ""),
            str(getattr(plan, "title", "") or ""),
        ],
    ) or _strip_spoken_title_phrases(hook, [str(getattr(plan, "title", "") or "")])


def _spoken_title_key(text: str) -> str:
    return re.sub(r"[^\u3400-\u9fffA-Za-z0-9]+", "", str(text or "")).casefold()


def _strip_spoken_title_phrases(text: str, titles: list[str]) -> str:
    """Remove whole narration sentences that read a visible title aloud."""
    sentences = _intro_sentence_parts(text)
    title_keys = {
        key
        for key in (_spoken_title_key(title) for title in titles)
        if len(key) >= 4
    }
    if not sentences or not title_keys:
        return " ".join(str(text or "").split()).strip()
    kept = [
        sentence
        for sentence in sentences
        if not any(key in _spoken_title_key(sentence) for key in title_keys)
    ]
    return "".join(kept).strip()


def _intro_narration_pair_without_cover_title(plan: StoryPlan) -> tuple[str, str]:
    """Keep bilingual intro narration aligned while omitting visual title lines."""
    intro = getattr(plan, "intro", None)
    narration_zh = " ".join(
        str(getattr(intro, "narration", "") or "").split()
    ).strip()
    narration_en = " ".join(
        str(getattr(intro, "narration_en", "") or "").split()
    ).strip()
    zh_parts = _intro_sentence_parts(narration_zh)
    en_parts = _intro_sentence_parts(narration_en)
    title_keys = {
        key
        for key in (
            _spoken_title_key(getattr(intro, "cover_title", "")),
        )
        if len(key) >= 4
    }
    removed = {
        index
        for index, sentence in enumerate(zh_parts)
        if any(key in _spoken_title_key(sentence) for key in title_keys)
    }
    if not removed:
        return narration_zh, narration_en
    narration_zh = "".join(
        sentence for index, sentence in enumerate(zh_parts) if index not in removed
    ).strip()
    # Enrichment writes aligned bilingual sentences. Removing the matching
    # indices prevents English subtitles from displaying a title that the
    # Chinese narration no longer speaks.
    if len(en_parts) == len(zh_parts):
        narration_en = " ".join(
            sentence for index, sentence in enumerate(en_parts) if index not in removed
        ).strip()
    return narration_zh, narration_en


def _intro_language(plan: StoryPlan, config: dict[str, Any]) -> str:
    intro_cfg = _intro_config(config)
    tts_cfg = config.get("tts") if isinstance(config.get("tts"), dict) else {}
    value = (
        getattr(plan, "voiceover_language", "")
        or getattr(plan, "subtitle_language", "")
        or intro_cfg.get("language")
        or tts_cfg.get("language_code")
        or "zh"
    )
    return "en" if str(value).strip().lower().startswith("en") else "zh"


def _intro_title_subtitle_alignment(
    cover_path: Path,
    intro_cfg: dict[str, Any],
    *,
    fallback_alignment: int | None = None,
) -> int:
    """Use the existing cover inspection, never a guess about title wording."""
    configured = intro_cfg.get("title_subtitle_alignment")
    if configured in (2, 8):
        return int(configured)
    saved = _saved_intro_asset(cover_path) if cover_path.is_file() else {}
    metadata = saved.get("metadata")
    cover_qa = metadata.get("cover_text_qa") if isinstance(metadata, dict) else {}
    if isinstance(cover_qa, dict) and cover_qa.get("subtitle_alignment") in (2, 8):
        return int(cover_qa["subtitle_alignment"])
    if fallback_alignment in (2, 8):
        return int(fallback_alignment)
    # Uninspected or legacy covers retain ordinary bottom subtitles; do not
    # unconditionally move them onto the top title region.
    return 2


def _burn_intro_subtitles(
    result: AssetResult,
    plan: StoryPlan,
    config: dict[str, Any],
) -> AssetResult:
    if bool(result.metadata.get("subtitle_already_burned", False)):
        return result
    intro_cfg = _intro_config(config)
    if str(intro_cfg.get("subtitle_mode", "none")).strip().lower() != "burn":
        return result
    text = intro_narration_text(plan, config)
    if not text:
        return result
    ass_path = result.path.with_suffix(".ass")
    if not ass_path.exists():
        duration = _probe_duration(result.path)
        lead = max(0.0, float(intro_cfg.get("audio_lead_in_seconds", 0.0)))
        tail = max(0.0, float(intro_cfg.get("audio_tail_silence_seconds", 0.15)))
        title_card = max(
            0.0,
            float(
                result.metadata.get("title_card_seconds")
                or (
                    intro_cfg.get("title_card_seconds", 0.0)
                    if str(intro_cfg.get("mode") or "").strip().lower()
                    in {
                        "cinematic_i2v",
                        "dynamic_i2v",
                        "cold_open_i2v",
                        "dynamic_sequence_i2v",
                        "animated_intro_i2v",
                        "multi_beat_i2v",
                    }
                    else 0.0
                )
            ),
        )
        try:
            cue_start = min(lead, max(0.0, duration - 0.02))
            audio_path = Path(str(result.metadata.get("audio_path") or ""))
            audio_duration = _probe_duration(audio_path) if audio_path.is_file() else 0.0
            alignment_payload: dict[str, Any] = {}
            alignment_path = audio_path.with_name("000_intro_alignment.json") if audio_path.is_file() else None
            if alignment_path is not None and alignment_path.is_file():
                loaded = json.loads(alignment_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    alignment_payload = loaded
            # Narration prefetch may finish before production-plan enrichment
            # changes the intro copy. Subtitle cues must follow the audio that
            # was actually synthesized, whose exact text is stored alongside
            # the ElevenLabs alignment.
            cue_plan = plan
            aligned_request_text = str(alignment_payload.get("request_text") or "").strip()
            if aligned_request_text:
                cue_plan = copy.deepcopy(plan)
                if _intro_language(plan, config) == "en":
                    cue_plan.intro.narration_en = aligned_request_text
                else:
                    cue_plan.intro.narration = aligned_request_text
            # Keep all narration captions without assuming that the cover
            # title is in the lower half. Reuse its existing layout inspection.
            subtitle_end = max(lead + 0.01, duration - tail)
            cue_end = (
                min(subtitle_end, lead + audio_duration)
                if audio_duration > 0
                else subtitle_end
            )
            title_card_start = (
                max(lead, duration - title_card)
                if title_card > 0.0
                else None
            )
            burn_subtitle_cues(
                result.path,
                _intro_subtitle_cues(
                    cue_plan,
                    config,
                    start_seconds=cue_start,
                    end_seconds=cue_end,
                    beat_count=int(result.metadata.get("beat_count") or len(plan.intro.beats) or 1),
                    alignment_payload=alignment_payload,
                    title_card_start_seconds=title_card_start,
                    title_card_alignment=_intro_title_subtitle_alignment(
                        Path(str(result.metadata.get("cover_path") or "")), intro_cfg,
                        fallback_alignment=result.metadata.get("title_subtitle_alignment"),
                    ),
                ),
                config=intro_cfg,
            )
        except CancelledError:
            raise
        except Exception as error:
            _check_intro_cancelled(config)
            print(f"[intro] subtitle burn failed; preserving flashback intro: {error}", flush=True)
            return AssetResult(
                path=result.path,
                provider=result.provider,
                kind=result.kind,
                metadata={
                    **result.metadata,
                    "subtitle": text,
                    "subtitle_mode": "burn_failed",
                    "subtitle_error": f"{type(error).__name__}: {error}",
                },
            )
    return AssetResult(
        path=result.path,
        provider=result.provider,
        kind=result.kind,
        metadata={
            **result.metadata,
            "subtitle": text,
            "subtitle_mode": "burn",
            "subtitle_already_burned": True,
        },
    )


def _intro_subtitle_cues(
    plan: StoryPlan,
    config: dict[str, Any],
    *,
    start_seconds: float,
    end_seconds: float,
    beat_count: int,
    alignment_payload: dict[str, Any] | None = None,
    title_card_start_seconds: float | None = None,
    title_card_alignment: int = 2,
) -> list[dict[str, Any]]:
    """Split intro narration into short bilingual cues that follow visual beats."""
    intro_cfg = _intro_config(config)
    text_zh, text_en = _intro_narration_pair_without_cover_title(plan)
    language = _intro_language(plan, config)
    spoken = text_en if language == "en" else text_zh
    if not spoken:
        return []

    duration = max(0.01, float(end_seconds) - float(start_seconds))
    max_cues = max(1, int(intro_cfg.get("subtitle_max_cues") or 4))
    max_page_seconds = max(1.4, float(intro_cfg.get("subtitle_max_page_seconds") or 3.4))
    if language == "en":
        spoken_units = max(1, len(re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", spoken)))
        density_parts = max(1, (spoken_units + 9) // 10)
    else:
        spoken_units = max(1, len(re.findall(r"[\u3400-\u9fff]", spoken)))
        density_parts = max(1, (spoken_units + 17) // 18)
    time_parts = max(1, int((duration + max_page_seconds - 0.001) // max_page_seconds))
    part_count = min(max_cues, max(1, int(beat_count or 1)), max(density_parts, time_parts))
    aligned_zh_sentences = _intro_sentence_parts(text_zh)
    aligned_en_sentences = _intro_sentence_parts(text_en)
    use_sentence_alignment = bool(
        part_count > 1
        and len(aligned_zh_sentences) == part_count
        and len(aligned_en_sentences) == part_count
    )
    if part_count == 1:
        zh_parts = [text_zh]
        en_parts = [text_en]
    elif use_sentence_alignment:
        zh_parts = aligned_zh_sentences
        en_parts = aligned_en_sentences
    else:
        zh_parts = _balanced_bilingual_text_parts(text_zh, part_count, latin=False)
        zh_weights = [max(1, len(re.sub(r"\s+", "", part))) for part in zh_parts]
        total_zh = max(1, sum(zh_weights))
        consumed = 0
        ratios: list[float] = []
        for weight in zh_weights[:-1]:
            consumed += weight
            ratios.append(consumed / total_zh)
        en_parts = _balanced_latin_text_parts_by_ratios(text_en, ratios)
    # A Chinese-only plan legitimately has no English narration. Keep one
    # empty translation slot per Chinese cue; otherwise ``zip`` silently
    # truncates the subtitle timeline to the single empty English part.
    if not text_en:
        en_parts = [""] * len(zh_parts)

    weights = [
        max(1, len(en_part.split()) if language == "en" else len(re.sub(r"\s+", "", zh_part)))
        for zh_part, en_part in zip(zh_parts, en_parts)
    ]
    total_weight = max(1, sum(weights))
    speaker = str(intro_cfg.get("speaker") or "Narrator")
    spoken_parts = en_parts if language == "en" else zh_parts
    aligned_ranges = _intro_aligned_part_ranges(spoken_parts, alignment_payload or {})
    cues: list[dict[str, Any]] = []
    cursor = float(start_seconds)
    for index, (zh_part, en_part, weight) in enumerate(zip(zh_parts, en_parts, weights)):
        proportional_end = (
            float(end_seconds)
            if index == len(weights) - 1
            else cursor + duration * weight / total_weight
        )
        aligned_range = aligned_ranges[index] if index < len(aligned_ranges) else None
        if aligned_range is not None:
            aligned_start = float(start_seconds) + aligned_range[0]
            if aligned_start >= float(end_seconds) - 0.01:
                continue
            cue_start = max(float(start_seconds), aligned_start)
            cue_end = min(float(end_seconds), float(start_seconds) + aligned_range[1] + 0.12)
            next_aligned = aligned_ranges[index + 1] if index + 1 < len(aligned_ranges) else None
            if next_aligned is not None:
                cue_end = min(cue_end, float(start_seconds) + next_aligned[0])
        else:
            cue_start = cursor
            cue_end = proportional_end
        final_cue_end = min(float(end_seconds), max(cue_start + 0.12, cue_end))
        cue = {
            "speaker": speaker,
            "text": en_part if language == "en" else zh_part,
            "text_zh": zh_part,
            "text_en": en_part,
            "language": language,
            "start_seconds": round(cue_start, 3),
            "end_seconds": round(final_cue_end, 3),
            "timing_source": "elevenlabs_character_alignment" if aligned_range is not None else "intro_semantic_progress",
        }
        if (
            title_card_start_seconds is not None
            and final_cue_end > float(title_card_start_seconds) + 0.01
        ):
            # A cue can straddle the start of the title card. Only move the
            # overlapping portion, not the same text over earlier intro shots.
            boundary = float(title_card_start_seconds)
            if title_card_alignment == 8 and cue_start + 0.01 < boundary < final_cue_end - 0.01:
                cues.append({**cue, "end_seconds": round(boundary, 3)})
                cue["start_seconds"] = round(boundary, 3)
            cue["ass_alignment"] = 8 if title_card_alignment == 8 else 2
            cue["placement_reason"] = "avoid_title_card_overlap"
        cues.append(cue)
        cursor = proportional_end
    return cues


def _intro_aligned_part_ranges(
    parts: list[str],
    payload: dict[str, Any],
) -> list[tuple[float, float] | None]:
    alignment = payload.get("normalized_alignment") if isinstance(payload.get("normalized_alignment"), dict) else payload.get("alignment")
    if not isinstance(alignment, dict):
        return [None] * len(parts)
    chars = alignment.get("characters") if isinstance(alignment.get("characters"), list) else []
    starts = alignment.get("character_start_times_seconds")
    ends = alignment.get("character_end_times_seconds")
    if not chars or not isinstance(starts, list) or not isinstance(ends, list):
        return [None] * len(parts)
    length = min(len(chars), len(starts), len(ends))
    text = "".join(str(char) for char in chars[:length])
    ranges: list[tuple[float, float] | None] = []
    cursor = 0
    for part in parts:
        start_index = text.find(part, cursor)
        if start_index < 0:
            ranges.append(None)
            continue
        end_index = start_index + len(part)
        timed_indices = [
            index
            for index in range(start_index, min(end_index, length))
            if str(chars[index]).strip()
            and isinstance(starts[index], (int, float))
            and isinstance(ends[index], (int, float))
        ]
        if not timed_indices:
            ranges.append(None)
            continue
        ranges.append((float(starts[timed_indices[0]]), float(ends[timed_indices[-1]])))
        cursor = end_index
    return ranges


def _intro_sentence_parts(text: str) -> list[str]:
    """Keep bilingual intro captions paired when both plans use aligned sentences."""
    cleaned = " ".join(str(text or "").split()).strip()
    if not cleaned:
        return []
    parts = [
        match.group(0).strip()
        for match in re.finditer(r"[^。！？!?.]+[。！？!?.]?", cleaned)
        if match.group(0).strip()
    ]
    return parts


def _valid_intro_video(path: Path) -> bool:
    try:
        return (
            path.exists()
            and path.stat().st_size > 1024
            and _probe_duration(path) > 0.05
            and _probe_video_duration(path) > 0.05
        )
    except Exception:
        return False


def _intro_hook(plan: StoryPlan, intro_cfg: dict[str, Any], brief: str) -> str:
    max_chars = _positive_int(intro_cfg.get("narration_hook_max_chars"), default=44)
    configured = str(intro_cfg.get("narration_hook") or "").strip()
    if configured:
        return _clip_text(configured, max_chars)

    hook = _first_hook_sentence(plan.summary or plan.request or brief)
    return _clip_text(hook, max_chars)


def _first_hook_sentence(text: str) -> str:
    cleaned = str(text or "").strip()
    if not cleaned:
        return "开局跌到谷底，下一秒翻盘机会出现。"

    parts = [
        part.strip(" ，,。！？!?；;：:")
        for part in re.split(r"[。！？!?；;]\s*", cleaned)
        if part.strip(" ，,。！？!?；;：:")
    ]
    if not parts:
        return cleaned

    return _ensure_sentence_punctuation(parts[0])


def intro_transition_spec(plan: StoryPlan) -> dict[str, Any]:
    next_id = plan.shots[0].id if plan.shots else ""
    return {
        "from_shot_id": "intro",
        "to_shot_id": next_id,
        "type": "fade",
        "source": "config",
        "reason": "开场闪回片段自然淡入第一幕。",
    }


def _intro_config(config: dict[str, Any]) -> dict[str, Any]:
    intro_cfg = config.get("intro")
    intro_cfg = intro_cfg if isinstance(intro_cfg, dict) else {}
    i2v_cfg = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
    merged = {
        "width": int(intro_cfg.get("width") or i2v_cfg.get("width") or 1440),
        "height": int(intro_cfg.get("height") or i2v_cfg.get("height") or 1080),
        "fps": int(intro_cfg.get("fps") or i2v_cfg.get("fps") or 30),
        **intro_cfg,
    }
    for key in (
        "font_name",
        "font_file",
        "subtitle_bilingual",
        "subtitle_english_font_scale",
    ):
        if not merged.get(key) and i2v_cfg.get(key):
            merged[key] = i2v_cfg[key]
    return merged


def _storyboard_keyframes(
    run_dir: Path,
    plan: StoryPlan,
    *,
    image_ext: str,
    max_keyframes: int,
) -> list[Path]:
    by_id = {
        shot.id: run_dir / "storyboard" / f"{index:03d}_{_safe_filename(shot.id)}{image_ext}"
        for index, shot in enumerate(plan.shots, start=1)
    }
    return [
        by_id[shot_id]
        for shot_id in _storyboard_keyframe_shot_ids(plan, max_keyframes=max_keyframes)
        if shot_id in by_id and by_id[shot_id].exists()
    ]


def _cover_qwen_reference_records(
    run_dir: Path,
    plan: StoryPlan,
    *,
    storyboard_references: list[Path],
    image_ext: str,
    max_subjects: int,
    max_references: int,
) -> list[dict[str, Any]]:
    """Give Qwen one cover canvas, then only missing character identities.

    A storyboard plus portraits of characters already visible in that
    storyboard gives an image model multiple visual instances of one identity.
    A portraits-first budget can also leave no room for the story's objects.
    Keep one accepted frame and add full character references only for missing
    cover identities. The cover itself is newly drawn, not a reused frame.
    """
    max_references = max(1, max_references)
    target_subjects = _rank_cover_subjects(plan)[: max(0, max_subjects)]
    target_subject_ids = [str(subject.id) for subject in target_subjects]
    path_to_shot = {
        str(
            (
                run_dir
                / "storyboard"
                / f"{index:03d}_{_safe_filename(shot.id)}{image_ext}"
            ).resolve()
        ): shot
        for index, shot in enumerate(plan.shots, start=1)
    }
    records: list[dict[str, Any]] = []
    anchor_subject_ids: list[str] = []
    anchor_path = next(
        (path for path in storyboard_references if path.is_file()),
        None,
    )
    if anchor_path is not None:
        resolved = str(anchor_path.resolve())
        anchor_shot = path_to_shot.get(resolved)
        opening = (getattr(anchor_shot, 'visual_directive', {}) or {}).get('opening_frame') or {}
        absent = set(opening.get('absent_subject_ids') or []) | set(opening.get('offscreen_subject_ids') or [])
        visible_ids = opening.get('subject_ids', getattr(anchor_shot, 'subjects', []) or [])
        anchor_subject_ids = [
            str(value or "").strip()
            for value in visible_ids
            if str(value or "").strip() and str(value) not in absent
        ]
        records.append(
            {
                "kind": "storyboard",
                "id": f"storyboard:{getattr(anchor_shot, 'id', 'cover_anchor')}",
                "name": "封面剧情参考帧",
                "role": "character, object and scene continuity for a newly composed cover",
                "path": resolved,
                "required": True,
                "subject_ids": [identity for identity in anchor_subject_ids if identity in target_subject_ids],
                "usage": "preserve the selected cover identities and story objects; recompose without copying extra people",
            }
        )

    for subject in target_subjects:
        subject_id = str(subject.id)
        if subject_id in anchor_subject_ids or len(records) >= max_references:
            continue
        path = run_dir / "assets" / "subjects" / f"{_safe_filename(subject_id)}{image_ext}"
        if not path.is_file():
            continue
        records.append(
            {
                "kind": "subject",
                "id": f"subject:{subject_id}",
                "name": subject.name or subject_id,
                "role": subject.role,
                "path": str(path.resolve()),
                "required": True,
                "usage": "identity only; add this missing character exactly once",
            }
        )
    return records[:max_references]


def _cover_reference_records(
    run_dir: Path,
    plan: StoryPlan,
    *,
    storyboard_references: list[Path],
    image_ext: str,
    max_subjects: int,
    max_references: int,
) -> list[dict[str, Any]]:
    """Keep full identity boards, including for back-facing people, plus story context."""
    limit = max(1, max_references)
    records: list[dict[str, Any]] = []
    for subject in _rank_cover_subjects(plan)[:max(0, max_subjects)]:
        path = run_dir/'assets'/'subjects'/f'{_safe_filename(subject.id)}{image_ext}'
        if not path.is_file():
            continue
        records.append({'kind':'subject', 'id':subject.id, 'name':subject.name or subject.id,
            'role':subject.role, 'path':str(path.resolve()), 'required':True,
            'usage':'preserve identity, face, hair and clothing; do not copy the reference-sheet layout'})
        if len(records) >= limit:
            break
    shot_ids = {str((run_dir/'storyboard'/f'{index:03d}_{_safe_filename(shot.id)}{image_ext}').resolve()):shot.id
                for index, shot in enumerate(plan.shots, 1)}
    for path in storyboard_references:
        if len(records) >= limit:
            break
        if not path.is_file():
            continue
        resolved = str(path.resolve())
        records.append({'kind':'continuity', 'id':shot_ids.get(resolved, 'cover_storyboard'),
            'name':'封面剧情参考帧', 'role':'story objects and scene context; character identity follows its board',
            'path':resolved, 'required':False,
            'usage':'preserve the story objects and scene appearance; recompose only the selected cover cast'})
    if storyboard_references and not any(r['kind']=='continuity' for r in records):
        print('[intro] cover reference budget is filled by identity boards; no slot remains for story context', flush=True)
    return records


def _rank_cover_subjects(plan: StoryPlan) -> list[Any]:
    shot_frequency = {subject.id: 0 for subject in plan.subjects}
    flashback_ids = set(plan.intro.flashback_shot_ids)
    flashback_frequency = {subject.id: 0 for subject in plan.subjects}
    priority_frequency = {subject.id: 0 for subject in plan.subjects}
    shot_by_id = {shot.id: shot for shot in plan.shots}
    priority_shot = shot_by_id.get(str(plan.intro.cold_open_shot_id or "").strip())
    if priority_shot is None:
        priority_shot = next(
            (shot_by_id.get(shot_id) for shot_id in plan.intro.flashback_shot_ids if shot_by_id.get(shot_id)),
            None,
        )
    if priority_shot is None:
        # Legacy plans may not carry ``cold_open_shot_id`` even though the
        # cover selector can resolve one concrete action from the title.  The
        # action actor and its target must outrank globally frequent cast;
        # otherwise a perfectly grounded title change can retain stale
        # references and make the image model swap who performs the action.
        cover_action = cover_visual_action_contract(plan)
        priority_shot = next(
            (
                shot
                for shot in plan.shots[:8]
                if _static_cover_action_contract(
                    str(shot.description or "").strip()
                ) == cover_action
            ),
            None,
        )
    if priority_shot is not None:
        for subject_id in priority_shot.subjects:
            if subject_id in priority_frequency:
                priority_frequency[subject_id] += 1
    for shot in plan.shots:
        for subject_id in shot.subjects:
            if subject_id in shot_frequency:
                shot_frequency[subject_id] += 1
                if shot.id in flashback_ids:
                    flashback_frequency[subject_id] += 1

    pov_id = str(plan.perspective_plan.get("pov_subject_id") or "").strip()

    def score(subject: Any) -> tuple[int, int, int, int]:
        return (
            priority_frequency.get(subject.id, 0),
            int(subject.id == pov_id),
            flashback_frequency.get(subject.id, 0),
            shot_frequency.get(subject.id, 0),
        )

    return sorted(plan.subjects, key=score, reverse=True)


def _cover_negative_prompt() -> str:
    return "标题以外的额外文字，中英混排，副标题，关键词，口号，水印，logo，二维码，社交平台 UI，按钮，进度条，字幕条，大段小字，乱码文字，错别字，多格拼贴，漫画页，边框分栏，合同外的推胸，抓臂，推脸，推肩，压制身体，动作升级，低清晰度，畸形角色"


def _clip_text(text: str, limit: int) -> str:
    text = str(text or "").strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip("，。；,. ") + "。"


def _ensure_sentence_punctuation(text: str) -> str:
    text = str(text or "").strip()
    if not text:
        return text
    return text if text.endswith(("。", "！", "？", "!", "?")) else f"{text}。"


def _extension(value: Any, default: str) -> str:
    text = str(value or default).strip() or default
    return text if text.startswith(".") else f".{text}"


def _safe_filename(value: str) -> str:
    cleaned = re.sub(r"[\\/:*?\"<>|\s]+", "_", str(value or "").strip())
    cleaned = cleaned.strip("._")
    return cleaned or "asset"


def _positive_int(value: Any, *, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _positive_float(value: Any, *, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default
