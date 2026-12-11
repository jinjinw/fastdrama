"""Reuse accepted storyboard bytes, not merely an existing output filename."""
from __future__ import annotations

import copy
import filecmp
import json
import time
from pathlib import Path

from shortdrama_pipeline.core.io_utils import write_json, write_text


def record_image_warning_selection(path: Path, attempt: dict, evaluation: dict, *, root: Path) -> dict:
    """Publish the selected candidate's provenance without rewriting its verdict."""
    selected = copy.deepcopy(evaluation)
    selected.update(acceptance='quality_warning', selected_image_attempt=attempt.get('attempt'))
    selected.setdefault('warnings', []).append('图片重试耗尽，已选择最佳可用候选；未通过的质检项仍保留。')
    semantic = selected.get('semantic') or {}
    if semantic:
        write_json(path.with_suffix('.review.json'), {
            **semantic, 'acceptance': 'quality_warning',
            'selected_image_attempt': attempt.get('attempt'),
        })
    prompt_path = str(attempt.get('prompt_path') or '')
    if prompt_path:
        prompt = Path(prompt_path)
        prompt = prompt if prompt.is_absolute() else root / prompt
        if prompt.is_file():
            write_text(path.with_suffix(path.suffix + '.prompt.txt'), prompt.read_text(encoding='utf-8'))
    meta_path = str(attempt.get('meta_path') or '')
    if meta_path:
        meta = Path(meta_path)
        meta = meta if meta.is_absolute() else root / meta
        if meta.is_file():
            write_json(meta.parent / 'current_version.json', {
                'attempt': attempt.get('attempt'), 'stage': attempt.get('stage') or '',
                'id': attempt.get('id') or '', 'accepted_at': time.time(),
                'acceptance': 'quality_warning',
            })
    return selected


def matching_storyboard_attempt(
    path: Path,
    *,
    run_dir: Path,
    shot_id: str,
) -> dict | None:
    """Return provenance for these bytes, not an unrelated selected version."""
    if not path.is_file() or path.stat().st_size == 0:
        return None
    attempt_dir = run_dir / "image_attempts" / "storyboard" / shot_id
    # Prefer the selected version, but compare bytes: a failed request can leave
    # a new candidate at the canonical path without updating this pointer.
    candidates: list[Path] = []
    try:
        current = json.loads((attempt_dir / "current_version.json").read_text(encoding="utf-8"))
        candidates.append(attempt_dir / f"attempt_{int(current['attempt']):03d}.json")
    except (OSError, ValueError, KeyError, TypeError):
        pass
    candidates.extend(p for p in sorted(attempt_dir.glob("attempt_*.json"), reverse=True) if p not in candidates)
    root = run_dir.parent.parent.resolve()
    for meta_path in candidates:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            source = Path(str(meta.get("image_path") or ""))
            if not source.is_absolute():
                source = root / source
            if not source.is_file() or not filecmp.cmp(source, path, shallow=False):
                continue
            return meta
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def storyboard_image_reusable(
    path: Path,
    *,
    run_dir: Path,
    shot_id: str,
    evaluation_enabled: bool,
    spatial_required: bool = False,
    continuity_required: bool = False,
    allow_quality_warning: bool = False,
    allow_review_unavailable: bool = False,
) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if not evaluation_enabled:
        return True
    meta = matching_storyboard_attempt(path, run_dir=run_dir, shot_id=shot_id)
    if meta is None:
        return False
    # Explicit user replacements are authoritative, not model candidates.
    if (meta.get("metadata") or {}).get("source") == "user_upload":
        return True
    evaluation = meta.get("evaluation") or {}
    semantic = evaluation.get("semantic") or {}
    if (allow_review_unavailable and evaluation.get('status') == 'unverified'
            and evaluation.get('acceptance') == 'review_unavailable_warning'):
        from .image_review import review_service_failure_can_continue
        return review_service_failure_can_continue(semantic, {'evaluation': {'semantic_fail_on_error': False}})
    if allow_quality_warning and evaluation.get('acceptance') == 'quality_warning':
        from shortdrama_pipeline.planning.spatial_input_repair import input_conflict_reported
        if not input_conflict_reported(evaluation):
            # Reuse the deliberately selected bytes for this shot. Callers
            # selecting a layout/continuity reference leave this option off:
            # a quality warning is not proof of a reliable reference image.
            return True
    if evaluation.get("status") != "pass" or (semantic and semantic.get("status") != "pass"):
        return False
    from .image_review import is_llm_review
    if is_llm_review(semantic):
        return semantic.get('decision') == 'accept' and bool((semantic.get('review_plan') or {}).get('checks'))
    spatial = semantic.get("spatial_assessment") or {}
    if continuity_required or any(record.get("spatial_anchor") for record in meta.get("reference_manifest") or []):
        if not spatial.get("continuity_checked"):
            return False
    return not spatial_required or spatial.get("status") in {"pass", "not_observable"}
