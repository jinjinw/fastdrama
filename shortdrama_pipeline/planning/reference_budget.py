"""Share image/video reference capacities with planning and production."""
from __future__ import annotations

from typing import Any
from copy import deepcopy
from shortdrama_pipeline.core.workflow_errors import RecoverableWorkflowError
from shortdrama_pipeline.providers.video_api import VIDEO_APIS


class StoryboardReferenceRepairExhausted(RecoverableWorkflowError):
    """Local repair failed; resampling the entire compiler is not a fallback."""

    def __init__(self, message: str):
        super().__init__(message, code='planning.reference_capacity_exceeded', details={
            'repair_scope': 'storyboard_composition',
            'next_action': 'Revise the failed framing or explicitly replan; do not retry the unchanged image request.',
        })


class VideoReferenceCapacityError(RecoverableWorkflowError):
    """An overfull shot must be reorganized before image/video generation."""

    def __init__(self, failures: list[dict[str, Any]]):
        summary = '; '.join(
            f"{row['id']}: {len(row['required'])}>{row['limit']} "
            f"({', '.join(row['required'])})" for row in failures[:3])
        super().__init__(
            'Video reference budget exceeded: ' + summary,
            code='planning.video_reference_capacity_exceeded',
            details={'repair_scope': 'shot_organization', 'shots': failures,
                     'next_action': 'Separate independent performance units or correct the shot-local asset list; '
                                    'preserve dialogue, character identities and essential prop references. '
                                    'Do not retry the unchanged video or raise the reference limit.'})
        self.public_message = '镜头需要的参考图超过配置容量，已在生成前停止；请拆分独立表演段或修正该镜道具清单，不要删除必要身份图。'


def video_reference_limit(config: dict[str, Any] | None) -> int | None:
    i2v = (config or {}).get('i2v') or {}
    mode = i2v.get("reference_mode")
    if mode == "first_frame" or (not mode and i2v.get("provider") in VIDEO_APIS):
        return None
    return max(0, min(8, int(i2v.get('max_reference_images', 3))))


def video_entering_prop_ids(shot: Any) -> list[str]:
    """The shot-local prop list is not the complete scene inventory."""
    opening = (shot.visual_directive or {}).get('opening_frame')
    if not isinstance(opening, dict) or not isinstance(opening.get('prop_ids'), list):
        return []
    present = set(opening['prop_ids'])
    return list(dict.fromkeys(prop_id for prop_id in shot.props if prop_id not in present))


def video_required_reference_ids(plan: Any, shot: Any) -> list[str]:
    """Match the runtime binder, without reading/generating any asset files."""
    from shortdrama_pipeline.planning.prompts import video_reference_subject_ids
    embedded = set((shot.visual_directive or {}).get('embedded_subject_ids') or [])
    return [f'subject:{sid}' for sid in video_reference_subject_ids(plan, shot) if sid not in embedded] + [
        f'prop:{pid}' for pid in video_entering_prop_ids(shot)]


def video_reference_overflows(plan: Any, limit: int, *, shots: Any = None) -> list[dict[str, Any]]:
    failures = []
    for shot in plan.shots if shots is None else shots:
        required = video_required_reference_ids(plan, shot)
        if len(required) > limit:
            failures.append({'id': shot.id, 'required': required, 'limit': limit})
    return failures


def validate_video_reference_budget(plan: Any, limit: int | None, *, shots: Any = None) -> None:
    if limit is None:
        return
    failures = video_reference_overflows(plan, limit, shots=shots)
    if failures:
        raise VideoReferenceCapacityError(failures)


def video_prop_scope_repair_context(plan: Any, limit: int) -> dict[str, Any]:
    """Only overflowing shots and the assets in their declared video scope."""
    rows = video_reference_overflows(plan, limit)[:4]
    by_id = {shot.id: shot for shot in plan.shots}
    props = {prop.id: prop for prop in plan.props}
    shots = []
    for row in rows:
        shot = by_id[row['id']]
        opening = shot.visual_directive.get('opening_frame') or {}
        shots.append({**row, 'action': shot.description,
            'dialogue': [{'speaker': d.speaker, 'text': d.text} for d in shot.dialogues],
            'opening_frame': {key: deepcopy(opening[key]) for key in
                              ('description', 'subject_ids', 'prop_ids', 'subject_states') if key in opening},
            'end_state': deepcopy((shot.visual_directive.get('performance_states') or {}).get('end_state', {})),
            'props': [{'id': pid, 'name': props[pid].name} for pid in shot.props]})
    return {'reference_limit': limit, 'shots': shots}


def apply_video_prop_scope_repair(plan: Any, context: dict[str, Any], patch: Any) -> Any:
    """Do not change actors, framing, states, dialogue or reference capacity."""
    if not isinstance(patch, dict) or set(patch) != {'shots'} or not isinstance(patch['shots'], list):
        raise ValueError('video prop-scope repair requires only a shots list')
    expected = [row['id'] for row in context['shots']]
    if (any(not isinstance(row, dict) or set(row) != {'id', 'prop_ids'} for row in patch['shots'])
            or [row['id'] for row in patch['shots']] != expected):
        raise ValueError('video prop-scope repair changed fields, shot IDs or order')
    candidate = deepcopy(plan)
    by_id = {shot.id: shot for shot in candidate.shots}
    for row in patch['shots']:
        shot = by_id[row['id']]
        ids = row['prop_ids']
        opening = (shot.visual_directive or {}).get('opening_frame') or {}
        if (not isinstance(ids, list) or any(not isinstance(pid, str) for pid in ids)
                or len(set(ids)) != len(ids) or not set(ids) <= set(shot.props)
                or not set(opening.get('prop_ids', [])) <= set(ids)):
            raise ValueError('video prop-scope repair may only remove off-frame scene inventory')
        shot.props = list(ids)
    validate_video_reference_budget(candidate, context['reference_limit'],
                                    shots=[by_id[sid] for sid in expected])
    candidate.validate()
    return candidate


def storyboard_reference_limit(config: dict[str, Any] | None) -> int:
    config = config or {}
    selector = config.get('reference_selector') or {}
    image = config.get('image') or {}

    def bound(value: Any, default: int) -> int:
        try:
            return max(1, min(16, int(value)))
        except (TypeError, ValueError):
            return default

    ordinary = bound(selector.get('max_images'), 8)
    required = bound(selector.get('max_required_images'), ordinary)
    capacity = max(ordinary, required)
    if image.get('max_reference_images') is not None:
        capacity = min(capacity, bound(image['max_reference_images'], capacity))
    if not selector.get('enabled', True):
        return bound(image.get('max_reference_images'), 8)
    return capacity


def storyboard_reference_overflows(plan: Any, limit: int) -> list[dict[str, Any]]:
    from shortdrama_pipeline.planning.prompts import storyboard_required_reference_ids
    failures = []
    for shot in plan.shots:
        required = storyboard_required_reference_ids(plan, shot)
        if len(required) > limit:
            failures.append({'id': shot.id, 'required': required, 'limit': limit})
    return failures


def validate_storyboard_reference_budget(plan: Any, limit: int) -> None:
    """Reject an impossible plan without removing identities or state facts."""
    failures = [f"{row['id']}: {len(row['required'])}>{limit}, " + ', '.join(row['required'])
                for row in storyboard_reference_overflows(plan, limit)]
    if failures:
        raise ValueError(
            'Storyboard reference budget exceeded: ' + '; '.join(failures[:3])
            + ('; additional shots also exceed capacity' if len(failures) > 3 else '')
            + '. Keep speakers, action participants, critical props, dialogue and world states; '
              'adjust only the listed shots\' framing and declared passive support. '
              'An off-frame prop retains its state but is omitted from opening_frame.prop_ids; '
              'do not trim required references downstream.'
        )


def budget_repair_context(plan: Any, limit: int) -> dict[str, Any]:
    """At most four local frames, not the full story or asset descriptions."""
    rows = storyboard_reference_overflows(plan, limit)[:4]
    shots = {shot.id: shot for shot in plan.shots}
    names = {asset.id: asset.name for field in ('subjects', 'props', 'scenes')
             for asset in getattr(plan, field)}
    return {'reference_limit': limit, 'shots': [
        {**row, 'minimum_references_to_crop': len(row['required']) - limit,
         'asset_names': {ref: names.get(ref.split(':', 1)[-1], '') for ref in row['required']},
         'action': shots[row['id']].description,
         'dialogue': [{'speaker': d.speaker, 'text': d.text} for d in shots[row['id']].dialogues],
         'opening_frame': deepcopy(shots[row['id']].visual_directive['opening_frame']),
         'performance_states': deepcopy(shots[row['id']].visual_directive.get('performance_states', {}))}
        for row in rows]}


def apply_budget_repair(plan: Any, context: dict[str, Any], patch: Any) -> Any:
    """Apply only frame crops atomically; never change story, cast or state."""
    from shortdrama_pipeline.planning.storyboard_composition import validate_opening_composition
    if not isinstance(patch, dict) or set(patch) != {'shots'} or not isinstance(patch['shots'], list):
        raise ValueError('reference repair requires only a shots list')
    expected = [row['id'] for row in context['shots']]
    if (any(not isinstance(row, dict) for row in patch['shots'])
            or [row.get('id') for row in patch['shots']] != expected):
        raise ValueError('reference repair changed shot IDs or order')
    candidate = deepcopy(plan)
    shots = {shot.id: shot for shot in candidate.shots}
    for row in patch['shots']:
        fields = {'id', 'prop_ids', 'description', 'framing', 'reason'}
        if set(row) not in (fields, fields | {'subject_ids'}):
            raise ValueError('reference repair may only crop declared support and adjust framing')
        if any(not isinstance(row[key], str) or not row[key].strip() or len(row[key]) > cap
               for key, cap in [('description', 240), ('framing', 80), ('reason', 160)]):
            raise ValueError('reference repair descriptions must be short and nonempty')
        opening = shots[row['id']].visual_directive['opening_frame']
        ids = row['prop_ids']
        if (not isinstance(ids, list) or any(not isinstance(value, str) for value in ids)
                or len(set(ids)) != len(ids) or not set(ids) <= set(opening.get('prop_ids', []))):
            raise ValueError('reference repair must retain a subset of existing opening props')
        composition = opening.get('composition')
        if not composition:
            raise ValueError('reference repair requires an explicit opening composition')
        original_subjects = opening['subject_ids']
        subjects = row.get('subject_ids', original_subjects)
        if (not isinstance(subjects, list) or any(not isinstance(sid, str) for sid in subjects)
                or len(set(subjects)) != len(subjects) or not set(subjects) <= set(original_subjects)):
            raise ValueError('reference repair cannot add or duplicate opening characters')
        removed = set(original_subjects) - set(subjects)
        speaker_ids = {str(key).strip().casefold(): subject.id for subject in plan.subjects
                       for key in (subject.id, subject.name) if str(key).strip()}
        speakers = {speaker_ids.get(str(line.speaker).strip().casefold(), line.speaker)
                    for line in shots[row['id']].dialogues if (line.text or line.text_en).strip()}
        if not removed <= (set(composition['support_subject_ids']) - speakers):
            raise ValueError('reference repair cannot crop a speaker or a non-support character')
        if not removed and set(ids) == set(opening.get('prop_ids', [])):
            raise ValueError('reference repair must actually reduce visible references')
        opening['subject_ids'] = subjects
        if removed:
            # Offscreen is not absent from the world or a newly planned entrance.
            opening['offscreen_subject_ids'] = list(dict.fromkeys([
                *opening.get('offscreen_subject_ids', []),
                *(sid for sid in original_subjects if sid in removed),
            ]))
            opening['subject_forms'] = {sid: form for sid, form in opening.get('subject_forms', {}).items()
                                        if sid in subjects}
        composition['support_subject_ids'] = [sid for sid in composition['support_subject_ids'] if sid in subjects]
        opening['prop_ids'] = ids
        opening['description'] = row['description']
        opening['prop_states'] = {key: value for key, value in opening.get('prop_states', {}).items() if key in ids}
        composition['framing'] = row['framing']
        composition['support_prop_ids'] = [key for key in composition['support_prop_ids'] if key in ids]
        validate_opening_composition(opening, row['id'])
    remaining = {row['id'] for row in storyboard_reference_overflows(candidate, context['reference_limit'])}
    if remaining.intersection(expected):
        raise ValueError('local reference repair still exceeds the configured capacity')
    candidate.validate()
    return candidate
