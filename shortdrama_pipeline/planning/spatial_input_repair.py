"""Bounded repairs of opening annotations; authored story remains immutable."""
from copy import deepcopy
from typing import Any

from shortdrama_pipeline.planning.storyboard_composition import validate_opening_composition
from shortdrama_pipeline.planning.production_state import validate_authored_handoff
from shortdrama_pipeline.core.workflow_errors import RecoverableWorkflowError


class StoryboardInputConflict(RecoverableWorkflowError):
    """Conflicting instructions must not become a usable image or reach H3."""

    def __init__(self, message: str):
        super().__init__(message, code='planning.storyboard_input_conflict',
                         details={'reason': message})


def input_conflict_reported(evaluation: dict[str, Any]) -> bool:
    semantic = evaluation.get('semantic') or {}
    repair = semantic.get('repair_plan') or {}
    if isinstance(repair, dict) and repair.get('mode') == 'input_conflict':
        return True
    if (semantic.get('spatial_assessment') or {}).get('status') == 'input_conflict':
        return True
    if any(row.get('severity') == 'input_conflict' for row in semantic.get('findings') or []):
        return True
    # Parse machine error labels, not story wording or visual descriptions.
    for item in [*(semantic.get('hard_fail') or []), *(semantic.get('issues') or [])]:
        if (isinstance(item, str) and item.split(':', 1)[0].split('：', 1)[0].strip()
                in {'input_conflict', 'storyboard_input_conflict'}):
            return True
    return False


def spatial_repair_context(plan: Any, shot: Any, evaluation: dict[str, Any]) -> dict[str, Any]:
    index = next(i for i, item in enumerate(plan.shots) if item.id == shot.id)
    visual = shot.visual_directive or {}
    spatial = visual.get('spatial_state') or {}
    opening = visual.get('opening_frame')
    if not isinstance(opening, dict) or spatial.get('version') != 1:
        raise StoryboardInputConflict('Local geometry repair requires an explicit opening and spatial_state')
    scene = next(scene for scene in plan.scenes if scene.id == shot.scene_id)
    labels = {}
    for item in plan.shots:
        if item.scene_id == shot.scene_id:
            for station, description in (item.visual_directive.get('spatial_state', {}).get('station_descriptions') or {}).items():
                if station in labels and labels[station] != description:
                    raise StoryboardInputConflict(f'Conflicting shared station definition: {station}')
                labels[station] = description
    incoming = {}
    previous_shot = {}
    if index and plan.shots[index - 1].scene_id == shot.scene_id:
        previous = plan.shots[index - 1].visual_directive.get('spatial_state') or {}
        previous_visual = plan.shots[index - 1].visual_directive
        previous_end = previous_visual.get('performance_states', {}).get('end_state') or {}
        previous_shot = {'action': plan.shots[index - 1].description,
                         'end_state': deepcopy(previous_end)}
        previous_present = set(previous_end.get('subject_ids', plan.shots[index - 1].subjects))
        incoming = {sid: station for sid, station in previous.get('ending_positions', {}).items()
                    if sid in opening['subject_ids'] and sid in previous_present}
    semantic = evaluation.get('semantic') or {}
    return {'global_context': {'scene_id': scene.id,
                               'scene_layout': (scene.visual_spec or {}).get('space_layout', ''),
                               'stations': labels,
                               'asset_appearance': [
                                   {'id': prop.id, **{key: deepcopy(value) for key, value in prop.visual_spec.items()
                                    if key in {'appearance', 'shape', 'material', 'colors', 'unique_marks'}}}
                                   for prop in plan.props if prop.id in (opening.get('prop_states') or {})]},
            'local_context': {'shot_id': shot.id, 'authored_action': shot.description,
                'previous_shot': previous_shot,
                'authored_boundaries': deepcopy(visual.get('performance_states') or {}),
                'opening_frame': deepcopy(opening),
                'opening_positions': deepcopy(spatial.get('opening_positions') or {}),
                'ending_positions': deepcopy(spatial.get('ending_positions') or {}),
                'subject_visibility': deepcopy(spatial.get('subject_visibility') or {}),
                'incoming_positions': incoming,
                'conflict': {'hard_fail': semantic.get('hard_fail', [])[:4],
                             'repair_plan': semantic.get('repair_plan')}}}


def apply_spatial_input_repair(shot: Any, context: dict[str, Any], patch: Any) -> Any:
    allowed = {'status', 'opening_positions', 'new_stations', 'subject_visibility', 'composition'}
    if (not isinstance(patch, dict) or not allowed <= set(patch)
            or set(patch) - allowed - {'subject_states', 'prop_states', 'scene_state', 'position_adjustments'}
            or patch.get('status') != 'repaired'):
        raise StoryboardInputConflict('Spatial conflict unresolved or repair changed forbidden fields')
    local = context['local_context']
    positions, visibility, added = (patch[k] for k in ('opening_positions', 'subject_visibility', 'new_stations'))
    if not all(isinstance(value, dict) for value in (positions, visibility, added)) or len(added) > 2:
        raise StoryboardInputConflict('Invalid bounded spatial repair')
    labels = dict(context['global_context']['stations'])
    if set(added) & set(labels) or any(
        not isinstance(key, str) or not key.strip() or len(key) > 80
        or not isinstance(value, str) or not value.strip() or len(value) > 160
        for key, value in added.items()
    ):
        raise StoryboardInputConflict('Repair may add adjacent spots, not redefine fixed landmarks')
    labels.update(added)
    if set(positions) != set(local['opening_positions']) or any(
        not isinstance(station, str) or station not in labels for station in positions.values()
    ) or len(set(positions.values())) != len(positions):
        raise StoryboardInputConflict('Repair changed cast, used unknown spots, or merged person stations')
    # A station ID is a production annotation, not a narrative fact. The same
    # landmark area can have multiple nearby staging points. Ask the existing
    # repair call to justify those adjustments instead of comparing IDs alone;
    # an unassessed change or a cross-landmark move still cannot pass.
    incoming = local.get('incoming_positions', local.get('locked_incoming_positions', {}))
    origins = {**local['opening_positions'], **incoming}
    changed = {sid: origin for sid, origin in origins.items() if positions.get(sid) != origin}
    required_assessments = {sid for sid in incoming if sid in changed}
    adjustments = patch.get('position_adjustments', [])
    if not isinstance(adjustments, list):
        raise StoryboardInputConflict('Position adjustments must be a list')
    assessed = set()
    for adjustment in adjustments:
        fields = {'subject_id', 'from_station', 'to_station', 'relation', 'reason'}
        if (not isinstance(adjustment, dict)
                or set(adjustment) != fields | ({'handoff'} if adjustment.get('relation') == 'authored_handoff' else set())):
            raise StoryboardInputConflict('Invalid position adjustment assessment')
        sid, reason = adjustment['subject_id'], adjustment['reason']
        if (not isinstance(sid, str) or sid not in changed or sid in assessed
                or adjustment['from_station'] != changed[sid]
                or adjustment['to_station'] != positions[sid]
                or adjustment['relation'] not in ('same_landmark_area', 'authored_handoff')
                or not isinstance(reason, str) or not reason.strip() or len(reason) > 120):
            raise StoryboardInputConflict('Repair must preserve landmark sides, story relations and reachable continuity')
        if adjustment['relation'] == 'authored_handoff':
            previous = local.get('previous_shot') or {}
            start = (local.get('authored_boundaries') or {}).get('start_state') or {}
            end = previous.get('end_state') or {}
            try:
                validate_authored_handoff(adjustment['handoff'], end, start, sid)
            except ValueError as error:
                raise StoryboardInputConflict(str(error)) from error
        assessed.add(sid)
    # Continuing actors require an assessment. A newly visible actor has no
    # incoming position, but may still carry a valid opening-annotation repair.
    # Validate that optional assessment rather than rejecting it as extraneous.
    if not required_assessments <= assessed:
        raise StoryboardInputConflict('Each incoming position adjustment needs a local continuity assessment')
    opening = local['opening_frame']
    if set(visibility) != set(opening['subject_ids']) or any(
        not isinstance(value, str) or not value.strip() or len(value) > 160 for value in visibility.values()
    ):
        raise StoryboardInputConflict('Repair changed opening visibility membership')
    candidate = deepcopy(shot)
    visual = candidate.visual_directive
    for field in ('subject_states', 'prop_states'):
        if field not in patch:
            continue
        states = patch[field]
        if (not isinstance(states, dict) or set(states) != set(opening.get(field) or {})
                or any(not isinstance(value, str) or not value.strip() or len(value) > 400
                       for value in states.values())):
            raise StoryboardInputConflict(f'Repair must preserve the opening {field} IDs and provide bounded states')
        visual['opening_frame'][field] = deepcopy(states)
        # This is the same time-zero snapshot, not a separate state authority.
        # Never propagate these values to the ending boundary: the authored
        # action may change them again during this shot.
        visual['spatial_state'].setdefault('opening_facts', {}).update(states)
    if 'scene_state' in patch:
        state = patch['scene_state']
        if not isinstance(state, str) or not state.strip() or len(state) > 400:
            raise StoryboardInputConflict('Repair needs a bounded, nonempty current-scene state')
        visual['opening_frame']['scene_state'] = state.strip()
        visual['spatial_state'].setdefault('opening_facts', {})[shot.scene_id] = state.strip()
    conflict = local.get('conflict') or {}
    requirements = (conflict.get('repair_plan') or {}).get('requirement_ids') or []
    for prefix, field in (('opening.subject.', 'subject_states'), ('opening.prop.', 'prop_states')):
        if any(isinstance(key, str) and key.startswith(prefix)
               and key[len(prefix):] in (opening.get(field) or {}) for key in requirements):
            if field not in patch:
                raise StoryboardInputConflict(f'Repair did not review the conflicting {field}')
    visual['opening_frame']['composition'] = deepcopy(patch['composition'])
    validate_opening_composition(visual['opening_frame'], shot.id)
    old = opening.get('composition') or {}
    for key in ('focus', 'must_show'):
        if key in old and patch['composition'].get(key) != old[key]:
            raise StoryboardInputConflict('Repair may change framing, not authored opening requirements')
    for key in ('support_subject_ids', 'support_prop_ids'):
        if patch['composition'].get(key) != old.get(key, []):
            raise StoryboardInputConflict('Repair may change geometry, not reference requirements')
    spatial = visual['spatial_state']
    spatial['opening_positions'] = dict(positions)
    spatial['subject_visibility'] = dict(visibility)
    used = set(positions.values()) | set(spatial['ending_positions'].values())
    spatial['station_descriptions'] = {key: labels[key] for key in used}
    visible = set(opening['subject_ids'])
    visual['world_blocking'] = '；'.join(
        f'subject:{sid}@{station}（{labels[station]}）'
        for sid, station in positions.items() if sid in visible)
    visual['blocking_change'] = '；'.join(
        f'subject:{sid}：{labels[origin]}->{labels[spatial["ending_positions"][sid]]}'
        for sid, origin in positions.items() if spatial['ending_positions'].get(sid, origin) != origin)
    if adjustments:
        visual['spatial_input_adjustments'] = deepcopy(adjustments)
    # A repaired first-frame contract must not reuse prose written for the
    # rejected arrangement. The image adapter authors a new local instruction.
    visual['opening_frame'].pop('image_prompt', None)
    # Legacy synthesized prose is not an independent source of geometry.
    for key in ('visible_subject_positions', 'subject_positions', 'spatial_continuity_contract'):
        visual.pop(key, None)
    return candidate
