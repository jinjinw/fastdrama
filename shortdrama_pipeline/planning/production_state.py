"""Carry authored stations, poses and prop state across continuous shot boundaries."""
from __future__ import annotations

from typing import Any
import copy
from shortdrama_pipeline.planning.storyboard_composition import validate_opening_composition
from shortdrama_pipeline.core.workflow_errors import RecoverableWorkflowError
from shortdrama_pipeline.core.retry_policy import ExhaustedOperation
from shortdrama_pipeline.planning.actor_positions import ending_subject_ids


INITIAL_STATE_INSTRUCTION = (
    'initial_state写本镜动作前的状态：逐一填写首帧人物和道具的当前起态，即使前镜出现过也要填写。'
    '以start_state为准，结合已有状态，不提前动作结果或擅改穿戴；人物手部姿态须与物件持有关系一致。'
    '本场设施或光线已在既定开场改变时，用场景ID更新当前状态；不改固定布局，也不把这类镜头间变化推迟到state_updates。'
    '其他已有资产沿用旧状态，不在此改写。每项为[资产ID,非空状态]，每ID一项。'
    '不写机位、遮挡范围或取景偏好。'
)
STATE_UPDATES_INSTRUCTION = (
    'state_updates只记本镜动作后改变的状态，人物、道具及场景设施均用所属登记ID记录；'
    '每项为[资产ID,状态]，每ID一项；'
    '空字符串仅用于清除旧状态。穿戴、持有人及所在容器只记在物件自身，容器不记库存。'
    '不继承镜头可见性，不复述固定外貌、站位、机位、遮挡或瞬时表情，不补造未知事实。'
)


class ProductionBindingError(ValueError):
    """A compiler field that can be repaired without regenerating the asset graph."""

    def __init__(self, message: str, *, shot_id: str, fields: tuple[str, ...], context: dict[str, Any]):
        super().__init__(message)
        self.shot_id = shot_id
        self.fields = fields
        self.context = context


class ProductionBindingRepairExhausted(RecoverableWorkflowError, ExhaustedOperation):
    """Stop after bounded local repair, rather than rerolling the entire graph."""

    def __init__(self, message: str):
        super().__init__(message, code='planning.production_binding_failed', details={
            'repair_scope': 'production_binding',
            'diagnosis': message,
            'next_action': 'Repair the cited compiler fields while preserving the authored screenplay.',
        })
        self.public_message = '生产字段的局部修复未通过，已保留剧本；需修复所报字段，不要原样重复整部策划。'


def validate_authored_handoff(evidence: Any, previous_end: Any, current_start: Any,
                              subject_id: str) -> None:
    """Validate the shape and cast scope of an LLM's boundary assessment.

    Narrative support is judged by the compiler/repair model. Its short reasons
    may paraphrase the adjacent boundaries; code does not match story wording
    or treat matching text as proof of a valid transition.
    """
    if (not isinstance(evidence, dict)
            or set(evidence) != {'previous_end', 'current_start'}):
        raise ValueError('Authored handoff requires evidence from both adjacent boundaries')
    for key, state in (('previous_end', previous_end), ('current_start', current_start)):
        basis = evidence[key]
        if (not isinstance(state, dict) or subject_id not in state.get('subject_ids', [])
                or not isinstance(state.get('description'), str) or not state['description'].strip()
                or not isinstance(basis, str) or not basis.strip() or len(basis) > 160):
            raise ValueError('Authored handoff requires a present subject and compact assessments of adjacent authored boundaries')


def bind_authored_boundaries(shot: dict[str, Any], source: dict[str, Any]) -> None:
    """Freeze authored time-zero and ending states before production hydration.

    Production may resolve asset IDs and geometry, not move the story forward
    while describing its first frame. Old scripts keep the legacy path.
    """
    if 'start_state' not in source and 'end_state' not in source:
        return
    visible = source.get('visible_character_ids', [])
    for key in ('start_state', 'end_state'):
        state = source.get(key)
        if (not isinstance(state, dict) or not isinstance(state.get('description'), str)
                or not state['description'].strip() or not isinstance(state.get('subject_ids'), list)
                or any(not isinstance(sid, str) or sid not in visible for sid in state['subject_ids'])
                or len(set(state['subject_ids'])) != len(state['subject_ids'])):
            raise ValueError(f"{source['id']}: invalid authored {key}")
    opening = shot.get('opening_frame')
    if not isinstance(opening, dict):
        raise ValueError(f"{source['id']}: production must resolve opening-frame prop references")
    start = source['start_state']
    opening.update(description=start['description'].strip(), subject_ids=list(start['subject_ids']),
                   absent_subject_ids=[sid for sid in visible if sid not in start['subject_ids']])
    shot.setdefault('visual_directive', {})['performance_states'] = {
        key: copy.deepcopy(source[key]) for key in ('start_state', 'end_state', 'dialogue_entry') if key in source}


def expand_production_patches(payload: dict[str, Any], screenplay: dict[str, Any]) -> None:
    """Fill sparse shot bindings in source order, never infer missing boundaries."""
    source = screenplay["shots"]
    starts = {group["shot_ids"][0] for group in screenplay.get("_scene_groups", [])
              if group.get("shot_ids")}
    by_id = {}
    allowed = {"id", "scene_id", "props", "initial_positions", "moves",
               "initial_state", "state_updates", "subject_visibility", "opening_frame", "reference_images",
               "storyboard_derivation"}
    valid_ids = {shot["id"] for shot in source}
    for patch in payload["shots"]:
        if not isinstance(patch, dict) or not isinstance(patch.get("id"), str):
            raise ValueError("production patch requires a shot ID")
        if patch["id"] not in valid_ids or patch["id"] in by_id:
            raise ValueError("production patch has duplicate or unknown shot IDs")
        if set(patch).difference(allowed):
            raise ValueError("production patch has unknown or immutable shot fields")
        by_id[patch["id"]] = patch
    expanded = []
    previous = None
    for shot in source:
        patch = dict(by_id.get(shot["id"], {"id": shot["id"]}))
        boundary = previous is None or shot["id"] in starts
        if boundary and not {"scene_id", "props"}.issubset(patch):
            raise ValueError("continuous scene start requires explicit scene_id and props")
        if previous is not None and patch.get("scene_id", previous["scene_id"]) != previous["scene_id"]:
            boundary = True
        if boundary and "props" not in patch:
            raise ValueError("new scene requires explicit props")
        for key in ("scene_id", "props"):
            if key not in patch:
                patch[key] = previous[key].copy() if key == "props" else previous[key]
        if not isinstance(patch["scene_id"], str) or not patch["scene_id"].strip():
            raise ValueError("production patch requires a nonempty scene ID")
        if not isinstance(patch["props"], list) or any(not isinstance(p, str) for p in patch["props"]):
            raise ValueError("production patch props must be an explicit list")
        for key in ("initial_positions", "moves", "initial_state", "state_updates"):
            patch.setdefault(key, [])
        expanded.append(patch)
        previous = patch
    payload["shots"] = expanded


def hydrate_production_state(payload: dict[str, Any], screenplay: dict[str, Any], *,
                             require_bound_opening_roles: bool = False) -> None:
    """Bind authored opening snapshots and inherit other state without inference."""
    intro = payload.get("intro")
    if not isinstance(intro, dict) or any(
        not isinstance(intro.get(key), str) or not intro[key].strip()
        for key in ("cover_title", "hook", "narration")
    ):
        raise ValueError("production patch requires nonempty intro title, hook and narration")
    stations: dict[str, dict[str, str]] = {}
    scenes = {scene["id"]: scene for scene in payload["scenes"]}
    prop_ids = {prop["id"] for prop in payload["props"]}
    for scene_id, scene in scenes.items():
        independent = scene.get("independent_prop_ids", [])
        if not isinstance(independent, list) or any(
            not isinstance(item, str) or item not in prop_ids for item in independent
        ):
            raise ValueError("production scene references an unknown independent prop")
        entries = scene.get("stations")
        if not isinstance(entries, list):
            raise ValueError("production scene requires its compiled actor positions")
        labels = {}
        for entry in entries:
            if not isinstance(entry, dict) or any(
                not isinstance(entry.get(key), str) or not entry[key].strip()
                for key in ("id", "description")
            ) or entry["id"] in labels:
                raise ValueError("production scene stations must have unique IDs and descriptions")
            labels[entry["id"]] = entry["description"].strip()
        stations[scene_id] = labels

    starts = {group["shot_ids"][0] for group in screenplay.get("_scene_groups", [])
              if group.get("shot_ids")}
    positions: dict[str, str] = {}
    previous_scene = None
    previous_framing = None
    facts: dict[str, str] = {}
    previous_cast: set[str] = set()
    previous_source: dict[str, Any] = {}
    asset_ids = {asset["id"] for field in ("subjects", "props", "scenes") for asset in payload[field]}
    for shot, source in zip(payload["shots"], screenplay["shots"]):
        scene_id = shot["scene_id"]
        if scene_id not in stations:
            raise ValueError("production state references an unknown scene")
        if previous_scene != scene_id or source["id"] in starts:
            positions = {}
            facts = {}
            previous_cast = set()
            previous_source = {}
            previous_framing = None
        visible = list(dict.fromkeys(source.get("visible_character_ids", [])))
        # A voice source needs identity/audio binding, not a physical station,
        # an entrance, or a body in the authored opening frame.
        audio_only = list(dict.fromkeys(line['speaker'] for line in source.get('dialogues', [])
                                       if line['speaker'] not in visible))
        shot.setdefault('visual_directive', {})['audio_only_subject_ids'] = audio_only
        bind_authored_boundaries(shot, source)
        visibility_entries = shot.pop("subject_visibility", [])
        opening_frame = shot.pop("opening_frame", None)
        if (not isinstance(opening_frame, dict)
                or not isinstance(opening_frame.get("description"), str)
                or not opening_frame["description"].strip()):
            raise ValueError("production shot requires a static opening_frame description")
        opening_ids = opening_frame.get("subject_ids")
        absent_ids = opening_frame.get("absent_subject_ids")
        for ids in (opening_ids, absent_ids):
            if (not isinstance(ids, list) or any(not isinstance(s, str) or s not in visible for s in ids)
                    or len(set(ids)) != len(ids)):
                raise ValueError("opening_frame has invalid or duplicate subject IDs")
        if set(opening_ids) & set(absent_ids) or set(opening_ids + absent_ids) != set(visible):
            raise ValueError("opening_frame must partition the shot cast into visible and not-yet-visible subjects")
        bound_roles = require_bound_opening_roles or (
            isinstance(visibility_entries, list)
            and any(isinstance(entry, dict) and 'is_support' in entry for entry in visibility_entries))
        required_support_ids: list[str] | None = None

        def composition_error(reason: str) -> ProductionBindingError:
            local = {'shot_id': source['id'], 'action': source.get('action', ''),
                     'opening_frame': copy.deepcopy(opening_frame)}
            if required_support_ids is not None:
                local['required_support_subject_ids'] = list(required_support_ids)
            return ProductionBindingError(
                reason, shot_id=source['id'], fields=('opening_frame.composition',),
                context={'global_context': {
                    'subjects': [{key: subject[key] for key in ('id', 'name') if key in subject}
                                 for subject in screenplay.get('characters', [])
                                 if subject.get('id') in opening_ids],
                    'registered_props': [{key: prop[key] for key in ('id', 'name') if key in prop}
                                         for prop in payload.get('props', [])
                                         if prop.get('id') in opening_frame.get('prop_ids', [])],
                }, 'local_context': local})

        def visibility_error(reason: str) -> ProductionBindingError:
            return ProductionBindingError(
                f"shot {source['id']}: {reason}; subject_visibility must describe exactly "
                f"the authored opening subjects {opening_ids!r}, without changing their membership",
                shot_id=source['id'], fields=('subject_visibility',),
                context={'global_context': {'subjects': [
                    {key: character[key] for key in ('id', 'name') if key in character}
                    for character in screenplay.get('characters', [])
                    if character.get('id') in opening_ids]},
                    'local_context': {'shot_id': source['id'],
                        'required_opening_subject_ids': list(opening_ids),
                        'visibility_entry_format': 'bound_roles' if bound_roles else 'legacy',
                        'opening_frame': copy.deepcopy(opening_frame),
                        'subject_visibility': copy.deepcopy(visibility_entries)}})

        if not isinstance(visibility_entries, list):
            raise visibility_error("subject_visibility must be a list")
        if bound_roles:
            if len(visibility_entries) != len(opening_ids):
                raise visibility_error("visibility entry count differs from authored opening cast")
            required_support_ids = []
            bound_entries = []
            for sid, entry in zip(opening_ids, visibility_entries):
                if (not isinstance(entry, dict) or set(entry) != {'visibility', 'is_support'}
                        or not isinstance(entry['visibility'], str) or not entry['visibility'].strip()
                        or not isinstance(entry['is_support'], bool)):
                    raise visibility_error("each fixed-order entry requires visibility text and a boolean is_support, without IDs")
                bound_entries.append({'subject_id': sid, 'visibility': entry['visibility']})
                if entry['is_support']:
                    required_support_ids.append(sid)
            composition = opening_frame.get('composition')
            if not isinstance(composition, dict):
                raise composition_error("opening_frame.composition must be an object")
            if ('support_subject_ids' in composition
                    and composition['support_subject_ids'] != required_support_ids):
                raise composition_error("composition.support_subject_ids conflicts with the fixed-roster is_support entries")
            # The compiler chooses visual emphasis, never a second cast list.
            # Keep the existing downstream representation for saved projects,
            # image QA, reference budgeting and video binding.
            composition['support_subject_ids'] = list(required_support_ids)
            visibility_entries = bound_entries
        elif all(isinstance(entry, str) for entry in visibility_entries):
            if len(visibility_entries) != len(opening_ids):
                raise visibility_error("visibility description count differs from authored opening cast")
            # New compilers author only descriptions. The server owns IDs and
            # binds them in the screenplay's explicit order, never by prose.
            visibility_entries = [
                {'subject_id': subject, 'visibility': scope}
                for subject, scope in zip(opening_ids, visibility_entries)]
        visibility = {}
        for entry in visibility_entries:
            if not isinstance(entry, dict):
                raise visibility_error("invalid subject_visibility entry")
            subject, scope = entry.get("subject_id"), entry.get("visibility")
            if (not isinstance(subject, str) or subject not in opening_ids or subject in visibility
                    or not isinstance(scope, str) or not scope.strip()):
                raise visibility_error(f"invalid subject_visibility entry {entry!r}")
            visibility[subject] = scope.strip()
        if set(visibility) != set(opening_ids):
            raise visibility_error("missing opening-subject visibility descriptions")
        if "prop_ids" in opening_frame:
            opening_props = opening_frame["prop_ids"]
            if (not isinstance(opening_props, list)
                    or any(not isinstance(p, str) or p not in shot["props"] or p not in prop_ids
                           for p in opening_props)
                    or len(set(opening_props)) != len(opening_props)):
                raise ProductionBindingError(
                    f"shot {source['id']}: opening_frame.prop_ids must be unique registered shot props; "
                    f"opening props={opening_props!r}, shot props={shot['props']!r}, "
                    f"registered props={sorted(prop_ids)!r}",
                    shot_id=source['id'], fields=('props', 'opening_frame.prop_ids'),
                    context={'global_context': {'registered_props': [
                        {key: prop[key] for key in ('id', 'name', 'description') if key in prop}
                        for prop in payload['props']]},
                        'local_context': {'shot_id': source['id'], 'action': source.get('action', ''),
                            'start_state': source.get('start_state'), 'end_state': source.get('end_state'),
                            'opening_frame': copy.deepcopy(opening_frame), 'props': list(shot['props'])}})
        shot.setdefault("visual_directive", {})["opening_frame"] = opening_frame
        derivation = shot.pop('storyboard_derivation', None)
        if isinstance(derivation, dict) and derivation.get('source_shot_id'):
            # This is an optional image-production route, not another opening
            # state or an instruction for the video model or image judge.
            shot['visual_directive']['storyboard_derivation'] = copy.deepcopy(derivation)
        try:
            validate_opening_composition(opening_frame, source["id"])
        except ValueError as error:
            # A malformed composition belongs to this shot, not to the whole
            # asset graph. Preserve visibility/position patches already made.
            raise composition_error(str(error)) from error

        framing = ((opening_frame.get("composition") or {}).get("framing") or "").strip()
        same_take = source.get("continues_previous_take", False if screenplay.get("_require_camera_change") else None)
        if not previous_source or same_take is False:
            opening_frame.pop("continue_previous_clip_tail", None)
        elif same_take is True:
            # The writer owns continuity. Reuse the tail only if the visual
            # compiler kept the immediately preceding camera and framing.
            if framing and framing == previous_framing:
                opening_frame["continue_previous_clip_tail"] = True
            else:
                opening_frame.pop("continue_previous_clip_tail", None)
        previous_framing = framing

        def position_error(key: str, detail: str) -> ProductionBindingError:
            return ProductionBindingError(
                # Opening positions and action-ending moves form one state
                # transition. Repairing only its start can silently erase the
                # authored walk and corrupt the next shot's inherited position.
                f"shot {source['id']}: {detail}", shot_id=source['id'],
                fields=('initial_positions', 'moves'),
                context={'global_context': {'scene_id': scene_id, 'stations': stations[scene_id],
                        'known_subjects': [{'id': person['id'], 'name': person.get('name', person['id'])}
                                           for person in payload['subjects']]},
                    'local_context': {'shot_id': source['id'], 'action': source.get('action', ''),
                        'start_state': source.get('start_state'), 'end_state': source.get('end_state'),
                        'allowed_subject_ids': visible, 'shot_subject_ids': visible,
                        'opening_frame': {field: copy.deepcopy(opening_frame[field]) for field in
                                          ('description', 'subject_ids', 'prop_ids') if field in opening_frame},
                        'initial_positions': copy.deepcopy(shot.get('initial_positions')),
                        'moves': copy.deepcopy(shot.get('moves')), 'inherited_positions': dict(positions),
                        'previous_shot': {key: copy.deepcopy(previous_source[key]) for key in
                                          ('id', 'action', 'end_state') if key in previous_source},
                        'required_opening_subject_ids': list(opening_ids),
                        'require_explicit_opening_positions': require_bound_opening_roles,
                        'required_new_subject_ids': sorted(set(visible).difference(positions)),
                        'returning_subject_ids': sorted(set(visible).intersection(positions).difference(previous_cast))}})

        def read_positions(key: str) -> dict[str, str]:
            entries = shot.get(key)
            if not isinstance(entries, list):
                raise position_error(key, f"production shot requires {key}")
            result = {}
            for entry in entries:
                if not isinstance(entry, dict):
                    raise position_error(key, f"invalid production {key}")
                subject = entry.get("subject_id")
                station = entry.get("station_id")
                if (not isinstance(subject, str) or subject not in visible or subject in result
                        or not isinstance(station, str) or station not in stations[scene_id]):
                    raise position_error(key,
                        f"invalid entry {entry!r} in {key}; "
                        f"allowed subjects={visible!r}, allowed stations={list(stations[scene_id])!r}, "
                        f"already listed subjects={list(result)!r}"
                    )
                allowed = {'subject_id', 'station_id'} | ({'handoff'} if key == 'initial_positions' else set())
                if set(entry) - allowed:
                    raise position_error(key, f'unknown fields in production {key}')
                result[subject] = station
            return result

        initial = read_positions("initial_positions")
        moves = read_positions("moves")
        new_subjects = set(visible).difference(positions)
        returning_subjects = set(visible).intersection(positions).difference(previous_cast)
        handoffs = []
        assessed = set()
        for entry in shot['initial_positions']:
            if 'handoff' not in entry:
                continue
            subject = entry['subject_id']
            if subject in returning_subjects and subject in opening_ids:
                # A returning actor already has an explicit local opening
                # position. No adjacent-boundary authorization is required;
                # an unused note must not turn this valid binding into a
                # retry, or be recorded as evidence of an on-screen move.
                continue
            if subject not in previous_cast or subject not in opening_ids:
                raise position_error('initial_positions',
                                     'handoff applies only to an opening subject changing an inherited station')
            try:
                validate_authored_handoff(entry['handoff'], previous_source.get('end_state'),
                                          source.get('start_state'), subject)
            except ValueError as error:
                raise position_error('initial_positions', str(error)) from error
            # Citing the boundary for an unchanged station is redundant but
            # harmless once its shape is checked. Do not spend a repair call
            # merely to remove that annotation, or record a fictitious move.
            if positions[subject] == initial[subject]:
                continue
            assessed.add(subject)
            handoffs.append({'subject_id': subject, 'from_station': positions[subject],
                             'to_station': initial[subject], 'handoff': copy.deepcopy(entry['handoff'])})
        invalid_initial = {
            subject for subject, station in initial.items()
            if subject not in new_subjects | returning_subjects | assessed and positions.get(subject) != station
        }
        required_positions = new_subjects.intersection(opening_ids) | (set(opening_ids) if require_bound_opening_roles else set())
        if not required_positions.issubset(initial) or invalid_initial:
            raise position_error('initial_positions',
                f"initial_positions must cover required new/opening subjects "
                f"{sorted(required_positions)!r}; missing={sorted(required_positions-set(initial))!r}, "
                f"conflicting continuous subjects={sorted(invalid_initial)!r}; "
                f"inherited positions={positions!r}. "
                "reuse the inherited station unless an authored handoff cites both adjacent boundaries; "
                "changes during the current action belong in moves"
            )
        candidate_positions = {**positions, **initial}
        missing_entry = new_subjects.difference(opening_ids).difference(initial).difference(moves)
        if missing_entry:
            raise position_error('moves', f"later participants need an initial position or entry destination: {sorted(missing_entry)!r}")
        opening = {subject: candidate_positions[subject] for subject in visible if subject in candidate_positions}
        if require_bound_opening_roles and len({opening[sid] for sid in opening_ids}) != len(opening_ids):
            raise position_error('initial_positions', 'opening subjects must use distinct single-person stations')
        positions.update(initial)

        current_props = set(opening_frame.get("prop_ids", shot.get("props", []))) & prop_ids if (
            isinstance(source.get("start_state"), dict)) else set()
        current_subjects = set(opening_ids) if isinstance(source.get("start_state"), dict) else set()
        current_scene = {scene_id} if isinstance(source.get('start_state'), dict) else set()
        refreshable = current_props | current_subjects | returning_subjects | current_scene

        def state_error(field: str, detail: str, entries: Any) -> ProductionBindingError:
            keys = {entry[0] for entry in entries
                    if isinstance(entry, list) and len(entry) == 2 and isinstance(entry[0], str)} if isinstance(entries, list) else set()
            return ProductionBindingError(
                f"shot {source['id']}: {detail}", shot_id=source['id'], fields=(field,),
                context={'global_context': {'registered_assets': [
                    {'id': asset['id'], 'name': asset.get('name', asset['id']), 'kind': kind}
                    for kind, field_name in (('subject', 'subjects'), ('prop', 'props'), ('scene', 'scenes'))
                    for asset in payload[field_name]]},
                    'local_context': {'shot_id': source['id'], 'action': source.get('action', ''),
                        'start_state': source.get('start_state'), 'end_state': source.get('end_state'),
                        field: copy.deepcopy(entries),
                        'required_opening_prop_ids': list(opening_frame.get('prop_ids', [])),
                        'required_opening_subject_ids': list(opening_ids),
                        'refreshable_asset_ids': sorted(refreshable),
                        'inherited_state': {key: facts[key] for key in keys if key in facts},
                        'new_or_returning_asset_ids': sorted(set(asset_ids).difference(facts) | returning_subjects)}})

        def read_facts(field: str) -> dict[str, str]:
            entries = shot.pop(field, None)
            if not isinstance(entries, list):
                raise state_error(field, f"production shot requires {field}", entries)
            result = {}
            for entry in entries:
                if not isinstance(entry, list) or len(entry) != 2:
                    raise state_error(field, f"invalid production {field} entry {entry!r}", entries)
                key, value = entry
                if (not isinstance(key, str) or not isinstance(value, str)
                        or key in result):
                    raise state_error(field, f"invalid or duplicate state key in {field}: {key!r}", entries)
                if key not in asset_ids:
                    raise state_error(field, f"unknown state asset {key!r} in {field}", entries)
                result[key] = value.strip()
            return result

        initial_facts = read_facts("initial_state")
        missing = (current_props | current_subjects).difference(initial_facts)
        if require_bound_opening_roles and missing:
            raise state_error('initial_state',
                f"initial_state must give the current start_state of each opening subject and prop; "
                f"missing={sorted(missing)!r}. Do not inherit an earlier screen, holding or container state",
                [[key, value] for key, value in initial_facts.items()])
        invalid = {key: value for key, value in initial_facts.items()
                   if not value or (key in facts and facts[key] != value
                                    and key not in refreshable)}
        if invalid:
            raise state_error('initial_state',
                f"initial_state cannot rewrite inherited state or initialize empty state; "
                f"invalid entries={invalid!r}, inherited values="
                f"{ {key: facts[key] for key in invalid if key in facts}!r}. "
                "Only current opening subjects, props, the current scene and returning characters may replace inherited state; "
                "changes during this shot belong in state_updates",
                [[key, value] for key, value in initial_facts.items()]
            )
        facts.update(initial_facts)
        opening_facts = dict(facts)
        # Last-known scene state is not an instruction to put every actor in
        # frame. Keep it available to distinguish cropping from disappearance.
        surrounding_subjects = {
            subject['id']: {'name': subject.get('name', subject['id']),
                            'position': stations[scene_id][positions[subject['id']]],
                            'state': opening_facts[subject['id']]}
            for subject in payload['subjects']
            if subject['id'] in positions and subject['id'] in opening_facts
            and subject['id'] not in opening_ids
        }
        relevant = set(visible) | set(shot.get("props", [])) | {scene_id}
        # Freeze scoped time-zero states before this shot's updates. Static
        # character portraits supply identity and baseline clothing; these
        # states supply current clothing/holding without importing future poses.
        opening_frame["subject_states"] = {
            sid: opening_facts[sid] for sid in opening_ids if sid in opening_facts
        }
        opening_frame["prop_states"] = {
            key: opening_facts[key]
            for key in opening_frame.get("prop_ids", shot.get("props", []))
            if key in opening_facts
        }
        if scene_id in opening_facts:
            opening_frame['scene_state'] = opening_facts[scene_id]
        else:
            opening_frame.pop('scene_state', None)
        subject_forms = {}
        for subject in payload["subjects"]:
            sid = subject["id"]
            spec = subject.get("visual_spec") or subject
            manifestation = spec.get("manifestation", subject.get("manifestation"))
            treatment = spec.get("visual_treatment_en", subject.get("visual_treatment_en"))
            if sid in visible and (manifestation or treatment):
                subject_forms[sid] = {
                    key: value for key, value in {
                        "manifestation": manifestation,
                        "visual_treatment_en": treatment,
                        "appearance": (spec.get("appearance", subject.get("appearance"))
                                       if not treatment else None),
                    }.items() if value
                }
        shot["visual_directive"]["subject_forms"] = copy.deepcopy(subject_forms)
        opening_frame["subject_forms"] = {
            sid: copy.deepcopy(form) for sid, form in subject_forms.items() if sid in opening_ids}

        def render_facts() -> str:
            return "；".join(f"{key}={value}" for key, value in facts.items()
                            if key in relevant)

        updates = read_facts("state_updates")
        for key, value in updates.items():
            if not value:
                if key not in facts:
                    raise ValueError("state_updates cannot clear an unknown state key")
                del facts[key]
            else:
                facts[key] = value
        ending_state = render_facts()
        rendered = "；".join(
            f"subject:{subject}@{station}（{stations[scene_id][station]}）"
            for subject, station in opening.items() if subject in opening_ids)
        shot["world_blocking"] = f"首帧站位={rendered}"
        # Full history stays in the ledger; the scoped snapshot above travels
        # with opening_frame through image generation, QA and video compilation.
        shot["world_blocking"] += f"；首帧={opening_frame['description'].strip()}"
        scene = scenes[scene_id]
        if not str(scene.get("blocking") or "").strip():
            scene["blocking"] = rendered
        changes = []
        for subject, destination in moves.items():
            origin = positions.get(subject)
            if origin is None:
                changes.append(f"subject:{subject}：本镜入画后位于{stations[scene_id][destination]}")
            elif origin != destination:
                changes.append(f"subject:{subject}：{stations[scene_id][origin]}->{stations[scene_id][destination]}")
            positions[subject] = destination
        shot["blocking_change"] = "；".join(changes)
        shot.setdefault("visual_directive", {})["spatial_state"] = {
            "version": 1, "opening_positions": opening,
            "station_descriptions": {station: stations[scene_id][station]
                                     for station in dict.fromkeys([*opening.values(),
                                         *(positions[subject] for subject in visible)])},
            "scene_layout": str(scene.get("layout") or "").strip(),
            "subject_visibility": visibility,
            "ending_positions": {subject: positions[subject] for subject in visible},
            "opening_state": opening_frame["description"].strip(), "ending_state": ending_state,
            "opening_facts": opening_facts, "ending_facts": dict(facts),
        }
        if surrounding_subjects:
            shot['visual_directive']['spatial_state']['surrounding_subjects'] = surrounding_subjects
        if handoffs:
            shot['visual_directive']['spatial_state']['opening_handoffs'] = handoffs
        previous_scene = scene_id
        previous_cast = ending_subject_ids(source)
        previous_source = source
