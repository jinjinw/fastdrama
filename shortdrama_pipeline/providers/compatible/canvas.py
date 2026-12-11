"""Compile the authored script into an editable production plan."""
from __future__ import annotations

import contextlib
import copy
import json

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shortdrama_pipeline.core.io_utils import ensure_dir, read_json, write_json, write_text
from shortdrama_pipeline.core.models import DialogueLine, StoryPlan
from shortdrama_pipeline.core.retry_policy import attempt_limit, retries_exhausted
from shortdrama_pipeline.planning.context import (
    apply_planning_context_to_plan,
    recalculate_planned_shot_durations,
)
from shortdrama_pipeline.planning.planner import (
    DIALOGUE_GENRE_FAMILIES,
    parse_canvas_draft_json,
    parse_json_object,
    validate_cover_title_contract,
    validate_reusable_scene_graph,
    validate_subject_casting_fields,
)
from shortdrama_pipeline.planning.production_compiler import validate_shot_camera_changes
from typing import Any
from .planning_support import (
    _CanvasOutputBudgetExhausted,
    _canvas_draft_request_fingerprint,
    _character_pressure_engine,
    _compact_stage_feedback,
    _dialogue_quality_error_report,
    _dialogue_review_allows_local_outcome_event_repair,
    _dialogue_review_allows_local_repair,
    _dialogue_review_allows_production_with_warnings,
    _duration_aware_source_shot_bounds,
    _lock_dialogue_script,
    _request_fidelity_allows_dialogue_only_repair,
    _request_fidelity_dialogue_repair_feedback,
)
from .transport import _extract_text
from .production_compiler import StagedProductionCompilerMixin


class CanvasCompilerMixin(StagedProductionCompilerMixin):

    @staticmethod
    def _finalize_compiled_plan(
        draft: StoryPlan,
        screenplay: dict[str, Any],
    ) -> None:
        """Validate the locked screenplay and restore server-side metadata.

        ``_lock_screenplay_before_parse`` owns all immutable-field replacement.
        This post-parse step must not silently repair title, action, casting, or
        dialogue.  It verifies that parsing preserved those values, then adds
        private screenplay context that was intentionally omitted from the
        compact production-compiler prompt.
        """

        source_shots = screenplay.get("shots")
        source_characters = screenplay.get("characters")
        if not isinstance(source_shots, list) or len(source_shots) != len(draft.shots):
            raise ValueError("production compiler changed screenplay shot count")
        draft_ids = [shot.id for shot in draft.shots]
        source_ids = [str(item.get("id") or "").strip() for item in source_shots]
        if draft_ids != source_ids:
            raise ValueError("production compiler changed screenplay shot ids or order")
        subjects = {subject.id: subject for subject in draft.subjects}
        scene_ids = {scene.id for scene in draft.scenes}
        if not scene_ids:
            raise ValueError("production compiler omitted all screenplay scenes")
        prop_ids = {prop.id for prop in draft.props}
        for character in source_characters if isinstance(source_characters, list) else []:
            if not isinstance(character, dict):
                continue
            subject = subjects.get(str(character.get("id") or "").strip())
            if subject is None:
                raise ValueError("production compiler omitted a screenplay character")
            expected_name = str(character.get("name") or "").strip()
            expected_role = str(character.get("role") or "").strip()
            if expected_name and subject.name != expected_name:
                raise ValueError("production compiler changed screenplay character name")
            if expected_role and subject.role != expected_role:
                raise ValueError("production compiler changed screenplay character role")
            for field in ('identity_id', 'manifestation'):
                if field in character and subject.visual_spec.get(field) != character[field]:
                    raise ValueError("production compiler changed a character manifestation binding")
        for shot, source in zip(draft.shots, source_shots):
            if shot.scene_id not in scene_ids:
                raise ValueError("production compiler emitted an invalid scene reference")
            expected_description = str(source.get("action") or "").strip()
            if shot.description != expected_description:
                raise ValueError("production compiler changed screenplay shot action")
            for key in ('start_state', 'end_state'):
                if key in source and (shot.visual_directive.get('performance_states') or {}).get(key) != source[key]:
                    raise ValueError("production compiler changed authored performance boundaries")
            expected_visible_ids = [
                str(value).strip()
                for value in source.get("visible_character_ids", [])
                if str(value).strip() in subjects
            ]
            expected_dialogues = [
                DialogueLine.from_dict(line)
                for line in source.get("dialogues", [])
                if isinstance(line, dict)
            ]
            for line in expected_dialogues:
                if line.speaker not in expected_visible_ids:
                    expected_visible_ids.append(line.speaker)
            if shot.subjects != expected_visible_ids:
                raise ValueError("production compiler changed screenplay visible characters")
            actual_dialogue = [(line.speaker, line.text) for line in shot.dialogues]
            expected_dialogue = [(line.speaker, line.text) for line in expected_dialogues]
            if actual_dialogue != expected_dialogue:
                raise ValueError("production compiler changed screenplay dialogue")
            if any(prop_id not in prop_ids for prop_id in shot.props):
                raise ValueError("production compiler emitted an invalid prop reference")
        expected_title = str(screenplay.get("title") or "").strip()
        expected_summary = str(screenplay.get("summary") or "").strip()
        if draft.title != expected_title:
            raise ValueError("production compiler changed screenplay title")
        if draft.summary != expected_summary:
            raise ValueError("production compiler changed screenplay summary")

        language = screenplay.get("voiceover_language")
        if language in ("en", "zh"):
            draft.voiceover_language = language
            draft.subtitle_language = language

        # Reattach private creative context omitted from the compact compiler
        # request.  Downstream shot direction uses it for character-consistent
        # performance; this does not overwrite any compiled production field.
        strategy = dict(draft.dialogue_strategy or {})
        genre_family = str(screenplay.get("genre_family") or "").strip().lower()
        if genre_family not in DIALOGUE_GENRE_FAMILIES:
            genre_family = "general"
        comedy_tone_value = screenplay.get("comedy_tone")
        comedy_tone = (
            comedy_tone_value
            if isinstance(comedy_tone_value, bool)
            else False
        )
        strategy["genre_family"] = genre_family
        strategy["comedy_tone"] = comedy_tone
        strategy["story_shape"] = str(screenplay.get("story_shape") or "").strip()
        strategy["dramatic_engine"] = dict(
            screenplay.get("dramatic_engine") or {}
        )
        strategy["story_contract"] = dict(screenplay.get("story_contract") or {})
        if screenplay.get('request_contract') is not None:
            strategy['request_contract'] = copy.deepcopy(screenplay['request_contract'])
        strategy["beat_ladder"] = list(screenplay.get("beat_ladder") or [])
        character_bibles: dict[str, dict[str, str]] = {}
        for item in source_characters if isinstance(source_characters, list) else []:
            if not isinstance(item, dict):
                continue
            character_id = str(item.get("id") or "").strip()
            if not character_id:
                continue
            bible = {
                key: str(item.get(key) or "").strip()
                for key in (
                    "name",
                    "role",
                    "lived_context",
                    "current_want",
                    "leverage",
                    "speech_logic",
                    "never_says",
                    "physical_habit",
                )
                if str(item.get(key) or "").strip()
            }
            pressure_engine = _character_pressure_engine(item)
            if pressure_engine:
                bible["pressure_engine"] = pressure_engine
            character_bibles[character_id] = bible
        strategy["character_bibles"] = character_bibles
        strategy["source"] = "immutable_dialogue_screenplay_v3"
        draft.dialogue_strategy = strategy

    @staticmethod
    def _lock_screenplay_before_parse(
        raw_text: str,
        screenplay: dict[str, Any],
        *,
        production_patch: bool = False,
        require_visual_treatments: bool = False,
        require_opening_compositions: bool = False,
        require_bound_opening_roles: bool = False,
    ) -> str:
        """Expand production patches and lock creative fields before validation.

        Invalid production bindings fail this stage, not the creative pass.
        This is the only step that replaces immutable screenplay fields.  The
        post-parse finalizer merely verifies the lock and restores metadata
        omitted from the compact compiler request.
        """

        payload = parse_json_object(raw_text)
        source_shots = screenplay.get("shots")
        source_characters = screenplay.get("characters")
        compiled_shots = payload.get("shots")
        if not isinstance(source_shots, list) or not isinstance(compiled_shots, list):
            raise ValueError("production compiler omitted screenplay shots")
        if not production_patch and len(source_shots) != len(compiled_shots):
            raise ValueError("production compiler changed screenplay shot count")
        if production_patch and any(not isinstance(item, dict) for item in compiled_shots):
            raise ValueError("production patch shots must be objects")
        source_ids = [str(item.get("id") or "").strip() for item in source_shots]
        compiled_ids = [str(item.get("id") or "").strip() for item in compiled_shots]
        if production_patch:
            if len(set(compiled_ids)) != len(compiled_ids) or not set(compiled_ids).issubset(source_ids):
                raise ValueError("production patch has missing, duplicate or unknown shot IDs")
            forbidden = {"title", "summary"}.intersection(payload)
            for item in compiled_shots:
                forbidden.update({"description", "action", "subjects", "dialogues"}.intersection(item))
            if forbidden:
                raise ValueError(f"production patch returned immutable fields: {sorted(forbidden)}")
            from shortdrama_pipeline.planning.production_state import expand_production_patches
            expand_production_patches(payload, screenplay)
            compiled_shots = payload["shots"]
        elif any(compiled_ids) and source_ids != compiled_ids:
            raise ValueError("production compiler changed screenplay shot ids or order")

        subjects = payload.get("subjects")
        subject_by_id = {
            str(item.get("id") or "").strip(): item
            for item in subjects if isinstance(item, dict)
        } if isinstance(subjects, list) else {}
        subject_ids = set(subject_by_id)
        if production_patch:
            expected_subject_ids = {str(item["id"]) for item in source_characters}
            if len(subject_by_id) != len(subjects) or subject_ids != expected_subject_ids:
                raise ValueError("production patch has missing, duplicate or unknown character IDs")
            if any({"name", "role"}.intersection(item) for item in subjects):
                raise ValueError("production patch returned immutable character fields")
        for character in source_characters if isinstance(source_characters, list) else []:
            character_id = str(character.get("id") or "").strip()
            if character_id and character_id not in subject_ids:
                raise ValueError("production compiler omitted a screenplay character")
            if character_id:
                subject = subject_by_id[character_id]
                if str(character.get("name") or "").strip():
                    subject["name"] = str(character.get("name") or "").strip()
                if str(character.get("role") or "").strip():
                    subject["role"] = str(character.get("role") or "").strip()
                visual = subject.setdefault("visual_spec", {})
                for field in ("identity_id", "manifestation"):
                    if field in character:
                        visual[field] = character[field]

        if require_visual_treatments:
            for subject in subject_by_id.values():
                visual = subject.setdefault("visual_spec", {})
                value = visual.get("visual_treatment_en")
                treatment = " ".join(value.split()) if isinstance(value, str) else ""
                if not treatment or len(treatment) > 240:
                    raise ValueError(
                        f"subject {subject['id']}: visual_treatment_en must be one nonempty "
                        "English rendering definition, at most 240 characters; explicitly "
                        "choose opacity and any local effect without changing identity"
                    )
                visual["visual_treatment_en"] = treatment

        scenes = payload.get("scenes")
        scene_ids = [
            str(item.get("id") or "").strip()
            for item in scenes if isinstance(item, dict) and str(item.get("id") or "").strip()
        ] if isinstance(scenes, list) else []
        if not scene_ids:
            raise ValueError("production compiler omitted all screenplay scenes")
        valid_scene_ids = set(scene_ids)
        prop_ids = {
            str(item.get("id") or "").strip()
            for item in payload.get("props", []) if isinstance(item, dict)
        }

        if production_patch:
            from shortdrama_pipeline.planning.production_state import hydrate_production_state
            if require_opening_compositions and any(
                not isinstance(item.get("opening_frame"), dict)
                or not isinstance(item["opening_frame"].get("composition"), dict)
                for item in compiled_shots
            ):
                raise ValueError("each production shot requires a short opening_frame.composition")
            hydrate_production_state(payload, screenplay, require_bound_opening_roles=require_bound_opening_roles)
            if screenplay.get('_require_camera_change'):
                scene_starts = {group['shot_ids'][0] for group in screenplay.get('_scene_groups', [])
                                if group.get('shot_ids')}
                validate_shot_camera_changes(compiled_shots, source_shots, {}, scene_starts=scene_starts)

        payload["title"] = str(screenplay.get("title") or payload.get("title") or "").strip()
        payload["summary"] = str(screenplay.get("summary") or payload.get("summary") or "").strip()
        for compiled, source in zip(compiled_shots, source_shots):
            compiled["id"] = str(source.get("id") or "").strip()
            if str(compiled.get("scene_id") or "").strip() not in valid_scene_ids:
                if production_patch:
                    raise ValueError("production patch references an unknown scene")
                compiled["scene_id"] = scene_ids[0]
            if production_patch:
                if not str(compiled.get("world_blocking") or "").strip():
                    raise ValueError("production patch omitted opening-frame state")
                if any(str(value).strip() not in prop_ids for value in compiled.get("props", [])):
                    raise ValueError("production patch references an unknown prop")
            visible_ids = [
                str(value).strip()
                for value in source.get("visible_character_ids", [])
                if str(value).strip() in subject_ids
            ]
            locked_dialogues = [
                dict(line) for line in source.get("dialogues", [])
                if isinstance(line, dict)
            ]
            for line in locked_dialogues:
                speaker = str(line.get("speaker") or "").strip()
                if speaker and speaker not in visible_ids:
                    visible_ids.append(speaker)
            compiled["description"] = str(source.get("action") or "").strip()
            compiled["action_duration_seconds"] = float(source.get("action_duration_seconds", 0.0))
            compiled["subjects"] = visible_ids
            compiled["dialogues"] = locked_dialogues
            if source.get("speech_mode") == "silent_action" and not locked_dialogues:
                compiled["frame_type"] = "nonverbal_insert"
            compiled["props"] = [
                str(value).strip()
                for value in compiled.get("props", [])
                if str(value).strip() in prop_ids
            ]
        compiled_by_id = {shot["id"]: shot for shot in compiled_shots}
        for group in screenplay.get("_scene_groups", []):
            group_ids = group["shot_ids"]
            if any(shot_id not in compiled_by_id for shot_id in group_ids):
                raise ValueError("authored scene group references an unknown shot")
            if len({compiled_by_id[shot_id]["scene_id"] for shot_id in group_ids}) > 1:
                raise ValueError(
                    "production compiler split one continuous scene across different "
                    "scene_ids; speaker/camera changes must retain the shared scene and blocking"
                )
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    def _repair_accepted_fidelity_dialogue(
        self, draft: StoryPlan, request: str, options: dict[str, Any], error: ValueError,
    ) -> StoryPlan:
        """Reopen only critic-named dialogue with its author, once, before media.

        Acceptance can change wording after the earlier fidelity check. A
        missing spoken anchor is not a reason to discard the whole screenplay
        or ask the production compiler to invent dialogue.
        """
        if not _request_fidelity_allows_dialogue_only_repair(error):
            raise error
        report = json.loads(str(error).split("Request fidelity gate failed: ", 1)[1])
        if report.get("contradictions"):
            raise error
        run_dir = Path(str(options.get("_run_dir") or ""))
        source_path = run_dir / "artifacts" / "dialogue_screenplay.json"
        result_path = run_dir / "reports" / "request_fidelity_dialogue_repair.json"
        if not options.get("_run_dir") or not source_path.is_file() or result_path.exists():
            raise error
        candidate = read_json(source_path)
        source_shots = candidate.get("shots", [])
        if [item.get("id") for item in source_shots] != [shot.id for shot in draft.shots]:
            raise ValueError("saved screenplay does not match the current draft")
        for source, shot in zip(source_shots, draft.shots):
            if [(line.get("speaker"), line.get("text")) for line in source.get("dialogues", [])] != [
                (line.speaker, line.text) for line in shot.dialogues
            ] or str(source.get("action") or "") != shot.description:
                raise ValueError("saved screenplay differs from current dialogue or action")
        budget = int((options.get("planning_context") or {}).get("i2v_max_chinese_chars_per_shot") or 0)
        candidate = self._repair_screenplay_fidelity_dialogue(
            candidate, request, options, error, spoken_unit_budget=budget)
        raw = self._lock_screenplay_before_parse(json.dumps(draft.to_dict(), ensure_ascii=False), candidate)
        repaired = StoryPlan.from_dict(json.loads(raw))
        self._finalize_compiled_plan(repaired, candidate)
        recalculate_planned_shot_durations(repaired, options)
        repaired.validate()
        write_json(source_path, candidate)
        snapshot_path = run_dir / "reports" / "planner_canvas_draft_pre_review.json"
        if snapshot_path.is_file():
            snapshot = read_json(snapshot_path)
            snapshot["plan"] = repaired.to_dict()
            write_json(snapshot_path, snapshot)
        return repaired

    def _compile_with_local_binding_repair(
        self, text: str, screenplay: dict[str, Any], options: dict[str, Any], budget: dict[str, Any],
        *, return_patch: bool = False,
    ) -> str:
        """Bound retries per shot/field, without spending another shot's allowance."""
        from shortdrama_pipeline.planning.production_state import (
            INITIAL_STATE_INSTRUCTION, ProductionBindingError, ProductionBindingRepairExhausted,
        )
        while True:
            try:
                compiled = self._lock_screenplay_before_parse(
                    text, screenplay, production_patch=True,
                    require_visual_treatments=True, require_opening_compositions=True,
                    require_bound_opening_roles=bool(options.get('_bound_opening_roles')))
                # Capacity belongs to the current batch's own retry boundary,
                # not a late whole-plan repair after all batches are committed.
                if '_compiler_local_shot_ids' in options:
                    self._validate_production_reference_budgets(compiled, options)
                return text if return_patch else compiled
            except ProductionBindingError as error:
                allowed_shots = options.get('_compiler_local_shot_ids')
                if allowed_shots is not None and error.shot_id not in allowed_shots:
                    raise ProductionBindingRepairExhausted(
                        f'{error.shot_id}: a committed earlier batch failed validation; '
                        'do not rewrite it while compiling a different batch') from error
                scope = (error.shot_id, tuple(sorted(error.fields)))
                with budget.get('_lock') or contextlib.nullcontext():
                    scopes = budget.setdefault('scopes', {})
                    scope_attempt = int(scopes.get(scope, 0))
                    if scope_attempt >= budget['limit']:
                        raise ProductionBindingRepairExhausted(str(error)) from error
                    budget['used'] += 1
                    repair_number = budget['used']
                    scopes[scope] = scope_attempt + 1
                context = {**error.context, 'allowed_fields': list(error.fields), 'diagnosis': str(error)}
                rules = [
                    '只修当前镜头列出的allowed_fields，输出JSON字段映射，不重写资产或故事。',
                    '原动作、起止状态、首帧描述、出场时机及其他字段均锁定。',
                ]
                if 'initial_positions' in error.fields:
                    rules.append(
                        '补齐required_new_subject_ids；稍后出现者登记入场位置，不代表首帧可见。'
                        'require_explicit_opening_positions为true时也逐人列出required_opening_subject_ids。'
                        '连续者保持inherited_positions；仅原位与本镜明示start_state冲突，且previous_shot.end_state支持接续时，'
                        '由你按两镜语义判断能否接续；修正项加handoff:{previous_end:前镜结尾依据,current_start:本镜开头依据}，可转述。'
                        '不把本镜未来动作提前到首帧，不凭空搬人；返回者可登记新起点。只用给定stations，不共占单人位。')
                if 'moves' in error.fields:
                    rules.append(
                        'moves只列allowed_subject_ids中由原动作发生位移的人及其终点；'
                        '不调度本镜从未入画的人，不新增动作，无位移则空数组。只用给定stations。')
                if {'initial_positions', 'moves'}.intersection(error.fields):
                    rules.append(
                        'initial_positions写动作前位置，moves写动作后终点；'
                        '修正开场时同步保留原动作的走位，首帧画外但本镜入画者也要记录既定移动。'
                        '若必须改既定动作、起止态或人物名单才能消除冲突，返回{"needs_author_repair":true}，不偷偷改故事。')
                if {'props', 'opening_frame.prop_ids'}.intersection(error.fields):
                    rules.append(
                        'props为整镜道具，opening_frame.prop_ids为首帧可见子集。只用registered_props；'
                        '不删除动作必需物件、不提前显现后续道具。')
                if 'subject_visibility' in error.fields:
                    if (error.context.get('local_context') or {}).get('visibility_entry_format') == 'bound_roles':
                        rules.append(
                            'subject_visibility按required_opening_subject_ids的固定顺序每人填'
                            '{visibility:可见范围,is_support:布尔值}，不输出ID，不增减人物；不填稍后入画者。')
                    else:
                        rules.append(
                            'subject_visibility只输出字符串数组，按required_opening_subject_ids原顺序每人一句'
                            '可见部位、朝向和景别；不输出人物ID，不增减首帧人物。')
                if 'opening_frame.composition' in error.fields:
                    rules.append(
                        'opening_frame.composition返回对象：focus为1–40字焦点，framing为1–80字取景，'
                        'must_show为1–3条静态细节、每条最多40字；support_subject_ids和support_prop_ids为ID数组，'
                        '分别只能取自opening_frame.subject_ids和prop_ids，无陪衬则[]。'
                        '若给出required_support_subject_ids，该列表已锁定，逐字回填，不重新选择人物。'
                        '整份构图只描述首帧，不画absent_subject_ids或稍后动作，不靠删关键证据凑数。')
                    local = error.context.get('local_context') or {}
                    if 'continue_same_take' in local:
                        rules.append(
                            'continue_same_take为true时沿用前镜framing及景别；否则选择实际不同的机位或景别。'
                            '若原有camera_setup，按修正后的取景更新same_viewpoint_as_previous与shot_size'
                            '（wide、medium、close、detail）。')
                if 'initial_state' in error.fields:
                    rules.append(
                        INITIAL_STATE_INSTRUCTION +
                        'required_opening_prop_ids必须逐项保留；refreshable_asset_ids可按既定开场更新，'
                        '其余inherited_state不改写。保留未报错的正确项，只修diagnosis指出的问题，不改state_updates。')
                if {'initial_state', 'state_updates'}.intersection(error.fields):
                    rules.append(
                        '状态项为[登记人物或道具id,静态状态]，不用名称、场景或临时id。'
                        '按原动作和起止状态，将错误引用对应到registered_assets，不重置或删除有效事实。'
                        '若没有可对应的登记资产且必须改资产表才成立，返回{"needs_author_repair":true}。')
                rules.append('每个allowed_fields逐字作为一个JSON键，按字段原类型返回完整值；不输出其他键或解释。')
                messages = [
                    {'role': 'system', 'content': ''.join(rules)},
                    {'role': 'user', 'content': json.dumps(context, ensure_ascii=False, separators=(',', ':'))},
                ]
                local_options = {key: value for key, value in options.items()
                                 if key not in {'_structured_output_schema', '_structured_output_name',
                                                '_structured_output_strict', '_prompt_cache_static_prefix'}}
                local_options.update(max_tokens=1800, max_tokens_cap=1800, _stream_override=False)
                try:
                    self._raise_if_cancelled(local_options)
                    data = self.client.post_json(self.endpoint, self._planner_payload(
                        messages, local_options, self.request_format))
                    self._record_api_usage(data, 'planner_local_binding_repair', local_options)
                    patch = parse_json_object(_extract_text(data))
                    if patch == {'needs_author_repair': True}:
                        raise ProductionBindingRepairExhausted(
                            f'{error.shot_id}: production binding cannot preserve the authored action, '
                            'boundaries or cast; return the cited local conflict to planning, '
                            'without deleting authored action or identity references')
                    if not isinstance(patch, dict) or set(patch) != set(error.fields):
                        raise ValueError('Local binding repair changed forbidden fields')
                    payload = parse_json_object(text)
                    row = next(item for item in payload['shots'] if item['id'] == error.shot_id)
                    for key, value in patch.items():
                        expected_type = dict if key == 'opening_frame.composition' else list
                        if not isinstance(value, expected_type):
                            raise ValueError(f'Local binding repair requires a complete {expected_type.__name__} for {key}')
                        target = row
                        path = key.split('.')
                        for part in path[:-1]:
                            target = target[part]
                        if key == 'opening_frame.composition':
                            camera = (target.get(path[-1]) or {}).get('camera_setup')
                            if camera is not None:
                                value.setdefault('camera_setup', camera)
                        target[path[-1]] = value
                    # A drawing instruction authored before this local repair
                    # may still describe the rejected geometry or visibility.
                    # Re-author only this affected image from its final contract.
                    if isinstance(row.get('opening_frame'), dict):
                        row['opening_frame'].pop('image_prompt', None)
                    if 'continue_same_take' in (error.context.get('local_context') or {}):
                        row.pop('storyboard_derivation', None)
                    if options.get('_run_dir'):
                        write_json(ensure_dir(Path(str(options['_run_dir'])) / 'reports') /
                                   f"compiler_binding_repair_{repair_number}.json",
                                   {'shot_id': error.shot_id, 'scope_attempt': scope_attempt + 1,
                                    'scope_limit': budget['limit'], 'input': context, 'patch': patch})
                    text = json.dumps(payload, ensure_ascii=False)
                except Exception as failure:
                    if getattr(failure, '_shortdrama_control', False):
                        raise
                    raise ProductionBindingRepairExhausted(
                        f'{error.shot_id}: local binding repair failed: {failure}') from failure

    def repair_storyboard_spatial_input(self, context: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
        """One shot-local call after an explicit input-conflict report, never a story reroll."""
        messages = [
            {'role': 'system', 'content': (
                '修正本镜制作安排中的矛盾，输出JSON。global_context给场景与固定外观，local_context给原剧情和本镜。'
                '保留人物、原动作、出场时序、关键道具状态和结束落点，不改故事。'
                '站位编号是制作安排；模糊方位词不自动等于另一个站位，也不要求精确摆姿。'
                '先用incoming_positions满足既定start_state；仅原位与明示开场冲突才校正旧标注。普通站位微调只限同一地标区域内自然伸手或小步可达，'
                '并在position_adjustments逐人说明原位、目标位及连续性依据，不凭空跨地标、换边或互换座位。'
                '若previous_shot与本镜既定start_state已说明镜头间的空间衔接，可用relation=authored_handoff校正滞后的站位标注；'
                '由你按两镜语义判断，仅原剧情支持时附handoff:{previous_end:前镜结尾依据,current_start:本镜开头依据}，可转述；'
                '不新增事件、不把本镜后续动作提前到首帧。'
                '不改已有站位定义，最多新增两个相邻单人位，不让两人占同一点；结束落点不变。'
                '只改opening_positions、subject_visibility、composition.framing、subject_states、prop_states和scene_state。'
                'focus、must_show和support列表逐字保留；两类states保持原有ID，按既定开场统一人物穿戴、持物与道具归属、容器内容，修正过期标注。'
                '状态不复述固定外观、不新增动作；不能只改一处说明，却留下另一处相反要求。'
                'scene_state仅按既定开场纠正本场设施或光线的过期状态，不改固定布局，不提前本镜结果。'
                '可见范围和新增站位描述各≤160字，状态各用一句话、尽量≤160字；framing≤80字。'
                '只输出{status:"repaired"或"unresolved",opening_positions:{人物ID:站位ID},'
                'new_stations:{新站位ID:地标关系},subject_visibility:{首帧人物ID:可见范围},'
                'composition:{focus,framing,must_show,support_subject_ids,support_prop_ids},'
                'subject_states:{原有人物ID:当前状态},prop_states:{原有道具ID:当前状态},scene_state:"仅需纠正时填写当前场景状态，否则省略",position_adjustments:[{subject_id,from_station,to_station,'
                'relation:"same_landmark_area"或"authored_handoff",reason:"≤120字"}]}。未改连续人物的站位时position_adjustments=[]。'
                '若须新增剧情事件、跳过既定动作或破坏前后连续性才能消除矛盾，返回status=unresolved。')},
            {'role': 'user', 'content': json.dumps(context, ensure_ascii=False, separators=(',', ':'))},
        ]
        local_options = {**options, 'max_tokens': 2500, 'max_tokens_cap': 2500}
        self._raise_if_cancelled(local_options)
        data = self.client.post_json(self.endpoint, self._planner_payload(messages, local_options, self.request_format))
        self._record_api_usage(data, 'planner_spatial_input_repair', local_options)
        return parse_json_object(_extract_text(data))

    def _repair_storyboard_reference_budget(
        self, draft: StoryPlan, limit: int, options: dict[str, Any], state: dict[str, int],
    ) -> StoryPlan:
        """Use a shared two-call budget for local framing patches, not story rewrites."""
        from shortdrama_pipeline.planning.reference_budget import (
            apply_budget_repair, budget_repair_context, storyboard_reference_overflows,
            validate_storyboard_reference_budget, StoryboardReferenceRepairExhausted,
        )
        feedback = ''
        while storyboard_reference_overflows(draft, limit) and state['used'] < 2:
            self._raise_if_cancelled(options)
            context = budget_repair_context(draft, limit)
            state['used'] += 1
            messages = [
                {'role': 'system', 'content': (
                    '只修正超出参考图容量的首帧构图，输出JSON。锁定故事、台词、'
                    '人物位置、道具持有人及起止状态。可用取景将不涉及动作和首帧重点的非关键陪衬道具，'
                    '以及support_subject_ids中无台词且不参与本镜动作的陪衬人物裁到画外。'
                    '说话人、动作参与者、must_show和故事证据不可裁掉。画外不等于消失或另行入场，'
                    '不可把状态变化提前，也不可新增参考图。保持focus和must_show不变。'
                    'subject_ids是取景内的人物，不是全场在场者；静默陪衬在原站位画外不破坏连续性。'
                    'prop_ids也只列首帧实际可见的物件本体，不是全镜道具清单。'
                    '被容器或遮挡物完全挡住的物件可从本帧prop_ids移除，即使它参与后续动作；'
                    '保留容器、包含关系及原剧情状态，不把内部物拿出来证明存在。'
                    'must_show要求看见物件本体时仍不可移除；其余世界在场、持有人和物内状态不变。'
                    '按minimum_references_to_crop核算总共须裁几项，人物和道具可以同时裁，不能只检查道具。'
                    '只输出{shots:[{id,subject_ids,prop_ids,description,framing,reason}]}，顺序与输入一致。'
                    'description为静态首帧描述且不超过240字，framing不超过80字，reason不超过160字。'
                    '若无法无损裁剪，返回{shots:[]}，不要伪造合格构图。')},
                {'role': 'user', 'content': json.dumps(context, ensure_ascii=False)
                 + ('\n上次局部补丁错误：' + feedback if feedback else '')},
            ]
            local_options = {**options, 'max_tokens': 3500, 'max_tokens_cap': 3500}
            run_dir = options.get('_run_dir')
            audit = {'attempt': state['used'], 'input': context, 'status': 'started'}
            path = (Path(str(run_dir)) / 'reports' / f"storyboard_reference_repair_{state['used']}.json"
                    if run_dir else None)
            if path:
                ensure_dir(path.parent)
                write_json(path, audit)
                write_json(path.parent / 'storyboard_reference_budget_candidate.json', draft.to_dict())
            try:
                data = self.client.post_json(
                    self.endpoint, self._planner_payload(messages, local_options, self._planner_formats()[0]))
                self._record_api_usage(data, 'planner_storyboard_reference_repair', local_options)
                patch = parse_json_object(_extract_text(data).strip())
                audit['output'] = patch
                if patch == {'shots': []}:
                    audit['status'] = 'not_safely_repairable'
                    break
                draft = apply_budget_repair(draft, context, patch)
                audit['status'] = 'applied'
                feedback = ''
            except ValueError as error:
                feedback = str(error)
                audit.update(status='rejected', error=feedback)
            finally:
                if path:
                    write_json(path, audit)
        try:
            validate_storyboard_reference_budget(draft, limit)
        except ValueError as error:
            raise StoryboardReferenceRepairExhausted(str(error)) from error
        return draft

    def _repair_video_reference_budget(
        self, draft: StoryPlan, limit: int, options: dict[str, Any], state: dict[str, int],
    ) -> StoryPlan:
        """Correct leaked scene inventory locally; never prune required identities."""
        from shortdrama_pipeline.planning.reference_budget import (
            apply_video_prop_scope_repair, video_prop_scope_repair_context,
            video_reference_overflows, validate_video_reference_budget,
        )
        feedback = ''
        while video_reference_overflows(draft, limit) and state['used'] < 2:
            context = video_prop_scope_repair_context(draft, limit)
            if any(sum(ref.startswith('subject:') for ref in row['required']) > limit
                   for row in context['shots']):
                break  # A cast overflow needs new authored shot boundaries.
            self._raise_if_cancelled(options)
            state['used'] += 1
            messages = [
                {'role': 'system', 'content': (
                    '只修列出镜头的整镜道具清单，不改动作、人物、台词、首帧和状态。'
                    '去掉本镜始终在画外、未参与本镜动作的全场库存；入画、穿戴、持有或被操作的道具必须保留。'
                    '容量仅用于判断能否制作，不是删除必要道具的理由。若确需全部道具仍超限，返回{shots:[]}，交给编剧拆段。'
                    '只返回JSON对象{shots:[{id,prop_ids}]}，镜头及顺序与输入一致。')},
                {'role': 'user', 'content': json.dumps(context, ensure_ascii=False)
                 + ('\n上次局部补丁错误：' + feedback if feedback else '')},
            ]
            local_options = {**options, 'max_tokens': 1800, 'max_tokens_cap': 1800}
            run_dir = options.get('_run_dir')
            path = (Path(str(run_dir)) / 'reports' / f"video_reference_repair_{state['used']}.json"
                    if run_dir else None)
            audit = {'attempt': state['used'], 'input': context, 'status': 'started'}
            if path:
                ensure_dir(path.parent)
                write_json(path, audit)
                write_json(path.parent / 'video_reference_budget_candidate.json', draft.to_dict())
            try:
                data = self.client.post_json(
                    self.endpoint, self._planner_payload(messages, local_options, self._planner_formats()[0]))
                self._record_api_usage(data, 'planner_video_reference_scope_repair', local_options)
                patch = parse_json_object(_extract_text(data).strip())
                audit['output'] = patch
                if patch == {'shots': []}:
                    audit['status'] = 'needs_authored_split'
                    break
                draft = apply_video_prop_scope_repair(draft, context, patch)
                audit['status'] = 'applied'
                feedback = ''
            except ValueError as error:
                feedback = str(error)
                audit.update(status='rejected', error=feedback)
            finally:
                if path:
                    write_json(path, audit)
        validate_video_reference_budget(draft, limit)
        return draft

    def _create_canvas_draft(self, request: str, options: dict[str, Any]) -> StoryPlan:
        shot_count = int(options.get("shot_count", 6))
        shot_count_mode = str(options.get("shot_count_mode") or "fixed").strip().lower()
        automatic_shot_count = shot_count_mode in {"auto", "automatic", "adaptive"}
        shot_count_min = max(1, int(options.get("shot_count_min") or 16))
        shot_count_max = max(
            shot_count_min,
            int(options.get("shot_count_max") or max(shot_count, shot_count_min)),
        )
        if automatic_shot_count:
            shot_count_min, shot_count_max = _duration_aware_source_shot_bounds(
                options.get("target_duration_seconds"),
                shot_count_min,
                shot_count_max,
            )
            shot_count = min(shot_count_max, max(shot_count_min, shot_count))
        else:
            shot_count_min = shot_count
            shot_count_max = shot_count
        planning_context = options.get("planning_context") if isinstance(options.get("planning_context"), dict) else {}
        native_dialogue = bool(
            options.get("veo_native_dialogue")
            or options.get("native_dialogue")
            or planning_context.get("i2v_native_dialogue")
        )
        # Resume the exact authored draft after a semantic review failure.
        # The pre-review artifact is written before critics run, so reusing it
        # avoids sampling a different complete story just because a process
        # stopped before its bounded line repair could finish.
        run_dir_value = options.get("_run_dir")
        pre_review_path = (
            Path(str(run_dir_value))
            / "reports"
            / "planner_canvas_draft_pre_review.json"
            if run_dir_value
            else None
        )
        request_fingerprint = _canvas_draft_request_fingerprint(request, options)
        recovery_paths = (
            sorted(
                pre_review_path.parent.glob("planner_canvas_draft_repair_*.json"),
                reverse=True,
            )
            + [pre_review_path]
            if pre_review_path is not None
            else []
        )
        recovery_path: Path | None = None
        recovery_saved: dict[str, Any] = {}
        for candidate_path in recovery_paths:
            if not candidate_path.exists():
                continue
            candidate_saved = read_json(candidate_path)
            if not isinstance(candidate_saved, dict):
                continue
            if str(candidate_saved.get("request_fingerprint") or "") != request_fingerprint:
                continue
            recovery_path = candidate_path
            recovery_saved = candidate_saved
            break
        if (
            native_dialogue
            and recovery_path is not None
            and not str(options.get("_structural_dialogue_retry_feedback") or "").strip()
            and bool(options.get("resume_pre_review_draft", True))
        ):
            saved = recovery_saved
            saved_plan = saved.get("plan") if isinstance(saved, dict) else None
            if isinstance(saved_plan, dict):
                recovered = StoryPlan.from_dict(saved_plan)
                apply_planning_context_to_plan(recovered, options)
                recovered.validate()
                validate_cover_title_contract(recovered)
                recovery_options = dict(options)
                recovery_options["_immutable_dialogue_screenplay"] = True
                try:
                    self._validate_request_fidelity(
                        recovered,
                        request,
                        recovery_options,
                        defer_camera_grammar=True,
                    )
                except ValueError as recovery_fidelity_error:
                    if _request_fidelity_allows_dialogue_only_repair(recovery_fidelity_error):
                        recovered = self._repair_accepted_fidelity_dialogue(
                            recovered, request, recovery_options, recovery_fidelity_error,
                        )
                    else:
                        raise recovery_fidelity_error
                try:
                    self._validate_native_dialogue_reviews(
                        recovered,
                        request,
                        recovery_options,
                        include_fidelity=False,
                    )
                except ValueError as recovery_review_error:
                    allow_quality_warnings = bool(
                        recovery_options.get(
                            "dialogue_allow_production_quality_warnings",
                            self.config.get(
                                "dialogue_allow_production_quality_warnings",
                                False,
                            ),
                        )
                    )
                    if not (
                        allow_quality_warnings
                        and _dialogue_review_allows_production_with_warnings(
                            recovery_review_error
                        )
                    ):
                        print(
                            "[planner] preserved draft failed dialogue review; "
                            "sampling a fresh screenplay",
                            flush=True,
                        )
                        fresh_options = dict(options)
                        fresh_options["resume_pre_review_draft"] = False
                        fresh_options["_replace_pre_review_draft"] = True
                        return self._create_canvas_draft(request, fresh_options)
                    warning_report = _dialogue_quality_error_report(
                        recovery_review_error
                    ) or {"raw_error": str(recovery_review_error)}
                    report_dir = Path(str(run_dir_value)).resolve() / "reports"
                    ensure_dir(report_dir)
                    write_json(
                        report_dir / "dialogue_quality_warnings.json",
                        {
                            "status": "accepted_with_warnings",
                            "resampled": False,
                            **warning_report,
                        },
                    )
                    print(
                        "[planner] recovered coherent draft accepted with "
                        "non-blocking performance/polish warnings",
                        flush=True,
                    )
                print(
                    "[planner] resumed preserved pre-review draft; repaired "
                    "cited dialogue without resampling the screenplay",
                    flush=True,
                )
                return recovered
        screenplay_artifact = (
            Path(str(run_dir_value)).resolve()
            / "artifacts"
            / "dialogue_screenplay.json"
            if run_dir_value
            else None
        )
        if (
            bool(options.get("resume_dialogue_screenplay"))
            and screenplay_artifact is not None
            and screenplay_artifact.is_file()
        ):
            loaded_screenplay = read_json(screenplay_artifact)
            if not isinstance(loaded_screenplay, dict):
                raise ValueError("saved dialogue screenplay is not a JSON object")
            screenplay_source = loaded_screenplay
            self._validate_screenplay_dialogue_contract(
                screenplay_source,
                options,
                spoken_unit_budget=int(
                    planning_context.get("i2v_max_chinese_chars_per_shot") or 0
                ),
            )
            print(
                "[planner] resumed the latest complete dialogue screenplay "
                "without calling the writer again",
                flush=True,
            )
        else:
            screenplay_source = self._create_dialogue_screenplay(
                request,
                options,
                shot_count=shot_count,
                automatic_shot_count=automatic_shot_count,
                shot_count_min=shot_count_min,
                shot_count_max=shot_count_max,
                spoken_unit_budget=int(
                    planning_context.get("i2v_max_chinese_chars_per_shot") or 0
                ),
            )
        review_mode = str(options.get("dialogue_story_review_mode")
                          or self.config.get("dialogue_story_review_mode") or "atomic").lower()
        if review_mode == "acceptance" and bool(options.get("dialogue_story_quality_gate", True)):
            screenplay_source = self._ensure_screenplay_acceptance(
                screenplay_source, options,
                spoken_unit_budget=int(planning_context.get("i2v_max_chinese_chars_per_shot") or 0),
            )
        # Story structure and final dialogue are immutable from this point on;
        # the compiler may only add the production asset graph.
        options = dict(options)
        options["_immutable_dialogue_screenplay"] = True
        draft_options = dict(options)
        # Each bounded request has its own smaller budget. Do not scale one
        # local response by the total number of shots in the production.
        draft_tokens = min(
            int(options.get("canvas_compiler_max_tokens", 7000)),
            int(options.get("max_tokens_cap", self.max_tokens_cap)),
        )
        draft_options["max_tokens"] = draft_tokens
        draft_options["max_tokens_cap"] = draft_tokens
        # Compile an already locked script, rather than asking this stage to
        # deliberate about the story again. Binding validation and bounded
        # stage-local retries remain enabled; creative stages are unaffected.
        draft_options["reasoning_effort"] = str(
            options.get("canvas_compiler_reasoning_effort", "none")
        )
        draft_options["verbosity"] = str(options.get("canvas_draft_verbosity", "low"))
        # Streaming remains available for compatible services; no request now
        # needs to emit the complete asset graph and all shots together.
        draft_options["_stream_override"] = bool(
            options.get(
                "canvas_draft_stream",
                self.config.get("canvas_draft_stream", True),
            )
        )
        authored_boundaries = bool(native_dialogue and screenplay_source and all(
                isinstance(shot.get("start_state"), dict) and isinstance(shot.get("end_state"), dict)
                for shot in screenplay_source["shots"]))
        if native_dialogue:
            draft_options['_bound_opening_roles'] = authored_boundaries
        canvas_compiler_model = str(
            options.get("_canvas_compiler_model_override")
            or options.get("canvas_compiler_model")
            or self.config.get("canvas_compiler_model")
            or ""
        ).strip()
        if canvas_compiler_model:
            draft_options["_model_override"] = canvas_compiler_model
        last_error: Exception | None = None
        # This bound applies separately to registration, each shot batch, and
        # each distinct local field repair, not to a reroll of the whole graph.
        retry_attempts = attempt_limit(options.get("canvas_compiler_attempts")
                                       or options.get("canvas_draft_retry_attempts"))
        validated_draft: StoryPlan | None = None
        precomputed_dialogue_review_error: Exception | None = None
        dialogue_review_precomputed = False
        reference_repair_state = {'used': 0}
        video_reference_repair_state = {'used': 0}
        # The compiler and each distinct local binding have separate bounds.
        # A new shot's first error must not be rejected because earlier shots
        # already needed small patches. Repeated failure of one scope still stops.
        binding_repair_budget = {'used': 0, 'limit': retry_attempts - 1, 'scopes': {}}
        # Each compiler stage owns its retries and checkpoint. Run assembly
        # and the existing downstream review flow once, never reroll the graph.
        for request_attempt in (1,):
            last_text = ""
            for request_format in (self.request_format,):
                self._raise_if_cancelled(options)
                try:
                    last_text = self._compile_production_in_stages(
                        request, screenplay_source, draft_options, binding_repair_budget)
                    if options.get('_run_dir') and last_text:
                        write_text(Path(str(options['_run_dir'])) / 'reports' /
                                   f'canvas_compiler_response_{request_attempt:02d}_{request_format}.txt', last_text)
                    parse_text = self._compile_with_local_binding_repair(
                        last_text, screenplay_source, draft_options, binding_repair_budget)
                    draft = parse_canvas_draft_json(
                        parse_text,
                        dialogue_driven=native_dialogue,
                    )
                    self._finalize_compiled_plan(draft, screenplay_source)
                    apply_planning_context_to_plan(draft, options)
                    draft.validate()
                    validate_subject_casting_fields(draft)
                    validate_reusable_scene_graph(draft)
                    reference_budget = planning_context.get("storyboard_reference_image_budget")
                    if reference_budget is not None:
                        draft = self._repair_storyboard_reference_budget(
                            draft, int(reference_budget), draft_options, reference_repair_state)
                    video_budget = planning_context.get("video_reference_image_budget")
                    if video_budget is not None:
                        draft = self._repair_video_reference_budget(
                            draft, int(video_budget), draft_options, video_reference_repair_state)
                    validate_cover_title_contract(draft)
                    # Preserve the single authored draft before any semantic
                    # critic runs.  A failed table read must not erase a usable
                    # screenplay and force the next process to sample another
                    # complete story; future recovery can resume from this
                    # immutable artifact and repair only cited lines.
                    if options.get("_run_dir"):
                        pre_review_path = (
                            Path(str(options["_run_dir"]))
                            / "reports"
                            / "planner_canvas_draft_pre_review.json"
                        )
                        existing_fingerprint = ""
                        if pre_review_path.exists():
                            existing_snapshot = read_json(pre_review_path)
                            if isinstance(existing_snapshot, dict):
                                existing_fingerprint = str(
                                    existing_snapshot.get("request_fingerprint") or ""
                                )
                        if (
                            existing_fingerprint != request_fingerprint
                            or bool(options.get("_replace_pre_review_draft"))
                        ):
                            ensure_dir(pre_review_path.parent)
                            write_json(
                                pre_review_path,
                                {
                                    "request_fingerprint": request_fingerprint,
                                    "request_attempt": request_attempt,
                                    "resampled": False,
                                    "plan": draft.to_dict(),
                                },
                            )
                    dialogue_coverage_validated = False
                    if native_dialogue:
                        # Reject dialogue-fit failures before any reference
                        # images are requested. Previously an over-budget or
                        # empty line was discovered only after the complete
                        # asset wave, wasting minutes and leaving a dead run.
                        draft.validate()
                        self._validate_compiled_dialogue_bindings(draft, options)
                        dialogue_coverage_validated = True
                    # New screenplays resolve request fidelity before asset
                    # compilation. Keep the old compiled-plan check only for a
                    # resumed artifact created before request_contract existed.
                    fidelity_already_resolved = bool(
                        options.get("_screenplay_fidelity_resolved")
                    )
                    dialogue_review_error: Exception | None = None
                    dialogue_title_report: dict[str, Any] | None = None
                    fidelity_error: ValueError | None = None

                    def run_dialogue_reviews() -> None:
                        nonlocal dialogue_review_error, dialogue_title_report
                        # Dialogue QA can request a screenplay repair, whereas
                        # cover copy is optional publication metadata. Run the
                        # two independent jobs together, but never let a title
                        # failure resample an otherwise valid screenplay.
                        with ThreadPoolExecutor(
                            max_workers=2,
                            thread_name_prefix="planner-post-screenplay",
                        ) as post_executor:
                            review_future = post_executor.submit(
                                self._validate_native_dialogue_reviews,
                                draft,
                                request,
                                options,
                                include_fidelity=False,
                                include_title=False,
                                coverage_already_validated=(
                                    dialogue_coverage_validated
                                ),
                            )
                            title_future = post_executor.submit(
                                self._polish_cover_title,
                                draft,
                                options,
                            )
                        try:
                            review_future.result()
                        except Exception as error:
                            if getattr(error, "_shortdrama_control", False) or retries_exhausted(error):
                                raise
                            dialogue_review_error = error
                        try:
                            dialogue_title_report = title_future.result()
                        except Exception as error:
                            if getattr(error, "_shortdrama_control", False) or retries_exhausted(error):
                                raise
                            print(
                                "[planner] cover title polish failed; "
                                f"preserving draft title: {error}",
                                flush=True,
                            )

                    if fidelity_already_resolved:
                        run_dialogue_reviews()
                    else:
                        fidelity_snapshot = StoryPlan.from_dict(draft.to_dict())
                        with ThreadPoolExecutor(
                            max_workers=1,
                            thread_name_prefix="planner-fidelity",
                        ) as fidelity_executor:
                            fidelity_future = fidelity_executor.submit(
                                self._validate_request_fidelity,
                                fidelity_snapshot,
                                request,
                                options,
                                defer_camera_grammar=True,
                            )
                            run_dialogue_reviews()
                            try:
                                fidelity_future.result()
                            except ValueError as error:
                                fidelity_error = error
                    fidelity_repaired = False
                    fidelity_repair_feedback: str | None = None
                    try:
                        if fidelity_error is not None:
                            raise fidelity_error
                    except ValueError as fidelity_error:
                        if review_mode == "acceptance":
                            draft = self._repair_accepted_fidelity_dialogue(
                                draft, request, options, fidelity_error,
                            )
                            validated_draft = draft
                            precomputed_dialogue_review_error = None
                            dialogue_review_precomputed = True
                            break
                        # If the requested event/mechanism is already present
                        # visually and only its spoken anchor is missing, keep
                        # the authored 16-30 shot graph and patch the exact
                        # critic-named lines.  Re-sampling the full JSON for one
                        # omitted explanatory sentence cost minutes and often
                        # damaged otherwise stronger dialogue.  Structural
                        # fidelity failures still escape to the complete-draft
                        # retry path below.
                        fidelity_repair_feedback = (
                            _request_fidelity_dialogue_repair_feedback(
                                draft,
                                fidelity_error,
                            )
                            if native_dialogue
                            else None
                        )
                        if not fidelity_repair_feedback:
                            raise
                        repair_options = dict(options)
                        repair_options["_dialogue_repair_feedback"] = fidelity_repair_feedback
                        repair_options["_dialogue_polish_attempt"] = (
                            "request_fidelity_dialogue_repair"
                        )
                        self._direct_dialogue_story(
                            draft,
                            request,
                            repair_options,
                        )
                        recalculate_planned_shot_durations(draft, options)
                        draft.validate()
                        self._validate_native_dialogue_coverage(draft, options)
                        self._validate_request_fidelity(
                            draft,
                            request,
                            options,
                            defer_camera_grammar=True,
                        )
                        fidelity_repaired = True
                    if fidelity_repaired:
                        if dialogue_review_error is None:
                            # The complete blind story review has already
                            # passed.  A fidelity repair can edit only 1-3
                            # named dialogue lines, so re-running the full
                            # 24-shot critic and title editor repeats 20-40s of
                            # work.  Audit the changed delta with the existing
                            # four-axis post-repair gate plus native wording
                            # scan; retain the prior title unless its quoted
                            # evidence was actually changed.
                            delta_options = dict(options)
                            delta_options[
                                "_dialogue_story_review_usage_stage"
                            ] = "planner_dialogue_story_review_fidelity_delta"
                            delta_options["_dialogue_post_repair_feedback"] = str(
                                fidelity_repair_feedback or "request fidelity dialogue repair"
                            )
                            if options.get("_run_dir"):
                                delta_options[
                                    "_dialogue_story_review_report_path"
                                ] = str(
                                    Path(str(options["_run_dir"]))
                                    / "reports"
                                    / "dialogue_story_review_fidelity_delta.json"
                                )
                            try:
                                dialogue_title_report = (
                                    self._validate_native_dialogue_reviews(
                                        draft,
                                        request,
                                        delta_options,
                                        include_fidelity=False,
                                        include_title=False,
                                        precomputed_title_report=dialogue_title_report,
                                    )
                                )
                            except Exception as error:
                                if getattr(error, "_shortdrama_control", False) or retries_exhausted(error):
                                    raise
                                dialogue_review_error = error
                        else:
                            # The fidelity patch changes only 1-3 locked
                            # dialogue lines. If the concurrent blind review
                            # already found a non-local structural gap, those
                            # edits cannot make its full-story evidence pass.
                            # Keep that result and let the one structural
                            # rewrite consume the repaired draft; re-running
                            # story, naturalness, and title here used to spend
                            # another 20-40s merely to reach the same rewrite.
                            # The rewritten draft still receives the complete
                            # unchanged review suite, so this skips duplicate
                            # evidence rather than a quality gate.
                            structural_review_already_known = bool(
                                isinstance(dialogue_review_error, ValueError)
                                and not _dialogue_review_allows_local_repair(
                                    dialogue_review_error,
                                    shot_count=len(draft.shots),
                                )
                            )
                            if not structural_review_already_known:
                                dialogue_review_error = None
                                try:
                                    dialogue_title_report = (
                                        self._validate_native_dialogue_reviews(
                                            draft,
                                            request,
                                            options,
                                            include_fidelity=False,
                                        )
                                    )
                                except Exception as error:
                                    if getattr(error, "_shortdrama_control", False) or retries_exhausted(error):
                                        raise
                                    dialogue_review_error = error
                    validated_draft = draft
                    precomputed_dialogue_review_error = dialogue_review_error
                    dialogue_review_precomputed = True
                    break
                except Exception as error:
                    from shortdrama_pipeline.planning.reference_budget import (
                        StoryboardReferenceRepairExhausted, VideoReferenceCapacityError,
                    )
                    from shortdrama_pipeline.planning.production_state import ProductionBindingRepairExhausted
                    if isinstance(error, (StoryboardReferenceRepairExhausted, VideoReferenceCapacityError,
                                          ProductionBindingRepairExhausted,
                                          _CanvasOutputBudgetExhausted)):
                        raise
                    if getattr(error, "_shortdrama_control", False) or retries_exhausted(error):
                        raise
                    # A production compiler cannot repair a contradiction
                    # already present in the immutable screenplay. Retrying
                    # the compiler with the same locked lines only reproduces
                    # the same failure. Route one such semantic failure back
                    # to the sole creative author as a complete screenplay
                    # rewrite; never patch individual lines here.
                    if "Request fidelity gate failed:" in str(error):
                        if review_mode == "acceptance":
                            raise
                        fidelity_retry_count = int(
                            options.get("_screenplay_fidelity_retry_count") or 0
                        )
                        fidelity_retry_limit = max(
                            0,
                            int(
                                options.get(
                                    "screenplay_fidelity_rewrite_attempts",
                                    self.config.get(
                                        "screenplay_fidelity_rewrite_attempts",
                                        1,
                                    ),
                                )
                            ),
                        )
                        if fidelity_retry_count < fidelity_retry_limit:
                            retry_options = dict(options)
                            retry_options["_screenplay_fidelity_retry_count"] = (
                                fidelity_retry_count + 1
                            )
                            retry_options["_structural_dialogue_retry_feedback"] = str(
                                _compact_stage_feedback(error)
                            )
                            print(
                                "[planner] immutable screenplay failed request "
                                "fidelity; rewriting the complete table read once",
                                flush=True,
                            )
                            return self._create_canvas_draft(
                                request,
                                retry_options,
                            )
                    last_error = error
                    print(
                        f"[planner] production compilation or assembly failed; "
                        f"preserving completed stages: {error}",
                        flush=True,
                    )
                    raise
            if validated_draft is not None:
                break
        if validated_draft is not None:
            if native_dialogue:
                try:
                    if dialogue_review_precomputed:
                        if precomputed_dialogue_review_error is not None:
                            raise precomputed_dialogue_review_error
                    else:
                        self._validate_native_dialogue_reviews(
                            validated_draft,
                            request,
                            options,
                            include_fidelity=False,
                        )
                except ValueError as dialogue_review_error:
                    is_story_gate_failure = (
                        "Dialogue-only story quality gate failed:"
                        in str(dialogue_review_error)
                    )
                    allow_quality_warnings = bool(
                        options.get(
                            "dialogue_allow_production_quality_warnings",
                            self.config.get(
                                "dialogue_allow_production_quality_warnings",
                                False,
                            ),
                        )
                    )
                    if (
                        is_story_gate_failure
                        and allow_quality_warnings
                        and _dialogue_review_allows_production_with_warnings(
                            dialogue_review_error
                        )
                    ):
                        warning_report = _dialogue_quality_error_report(
                            dialogue_review_error
                        ) or {"raw_error": str(dialogue_review_error)}
                        run_dir_value = options.get("_run_dir")
                        if run_dir_value:
                            report_dir = Path(str(run_dir_value)).resolve() / "reports"
                            ensure_dir(report_dir)
                            write_json(
                                report_dir / "dialogue_quality_warnings.json",
                                {
                                    "status": "accepted_with_warnings",
                                    "resampled": False,
                                    **warning_report,
                                },
                            )
                        print(
                            "[planner] coherent first draft accepted with "
                            "non-blocking performance/polish warnings; no resampling",
                            flush=True,
                        )
                        _lock_dialogue_script(validated_draft)
                        return validated_draft
                    outcome_event_repair_attempted = False
                    if (
                        is_story_gate_failure
                        and not bool(options.get("_immutable_dialogue_screenplay"))
                        and not bool(
                            options.get(
                                "_localized_outcome_event_repair_attempted",
                                False,
                            )
                        )
                        and _dialogue_review_allows_local_outcome_event_repair(
                            dialogue_review_error,
                            shot_count=len(validated_draft.shots),
                        )
                    ):
                        outcome_event_repair_attempted = True
                        candidate = StoryPlan.from_dict(validated_draft.to_dict())
                        repair_options = dict(options)
                        repair_options["_dialogue_repair_feedback"] = str(
                            dialogue_review_error
                        )
                        repair_options["_dialogue_allow_event_rewrite"] = True
                        repair_options["_dialogue_polish_attempt"] = (
                            "outcome_event_repair"
                        )
                        try:
                            self._direct_dialogue_story(
                                candidate,
                                request,
                                repair_options,
                            )
                            recalculate_planned_shot_durations(candidate, options)
                            candidate.validate()
                            self._validate_native_dialogue_coverage(candidate, options)
                            self._validate_request_fidelity(
                                candidate,
                                request,
                                options,
                                defer_camera_grammar=True,
                            )
                            # The initial review already completed the title
                            # branch before surfacing the dialogue error. Keep
                            # that audited report across a tail-event patch;
                            # _validate_native_dialogue_reviews will re-polish
                            # only if the changed lines invalidate its quoted
                            # evidence. Re-running a still-grounded title and
                            # blind title judge added 8-20 seconds to otherwise
                            # local outcome repairs.
                            preserved_title_report: dict[str, Any] | None = None
                            run_dir_value = options.get("_run_dir")
                            if run_dir_value:
                                title_report_path = (
                                    Path(str(run_dir_value)).resolve()
                                    / "reports"
                                    / "cover_title_polish.json"
                                )
                                if title_report_path.is_file():
                                    with contextlib.suppress(Exception):
                                        loaded_title_report = read_json(
                                            title_report_path
                                        )
                                        if isinstance(loaded_title_report, dict):
                                            preserved_title_report = (
                                                loaded_title_report
                                            )
                            self._validate_native_dialogue_reviews(
                                candidate,
                                request,
                                options,
                                include_fidelity=False,
                                include_title=preserved_title_report is None,
                                precomputed_title_report=preserved_title_report,
                            )
                        except Exception as event_repair_error:
                            if getattr(event_repair_error, "_shortdrama_control", False):
                                raise
                            run_dir_value = options.get("_run_dir")
                            if run_dir_value:
                                report_dir = (
                                    Path(str(run_dir_value)).resolve() / "reports"
                                )
                                ensure_dir(report_dir)
                                write_json(
                                    report_dir
                                    / "dialogue_outcome_event_repair_failure.json",
                                    {"error": str(event_repair_error)},
                                )
                        else:
                            _lock_dialogue_script(candidate)
                            return candidate
                    structural_retry_count = int(
                        options.get("_structural_dialogue_retry_count") or 0
                    )
                    structural_rewrite_limit = max(
                        0,
                        int(
                            options.get(
                                "dialogue_structural_rewrite_attempts",
                                self.config.get(
                                    "dialogue_structural_rewrite_attempts",
                                    1,
                                ),
                            )
                        ),
                    )
                    if (
                        not is_story_gate_failure
                        or structural_retry_count >= structural_rewrite_limit
                    ):
                        raise
                    retry_options = dict(options)
                    if outcome_event_repair_attempted:
                        retry_options[
                            "_localized_outcome_event_repair_attempted"
                        ] = True
                    retry_options["_structural_dialogue_retry_count"] = (
                        structural_retry_count + 1
                    )
                    retry_options["_structural_dialogue_retry_feedback"] = str(
                        _compact_stage_feedback(dialogue_review_error)
                    )
                    # The critic is rewriting this exact authored draft, not
                    # choosing the story length again. Pin the already-valid
                    # shot count so the schema and output-token ceiling do not
                    # reserve space for the original auto range (often up to
                    # 36 shots). This preserves every shot while making a rare
                    # structural repair materially cheaper and faster.
                    locked_shot_count = len(validated_draft.shots)
                    retry_options["shot_count_mode"] = "fixed"
                    retry_options["shot_count"] = locked_shot_count
                    retry_options["shot_count_min"] = locked_shot_count
                    retry_options["shot_count_max"] = locked_shot_count
                    # Preserve the exact trigger before the recursive rewrite
                    # overwrites the canonical review report.  Production
                    # profiles otherwise only show that a rewrite happened,
                    # not which score or issue made it necessary, which makes
                    # prompt-quality regressions impossible to diagnose.
                    run_dir_value = options.get("_run_dir")
                    if run_dir_value:
                        report_dir = Path(str(run_dir_value)).resolve() / "reports"
                        ensure_dir(report_dir)
                        trigger_report = _dialogue_quality_error_report(
                            dialogue_review_error
                        ) or {"raw_error": str(dialogue_review_error)}
                        write_json(
                            report_dir / "dialogue_structural_rewrite_trigger.json",
                            trigger_report,
                        )
                        write_json(
                            report_dir / "dialogue_plan_pre_rewrite.json",
                            validated_draft.to_core_dict(),
                        )
                        canonical_review = report_dir / "dialogue_story_review.json"
                        if canonical_review.exists():
                            with contextlib.suppress(Exception):
                                write_json(
                                    report_dir
                                    / "dialogue_story_review_pre_rewrite.json",
                                    read_json(canonical_review),
                                )
                    # Keep the schema-stable planning model by default. The
                    # dialogue reviewer/director may be a different model, but
                    # experiments showed that handing the full production JSON
                    # to it caused repeated omissions (summary, voice_profile,
                    # casting age) and dominated planning latency. A dedicated
                    # rewrite model remains opt-in for configs that validate it.
                    rewrite_model = str(
                        options.get("dialogue_structural_rewrite_model")
                        or self.config.get("dialogue_structural_rewrite_model")
                        or ""
                    ).strip()
                    if rewrite_model:
                        retry_options["_canvas_compiler_model_override"] = rewrite_model
                    print(
                        "[planner] blind review found a structural quality gap; "
                        "running one critic-guided rewrite of the same draft",
                        flush=True,
                    )
                    return self._create_canvas_draft(request, retry_options)
                _lock_dialogue_script(validated_draft)
            else:
                self._polish_cover_title(validated_draft, options)
            return validated_draft
        if last_error:
            raise last_error
        raise RuntimeError("Compatible API canvas draft failed without an error")
