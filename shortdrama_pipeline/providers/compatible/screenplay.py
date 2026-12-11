"""Story and complete-script generation, packaging, and dialogue realization."""
from __future__ import annotations

import copy
import json
import time
import math
import re

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from shortdrama_pipeline.core.io_utils import ensure_dir, read_json, write_json
from shortdrama_pipeline.core.workflow_errors import (
    PlanningStageError, RecoverableWorkflowError, RequestFidelityError,
)
from shortdrama_pipeline.core.retry_policy import (
    RetryExhaustedError, attempt_limit, retries_exhausted, RequestAttemptBudget,
)
from shortdrama_pipeline.planning.planner import (
    DIALOGUE_GENRE_FAMILIES,
    DRAMATIC_ENGINE_TYPES,
    atomic_beat_shots_json_schema,
    atomic_story_beats_json_schema,
    atomic_story_characters_json_schema,
    atomic_story_core_json_schema,
    build_atomic_beat_shots_prompt,
    build_atomic_story_beats_prompt,
    build_atomic_story_characters_prompt,
    build_atomic_story_core_prompt,
    build_dialogue_screenplay_prompt,
    dialogue_screenplay_json_schema,
    parse_json_object,
    spoken_unit_hard_ceiling,
)
from shortdrama_pipeline.planning.prompts import estimate_native_dialogue_seconds
from shortdrama_pipeline.planning.progress import planning_progress
from shortdrama_pipeline.planning.request_provenance import grounded_ending_beat
from shortdrama_pipeline.planning.script_authoring import (
    writer_schema, writer_prompt, validate_writer,
    video_unit_schema, expand_unit, repair_prompt, validate_repair,
    grounded_continuous_take_quotes, compact,
)
from shortdrama_pipeline.planning.scene_screenplay import (
    package_scene_dialogue,
    repackage_scene_screenplay,
    scene_dialogue_repair_prompt,
    scene_dialogue_schema,
    script_story_context,
    validate_complete_script,
    validate_scene_dialogue,
    validate_script_characters,
)
from typing import Any
from .media import _normalized_dialogue_identity
from .planning_support import (
    _character_pressure_engine,
    _compact_stage_feedback,
    _request_fidelity_allows_dialogue_only_repair,
    _scoped_prompt_cache_key,
    _screenplay_requires_request_fidelity,
)
from .transport import _extract_text, post_json_budgeted


class ScreenplayMixin:

    @staticmethod
    def _validate_atomic_screenplay_stage(
        stage: str,
        result: dict[str, Any],
        schema: dict[str, Any],
    ) -> None:
        """Catch semantic omissions while only the responsible stage can retry."""

        missing = [
            name for name in schema.get("required", [])
            if result.get(name) in (None, "") or (
                result.get(name) == [] and schema.get('properties', {}).get(name, {}).get('minItems', 0) > 0)
        ]
        if missing:
            raise ValueError(f"{stage} is missing required fields: {missing}")
        if stage == "story_core":
            if str(result.get("genre_family") or "") not in DIALOGUE_GENRE_FAMILIES:
                raise ValueError("story_core.genre_family is invalid")
            if not isinstance(result.get("comedy_tone"), bool):
                raise ValueError("story_core.comedy_tone is invalid")
            request_contract = result.get("request_contract")
            story_contract = result.get("story_contract")
            if not isinstance(request_contract, dict):
                raise ValueError("story_core.request_contract is invalid")
            adaptation_mode = str(
                request_contract.get("adaptation_mode") or ""
            ).strip()
            required_anchors = request_contract.get("required_anchors")
            if adaptation_mode not in {
                "open_original", "inspired_original", "explicit_adaptation",
            }:
                raise ValueError(
                    "story_core.request_contract.adaptation_mode is invalid"
                )
            if not isinstance(required_anchors, list) or any(
                not isinstance(anchor, dict)
                or not str(anchor.get("category") or "").strip()
                or not str(anchor.get("value") or "").strip()
                for anchor in required_anchors
            ):
                raise ValueError(
                    "story_core.request_contract.required_anchors is invalid"
                )
            if adaptation_mode != "open_original" and not required_anchors:
                raise ValueError(
                    "adapted story_core.request_contract requires at least one anchor"
                )
            if "story" in schema.get("properties", {}):
                if not isinstance(result.get("story"), str) or not result["story"].strip():
                    raise ValueError("story_core.story must be a complete narrative")
            elif not isinstance(story_contract, dict) or any(
                not str(story_contract.get(key) or "").strip()
                for key in (
                    "protagonist_want", "obstacle", "decisive_fact",
                    "choice_reason", "protagonist_choice", "outcome",
                )
            ):
                raise ValueError("story_core.story_contract is incomplete")
        elif stage == "story_characters":
            characters = result.get("characters")
            if not isinstance(characters, list) or not characters:
                raise ValueError("story_characters.characters is empty")
            seen: set[str] = set()
            for character in characters:
                if not isinstance(character, dict):
                    raise ValueError("story_characters contains a non-object")
                character_id = str(character.get("id") or "").strip()
                if not character_id or character_id in seen:
                    raise ValueError("story_characters contains invalid ids")
                seen.add(character_id)
                if any(
                    not str(character.get(key) or "").strip()
                    for key in (
                        "name", "role", "pressure_engine",
                        "current_want", "speech_logic",
                    )
                ):
                    raise ValueError(f"character {character_id} is incomplete")
        elif stage == "story_beats":
            beats = result.get("beat_ladder")
            decision = result.get("shot_count_decision")
            if not isinstance(beats, list) or not beats:
                raise ValueError("story_beats.beat_ladder is empty")
            if not isinstance(decision, dict):
                raise ValueError("story_beats.shot_count_decision is invalid")
            allocated = [
                str(shot_id).strip()
                for beat in beats if isinstance(beat, dict)
                for shot_id in beat.get("shot_ids", [])
                if str(shot_id).strip()
            ]
            if int(decision.get("chosen_count") or 0) != len(allocated):
                raise ValueError("story_beats chosen_count does not match allocation")
            expected = [f"shot_{index:03d}" for index in range(1, len(allocated) + 1)]
            if allocated != expected:
                raise ValueError("story_beats shot allocation is not continuous")
        elif stage.startswith("story_shots_"):
            shots = result.get("shots")
            if not isinstance(shots, list) or not shots:
                raise ValueError(f"{stage}.shots is empty")
            for shot in shots:
                if not isinstance(shot, dict):
                    raise ValueError(f"{stage} contains a non-object shot")

        elif stage == "story_complete_script":
            if schema.get("x-inline-cast"):
                for character in result.get("characters") or []:
                    if not isinstance(character, dict) or any(key not in character for key in ('identity_id', 'manifestation')):
                        raise ValueError("new authored characters require identity_id and manifestation")
            character_ids = (validate_script_characters(result.get("characters"))
                             if schema.get("x-inline-cast")
                             else set(schema.get("x-character-ids", [])))
            validate_complete_script(
                result, character_ids,
                spoken_budget=int(schema.get("x-spoken-budget", 0)),
                language=str(schema.get("x-language", "zh")),
                require_boundaries=True,
                reference_image_budget=schema.get("x-reference-image-budget"),
                video_reference_image_budget=schema.get("x-video-reference-image-budget"),
            )
        elif stage.startswith("story_scene_dialogue_"):
            validate_scene_dialogue(
                result, set(schema.get("x-character-ids", [])),
                spoken_budget=int(schema.get("x-spoken-budget", 0)),
                language=str(schema.get("x-language", "zh")),
                require_boundaries=True,
                reference_image_budget=schema.get("x-reference-image-budget"),
                video_reference_image_budget=schema.get("x-video-reference-image-budget"),
            )

    def _request_atomic_screenplay_stage(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        options: dict[str, Any],
        max_tokens: int,
        validate_result: Any = None,
    ) -> dict[str, Any]:
        """Run and commit one bounded planning unit; retry only that unit."""

        stage_options = dict(options)
        stage_options["max_tokens"] = min(
            max_tokens,
            int(options.get("max_tokens_cap", self.max_tokens_cap)),
        )
        stage_options["max_tokens_cap"] = stage_options["max_tokens"]
        stage_options["reasoning_effort"] = str(
            options.get("screenplay_reasoning_effort") or "low"
        )
        stage_options["verbosity"] = "low"
        if stage == "story_script_authoring":
            # Long structured replies can exceed the non-streaming read timeout.
            # The validator still receives the complete JSON response.
            stage_options["_stream_override"] = True
        stage_options["temperature"] = float(
            options.get("screenplay_temperature", options.get("temperature", 1.0))
        )
        stage_options["_prompt_cache_static_prefix"] = True
        stage_options["_prompt_cache_key"] = _scoped_prompt_cache_key(
            f"shortdrama-atomic-{stage}-v1",
            user_prompt,
        )
        stage_options["_prompt_cache_ttl"] = "30m"
        screenplay_model = str(
            options.get("screenplay_model")
            or self.config.get("screenplay_model")
            or ""
        ).strip()
        if screenplay_model:
            stage_options["_model_override"] = screenplay_model
        if self.response_format_json_schema:
            stage_options["_structured_output_name"] = f"shortdrama_{stage}"
            stage_options["_structured_output_schema"] = {
                key: value for key, value in schema.items() if not key.startswith("x-")
            }
        else:
            # JSON-only providers need the same field contract at every stage. Do not
            # repeat this guide when the API already receives the schema.
            user_prompt += "\n输出字段定义：\n" + json.dumps(
                schema, ensure_ascii=False, separators=(",", ":"),
            )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        # A malformed bounded JSON response is recoverable and should not
        # discard the entire screenplay. Bounded local attempts affect only
        # the failing atomic unit; successful stages still make one request.
        attempts = attempt_limit(options.get("atomic_stage_attempts"))
        request_budget = RequestAttemptBudget(attempts)
        last_error: Exception | None = None
        last_report: dict[str, Any] = {}
        for attempt in range(attempts):
            if not request_budget.remaining:
                break
            progress = planning_progress(options)
            if attempt and progress:
                progress.retry(operation=stage, attempt=attempt + 1, maximum=attempts)
            attempt_messages = list(messages)
            if attempt:
                # Correct the actual failed local output, not a fresh story
                # generated from an error string without its offending data.
                if last_report.get('raw_response') and last_report.get('response_status') != 'incomplete':
                    attempt_messages.append({"role": "assistant", "content": last_report['raw_response']})
                attempt_messages.append({
                    "role": "user",
                    "content": (
                        "上一响应没有通过本阶段 JSON 合同。完整返回当前schema要求的全部内容，"
                        "不是只返回修改片段；前序输入只读，不改故事目标。错误："
                        f"{_compact_stage_feedback(last_error, limit=900)}"
                    ),
                })
            for request_format in (self._planner_formats()[min(attempt, len(self._planner_formats()) - 1)],):
                self._raise_if_cancelled(options)
                report = {'stage': stage, 'attempt': attempt + 1, 'valid': False,
                          'messages': attempt_messages, 'request_format': request_format,
                          'max_output_tokens': stage_options['max_tokens']}
                last_report = report
                started = time.monotonic()
                try:
                    data = post_json_budgeted(self.client,
                        self.endpoint,
                        self._planner_payload(
                            attempt_messages,
                            stage_options,
                            request_format,
                        ),
                        budget=request_budget,
                    )
                    report['http_attempts'] = request_budget.used
                    self._record_api_usage(
                        data,
                        f"planner_atomic_{stage}",
                        stage_options,
                    )
                    response_text = _extract_text(data)
                    raw = response_text.strip()
                    report['raw_response'] = raw
                    report['response_text_characters'] = len(response_text)
                    report['trailing_whitespace_characters'] = len(response_text) - len(response_text.rstrip())
                    usage = data.get('usage') or {}
                    report['output_tokens'] = usage.get('output_tokens', usage.get('completion_tokens'))
                    report['response_status'] = data.get('status')
                    report['incomplete_details'] = data.get('incomplete_details')
                    choices = data.get('choices') or []
                    report['finish_reason'] = choices[0].get('finish_reason') if choices else None
                    result = parse_json_object(raw)
                    if not isinstance(result, dict):
                        raise ValueError(f"{stage} response is not an object")
                    self._validate_atomic_screenplay_stage(stage, result, schema)
                    if validate_result is not None:
                        validate_result(result)
                    report['valid'] = True
                    run_dir_value = options.get("_run_dir")
                    if run_dir_value:
                        artifact_path = (
                            Path(str(run_dir_value)).resolve()
                            / "artifacts"
                            / "planning"
                            / f"{stage}.json"
                        )
                        ensure_dir(artifact_path.parent)
                        write_json(artifact_path, result)
                    if isinstance(options.get('_planning_attempt_usage'), dict):
                        options['_planning_attempt_usage'][stage] = request_budget.used
                    return result
                except Exception as error:
                    report['error'] = str(error)
                    report['error_type'] = type(error).__name__
                    if getattr(error, "_shortdrama_control", False) or retries_exhausted(error):
                        raise
                    last_error = error
                finally:
                    report["elapsed_seconds"] = round(time.monotonic() - started, 3)
                    run_dir_value = options.get('_run_dir')
                    if run_dir_value:
                        write_json(ensure_dir(Path(str(run_dir_value)).resolve() / 'reports' / 'atomic_screenplay')
                                   / f'{stage}_attempt_{attempt + 1:02d}.json', report)
            if attempt + 1 < attempts and request_budget.remaining:
                print(
                    f"[planner] atomic {stage} failed; retrying only this stage "
                    f"({attempt + 2}/{attempts}): {last_error}",
                    flush=True,
                )
        failure = (PlanningStageError(stage, last_error, last_report)
            if isinstance(last_error, ValueError) and not isinstance(last_error, RecoverableWorkflowError)
            else last_error or RuntimeError(f'atomic planning stage {stage} failed'))
        if failure is not last_error:
            failure.__cause__ = last_error
        raise RetryExhaustedError(failure, attempts=attempts) from failure

    def _create_atomic_screenplay_structure(
        self,
        request: str,
        options: dict[str, Any],
        *,
        shot_count: int,
        automatic_shot_count: bool,
        shot_count_min: int,
        shot_count_max: int,
        spoken_unit_budget: int,
        scene_first: bool = False,
    ) -> dict[str, Any]:
        """Scene-first writes a story then a script; atomic mode retains its contract."""

        # Keep the user's source through both authoring calls. Frontend turns
        # supply it explicitly; direct callers can use their request verbatim.
        options = {**options, "verbatim_user_request": str(
            options.get("verbatim_user_request") or request
        ).strip()}
        series_context = options.get("series_context")
        story_prompt = build_atomic_story_core_prompt(
            request, verbatim_user_request=str(options.get("verbatim_user_request") or ""),
            narrative=scene_first, default_language=self._default_output_language(options),
        )
        if series_context:
            story_prompt += ("\n这是同一剧集的新一集，延续已登记人物、年龄、关系、场景与物件状态；"
                             "只续写本集，不重演前集。新增人物、地点或状态变化须来自本集情节。\n<series_context>"
                             + json.dumps(series_context, ensure_ascii=False, separators=(",", ":"))
                             + "</series_context>")
        progress = planning_progress(options)
        if progress:
            progress.start("story")
        core = self._request_atomic_screenplay_stage(
            stage="story_core",
            system_prompt=("你是短剧编剧。本次只写简短完整故事，不写分镜、逐句台词或生产信息。只输出 JSON。" if scene_first else
                "你是短剧总编剧。本次只锁定全局故事合同，不写人物表、"
                "分镜或台词。只输出合法 JSON。"
            ),
            user_prompt=story_prompt,
            schema=atomic_story_core_json_schema(narrative=scene_first),
            options=options,
            max_tokens=2800,
        )
        if scene_first:
            language = core.get("output_language")
            if language not in ("zh", "en"):
                language = options.get("voiceover_language") or self._default_output_language(options)
            options["voiceover_language"] = language
            core["request_contract"]["ending_beat"] = grounded_ending_beat(
                core["request_contract"], options["verbatim_user_request"],
            )
        if progress:
            progress.complete("story", core)
        if scene_first:
            if series_context:
                core["series_context"] = series_context
            return self._create_scene_first_dialogue(
                core, [], options,
                shot_count_min=shot_count_min, shot_count_max=shot_count_max,
                spoken_unit_budget=spoken_unit_budget,
            )
        if progress:
            progress.start("screenplay")
        characters_result = self._request_atomic_screenplay_stage(
            stage="story_characters",
            system_prompt=(
                "你是人物编剧。本次只根据已锁定故事合同设计必要人物和冲突手段，"
                "不得改故事合同。只输出合法 JSON。"
            ),
            user_prompt=build_atomic_story_characters_prompt(core),
            schema=atomic_story_characters_json_schema(),
            options=options,
            max_tokens=2600,
        )
        characters = characters_result.get("characters")
        if not isinstance(characters, list) or not characters:
            raise ValueError("atomic story_characters returned no characters")
        beats_result = self._request_atomic_screenplay_stage(
            stage="story_beats",
            system_prompt=(
                "你是短剧节奏编剧。本次只规划节拍和分配 shot id，"
                "不写具体 shot 或台词。只输出合法 JSON。"
            ),
            user_prompt=build_atomic_story_beats_prompt(
                core,
                characters,
                shot_count=shot_count,
                automatic_shot_count=automatic_shot_count,
                shot_count_min=shot_count_min,
                shot_count_max=shot_count_max,
            ),
            schema=atomic_story_beats_json_schema(
                shot_count_min=shot_count_min,
                shot_count_max=shot_count_max,
            ),
            options=options,
            max_tokens=2200,
        )
        beat_ladder = beats_result.get("beat_ladder")
        if not isinstance(beat_ladder, list) or not beat_ladder:
            raise ValueError("atomic story_beats returned no beats")

        beat_items = [
            (index, beat)
            for index, beat in enumerate(beat_ladder, start=1)
            if isinstance(beat, dict)
        ]
        def author_beat(index_and_beat: tuple[int, dict[str, Any]]) -> tuple[int, list[Any]]:
            index, beat = index_and_beat
            expected_ids = [
                str(value).strip()
                for value in beat.get("shot_ids", [])
                if str(value).strip()
            ]
            result = self._request_atomic_screenplay_stage(
                stage=f"story_shots_beat_{index:02d}",
                system_prompt=(
                    "你是短剧分场编剧。本次只写一个已锁定 beat 的少量 shot，"
                    "不得越界改写其他部分。只输出合法 JSON。"
                ),
                user_prompt=build_atomic_beat_shots_prompt(
                    core,
                    characters,
                    beat_ladder,
                    beat,
                    spoken_unit_budget=spoken_unit_budget,
                ),
                schema=atomic_beat_shots_json_schema(
                    shot_count_min=shot_count_min,
                    shot_count_max=shot_count_max,
                    expected_count=len(expected_ids),
                ),
                options=options,
                max_tokens=max(1400, len(expected_ids) * 700),
            )
            shots = result.get("shots")
            if not isinstance(shots, list):
                raise ValueError(f"beat {index} returned invalid shots")
            actual_ids = [str(shot.get("id") or "").strip() for shot in shots]
            if actual_ids != expected_ids:
                raise ValueError(
                    f"beat {index} returned {actual_ids}, expected {expected_ids}"
                )
            return index, shots

        beat_shots: dict[int, list[Any]] = {}
        workers = min(
            len(beat_items),
            max(1, int(options.get("atomic_beat_workers") or 4)),
        )
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(author_beat, item) for item in beat_items]
            for future in as_completed(futures):
                index, shots = future.result()
                beat_shots[index] = shots
        shots = [
            shot
            for index in range(1, len(beat_items) + 1)
            for shot in beat_shots[index]
        ]
        screenplay = dict(core)
        screenplay["characters"] = characters
        screenplay.update(beats_result)
        screenplay["shots"] = shots
        return screenplay

    def _create_scene_first_dialogue(
        self, core: dict[str, Any], characters: list[dict[str, Any]],
        options: dict[str, Any], *, shot_count_min: int, shot_count_max: int,
        spoken_unit_budget: int,
    ) -> dict[str, Any]:
        """Write once; count/check locally and repair only failing authored units."""
        progress = planning_progress(options)
        if progress:
            progress.start("screenplay")
        context = options.get("planning_context") or {}
        try:
            tolerance = float(options.get("spoken_unit_validation_tolerance_ratio")
                              or context.get("i2v_spoken_unit_validation_tolerance_ratio") or 1.25)
        except (TypeError, ValueError):
            tolerance = 1.25
        capacity = (max(1, int(spoken_unit_budget * max(1.0, min(1.5, tolerance)) + 0.999999))
                    if spoken_unit_budget > 0 else 0)
        # A default shot-count range is a packaging preference, not a request
        # for more dialogue. Only an explicit total duration warrants a length
        # reference; otherwise let the complete exchange determine its length.
        language = str(options.get("voiceover_language") or "zh")
        target = options.get('target_duration_seconds')
        if isinstance(target, dict):
            # The frontend's evidence-backed contract is a min/max range.
            target_seconds = (float(target['min']) + float(target['max'])) / 2
        else:
            target_seconds = float(target or core.get('target_duration_seconds') or 0)
        timing = context.get('i2v_dialogue_timing') or {}
        policy = timing.get('dialogue_duration_policy') or {}
        speech_rate = float(policy.get('english_words_per_second', 2.4)
                            if language == 'en' else policy.get('chinese_chars_per_second', 4.0))
        # Reserve room for reactions and the introduction. A whole-film budget
        # must scale with seconds, never with the default shot-count ceiling.
        script_scale = max(1, int(target_seconds * speech_rate * 0.7)) if target_seconds > 0 else 0
        maximum_seconds = min(15.0, float(context.get("i2v_max_duration_seconds") or 15.0))
        reference_budget = context.get('storyboard_reference_image_budget')
        video_budget = context.get('video_reference_image_budget')
        request = str(options.get('verbatim_user_request') or '')
        take_quotes = grounded_continuous_take_quotes(core, request)
        if core.get('request_contract'):
            core = {**core, 'request_contract': {
                **core['request_contract'], 'continuous_take_quotes': list(take_quotes)}}
        schema_options = {'inline_cast': not characters, 'maximum_seconds': maximum_seconds,
                          'continuous_take_quotes': take_quotes}
        schema = writer_schema(**schema_options)
        request_schema = writer_schema(**schema_options, strict=self.response_format_json_schema)
        usage: dict[str, int] = {}
        authored = self._request_atomic_screenplay_stage(
            stage="story_script_authoring",
            system_prompt="你是短剧编剧。写完整、自然、可表演的剧本，按连续视频片段组织。只输出 JSON。",
            user_prompt=writer_prompt(core, characters,
                request=request, language=language,
                target_seconds=target_seconds, spoken_scale=script_scale, maximum_seconds=maximum_seconds,
                reference_budget=reference_budget, video_budget=video_budget, continuous_take_quotes=take_quotes,
                reference_video_evidence=str(options.get("reference_video_evidence") or "")),
            schema=request_schema, options={**options, '_planning_attempt_usage': usage},
            max_tokens=max(3200, shot_count_max * 240 + 1000),
            validate_result=lambda result: validate_writer(result, schema, characters),
        )
        characters = authored.get('characters') or characters
        if progress:
            progress.publish("screenplay", authored)

        def expand(unit: dict[str, Any]) -> dict[str, Any]:
            payload = {key: value for key, value in unit.items() if key != 'continuous_take_quote'}
            return expand_unit(payload, characters=characters, props=authored['props'],
                maximum_seconds=maximum_seconds, language=language, spoken_budget=capacity,
                timing_config=context.get('i2v_dialogue_timing') or {},
                reference_budget=reference_budget, video_budget=video_budget)

        # Normal units need no further model request. A failed unit uses only
        # the budget left after authoring, never a whole-script reroll or a
        # fresh budget for each defect discovered inside that same unit.
        compiled_scenes = []
        for scene_index, scene in enumerate(authored['scenes'], 1):
            compiled_units = []
            previous_is_original = False
            for unit_index, unit in enumerate(scene['units'], 1):
                stage = f'story_unit_repair_{scene_index:03d}_{unit_index:03d}'
                try:
                    accepted = [expand(unit)]
                except ValueError as error:
                    if usage.get('story_script_authoring', 1) >= attempt_limit(options.get('atomic_stage_attempts')):
                        failure = PlanningStageError(stage, error, {'attempt': usage.get('story_script_authoring', 1)})
                        raise RetryExhaustedError(failure, attempts=usage.get('story_script_authoring', 1)) from failure
                    remaining = attempt_limit(options.get('atomic_stage_attempts')) - usage.get('story_script_authoring', 1)
                    print(f'[planner] {stage}: correcting this unit within {remaining} remaining attempt(s): {error}', flush=True)
                    local_schema = {'type':'object', 'properties':{'units':{'type':'array', 'minItems':1,
                        'items':video_unit_schema(maximum_seconds=maximum_seconds,
                            character_ids=[c['id'] for c in characters], prop_names=authored['props'])}},
                        'required':['units'], 'additionalProperties':False}

                    def check_patch(result: dict[str, Any]) -> None:
                        from shortdrama_pipeline.planning.production_compiler import validate_json_fields
                        validate_json_fields(result, local_schema)
                        validate_repair(unit, result['units'])
                        for replacement in result['units']:
                            expand(replacement)

                    following = scene['units'][unit_index] if unit_index < len(scene['units']) else None
                    patch = self._request_atomic_screenplay_stage(
                        stage=stage,
                        system_prompt="你是短剧分镜编剧。只修指定片段，不改原台词、说话人或其他片段。只输出 JSON。",
                        user_prompt=repair_prompt(unit, error=error, scene=scene, characters=characters,
                            props=authored['props'], previous=compiled_units[-1]['end_state'] if compiled_units else None,
                            following=({'description':following['start_description'], 'characters':following['characters'],
                                        'props':following['props']} if following else None),
                            maximum_seconds=maximum_seconds, reference_budget=reference_budget, video_budget=video_budget),
                        schema=local_schema, options={**options, 'atomic_stage_attempts':remaining},
                        max_tokens=min(4000, max(1600, len(json.dumps(unit, ensure_ascii=False)) * 3)),
                        validate_result=check_patch)
                    accepted = [expand(replacement) for replacement in patch['units']]
                    previous_is_original = False
                else:
                    # A repaired unit may change the framing or split its action.
                    if previous_is_original and unit.get('continuous_take_quote') in take_quotes:
                        accepted[0]["continues_previous_take"] = True
                    previous_is_original = True
                compiled_units.extend(accepted)
            compiled_scenes.append({'location': scene['location'], 'time': scene['time'], 'units': compiled_units})
        script = {'characters': characters, 'scenes': compiled_scenes}
        scenes = [{"location": scene["location"], "time": scene["time"],
                   "character_ids": list(dict.fromkeys(
                       cid for unit in scene["units"] for cid in [*unit["visible_character_ids"],
                           *[line['speaker'] for line in unit['dialogues']]]))}
                  for scene in script["scenes"]]
        drafts = [{"units": scene["units"]} for scene in script["scenes"]]
        # Do not let the first call's unused suggested tactics become immutable
        # facts in downstream production or repair. The written script is truth.
        if "story" in core:
            # One canonical narrative, not duplicate summary/contract analyses.
            core = {key: value for key, value in core.items() if key != "story"} | {
                "summary": core["story"], "story_contract": {},
                "_authoring_mode": "complete_script",
            }
        else:
            core = {**core, "story_contract": script_story_context(core),
                    "_authoring_mode": "complete_script"}
        screenplay = package_scene_dialogue(
            core, characters, {"scenes": scenes}, drafts,
            spoken_budget=capacity,
            max_lines=int(options.get("max_spoken_lines_per_shot")
                          or context.get("i2v_max_spoken_lines_per_shot") or 0),
            language=str(options.get("voiceover_language") or "zh"),
            minimum_shots=(shot_count_min if str(options.get("shot_count_mode") or "auto") != "auto" else 1),
            maximum_seconds=min(15.0, float(context.get("i2v_max_duration_seconds") or 15.0)),
            timing_config=context.get("i2v_dialogue_timing") or {},
            max_speakers=int(context.get("i2v_max_audio_references") or 1),
            reference_image_budget=reference_budget,
            video_reference_image_budget=video_budget,
        )
        screenplay["voiceover_language"] = language
        screenplay["_require_camera_change"] = True
        actual_count = len(screenplay["shots"])
        if not shot_count_min <= actual_count <= shot_count_max:
            screenplay["shot_count_decision"]["decision_basis"] += (
                f" 连续交锋按时长打包后的实际片段数为 {actual_count}，"
                f"与原目标区间 {shot_count_min}-{shot_count_max} 不同；"
                "没有通过删台词或增加空镜来凑数。"
            )
        run_dir = options.get("_run_dir")
        if run_dir:
            path = Path(str(run_dir)).resolve() / "artifacts" / "scene_screenplay.json"
            ensure_dir(path.parent)
            write_json(path, {"authoring_mode": "complete_script", "planning_contract_version": 2,
                              "packaging_capacity": capacity,
                              "characters": characters,
                              "scenes": script["scenes"],
                              "packaged_shot_count": len(screenplay["shots"])})
        if progress:
            progress.publish("screenplay", screenplay)
        return screenplay

    def _create_dialogue_screenplay(
        self,
        request: str,
        options: dict[str, Any],
        *,
        shot_count: int,
        automatic_shot_count: bool,
        shot_count_min: int,
        shot_count_max: int,
        spoken_unit_budget: int,
    ) -> dict[str, Any]:
        """Write the immutable table read before production fields exist."""

        planning_mode = str(
            options.get("screenplay_planning_mode")
            or self.config.get("screenplay_planning_mode")
            or "atomic"
        ).strip().lower()
        atomic_screenplay = None
        if planning_mode in {"atomic", "scene_first"}:
            atomic_screenplay = self._create_atomic_screenplay_structure(
                request,
                options,
                shot_count=shot_count,
                automatic_shot_count=automatic_shot_count,
                shot_count_min=shot_count_min,
                shot_count_max=shot_count_max,
                spoken_unit_budget=spoken_unit_budget,
                scene_first=planning_mode == "scene_first",
            )
        prompt = build_dialogue_screenplay_prompt(
            request,
            shot_count,
            automatic_shot_count=automatic_shot_count,
            shot_count_min=shot_count_min,
            shot_count_max=shot_count_max,
            spoken_unit_budget=spoken_unit_budget,
        )
        structural_feedback = str(
            options.get("_structural_dialogue_retry_feedback") or ""
        ).strip()
        if structural_feedback:
            prompt += (
                "\n\n<single-screenplay-rewrite>\n"
                "上一版桌读没有通过。只重写这一部剧本，不生成候选；把审稿指出的因果或戏剧问题"
                "解决在人物行动和正文台词中，不得只改 story_contract。\n"
                f"审稿结果：{_compact_stage_feedback(structural_feedback)}\n"
            )
            prompt += "</single-screenplay-rewrite>"
        base_messages = [
            {
                "role": "system",
                "content": (
                    "你是短剧结构编剧。本阶段锁定故事事实、人物行动、"
                    "镜头顺序、说话人和每句言语动作；下一阶段只负责"
                    "最终措辞。只输出剧本 JSON，不做生产规划。"
                ),
            },
            {"role": "user", "content": prompt},
        ]
        messages = list(base_messages)
        screenplay_options = dict(options)
        token_budget_shots = shot_count_max if automatic_shot_count else shot_count
        max_tokens = min(
            max(
                int(options.get("screenplay_max_tokens") or 0),
                token_budget_shots * 190 + 1900,
            ),
            int(options.get("max_tokens_cap", self.max_tokens_cap)),
        )
        screenplay_options["max_tokens"] = max_tokens
        screenplay_options["max_tokens_cap"] = max_tokens
        screenplay_options["reasoning_effort"] = str(
            options.get("screenplay_reasoning_effort") or "low"
        )
        screenplay_options["verbosity"] = "low"
        screenplay_options["temperature"] = float(
            options.get("screenplay_temperature", options.get("temperature", 1.0))
        )
        screenplay_options["_prompt_cache_static_prefix"] = True
        screenplay_options["_prompt_cache_key"] = _scoped_prompt_cache_key(
            "shortdrama-screenplay-structure-v36",
            request,
        )
        screenplay_options["_prompt_cache_ttl"] = "30m"
        screenplay_model = str(
            options.get("screenplay_model")
            or self.config.get("screenplay_model")
            or ""
        ).strip()
        if screenplay_model:
            screenplay_options["_model_override"] = screenplay_model
        if self.response_format_json_schema:
            screenplay_options["_structured_output_name"] = (
                "shortdrama_dialogue_screenplay"
            )
            screenplay_options["_structured_output_schema"] = (
                dialogue_screenplay_json_schema(
                    shot_count_min=shot_count_min,
                    shot_count_max=shot_count_max,
                )
            )
        last_error: Exception | None = None
        screenplay_stage_attempts = attempt_limit(options.get("screenplay_stage_attempts"))
        if atomic_screenplay is not None:
            screenplay_stage_attempts = 1
        for attempt in range(screenplay_stage_attempts):
            for request_format in (self._planner_formats()[min(attempt, len(self._planner_formats()) - 1)],):
                self._raise_if_cancelled(options)
                try:
                    if atomic_screenplay is None:
                        data = self.client.post_json(
                            self.endpoint,
                            self._planner_payload(
                                messages,
                                screenplay_options,
                                request_format,
                            ),
                        )
                        self._record_api_usage(
                            data,
                            "planner_dialogue_screenplay",
                            screenplay_options,
                        )
                        screenplay = parse_json_object(_extract_text(data).strip())
                    else:
                        screenplay = json.loads(json.dumps(atomic_screenplay))
                    if not isinstance(screenplay, dict):
                        raise ValueError("screenplay response is not an object")
                    characters = screenplay.get("characters")
                    shots = screenplay.get("shots")
                    contract = screenplay.get("story_contract")
                    request_contract = screenplay.get("request_contract")
                    story_shape = str(screenplay.get("story_shape") or "").strip()
                    genre_family = str(
                        screenplay.get("genre_family") or ""
                    ).strip().lower()
                    comedy_tone = screenplay.get("comedy_tone")
                    dramatic_engine = screenplay.get("dramatic_engine", {})
                    beat_ladder = screenplay.get("beat_ladder")
                    if not isinstance(characters, list) or not characters:
                        raise ValueError("screenplay.characters is empty")
                    if not isinstance(request_contract, dict):
                        raise ValueError("screenplay.request_contract is missing")
                    adaptation_mode = str(
                        request_contract.get("adaptation_mode") or ""
                    ).strip()
                    if adaptation_mode not in {
                        "open_original", "inspired_original", "explicit_adaptation",
                    }:
                        raise ValueError(
                            "screenplay.request_contract.adaptation_mode is invalid"
                        )
                    required_anchors = request_contract.get("required_anchors")
                    if not isinstance(required_anchors, list) or any(
                        not isinstance(anchor, dict)
                        or str(anchor.get("category") or "").strip()
                        not in {
                            "character", "relationship", "setting",
                            "event", "mechanism", "style",
                        }
                        or not str(anchor.get("value") or "").strip()
                        for anchor in required_anchors
                    ):
                        raise ValueError(
                            "screenplay.request_contract.required_anchors is invalid"
                        )
                    if adaptation_mode != "open_original" and not required_anchors:
                        raise ValueError(
                            "adapted screenplay.request_contract requires at least one anchor"
                        )
                    # A scene-first auto plan is packaged from immutable,
                    # complete dialogue, not forced back into the initial
                    # estimate by merging different speaking roles.
                    if not isinstance(shots, list) or not shots or (
                        not shot_count_min <= len(shots) <= shot_count_max
                        and not (planning_mode == "scene_first" and automatic_shot_count)
                    ):
                        raise ValueError(
                            "screenplay.shots count is outside the requested range"
                        )
                    complete_script = screenplay.get("_authoring_mode") == "complete_script"
                    if complete_script:
                        if not str(screenplay.get("summary") or "").strip():
                            raise ValueError("complete screenplay has no story")
                        validate_script_characters(characters)
                    elif not isinstance(contract, dict) or any(
                        not str(contract.get(key) or "").strip()
                        for key in ("protagonist_want", "obstacle", "decisive_fact", "choice_reason", "outcome")
                    ):
                        raise ValueError("screenplay.story_contract is incomplete")
                    if atomic_screenplay is None and not story_shape:
                        raise ValueError("screenplay.story_shape is empty")
                    if genre_family not in DIALOGUE_GENRE_FAMILIES:
                        raise ValueError("screenplay.genre_family is invalid")
                    if not isinstance(comedy_tone, bool):
                        raise ValueError("screenplay.comedy_tone is invalid")
                    if not isinstance(dramatic_engine, dict):
                        raise ValueError("screenplay.dramatic_engine is missing")
                    primary_engine = str(
                        dramatic_engine.get("primary") or ""
                    ).strip()
                    secondary_engine = str(
                        dramatic_engine.get("secondary") or ""
                    ).strip()
                    if atomic_screenplay is None and primary_engine not in DRAMATIC_ENGINE_TYPES:
                        raise ValueError(
                            "screenplay.dramatic_engine.primary is invalid"
                        )
                    if atomic_screenplay is None and secondary_engine not in {"none", *DRAMATIC_ENGINE_TYPES}:
                        raise ValueError(
                            "screenplay.dramatic_engine.secondary is invalid"
                        )
                    if atomic_screenplay is None and secondary_engine == primary_engine:
                        raise ValueError(
                            "screenplay dramatic engines must be distinct"
                        )
                    escalation_ladder = dramatic_engine.get(
                        "escalation_ladder"
                    )
                    if atomic_screenplay is None and (not isinstance(escalation_ladder, list) or not (
                        3 <= len(escalation_ladder) <= 6
                    )):
                        raise ValueError(
                            "screenplay dramatic escalation must have 3-6 steps"
                        )
                    if atomic_screenplay is None and any(
                        not str(dramatic_engine.get(key) or "").strip()
                        for key in ("audience_promise", "protagonist_advantage",
                                    "antagonist_weapon", "climax_mechanism")
                    ):
                        raise ValueError(
                            "screenplay.dramatic_engine is incomplete"
                        )
                    forbidden_resolutions = dramatic_engine.get(
                        "forbidden_resolutions"
                    )
                    if atomic_screenplay is None and (not isinstance(forbidden_resolutions, list) or not all(
                        str(value or "").strip()
                        for value in forbidden_resolutions
                    )):
                        raise ValueError(
                            "screenplay dramatic forbidden resolutions are invalid"
                        )
                    if not isinstance(beat_ladder, list) or not beat_ladder:
                        raise ValueError("screenplay.beat_ladder is empty")
                    shot_count_decision = screenplay.get("shot_count_decision")
                    if not isinstance(shot_count_decision, dict):
                        # Backward compatibility for stored drafts and test fixtures;
                        # live structured output requires this field in its schema.
                        shot_count_decision = {
                            "chosen_count": len(shots),
                            "rhythm_profile": "standard",
                            "decision_basis": "legacy screenplay without an explicit count decision",
                        }
                        screenplay["shot_count_decision"] = shot_count_decision
                    try:
                        chosen_shot_count = int(
                            shot_count_decision.get("chosen_count")
                        )
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            "screenplay.shot_count_decision.chosen_count is invalid"
                        ) from exc
                    if chosen_shot_count != len(shots):
                        raise ValueError(
                            "screenplay.shot_count_decision.chosen_count does not "
                            "match screenplay.shots"
                        )
                    rhythm_profile = str(
                        shot_count_decision.get("rhythm_profile") or "standard"
                    ).strip()
                    if rhythm_profile not in {
                        "rapid_exchange", "standard", "reflective",
                    }:
                        raise ValueError(
                            "screenplay.shot_count_decision.rhythm_profile is invalid"
                        )
                    shot_count_decision["rhythm_profile"] = rhythm_profile
                    raw_short_pressure_ids = shot_count_decision.get(
                        "short_pressure_line_shot_ids"
                    )
                    if raw_short_pressure_ids is None:
                        # Backward compatibility for stored drafts and tests.
                        raw_short_pressure_ids = []
                        shot_count_decision["short_pressure_line_shot_ids"] = []
                    if not isinstance(raw_short_pressure_ids, list):
                        raise ValueError(
                            "screenplay.shot_count_decision."
                            "short_pressure_line_shot_ids is not a list"
                        )
                    character_ids: set[str] = set()
                    character_name_to_id: dict[str, str] = {}
                    for character in characters:
                        if not isinstance(character, dict):
                            raise ValueError("screenplay character is not an object")
                        character_id = str(character.get("id") or "").strip()
                        character_name = str(character.get("name") or "").strip()
                        if not character_id or character_id in character_ids:
                            raise ValueError("screenplay character ids are invalid")
                        pressure_engine = _character_pressure_engine(character)
                        if not complete_script and (any(
                            not str(character.get(key) or "").strip()
                            for key in (
                                "role",
                                "current_want",
                                "speech_logic",
                            )
                        ) or not pressure_engine):
                            raise ValueError(
                                "screenplay character conflict fields are incomplete"
                            )
                        if pressure_engine:
                            character["pressure_engine"] = pressure_engine
                        character_ids.add(character_id)
                        if character_name:
                            character_name_to_id[character_name] = character_id
                    spoken_lines = 0
                    for index, shot in enumerate(shots, start=1):
                        if not isinstance(shot, dict):
                            raise ValueError("screenplay shot is not an object")
                        shot["id"] = f"shot_{index:03d}"
                        action = str(shot.get("action") or "").strip()
                        if not action:
                            raise ValueError(f"{shot['id']} has no action")
                        visible_ids = []
                        for value in shot.get("visible_character_ids", []):
                            normalized = character_name_to_id.get(
                                str(value).strip(), str(value).strip()
                            )
                            if normalized in character_ids and normalized not in visible_ids:
                                visible_ids.append(normalized)
                        dialogues = shot.get("dialogues")
                        if not isinstance(dialogues, list):
                            raise ValueError(f"{shot['id']}.dialogues is not a list")
                        speech_mode = str(shot.get("speech_mode") or "").strip()
                        actual_speech_mode = ("silent_action" if not dialogues else
                                              "single_move" if len(dialogues) == 1 else "immediate_exchange")
                        if not speech_mode:
                            speech_mode = actual_speech_mode
                            shot["speech_mode"] = speech_mode
                        if speech_mode not in {"silent_action", "single_move", "immediate_exchange"}:
                            raise ValueError(f"{shot['id']}.speech_mode is invalid")
                        if speech_mode != actual_speech_mode:
                            raise ValueError(
                                f"{shot['id']}.speech_mode does not match its dialogue count"
                            )
                        for line in dialogues:
                            if not isinstance(line, dict):
                                raise ValueError(f"{shot['id']} has an invalid line")
                            speaker = character_name_to_id.get(
                                str(line.get("speaker") or "").strip(),
                                str(line.get("speaker") or "").strip(),
                            )
                            text = str(line.get("text") or "").strip()
                            if speaker not in character_ids or not text:
                                raise ValueError(
                                    f"{shot['id']} has an invalid speaker or empty line"
                                )
                            line["speaker"] = speaker
                            line["text"] = text
                            line["emotion"] = str(line.get("emotion") or "").strip()
                            spoken_lines += 1
                        shot["action"] = action
                        shot["visible_character_ids"] = visible_ids
                    self._validate_and_normalize_screenplay_structure(
                        screenplay,
                        shots=shots,
                        beat_ladder=beat_ladder,
                        story_shape=story_shape,
                        genre_family=genre_family,
                        comedy_tone=comedy_tone,
                        dramatic_engine=dramatic_engine,
                    )
                    self._validate_screenplay_dialogue_contract(
                        screenplay,
                        options,
                        spoken_unit_budget=spoken_unit_budget,
                    )
                    if (spoken_lines and planning_mode != "scene_first"
                            and bool(options.get("screenplay_dialogue_realization", False))):
                        try:
                            screenplay = self._realize_screenplay_dialogue(
                                screenplay,
                                options,
                                spoken_unit_budget=spoken_unit_budget,
                                short_pressure_shot_ids=[
                                    str(value).strip()
                                    for value in raw_short_pressure_ids
                                    if str(value).strip()
                                ],
                            )
                        except Exception as realization_error:
                            if getattr(
                                realization_error, "_shortdrama_control", False
                            ):
                                raise
                            # The first-pass screenplay already locks a complete
                            # and valid causal structure plus usable working
                            # lines. A wording final must never resample the
                            # whole story or make planning fail. The
                            # realization method commits atomically, so this
                            # fallback preserves every original locked line.
                            run_dir_value = options.get("_run_dir")
                            if run_dir_value:
                                fallback_path = (
                                    Path(str(run_dir_value)).resolve()
                                    / "artifacts"
                                    / "dialogue_realization_fallback.json"
                                )
                                ensure_dir(fallback_path.parent)
                                write_json(
                                    fallback_path,
                                    {
                                        "status": "kept_locked_screenplay",
                                        "error": str(realization_error),
                                        "extra_model_calls": 0,
                                    },
                                )
                            print(
                                "[planner] dialogue final was structurally invalid; "
                                "kept the locked first-pass dialogue without "
                                "resampling the screenplay",
                                flush=True,
                            )
                        shots = screenplay["shots"]
                        spoken_lines = sum(
                            len(shot.get("dialogues") or [])
                            for shot in shots
                            if isinstance(shot, dict)
                        )
                    self._validate_screenplay_dialogue_contract(
                        screenplay,
                        options,
                        spoken_unit_budget=spoken_unit_budget,
                    )
                    if _screenplay_requires_request_fidelity(screenplay):
                        # Audit the final screenplay wording before paying the
                        # production compiler to build subjects, props, scenes,
                        # and shot bindings. The dialogue final is included so
                        # it cannot accidentally remove a required story fact.
                        try:
                            self._validate_request_fidelity(
                                screenplay, request, options, defer_camera_grammar=True)
                        except ValueError as error:
                            if (complete_script and isinstance(error, RequestFidelityError)
                                    and error.recovery_details.get("ending_repair")):
                                screenplay = self._repair_screenplay_ending(
                                    screenplay, request, options, error,
                                    spoken_unit_budget=spoken_unit_budget,
                                    minimum_shots=1 if automatic_shot_count else shot_count_min,
                                )
                                shot_count_decision = screenplay["shot_count_decision"]
                                beat_ladder = screenplay["beat_ladder"]
                                spoken_lines = sum(len(shot["dialogues"]) for shot in screenplay["shots"])
                            else:
                                screenplay = self._repair_screenplay_fidelity_dialogue(
                                    screenplay, request, options, error,
                                    spoken_unit_budget=spoken_unit_budget)
                            shots = screenplay["shots"]
                    # Open-ended originals have no user-authored semantic
                    # anchor to compare, so they reach this point without an
                    # extra critic request. Either way, the later compiled-plan
                    # fidelity pass is now redundant.
                    options["_screenplay_fidelity_resolved"] = True
                    short_pressure_ids = list(dict.fromkeys(
                        str(value).strip()
                        for value in raw_short_pressure_ids
                        if str(value).strip()
                    ))
                    expected_short_pressure_count = 3 if len(shots) >= 13 else 1
                    shot_by_id = {str(shot["id"]): shot for shot in shots}
                    actual_short_pressure_ids = [
                        str(shot["id"])
                        for shot in shots
                        if any(
                            0 < len(str(line.get("text") or "").strip()) <= 14
                            for line in shot.get("dialogues", [])
                            if isinstance(line, dict)
                        )
                    ]
                    # Short pressure lines are a pacing hint, not story
                    # structure.  Models sometimes nominate a shot and then
                    # write its natural spoken line slightly longer than the
                    # heuristic threshold.  Rejecting an otherwise complete
                    # screenplay here resampled the entire plan for cosmetic
                    # metadata.  Preserve valid nominations, then derive the
                    # remainder from the dialogue that was actually written.
                    short_pressure_ids = [
                        shot_id
                        for shot_id in short_pressure_ids
                        if shot_id in shot_by_id
                        and shot_id in actual_short_pressure_ids
                    ]
                    short_pressure_ids = list(
                        dict.fromkeys(
                            [*short_pressure_ids, *actual_short_pressure_ids]
                        )
                    )[:expected_short_pressure_count]
                    shot_count_decision["short_pressure_line_shot_ids"] = short_pressure_ids
                    run_dir_value = options.get("_run_dir")
                    if run_dir_value:
                        artifact_path = (
                            Path(str(run_dir_value)).resolve()
                            / "artifacts"
                            / "dialogue_screenplay.json"
                        )
                        ensure_dir(artifact_path.parent)
                        write_json(artifact_path, screenplay)
                        silent_shots = sum(
                            1 for shot in shots if not shot.get("dialogues")
                        )
                        single_line_shots = sum(
                            1 for shot in shots if len(shot.get("dialogues") or []) == 1
                        )
                        double_line_shots = sum(
                            1 for shot in shots if len(shot.get("dialogues") or []) == 2
                        )
                        total_shots = max(1, len(shots))
                        write_json(
                            artifact_path.with_name("dialogue_screenplay_metrics.json"),
                            {
                                "story_shape": story_shape,
                                "genre_family": genre_family,
                                "comedy_tone": comedy_tone,
                                "dramatic_engine": dramatic_engine,
                                "beat_count": len(beat_ladder),
                                "shot_count": len(shots),
                                "spoken_line_count": spoken_lines,
                                "silent_shots": silent_shots,
                                "single_line_shots": single_line_shots,
                                "double_line_shots": double_line_shots,
                                "silent_ratio": round(silent_shots / total_shots, 4),
                                "single_line_ratio": round(
                                    single_line_shots / total_shots, 4
                                ),
                                "target_distribution": {
                                    "silent_ratio": "story_determined",
                                    "single_line_ratio": "story_determined",
                                    "double_line_ratio": "story_determined",
                                },
                                "distribution_has_no_quota": True,
                            },
                        )
                    return screenplay
                except Exception as error:
                    if getattr(error, "_shortdrama_control", False) or retries_exhausted(error):
                        raise
                    last_error = error
            if attempt + 1 < screenplay_stage_attempts:
                print(
                    "[planner] screenplay stage failed; retrying the same "
                    f"stage ({attempt + 2}/{screenplay_stage_attempts}): {last_error}",
                    flush=True,
                )
                retry_feedback = (
                    "上一版偏离用户明确要求："
                    f"{_compact_stage_feedback(last_error, limit=1200)}。重新输出同一份完整 screenplay；逐项落实 "
                    "request_contract.required_anchors，不增加生产字段。"
                    if "Request fidelity gate failed" in str(last_error)
                    else (
                        "上一响应未通过剧本 JSON 合同："
                        f"{_compact_stage_feedback(last_error, limit=1200)}。重新输出完整合法 JSON；"
                        "不要增加生产字段。"
                    )
                )
                messages = [
                    *base_messages,
                    {
                        "role": "user",
                        "content": retry_feedback,
                    },
                ]
        if isinstance(last_error, RecoverableWorkflowError):
            raise last_error
        raise RuntimeError(f"dialogue screenplay generation failed: {last_error}")

    def _repair_screenplay_ending(
        self, screenplay: dict[str, Any], request: str, options: dict[str, Any],
        error: RequestFidelityError, *, spoken_unit_budget: int, minimum_shots: int,
    ) -> dict[str, Any]:
        """Repair a cited ending before the script acquires production assets."""
        report = error.recovery_details
        contradictions = report.get("contradictions") or []
        if report.get("missing_required_anchors") or len(contradictions) != 1:
            raise error
        if contradictions[0].get("category") != "event":
            raise error
        edit = report["ending_repair"]
        source_request = str(options.get("verbatim_user_request") or request).strip()
        ending = grounded_ending_beat(edit, source_request)
        planned_ending = grounded_ending_beat(screenplay.get("request_contract"), source_request)
        if not ending or (planned_ending and planned_ending != ending):
            raise error
        shot_ids = [shot["id"] for shot in screenplay["shots"]]
        last_shot_id = edit.get("last_shot_id")
        if last_shot_id not in shot_ids:
            raise error
        retained_count = shot_ids.index(last_shot_id) + 1
        extra_ids = shot_ids[retained_count:]
        rewrite_last = edit.get("rewrite_last_shot")
        summary_suffix = edit.get("summary_suffix", "")
        summary = screenplay["summary"].rstrip()
        if (edit.get("extra_shot_ids") != extra_ids
                or retained_count < minimum_shots
                or not isinstance(rewrite_last, bool)
                or not isinstance(summary_suffix, str)
                or not (extra_ids or rewrite_last or summary_suffix)):
            raise error
        if summary_suffix:
            if not summary.endswith(summary_suffix):
                raise error
            summary = summary.removesuffix(summary_suffix).rstrip()
            if not summary:
                raise error

        candidate = copy.deepcopy(screenplay)
        candidate["summary"] = summary
        candidate["request_contract"]["ending_beat"] = ending
        shots = candidate["shots"][:retained_count]
        candidate["shots"] = shots
        retained_ids = set(shot_ids[:retained_count])
        for key in ("beat_ladder", "_scene_groups"):
            candidate[key] = [
                {**group, "shot_ids": [sid for sid in group["shot_ids"] if sid in retained_ids]}
                for group in candidate[key]
                if retained_ids.intersection(group["shot_ids"])
            ]
        count = candidate["shot_count_decision"]
        count["chosen_count"] = retained_count
        count["short_pressure_line_shot_ids"] = [
            sid for sid in count.get("short_pressure_line_shot_ids", []) if sid in retained_ids
        ]
        if extra_ids:
            count["decision_basis"] = "保留到用户指定的最后事件，片段数量按实际表演确定。"

        audit = {
            "kept_through_shot_id": last_shot_id,
            "removed_shot_ids": extra_ids,
            "rewrote_last_shot": rewrite_last,
            "trimmed_summary": bool(summary_suffix),
        }
        run_dir = Path(str(options["_run_dir"])) if options.get("_run_dir") else None
        review_options = dict(options)
        if run_dir is not None:
            reports = run_dir / "reports"
            write_json(reports / "request_fidelity_ending_repair.json", {**audit, "status": "started"})
            review_options["_request_fidelity_review_report_path"] = str(
                reports / "request_fidelity_after_ending_repair.json"
            )
        try:
            if rewrite_last:
                shots[-1] = self._rewrite_last_screenplay_shot(
                    shots[-1], ending, candidate, options, spoken_unit_budget=spoken_unit_budget,
                )
            self._validate_screenplay_dialogue_contract(candidate, options, spoken_unit_budget=spoken_unit_budget)
            self._validate_request_fidelity(candidate, request, review_options, defer_camera_grammar=True)
        except Exception as failure:
            if run_dir is not None:
                write_json(reports / "request_fidelity_ending_repair.json", {
                    **audit, "status": "failed", "error": str(failure)[:1200],
                })
            raise

        if run_dir is not None:
            write_json(reports / "request_fidelity_ending_repair.json", {**audit, "status": "accepted"})
        progress = planning_progress(options)
        if progress:
            progress.publish("screenplay", candidate)
            if summary_suffix:
                progress.publish("story", {"title": candidate["title"], "story": summary})
        return candidate

    def _rewrite_last_screenplay_shot(
        self, shot: dict[str, Any], ending: str, screenplay: dict[str, Any],
        options: dict[str, Any], *, spoken_unit_budget: int,
    ) -> dict[str, Any]:
        context = options.get("planning_context") or {}
        maximum_seconds = min(15.0, float(context.get("i2v_max_duration_seconds") or 15.0))
        ids = set(shot["visible_character_ids"]) | {line["speaker"] for line in shot["dialogues"]}
        characters = [person for person in screenplay["characters"] if person["id"] in ids]
        props = shot["visible_prop_names"]
        schema = video_unit_schema(
            maximum_seconds=maximum_seconds, character_ids=[person["id"] for person in characters],
            prop_names=props, include_dialogue_entry=True,
        )
        def spoken_stream(lines: list[dict[str, Any]]) -> list[tuple[str, str]]:
            return [(line["speaker"], char) for line in lines for char in line["text"]]

        source_lines = spoken_stream(shot["dialogues"])

        def check_unit(unit: dict[str, Any]) -> dict[str, Any]:
            replacement = expand_unit(
                unit, characters=characters, props=props, maximum_seconds=maximum_seconds,
                language=str(screenplay.get("voiceover_language") or options.get("voiceover_language") or "zh"),
                spoken_budget=spoken_unit_budget, timing_config=context.get("i2v_dialogue_timing") or {},
                reference_budget=context.get("storyboard_reference_image_budget"),
                video_budget=context.get("video_reference_image_budget"),
            )
            if replacement["start_state"] != shot["start_state"]:
                raise ValueError("ending repair moved the opening state")
            revised_lines = spoken_stream(replacement["dialogues"])
            if revised_lines != source_lines[:len(revised_lines)]:
                raise ValueError("ending repair changed dialogue or speakers before the extra ending")
            return replacement

        result = self._request_atomic_screenplay_stage(
            stage="story_ending_repair",
            system_prompt="你是短剧编剧。只修指定的结尾镜头，按视频片段 schema 输出 JSON。",
            user_prompt=(
                "让这一镜在指定收尾结束，只删之后额外发生的事件及相关动作、对白和状态。"
                "保留前面的行动、原有说话人和台词原文，start_description 与起始可见人和物保持原样。"
                "可保留同一收尾事件内的自然反应，end_description 对应修过的结果。人物和道具只用原镜名称。"
                f"\n指定收尾原话：{ending}\n待修镜头：{compact(shot)}"
            ),
            schema=schema, options={**options, "atomic_stage_attempts": 1},
            max_tokens=2000, validate_result=check_unit,
        )
        replacement = check_unit(result)
        lines = replacement["dialogues"]
        replacement["speech_mode"] = (
            "silent_action" if not lines else "single_move" if len(lines) == 1 else "immediate_exchange"
        )
        if "continues_previous_take" in shot:
            replacement["continues_previous_take"] = shot["continues_previous_take"]
        return {"id": shot["id"], **replacement}

    def _repair_screenplay_fidelity_dialogue(
        self, screenplay: dict[str, Any], request: str, options: dict[str, Any],
        error: ValueError, *, spoken_unit_budget: int,
    ) -> dict[str, Any]:
        """Use one shared, shot-local fidelity repair before or after compilation."""
        if not _request_fidelity_allows_dialogue_only_repair(error):
            raise error
        report = json.loads(str(error).split('Request fidelity gate failed: ', 1)[1])
        if report.get('contradictions'):
            raise error
        result_path = (Path(str(options['_run_dir'])) / 'reports/request_fidelity_dialogue_repair.json'
                       if options.get('_run_dir') else None)
        if options.get('_screenplay_fidelity_repair_attempted') or (result_path and result_path.exists()):
            raise error
        candidate = json.loads(json.dumps(screenplay, ensure_ascii=False))
        wanted = set(report['repair_shot_ids'])
        shots = candidate['shots']
        local_shots = [shot for shot in shots if shot['id'] in wanted]
        if len(local_shots) != len(wanted) or any(not shot.get('dialogues') for shot in local_shots):
            raise error
        options['_screenplay_fidelity_repair_attempted'] = True
        audit = {'status':'started', 'shot_ids':sorted(wanted), 'resampled':False}
        if result_path:
            write_json(result_path, audit)
        local = {**candidate, 'shots':local_shots}
        local['_local_boundary_context'] = [shots[i] for i in sorted({
            neighbor for index, shot in enumerate(shots) if shot['id'] in wanted
            for neighbor in (index-1, index+1) if 0 <= neighbor < len(shots)
            and shots[neighbor]['id'] not in wanted})]
        try:
            self._realize_screenplay_dialogue(local, {
                **options, '_dialogue_realization_local_chunk':True,
                '_dialogue_acceptance_feedback':[report]}, spoken_unit_budget=spoken_unit_budget)
            self._validate_screenplay_dialogue_contract(candidate, options,
                                                       spoken_unit_budget=spoken_unit_budget)
            self._validate_request_fidelity(candidate, request, options, defer_camera_grammar=True)
            blind = self._review_screenplay_acceptance(candidate, options, phase='fidelity_repair')
            if not blind['pass']:
                raise ValueError('fidelity dialogue repair did not pass fresh blind acceptance')
            from shortdrama_pipeline.planning.dialogue_acceptance import dialogue_fingerprint
            options['_screenplay_acceptance_hash'] = dialogue_fingerprint(candidate)
            options['_screenplay_fidelity_resolved'] = True
            audit.update(status='pass',fidelity_pass=True,blind_acceptance_pass=True)
        except Exception as failure:
            audit.update(status='failed',error=str(failure))
            raise
        finally:
            if result_path:
                write_json(result_path,audit)
        return candidate

    @staticmethod
    def _validate_and_normalize_screenplay_structure(
        screenplay: dict[str, Any],
        *,
        shots: list[dict[str, Any]],
        beat_ladder: list[Any],
        story_shape: str,
        genre_family: str,
        comedy_tone: bool,
        dramatic_engine: dict[str, Any],
    ) -> None:
        """Reject an invalid story skeleton before any dialogue-final call."""
        expected_shot_ids = [
            f"shot_{index:03d}" for index in range(1, len(shots) + 1)
        ]
        covered_shot_ids: list[str] = []
        for index, beat in enumerate(beat_ladder, start=1):
            if not isinstance(beat, dict):
                raise ValueError("screenplay beat is not an object")
            beat["id"] = f"beat_{index:02d}"
            beat_shot_ids = [
                str(value).strip()
                for value in beat.get("shot_ids", [])
                if str(value).strip()
            ]
            if not beat_shot_ids or (screenplay.get("_authoring_mode") != "complete_script" and any(
                not str(beat.get(key) or "").strip()
                for key in ("objective", "move_and_countermove", "turn")
            )):
                raise ValueError(f"{beat['id']} has incomplete dramatic progression")
            beat["shot_ids"] = beat_shot_ids
            covered_shot_ids.extend(beat_shot_ids)
        if covered_shot_ids != expected_shot_ids:
            raise ValueError(
                "screenplay.beat_ladder must cover every shot exactly once "
                "in chronological order; "
                f"expected={expected_shot_ids}; received={covered_shot_ids}"
            )
        screenplay["title"] = str(screenplay.get("title") or "").strip()
        screenplay["summary"] = str(screenplay.get("summary") or "").strip()
        if story_shape:
            screenplay["story_shape"] = story_shape
        screenplay["genre_family"] = genre_family
        screenplay["comedy_tone"] = comedy_tone
        if dramatic_engine:
            screenplay["dramatic_engine"] = dramatic_engine
        if not screenplay["title"] or not screenplay["summary"]:
            raise ValueError("screenplay title or summary is empty")

    @staticmethod
    def _validate_screenplay_dialogue_contract(
        screenplay: dict[str, Any],
        options: dict[str, Any],
        *,
        spoken_unit_budget: int,
    ) -> None:
        """Validate author-owned dialogue before production compilation.

        These fields can only be repaired by the screenplay writer. Keeping
        the gate inside that writer's bounded retry loop prevents the later
        production compiler from being asked to change locked dialogue.
        """
        context = (
            options.get("planning_context")
            if isinstance(options.get("planning_context"), dict)
            else {}
        )
        max_spoken_lines = max(
            0,
            int(
                options.get("max_spoken_lines_per_shot")
                or context.get("i2v_max_spoken_lines_per_shot")
                or 0
            ),
        )
        voiceover_language = str(
            screenplay.get("voiceover_language")
            or options.get("voiceover_language")
            or "zh"
        ).strip().lower()
        try:
            tolerance = float(
                options.get("spoken_unit_validation_tolerance_ratio")
                or context.get("i2v_spoken_unit_validation_tolerance_ratio")
                or 1.25
            )
        except (TypeError, ValueError):
            tolerance = 1.25
        tolerance = max(1.0, min(1.5, tolerance))
        absolute_budget = (
            max(1, int(spoken_unit_budget * tolerance + 0.999999))
            if spoken_unit_budget > 0
            else 0
        )
        unit_label = "English words" if voiceover_language == "en" else "Chinese characters"
        issues: list[str] = []
        character_lookup: dict[str, str] = {}
        for character in screenplay.get("characters") or []:
            if not isinstance(character, dict):
                continue
            character_id = str(character.get("id") or "").strip()
            for value in (character_id, character.get("name")):
                key = _normalized_dialogue_identity(value)
                if key and character_id:
                    character_lookup[key] = character_id
        for shot in screenplay.get("shots") or []:
            if not isinstance(shot, dict):
                continue
            shot_id = str(shot.get("id") or "unknown_shot").strip()
            dialogues = shot.get("dialogues")
            visible_ids = {
                str(value or "").strip()
                for value in shot.get("visible_character_ids") or []
                if str(value or "").strip()
            }
            if not isinstance(dialogues, list):
                issues.append(f"{shot_id}.dialogues is not an array")
                continue
            if max_spoken_lines and len(dialogues) > max_spoken_lines:
                issues.append(
                    f"{shot_id}.dialogues has more than {max_spoken_lines} spoken lines"
                )
            localized_parts: list[str] = []
            for index, line in enumerate(dialogues, start=1):
                if not isinstance(line, dict):
                    issues.append(f"{shot_id}.dialogues[{index}] is not an object")
                    continue
                if not str(line.get("speaker") or "").strip():
                    issues.append(f"{shot_id}.dialogues[{index}].speaker is empty")
                else:
                    speaker = str(line.get("speaker") or "").strip()
                    speaker_id = character_lookup.get(
                        _normalized_dialogue_identity(speaker)
                    )
                    if not speaker_id:
                        issues.append(
                            f"{shot_id}.dialogues[{index}].speaker {speaker!r} "
                            "is not a declared character"
                        )
                text = str(line.get("text") or "").strip()
                if not text:
                    issues.append(f"{shot_id}.dialogues[{index}].text is empty")
                localized_parts.append(text)
            localized_text = " ".join(localized_parts)
            required_seconds = estimate_native_dialogue_seconds(
                localized_parts, language=voiceover_language,
                i2v_config=context.get("i2v_dialogue_timing") or {},
            )
            duration_limit = min(15.0, float(context.get("i2v_max_duration_seconds") or 15.0))
            if localized_parts and required_seconds > duration_limit:
                issues.append(f"{shot_id}.dialogues requires {required_seconds:.2f}s; maximum is {duration_limit:g}s")
            spoken_units = (
                len(re.findall(r"\b[\w']+\b", localized_text))
                if voiceover_language == "en"
                else len(re.findall(r"[\u3400-\u9fff]", localized_text))
            )
            if absolute_budget and spoken_units > absolute_budget:
                issues.append(
                    f"{shot_id}.dialogues has {spoken_units} {unit_label}; "
                    f"maximum is {absolute_budget}"
                )
        if issues:
            preview = ", ".join(issues[:12])
            suffix = "" if len(issues) <= 12 else f", ... +{len(issues) - 12}"
            raise ValueError(
                f"Screenplay dialogue contract failed: {preview}{suffix}"
            )

    @staticmethod
    def _cached_dialogue_acceptance(options: dict[str, Any], fingerprint: str) -> bool:
        if not options.get("_run_dir"):
            return False
        for phase in ("final", "initial", "compiled"):
            path = Path(str(options["_run_dir"])) / "reports" / f"dialogue_acceptance_{phase}.json"
            if not path.is_file():
                continue
            try:
                report = read_json(path)
            except (OSError, ValueError):
                continue
            if not isinstance(report, dict):
                continue
            if (report.get("acceptance_policy_version") == 7 and report.get("pass") is True
                    and report.get("dialogue_hash") == fingerprint):
                return True
        return False

    def _review_screenplay_acceptance(
        self, screenplay: dict[str, Any], options: dict[str, Any], *, phase: str,
    ) -> dict[str, Any]:
        from shortdrama_pipeline.planning.dialogue_acceptance import (
            acceptance_prompt, acceptance_schema, blind_transcript,
            dialogue_fingerprint, validate_acceptance_report,
        )

        rows = blind_transcript(screenplay)
        if not rows:
            raise ValueError("blind dialogue acceptance requires spoken dialogue")
        review_tokens = max(800, min(2400, int(options.get("dialogue_story_review_max_tokens")
                                             or self.config.get("dialogue_story_review_max_tokens") or 1800)))
        review_options = {**options, "max_tokens": review_tokens, "max_tokens_cap": review_tokens,
                          "reasoning_effort": "low", "temperature": 0.0,
                          "_structured_output_name": "dialogue_acceptance",
                          "_structured_output_schema": acceptance_schema(),
                          "_model_override": options.get("dialogue_story_review_model")
                          or self.config.get("dialogue_story_review_model") or self.model,
                          "_prompt_cache_key": _scoped_prompt_cache_key("dialogue-accept-v5", rows)}
        messages = [
            {"role": "system", "content": "只依据收到的匿名对白审核，不补充背景知识。只输出合法 JSON。"},
            {"role": "user", "content": acceptance_prompt(rows)},
        ]
        last_error: Exception | None = None
        # A broken API/JSON response gets one technical retry. A valid failed
        # assessment returns immediately; it is never sampled until it passes.
        budget = RequestAttemptBudget(options.get('atomic_stage_attempts'))
        last_text = ''
        for attempt in range(budget.limit):
            if not budget.remaining:
                break
            self._raise_if_cancelled(options)
            try:
                attempt_messages = list(messages)
                if attempt:
                    if last_text:
                        attempt_messages.append({'role':'assistant','content':last_text})
                    attempt_messages.append({'role':'user','content':
                        '上一份审核报告的结构或证据引用无效。只修审核报告，不改台词、不补背景，'
                        '按原对白重新核实引用。错误：' + _compact_stage_feedback(last_error, limit=500)})
                data = post_json_budgeted(self.client,
                    self.endpoint, self._planner_payload(attempt_messages, review_options, self._planner_formats()[0]),
                    budget=budget,
                    timeout_seconds=min(60, max(1, int(options.get("dialogue_story_review_timeout_seconds") or 60))),
                )
                self._record_api_usage(data, f"planner_dialogue_acceptance_{phase}", review_options)
                last_text = _extract_text(data)
                report = validate_acceptance_report(parse_json_object(last_text), rows)
                report.update({"phase": phase, "acceptance_policy_version": 7,
                               "dialogue_hash": dialogue_fingerprint(screenplay),
                               "technical_attempts": attempt + 1})
                if options.get("_run_dir"):
                    write_json(Path(str(options["_run_dir"])) / "reports" / f"dialogue_acceptance_{phase}.json", report)
                return report
            except Exception as error:
                if getattr(error, "_shortdrama_control", False) or retries_exhausted(error):
                    raise
                last_error = error
        failure = PlanningStageError('dialogue_acceptance', last_error, {'attempt': budget.used})
        raise RetryExhaustedError(failure, attempts=budget.used) from failure

    def _ensure_screenplay_acceptance(
        self, screenplay: dict[str, Any], options: dict[str, Any], *, spoken_unit_budget: int,
    ) -> dict[str, Any]:
        """For scripts with speech, run a blind read and bounded scene repairs."""
        from shortdrama_pipeline.planning.dialogue_acceptance import blind_transcript, dialogue_fingerprint

        rows = blind_transcript(screenplay)
        if not rows:
            return screenplay
        fingerprint = dialogue_fingerprint(screenplay)
        if options.get("_screenplay_acceptance_hash") == fingerprint:
            return screenplay
        if self._cached_dialogue_acceptance(options, fingerprint):
            options["_screenplay_acceptance_hash"] = fingerprint
            return screenplay
        run_dir = Path(str(options["_run_dir"])) if options.get("_run_dir") else None
        if run_dir:
            write_json(run_dir / "artifacts" / "dialogue_acceptance_first_draft.json", screenplay)
        initial = self._review_screenplay_acceptance(screenplay, options, phase="initial")
        final = initial
        repaired_scenes: list[str] = []
        if not initial["pass"]:
            evidence = {row["line_id"]: row["text"] for row in rows}
            line_order = {line_id: i for i, line_id in enumerate(evidence)}

            def issue_targets(issue: dict[str, Any]) -> list[str]:
                # Other cited turns may establish the earlier, legitimate
                # request. Only the quoted defect is a repair target; context
                # citations must not cause unrelated scenes to be rewritten.
                if issue.get("quote_line_id"):
                    return [issue["quote_line_id"]]
                quote = str(issue["quote"])
                targets = [value for value in issue["line_ids"] if quote in evidence.get(value, "")]
                if issue["kind"] == "repetition" and targets:
                    # Identical wording can occur at both citations. The
                    # earlier legitimate setup is context, never the target.
                    return [max(targets, key=lambda value: line_order[value])]
                return targets

            affected = {line_id.split(":line_", 1)[0]
                        for issue in initial["issues"] for line_id in issue_targets(issue)}
            beats = [beat for beat in screenplay.get("beat_ladder", [])
                     if affected.intersection(beat.get("shot_ids", []))]
            covered = {value for beat in beats for value in beat.get("shot_ids", [])}
            if not beats or len(beats) > 2 or not affected.issubset(covered):
                raise ValueError("Dialogue acceptance failed: requires a structural rewrite; no whole-story resampling")
            candidate = json.loads(json.dumps(screenplay, ensure_ascii=False))
            by_id = {shot["id"]: shot for shot in candidate["shots"]}
            order = list(by_id)
            scene_replacements: dict[tuple[str, ...], list[dict[str, Any]]] = {}
            for beat in beats:
                ids = beat["shot_ids"]
                local = {**candidate, "shots": [by_id[value] for value in ids],
                         "_local_beat_context": beat}
                first, last = order.index(ids[0]), order.index(ids[-1])
                local["_local_boundary_context"] = [by_id[order[index]] for index in (first - 1, last + 1)
                                                    if 0 <= index < len(order)]
                issues = [issue for issue in initial["issues"]
                          if any(value.split(":line_", 1)[0] in ids for value in issue_targets(issue))]
                repair_options = {**options, "_dialogue_realization_local_chunk": True,
                                  "_dialogue_acceptance_feedback": issues}
                group = next((g for g in candidate.get("_scene_groups", []) if g["shot_ids"] == ids), None)
                if issues and all(issue['kind'] == 'cohesion' for issue in issues):
                    from shortdrama_pipeline.planning.dialogue_repair import (
                        apply_cohesion_repairs, cohesion_repair_request,
                    )
                    prompt, schema = cohesion_repair_request(candidate, ids, issues)
                    def validate_edits(value: dict[str, Any]) -> None:
                        apply_cohesion_repairs(copy.deepcopy(candidate), ids, value)
                    result = self._request_atomic_screenplay_stage(
                        stage=f"story_dialogue_cohesion_repair_{beat.get('id') or ids[0]}",
                        system_prompt="你是对白修订编辑，只修引用的断接，不改剧情或动作。只输出 JSON。",
                        user_prompt=prompt, schema=schema, options=repair_options,
                        max_tokens=2400, validate_result=validate_edits)
                    apply_cohesion_repairs(candidate, ids, result)
                elif group is not None and any(issue["kind"] in {"repetition", "cohesion"} for issue in issues):
                    reference_budget = (options.get('planning_context') or {}).get('storyboard_reference_image_budget')
                    video_budget = (options.get('planning_context') or {}).get('video_reference_image_budget')
                    schema = scene_dialogue_schema(include_reference_props=reference_budget is not None or video_budget is not None)
                    if reference_budget is not None:
                        schema['x-reference-image-budget'] = int(reference_budget)
                    if video_budget is not None:
                        schema['x-video-reference-image-budget'] = int(video_budget)
                    schema["x-character-ids"] = sorted({cid for sid in ids
                        for cid in [*by_id[sid]["visible_character_ids"],
                            *[line['speaker'] for line in by_id[sid]['dialogues']]]})
                    schema["x-spoken-budget"] = spoken_unit_hard_ceiling(spoken_unit_budget)
                    schema["x-language"] = str(options.get("voiceover_language") or "zh")
                    result = self._request_atomic_screenplay_stage(
                        stage=f"story_scene_dialogue_repair_{beat.get('id') or ids[0]}",
                        system_prompt="你是场景对白编剧。只修指定场景，保留事实与结果，修复断接和重复交锋。只输出 JSON。",
                        user_prompt=scene_dialogue_repair_prompt(candidate, group, issues),
                        # Repairs emit the same action/boundary fields as the
                        # writer; a fixed 2600-token cap truncates long scenes.
                        schema=schema, options=repair_options,
                        max_tokens=max(3200, len(ids) * 270 + 1000))
                    scene_replacements[tuple(ids)] = result["units"]
                else:
                    self._realize_screenplay_dialogue(local, repair_options, spoken_unit_budget=spoken_unit_budget)
                repaired_scenes.append(str(beat.get("id") or ids[0]))
            if candidate.get("_scene_groups"):
                context = options.get("planning_context") or {}
                # Saved scripts from before explicit prop inventories remain
                # usable; their compiled asset bindings are checked later.
                has_reference_inventory = all(
                    isinstance((shot.get(key) or {}).get('prop_names'), list)
                    for shot in candidate['shots'] for key in ('start_state', 'end_state'))
                tolerance = max(1.0, min(1.5, float(options.get("spoken_unit_validation_tolerance_ratio")
                    or context.get("i2v_spoken_unit_validation_tolerance_ratio") or 1.25)))
                candidate = repackage_scene_screenplay(candidate,
                    scene_replacements=scene_replacements,
                    spoken_budget=math.ceil(spoken_unit_budget * tolerance),
                    max_lines=int(options.get("max_spoken_lines_per_shot")
                        or context.get("i2v_max_spoken_lines_per_shot") or 0),
                    language=str(candidate.get("voiceover_language") or options.get("voiceover_language") or "zh"),
                    maximum_seconds=min(15.0, float(context.get("i2v_max_duration_seconds") or 15.0)),
                    timing_config=context.get("i2v_dialogue_timing") or {},
                    max_speakers=int(context.get("i2v_max_audio_references") or 1),
                    reference_image_budget=(context.get("storyboard_reference_image_budget")
                                            if has_reference_inventory else None),
                    video_reference_image_budget=context.get("video_reference_image_budget"))
            self._validate_screenplay_dialogue_contract(candidate, options, spoken_unit_budget=spoken_unit_budget)
            if run_dir:
                write_json(run_dir / "artifacts" / "dialogue_acceptance_repaired_draft.json", candidate)
            # No prior diagnosis is supplied to this reviewer: it must be able
            # to reconstruct the revised story independently from dialogue.
            final = self._review_screenplay_acceptance(candidate, options, phase="final")
            final["repaired_scenes"] = repaired_scenes
            if not final["pass"]:
                raise ValueError("Dialogue acceptance failed after one local repair round; no further rewriting")
            screenplay = candidate
            if _screenplay_requires_request_fidelity(screenplay):
                options["_screenplay_fidelity_resolved"] = False
        if run_dir:
            write_json(run_dir / "artifacts" / "dialogue_screenplay.json", screenplay)
            write_json(run_dir / "reports" / "dialogue_acceptance_result.json", {
                "first_pass": initial["pass"], "first_clarity_pass": initial["clarity_pass"],
                "first_dialogue_pass": initial["dialogue_pass"], "final_pass": final["pass"],
                "repaired_scenes": repaired_scenes, "repair_rounds": int(bool(repaired_scenes)),
            })
        options["_screenplay_acceptance_hash"] = dialogue_fingerprint(screenplay)
        return screenplay

    def _realize_screenplay_dialogue_by_beat(
        self,
        screenplay: dict[str, Any],
        options: dict[str, Any],
        *,
        spoken_unit_budget: int,
        short_pressure_shot_ids: list[str] | None,
    ) -> dict[str, Any]:
        """Realize a complete dramatic exchange without fixed-size cuts."""
        source_shots = [
            shot for shot in screenplay.get("shots", []) if isinstance(shot, dict)
        ]
        shot_by_id = {
            str(shot.get("id") or "").strip(): shot
            for shot in source_shots
            if str(shot.get("id") or "").strip()
        }
        shot_order = list(shot_by_id)
        groups: list[tuple[dict[str, Any], list[str]]] = []
        assigned: set[str] = set()
        for beat in screenplay.get("beat_ladder") or []:
            if not isinstance(beat, dict):
                continue
            beat_ids = [
                str(value or "").strip()
                for value in beat.get("shot_ids") or []
                if str(value or "").strip() in shot_by_id
                and str(value or "").strip() not in assigned
            ]
            if beat_ids:
                groups.append((beat, beat_ids))
                assigned.update(beat_ids)
        remaining = [shot_id for shot_id in shot_by_id if shot_id not in assigned]
        if remaining:
            # Legacy input may not contain beats. Keep its exchange together
            # rather than arbitrarily cutting an answer away from a question.
            groups.append(({}, remaining))
        if len(groups) <= 1:
            local_options = dict(options)
            local_options["_dialogue_realization_local_chunk"] = True
            return self._realize_screenplay_dialogue(
                screenplay,
                local_options,
                spoken_unit_budget=spoken_unit_budget,
                short_pressure_shot_ids=short_pressure_shot_ids,
            )

        pressure_ids = {
            str(value or "").strip() for value in short_pressure_shot_ids or []
        }
        local_jobs: list[tuple[list[str], dict[str, Any], dict[str, Any]]] = []
        for index, (beat, shot_ids) in enumerate(groups, start=1):
            local_screenplay = {
                key: value
                for key, value in screenplay.items()
                if key not in {"shots", "beat_ladder"}
            }
            local_screenplay["shots"] = json.loads(json.dumps(
                [shot_by_id[shot_id] for shot_id in shot_ids],
                ensure_ascii=False,
            ))
            local_screenplay["_local_beat_context"] = {
                key: beat.get(key)
                for key in ("id", "objective", "move_and_countermove", "turn")
                if beat.get(key) not in (None, "")
            }
            first_index = shot_order.index(shot_ids[0])
            last_index = shot_order.index(shot_ids[-1])
            boundary_ids = [
                shot_order[index]
                for index in (first_index - 1, last_index + 1)
                if 0 <= index < len(shot_order)
                and shot_order[index] not in shot_ids
            ]
            local_screenplay["_local_boundary_context"] = [
                {
                    "id": shot_by_id[shot_id].get("id"),
                    "action": shot_by_id[shot_id].get("action"),
                    "dialogues": shot_by_id[shot_id].get("dialogues") or [],
                }
                for shot_id in boundary_ids
            ]
            local_options = dict(options)
            local_options["_dialogue_realization_local_chunk"] = True
            local_options["_dialogue_realization_chunk_id"] = index
            local_jobs.append((shot_ids, local_screenplay, local_options))

        results: dict[str, dict[str, Any]] = {}
        local_attempts = attempt_limit(options.get("dialogue_realization_chunk_attempts"))

        def realize_local_job(
            shot_ids: list[str],
            local_screenplay: dict[str, Any],
            local_options: dict[str, Any],
        ) -> dict[str, Any]:
            last_error: Exception | None = None
            for attempt in range(1, local_attempts + 1):
                attempt_options = dict(local_options)
                if last_error is not None:
                    attempt_options["_dialogue_realization_retry_feedback"] = (
                        _compact_stage_feedback(last_error, limit=600)
                    )
                try:
                    return self._realize_screenplay_dialogue(
                        local_screenplay,
                        attempt_options,
                        spoken_unit_budget=spoken_unit_budget,
                        short_pressure_shot_ids=[
                            shot_id for shot_id in shot_ids if shot_id in pressure_ids
                        ],
                    )
                except Exception as error:
                    if getattr(error, "_shortdrama_control", False) or retries_exhausted(error):
                        raise
                    last_error = error
                    if attempt < local_attempts:
                        print(
                            "[planner] dialogue beat failed; retrying only "
                            f"{shot_ids[0]}-{shot_ids[-1]} "
                            f"({attempt + 1}/{local_attempts}): {error}",
                            flush=True,
                        )
            raise RuntimeError(
                f"dialogue beat {shot_ids[0]}-{shot_ids[-1]} failed after "
                f"{local_attempts} attempts: {last_error}"
            )

        max_workers = min(
            len(local_jobs),
            max(1, int(options.get("dialogue_realization_parallelism") or 4)),
        )
        with ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="planner-dialogue-beat",
        ) as executor:
            futures = {
                executor.submit(
                    realize_local_job,
                    shot_ids,
                    local_screenplay,
                    local_options,
                ): shot_ids
                for shot_ids, local_screenplay, local_options in local_jobs
            }
            for future in as_completed(futures):
                local_result = future.result()
                for shot in local_result.get("shots") or []:
                    if isinstance(shot, dict):
                        results[str(shot.get("id") or "").strip()] = shot

        if set(results) != set(shot_by_id):
            raise ValueError("dialogue realization chunks did not cover every shot")
        # Commit only after every independent local patch has passed its schema,
        # id, speaker, ordering, and spoken-budget checks.
        for shot_id, source_shot in shot_by_id.items():
            local_lines = results[shot_id].get("dialogues") or []
            source_lines = source_shot.get("dialogues") or []
            if len(local_lines) != len(source_lines):
                raise ValueError(f"{shot_id} dialogue chunk changed line count")
            for source_line, local_line in zip(source_lines, local_lines):
                source_line["text"] = local_line.get("text")
                source_line["emotion"] = local_line.get("emotion")
        return screenplay

    def _realize_screenplay_dialogue(
        self,
        screenplay: dict[str, Any],
        options: dict[str, Any],
        *,
        spoken_unit_budget: int,
        short_pressure_shot_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Turn a locked story architecture into one focused dialogue final.

        This is a fixed second writing stage, not a judge, candidate sampler,
        or retry.  The model sees only character voice/psychology and the
        already-locked shot action.  Code then proves that shot ids, line
        counts, and speaker order did not move before accepting any text.
        """

        source_shots_value = [
            shot for shot in screenplay.get("shots", []) if isinstance(shot, dict)
        ]
        if (
            not bool(options.get("_dialogue_realization_local_chunk"))
            and len(source_shots_value) > 6
        ):
            return self._realize_screenplay_dialogue_by_beat(
                screenplay,
                options,
                spoken_unit_budget=spoken_unit_budget,
                short_pressure_shot_ids=short_pressure_shot_ids,
            )

        source_shots = [
            shot for shot in screenplay.get("shots", []) if isinstance(shot, dict)
        ]
        source_characters = [
            character
            for character in screenplay.get("characters", [])
            if isinstance(character, dict)
        ]
        compact_characters = []
        for character in source_characters:
            compact_character = {
                key: character.get(key)
                for key in (
                    "id",
                    "name",
                    "role",
                    "lived_context",
                    "current_want",
                    "leverage",
                    "speech_logic",
                    "never_says",
                    "physical_habit",
                )
                if character.get(key) not in (None, "")
            }
            compact_characters.append(compact_character)
        source_line_entries: list[dict[str, Any]] = []
        compact_shots: list[dict[str, Any]] = []
        for shot in source_shots:
            shot_id = str(shot.get("id") or "").strip()
            compact_lines: list[dict[str, str]] = []
            for line_index, line in enumerate(shot.get("dialogues", []), start=1):
                if not isinstance(line, dict):
                    continue
                line_id = f"{shot_id}:line_{line_index:02d}"
                speaker = str(line.get("speaker") or "").strip()
                compact_lines.append(
                    {
                        "line_id": line_id,
                        "speaker": speaker,
                        "text": str(line.get("text") or "").strip(),
                    }
                )
                source_line_entries.append(
                    {
                        "line_id": line_id,
                        "shot_id": shot_id,
                        "speaker": speaker,
                        "source_line": line,
                    }
                )
            compact_shots.append(
                {
                    "id": shot_id,
                    "action": str(shot.get("action") or "").strip(),
                    "dialogues": compact_lines,
                }
            )
        genre_family = str(screenplay.get("genre_family") or "").strip().lower()
        if genre_family not in DIALOGUE_GENRE_FAMILIES:
            genre_family = "general"
        comedy_tone_value = screenplay.get("comedy_tone")
        comedy_tone = (
            comedy_tone_value
            if isinstance(comedy_tone_value, bool)
            else False
        )
        payload = {
            "characters": compact_characters,
            "summary": str(screenplay.get("summary") or "").strip(),
            "genre_family": genre_family,
            "comedy_tone": comedy_tone,
            "story_contract": {
                key: (screenplay.get("story_contract") or {}).get(key)
                for key in (
                    "protagonist_want",
                    "obstacle",
                    "decisive_fact",
                    "outcome",
                )
                if (screenplay.get("story_contract") or {}).get(key)
            },
            "short_pressure_shot_ids": list(short_pressure_shot_ids or []),
            "local_beat": screenplay.get("_local_beat_context") or {},
            "read_only_boundary": screenplay.get("_local_boundary_context") or [],
            "shots": compact_shots,
        }
        local_ids = {shot["id"] for shot in source_shots}
        prior_facts: list[str] = []
        for group in screenplay.get("_scene_groups", []):
            if local_ids.intersection(group["shot_ids"]):
                break
            prior_facts.extend(group.get("introduced_facts", []))
        if prior_facts:
            payload["prior_facts"] = prior_facts
        if spoken_unit_budget > 0:
            hard_spoken_limit = spoken_unit_hard_ceiling(spoken_unit_budget)
            line_limit = (
                f"每个 shot 以 {spoken_unit_budget} 个汉字为自然朗读目标；"
                f"为保全完整口语动作可到 {hard_spoken_limit} 字，但绝不超过 "
                f"{hard_spoken_limit} 字。"
            )
        else:
            hard_spoken_limit = 0
            line_limit = "每句必须能在短视频单镜中自然说完。"
        prompt = f"""你是短剧对白编剧。本次把一场连续交锋写顺，然后将对白填回已有镜头。先在内部连着演一遍，不要逐镜换同义词。只输出 JSON。

输入：
{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}

硬约束：
- 只输出 shots 中的扁平 lines 数组；按输入顺序原样返回每个 line_id 和 speaker，且各出现一次。read_only_boundary 只用于承接上下文，绝不能输出或修改。只能改 text 和 emotion；禁止增删、换人、改事实，或增加人物、规则和证据。
- 从 local_beat 和人物小传确定双方要对方做的具体事。输入 text 锁定事实和意图，不锁措辞。说话是在应付眼前这个人：后一句接住上一句的具体意思，允许误会、嘴硬、改口、追问与犹豫，不强求每句都反击或贡献新信息。
- 全场必须推进一次局面：被拒后换一个具体条件或筹码，或者行动、让步、承担后果。不能把同一请求—拒绝换词演好几遍；边界中已经完成的争论不能重新开始。真正的回声只用于含义改变的伏笔回收。
- prior_facts 是前场安排交代的背景，结合只读边界承接，不再复述其来历或整套理由。人物选择之后用回应与动作继续，不让人物替作者总结成长；不为用满槽位解释第二遍，也不把自然口语压短。
- 首次听也应明白眼下争什么、为何着急、拒绝会怎样。首次影响选择的术语或物件，要用人物当下会说的话说明其作用；不要堆缩写，也不要用含混的“那个、这部分、说清楚”遮掉关键内容。保留事实，不能新增证据或让角色知道尚未发生的事。
- 按 speech_logic 写自然口语，允许承接词、语气词、绕话及长短不齐的句子，让人把意思说完整。不要压缩成电报，不要写总结、流程通知或人物对自身心理的分析；也不要为口语化给每句机械添加口头禅。
- 人物可以边做事边说话、听完才回答，不必每镜说满。保留已有动作的表演空间；这次仅输出锁定的台词槽位，事件或槽位本身的问题不能靠新增事实掩盖。
- 长短自然混合，短句只用于真实的抢话、否认、追问或命令。{line_limit} short_pressure_shot_ids 中每镜至少保留一句 1-14 个汉字的短台词。
- emotion 用一句话写可执行的说法或变化，如从勉强敷衍转为认真追问，不堆情绪形容词。

只输出严格 JSON。"""
        retry_feedback = str(
            options.get("_dialogue_realization_retry_feedback") or ""
        ).strip()
        acceptance_feedback = options.get("_dialogue_acceptance_feedback")
        if acceptance_feedback:
            prompt += "\n本场盲审发现的问题（P编号是审核时的匿名说话人，输出仍用原 speaker）：\n" + json.dumps(acceptance_feedback, ensure_ascii=False, separators=(",", ":"))
        if retry_feedback:
            prompt += (
                "\n\n上一次局部输出未通过代码校验："
                f"{retry_feedback}。只修正该结构或预算问题，仍然只返回当前 lines。"
            )
        line_schema = {
            "type": "object",
            "properties": {
                "line_id": {"type": "string"},
                "speaker": {"type": "string"},
                "text": {"type": "string"},
                "emotion": {"type": "string"},
            },
            "required": ["line_id", "speaker", "text", "emotion"],
            "additionalProperties": False,
        }
        result_schema = {
            "type": "object",
            "properties": {
                "lines": {
                    "type": "array",
                    "minItems": len(source_line_entries),
                    "maxItems": len(source_line_entries),
                    "items": line_schema,
                }
            },
            "required": ["lines"],
            "additionalProperties": False,
        }
        realization_options = dict(options)
        realization_tokens = min(
            max(
                int(options.get("screenplay_dialogue_realization_max_tokens") or 0),
                900 + len(source_shots) * 105,
            ),
            int(options.get("max_tokens_cap", self.max_tokens_cap)),
        )
        realization_options["max_tokens"] = realization_tokens
        realization_options["max_tokens_cap"] = realization_tokens
        realization_options["reasoning_effort"] = str(
            options.get("screenplay_dialogue_realization_reasoning_effort") or "low"
        )
        realization_options["verbosity"] = "low"
        realization_options["temperature"] = float(
            options.get("screenplay_dialogue_realization_temperature", 0.7)
        )
        realization_options["_stream_override"] = True
        realization_options["_prompt_cache_static_prefix"] = True
        realization_options["_prompt_cache_key"] = _scoped_prompt_cache_key(
            "shortdrama-dialogue-realization-v13-compact-scene",
            screenplay.get("story_shape"),
            screenplay.get("characters"),
        )
        realization_options["_prompt_cache_ttl"] = "30m"
        realization_model = str(
            options.get("screenplay_dialogue_realization_model")
            or self.config.get("screenplay_dialogue_realization_model")
            or options.get("screenplay_model")
            or self.config.get("screenplay_model")
            or self.model
        ).strip()
        if realization_model:
            realization_options["_model_override"] = realization_model
        if self.response_format_json_schema:
            realization_options["_structured_output_name"] = (
                "shortdrama_dialogue_final"
            )
            realization_options["_structured_output_schema"] = result_schema
        messages = [
            {
                "role": "system",
                "content": (
                    "你只负责把锁定短剧写成可信、具体、可表演的生活口语终稿。"
                    "不改故事，不评论，只输出 JSON。"
                ),
            },
            {"role": "user", "content": prompt},
        ]
        last_error: Exception | None = None
        for request_format in self._planner_formats():
            self._raise_if_cancelled(options)
            try:
                data = self.client.post_json(
                    self.endpoint,
                    self._planner_payload(
                        messages,
                        realization_options,
                        request_format,
                    ),
                )
                self._record_api_usage(
                    data,
                    "planner_dialogue_realization",
                    realization_options,
                )
                result = parse_json_object(_extract_text(data).strip())
                result_lines = result.get("lines") if isinstance(result, dict) else None
                if not isinstance(result_lines, list) or len(result_lines) != len(
                    source_line_entries
                ):
                    raise ValueError("dialogue final changed line count")
                candidate_lines: list[dict[str, str]] = []
                for source_entry, result_line in zip(
                    source_line_entries, result_lines
                ):
                    shot_id = str(source_entry["shot_id"])
                    if not isinstance(result_line, dict):
                        raise ValueError(f"{shot_id} dialogue final line is invalid")
                    if str(result_line.get("line_id") or "").strip() != str(
                        source_entry["line_id"]
                    ):
                        raise ValueError("dialogue final changed line ids or order")
                    if str(result_line.get("speaker") or "").strip() != str(
                        source_entry["speaker"]
                    ):
                        raise ValueError(f"{shot_id} dialogue final changed speaker order")
                    text = str(result_line.get("text") or "").strip()
                    emotion = str(result_line.get("emotion") or "").strip()
                    if not text:
                        raise ValueError(f"{shot_id} dialogue final contains empty text")
                    candidate_lines.append(
                        {
                            "line_id": str(source_entry["line_id"]),
                            "shot_id": shot_id,
                            "text": text,
                            "emotion": emotion,
                        }
                    )
                candidate_by_shot: dict[str, list[dict[str, str]]] = {}
                for candidate in candidate_lines:
                    candidate_by_shot.setdefault(candidate["shot_id"], []).append(
                        candidate
                    )
                if hard_spoken_limit > 0:
                    for shot_id, shot_lines in candidate_by_shot.items():
                        spoken_units = sum(
                            len(re.findall(r"[\u3400-\u9fff]", line["text"]))
                            for line in shot_lines
                        )
                        if spoken_units > hard_spoken_limit:
                            raise ValueError(
                                f"{shot_id} dialogue final exceeds spoken budget"
                            )
                for shot_id in short_pressure_shot_ids or []:
                    pressure_lines = candidate_by_shot.get(str(shot_id).strip())
                    if not pressure_lines or not any(
                        0 < len(line["text"]) <= 14 for line in pressure_lines
                    ):
                        raise ValueError(
                            f"{shot_id} dialogue final removed its short pressure line"
                        )
                # Commit only after the entire response has passed every
                # structural and budget check. A malformed final can never
                # leave a half-polished screenplay behind.
                for source_entry, candidate in zip(
                    source_line_entries, candidate_lines
                ):
                    source_line = source_entry["source_line"]
                    source_line["text"] = candidate["text"]
                    source_line["emotion"] = candidate["emotion"]
                return screenplay
            except Exception as error:
                if getattr(error, "_shortdrama_control", False) or retries_exhausted(error):
                    raise
                last_error = error
        raise RuntimeError(f"dialogue realization failed: {last_error}")
