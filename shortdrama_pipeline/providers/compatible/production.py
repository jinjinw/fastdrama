"""Add production details to the approved editable plan in bounded batches."""
from __future__ import annotations

import json
import re
import threading

from concurrent.futures import ThreadPoolExecutor, as_completed
from shortdrama_pipeline.core.models import StoryPlan, _repair_visible_interlocutor_subjects
from shortdrama_pipeline.core.retry_policy import attempt_limit, retries_exhausted, RequestAttemptBudget
from shortdrama_pipeline.core.workflow_errors import ProductionEnrichmentError
from shortdrama_pipeline.planning.image_prompts import IMAGE_PROMPT_MAX_CHARS
from shortdrama_pipeline.planning.llm_context import (
    production_enrichment_context,
    production_enrichment_messages,
    production_field_repair_messages,
)
from shortdrama_pipeline.planning.planner import (
    has_cjk_text,
    has_latin_text,
    parse_json_object,
    validate_generated_plan_fields,
)
from shortdrama_pipeline.planning.voice_casting import (
    VoiceCastingContractError,
    cast_bound_voice_profile,
)
from typing import Any
from .planning_support import (
    _assert_dialogue_script_lock,
    _is_content_filter_error,
    stabilize_dialogue_coverage_geometry,
)
from .transport import _extract_text, post_json_budgeted


class _SplitEnrichmentRequest(Exception):
    """A smaller request inherits, rather than resets, each target's budget."""

    def __init__(self, cause: Exception, budget: RequestAttemptBudget, prior_attempts: int):
        super().__init__(str(cause))
        self.cause = cause
        self.remaining = budget.remaining
        self.spent = prior_attempts + budget.used


class ProductionEnrichmentMixin:

    def _enrich_canvas_draft(self, plan: StoryPlan, options: dict[str, Any]) -> StoryPlan:
        """Fill production-only fields without allowing the visible story graph to drift."""
        locked_dialogue_hash = str(
            plan.dialogue_strategy.get("dialogue_script_hash") or ""
        ).strip()
        if bool(plan.dialogue_strategy.get("dialogue_locked")):
            _assert_dialogue_script_lock(plan, locked_dialogue_hash)
        context = options.get("planning_context") if isinstance(options.get("planning_context"), dict) else {}
        native_dialogue = bool(
            options.get("veo_native_dialogue")
            or options.get("native_dialogue")
            or context.get("i2v_native_dialogue")
        )
        batch_ready_callback = options.get("_production_batch_ready_callback")

        def validate_and_publish_batch(shot_ids: list[str]) -> None:
            """Release only a fully validated production batch to the DAG."""
            if locked_dialogue_hash:
                _assert_dialogue_script_lock(plan, locked_dialogue_hash)
            wanted = {str(shot_id) for shot_id in shot_ids if str(shot_id)}
            batch_plan = StoryPlan.from_dict(plan.to_dict())
            batch_plan.shots = [shot for shot in batch_plan.shots if shot.id in wanted]
            batch_plan.validate()
            validate_generated_plan_fields(
                batch_plan,
                require_bilingual_narration=not native_dialogue,
                require_detailed_performance=native_dialogue,
            )
            self._validate_native_dialogue_coverage(batch_plan, options)
            if callable(batch_ready_callback):
                batch_ready_callback(plan, [shot.id for shot in batch_plan.shots])
        drawing_language = "英语" if plan.voiceover_language == "en" else "中文"
        enrichment_schema = {
            "perspective_plan": {
                "mode": "first_person or third_person",
                "narration_person": "first or third",
                "narrator_identity": "existing subject id, or objective narrator",
                "pronoun_policy": "brief stable viewpoint rule",
                "switch_policy": "do not switch viewpoint unless explicitly requested",
            },
            "intro": {
                "narration": "2-4句自然中文片头口播，朗读时长覆盖全部片头节拍和封面落版",
                "narration_en": "natural English translation",
                "beats": [{
                    "id": "intro_beat_01",
                    "visual": "中文可见画面",
                    "visual_en": "visible image in English",
                    "action": "中文单一动作",
                    "action_en": "single action in English",
                    "sound": "中文现场声",
                    "sound_en": "diegetic sound in English",
                    "image_prompt": (
                        f"用简洁{drawing_language}写完整首帧指令，最多{IMAGE_PROMPT_MAX_CHARS}字符（含空格）。"
                        "写画风、构图、可见人物和起始持有关系；画动作开始前，沿用锚定分镜的空间和人物身份。"
                        "每人只画一次，不加文字或拼贴。"
                    ),
                    "anchor_shot_id": "existing shot id",
                    "subject_ids": ["all intro participants visible at time zero, including action_subject_id; visual must show exactly these people"],
                    "action_subject_id": "existing participant performing the action",
                    "action_prop_ids": ["registered props manipulated, or empty"],
                    "prop_holders": {"each action_prop_id": "starting holder subject ID, or empty if unheld"},
                    "duration_seconds": 3.0,
                    "transition": "cut/dissolve/fadefast",
                }],
            },
            "art_style": {
                "prompt_prefix": "纯渲染风格生图前缀，只含媒介、色彩、材质和光线，不含人物或剧情效果",
                "i2v_description_en": "global rendering medium, palette, materials and lighting only; no participants, manifestations or events",
                "negative_prompt": "通用负面词",
            },
            "subjects": [{
                "id": "existing subject id",
                "voice_profile": {
                    "voice_zh": "直接用于ElevenLabs的一两句中文音色描述，220字以内：录音语言、已定年龄和声音性别、具体音质和自然说话节奏，不含临时情绪",
                    "age_en": "copy supplied age_en",
                    "gender": "copy supplied voice_gender exactly; only for legacy plans without voice_gender, copy gender",
                    "casting_en": "same language, age and gender as voice_zh and the supplied character casting; do not recast",
                    "sound_en": "at least two character-specific acoustic qualities matching the explicitly authored age; no automatic aging or age inference",
                    "delivery_en": "stable rhythm and articulation, preserving the authored vocal age and texture",
                    "range_en": "emotional range without changing voice identity or audible age",
                },
            }],
            "shots": [{
                "id": "existing shot id",
                "perspective": "viewpoint under perspective_plan",
                "reference_views": {"subject:existing_id": "front"},
                "concealed_prop_ids": [],
                "interaction_focus": False,
                "pov_subject_id": "",
                "narration_en": "English translation, or empty in dialogue mode",
                "i2v_direction_en": {
                    "event": "authored action in English",
                    "composition": "framing with subject:<id> placements",
                    "camera": "authored camera behavior, one continuous take",
                    "performance": "playable micro-beat with silent listener reaction",
                    "lighting": "continuous lighting",
                    "ending_state": "authored final visible state",
                },
                "dialogues": [{
                    "index": 0,
                    "text_en": "complete English subtitle",
                    "text_zh": "optional Chinese subtitle for foreign speech",
                    "spoken_language": "optional language code or mixed",
                    "intent": "brief dramatic purpose",
                    "performance_tags": ["starting emotion", "landing emotion"],
                    "performance": {
                        "emotion_start": "English starting emotion",
                        "emotion_turn": "English emotional response, or how the emotion is held",
                        "emotion_end": "English landing emotion",
                        "pace": "where delivery accelerates or slows",
                        "emphasis": ["one", "or two", "spoken words"],
                        "pause": "where and why the speaker pauses",
                        "energy": "brief natural-language delivery intensity; may remain steady",
                        "pitch": "subtle contour within fixed register",
                        "volume": "volume movement tied to the thought",
                    },
                }],
                "sound_cue_en": {
                    "ambience": "quiet diegetic ambience",
                    "effects": ["one visible synchronized physical sound"],
                    "intensity": "low/mid/high",
                    "dialogue_priority": "keep speech clear",
                },
                "transition_to_next": {
                    "type": "cut/dissolve/fadefast",
                    "reason": "brief editorial reason",
                },
            }],
        }
        batch_size = max(1, int(options.get("canvas_enrichment_shot_batch_size") or 5))
        enrichment_limit = attempt_limit(options.get('canvas_enrichment_attempts',
            options.get('canvas_enrichment_retry_attempts')))
        spent_by_shot: dict[str, int] = {}
        attempt_record_lock = threading.Lock()

        def record_batch_attempts(shot_batch: list[Any], spent: int) -> None:
            with attempt_record_lock:
                for identity in [shot.id for shot in shot_batch] or ['']:
                    spent_by_shot[identity] = max(spent_by_shot.get(identity, 0), spent)

        def remaining_batch_attempts(shot_batch: list[Any]) -> tuple[int, int]:
            with attempt_record_lock:
                prior = max((spent_by_shot.get(shot.id, 0) for shot in shot_batch),
                            default=spent_by_shot.get('', 0))
            return max(0, enrichment_limit - prior), prior

        shot_batches = [plan.shots[index:index + batch_size] for index in range(0, len(plan.shots), batch_size)]
        if not shot_batches:
            shot_batches = [[]]
        try:
            configured_workers = int(
                options.get("canvas_enrichment_parallel_workers") or 4
            )
        except (TypeError, ValueError):
            configured_workers = 4
        configured_workers = max(1, min(configured_workers, 8))
        # Recursive timeout splitting may create two replacement requests for
        # one stalled batch. Keep those replacements parallel without ever
        # exceeding the configured provider concurrency across all batches.
        enrichment_request_slots = threading.BoundedSemaphore(configured_workers)
        shared_enrichment_model_override = ""
        base_enrichment_tokens = int(
            options.get("canvas_enrichment_max_tokens")
            or options.get("max_tokens")
            or self.max_tokens
        )

        def post_enrichment_json(payload: dict[str, Any], *, budget: RequestAttemptBudget) -> dict[str, Any]:
            request_kwargs: dict[str, Any] = {}
            enrichment_timeout = options.get("canvas_enrichment_timeout_seconds")
            if enrichment_timeout not in (None, ""):
                request_kwargs["timeout_seconds"] = max(
                    1.0, float(enrichment_timeout)
                )
            with enrichment_request_slots:
                return post_json_budgeted(self.client, self.endpoint, payload,
                                          budget=budget, **request_kwargs)

        def request_batch(
            source_plan: StoryPlan,
            shot_batch: list[Any],
            batch_index: int,
            batch_count: int,
            *,
            first_batch: bool,
            remaining_attempts: int | None = None,
            prior_attempts: int = 0,
        ) -> dict[str, Any]:
            nonlocal shared_enrichment_model_override
            batch_id_list = [shot.id for shot in shot_batch]
            task_context = production_enrichment_context(
                source_plan, batch_id_list, include_global_outputs=first_batch,
            )
            batch_schema = enrichment_schema if first_batch else {"shots": enrichment_schema["shots"]}
            if first_batch and source_plan.intro.beats_edited:
                batch_schema = {**batch_schema, "intro": {
                    key: value for key, value in batch_schema["intro"].items() if key != "beats"
                }}
            messages = production_enrichment_messages(
                task_context, batch_schema, batch_id_list, first_batch=first_batch,
                native_dialogue=native_dialogue, batch_index=batch_index, batch_count=batch_count,
            )
            dialogue_count = sum(len(shot.dialogues) for shot in shot_batch)
            enrichment_tokens = min(
                max(base_enrichment_tokens, 2000 + len(shot_batch) * 900 + dialogue_count * 550),
                int(options.get("max_tokens_cap", self.max_tokens_cap)),
            )
            enrich_options = dict(options)
            enrich_options["max_tokens"] = enrichment_tokens
            enrich_options["max_tokens_cap"] = enrichment_tokens
            enrich_options["reasoning_effort"] = str(options.get("canvas_enrichment_reasoning_effort", "low"))
            # Production enrichment returns a sizeable structured document.
            # Receive it as SSE, as the canvas draft already does, so token
            # progress keeps the socket alive and a valid completed JSON
            # object is not discarded behind a silent non-streaming tail.
            enrich_options["_stream_override"] = bool(
                options.get(
                    "canvas_enrichment_stream",
                    getattr(self, "config", {}).get(
                        "canvas_enrichment_stream", True
                    ),
                )
            )
            if shared_enrichment_model_override:
                enrich_options["_model_override"] = shared_enrichment_model_override
            last_error: Exception | None = None
            completed = False
            enrichment: dict[str, Any] = {}
            repair_field = ""
            # Production enrichment runs concurrently with image generation,
            # and the gateway can occasionally complete an SSE stream without
            # any usable text. Retrying an empty response is quality-neutral;
            # The configured total-attempt budget also covers local repairs.
            # Canonical name explicitly counts total attempts. Keep the old
            # misleadingly named key as an alias for existing user configs.
            max_attempts = attempt_limit(remaining_attempts if remaining_attempts is not None else
                enrichment_limit)
            request_budget = RequestAttemptBudget(max_attempts)
            content_filter_fallback_model = str(
                options.get("canvas_enrichment_content_filter_fallback_model")
                or getattr(self, "config", {}).get(
                    "canvas_enrichment_content_filter_fallback_model"
                )
                or ""
            ).strip()
            switched_for_content_filter = False
            for request_attempt in range(1, max_attempts + 1):
                if not request_budget.remaining:
                    break
                for request_format in (self._planner_formats()[min(request_attempt - 1, len(self._planner_formats()) - 1)],):
                    self._raise_if_cancelled(options)
                    try:
                        data = post_enrichment_json(
                            self._planner_payload(messages, enrich_options, request_format),
                            budget=request_budget,
                        )
                        self._record_api_usage(
                            data, "planner_canvas_enrichment", enrich_options
                        )
                        response = parse_json_object(_extract_text(data).strip())
                        if repair_field:
                            if repair_field not in response:
                                from shortdrama_pipeline.planning.intro_contract import IntroBeatContractError
                                error_type = (VoiceCastingContractError if repair_field == "subjects"
                                              else IntroBeatContractError)
                                raise error_type(f"repair response omitted {repair_field}")
                            # A repair can replace only the rejected field. Even
                            # unsolicited siblings cannot erase accepted data.
                            enrichment = {**enrichment, repair_field: response[repair_field]}
                        else:
                            enrichment = {key: value for key, value in response.items() if key in batch_schema}
                        cast_by_id = {subject.id: subject for subject in source_plan.subjects}
                        cast_items = enrichment.get("subjects", [])
                        if not isinstance(cast_items, list) or any(not isinstance(item, dict) for item in cast_items):
                            raise VoiceCastingContractError("subjects must contain character voice_profile objects")
                        ids = [item.get("id") for item in cast_items]
                        if (any(not isinstance(identity, str) for identity in ids)
                                or len(set(ids)) != len(ids) or any(identity not in cast_by_id for identity in ids)):
                            raise VoiceCastingContractError("voice profiles must use unique registered character IDs")
                        if first_batch and set(ids) != set(cast_by_id):
                            raise VoiceCastingContractError(
                                f"voice profiles must cover every character; missing={sorted(set(cast_by_id) - set(ids))!r}"
                            )
                        for item in cast_items:
                            subject = cast_by_id[item["id"]]
                            cast_bound_voice_profile(subject, item.get("voice_profile") or {},
                                                     require_shared_cast=first_batch)
                        if first_batch and not source_plan.intro.beats_edited:
                            from shortdrama_pipeline.planning.intro_contract import validate_intro_beats
                            validate_intro_beats(
                                source_plan, (enrichment.get('intro') or {}).get('beats') or [],
                                require_image_prompt=True,
                            )
                        completed = True
                        break
                    except json.JSONDecodeError as error:
                        last_error = error
                        print(
                            f"[planner] canvas enrichment batch {batch_index + 1}/{batch_count} "
                            f"attempt {request_attempt}/{max_attempts} returned malformed JSON; "
                            "splitting immediately instead of resampling the same large batch",
                            flush=True,
                        )
                        # Repeating the same over-large schema commonly returns
                        # another truncated object and burns the whole planning
                        # tail.  The recursive caller preserves every field and
                        # asks for two smaller, independently validated batches.
                        if len(shot_batch) > 1 and not repair_field:
                            raise _SplitEnrichmentRequest(error, request_budget, prior_attempts) from error
                        # A single-shot request cannot be split further. Only
                        # an explicitly configured fallback may use a remaining
                        # attempt; never choose another model implicitly.
                        active_model = str(
                            enrich_options.get("_model_override")
                            or getattr(self, "model", "")
                        ).strip()
                        if (
                            not switched_for_content_filter
                            and content_filter_fallback_model
                            and content_filter_fallback_model != active_model
                        ):
                            enrich_options["_model_override"] = (
                                content_filter_fallback_model
                            )
                            shared_enrichment_model_override = (
                                content_filter_fallback_model
                            )
                            switched_for_content_filter = True
                            print(
                                "[planner] singleton canvas enrichment returned "
                                "no usable JSON; switching production-only request "
                                f"from {active_model} to "
                                f"{content_filter_fallback_model}",
                                flush=True,
                            )
                            # Leave the wire-format loop and retry this exact
                            # singleton on the next bounded model attempt.
                            break
                    except Exception as error:
                        if getattr(error, "_shortdrama_control", False) or retries_exhausted(error):
                            raise
                        last_error = error
                        if isinstance(error, VoiceCastingContractError):
                            repair_field = "subjects"
                        from shortdrama_pipeline.planning.intro_contract import IntroBeatContractError
                        if isinstance(error, IntroBeatContractError):
                            repair_field = "intro"
                        if isinstance(error, (VoiceCastingContractError, IntroBeatContractError)):
                            messages = production_field_repair_messages(
                                task_context, enrichment, batch_schema, repair_field, error,
                            )
                        print(
                            f"[planner] canvas enrichment batch {batch_index + 1}/{batch_count} "
                            f"attempt {request_attempt}/{max_attempts} failed for "
                            f"format={request_format}: {error}",
                            flush=True,
                        )
                        active_model = str(
                            enrich_options.get("_model_override")
                            or getattr(self, "model", "")
                        ).strip()
                        is_empty_response = any(
                            marker in str(error).lower()
                            for marker in (
                                "could not extract text",
                                "no json object found",
                                "empty response",
                            )
                        )
                        if (
                            is_empty_response
                            and len(shot_batch) <= 1
                            and not switched_for_content_filter
                            and content_filter_fallback_model
                            and content_filter_fallback_model != active_model
                        ):
                            enrich_options["_model_override"] = (
                                content_filter_fallback_model
                            )
                            shared_enrichment_model_override = (
                                content_filter_fallback_model
                            )
                            switched_for_content_filter = True
                            print(
                                "[planner] singleton canvas enrichment returned "
                                "no usable text; switching production-only request "
                                f"from {active_model} to "
                                f"{content_filter_fallback_model}",
                                flush=True,
                            )
                            break
                        if (
                            _is_content_filter_error(error)
                            and not switched_for_content_filter
                            and content_filter_fallback_model
                            and content_filter_fallback_model != active_model
                        ):
                            enrich_options["_model_override"] = (
                                content_filter_fallback_model
                            )
                            shared_enrichment_model_override = (
                                content_filter_fallback_model
                            )
                            switched_for_content_filter = True
                            print(
                                "[planner] canvas enrichment content filter; "
                                f"switching production-only request from {active_model} "
                                f"to {content_filter_fallback_model}",
                                flush=True,
                            )
                            # A different wire format cannot fix a deterministic
                            # policy rejection.  Continue the next bounded
                            # attempt immediately with the compatible model.
                            break
                        is_transport_timeout = isinstance(error, TimeoutError)
                        if is_transport_timeout and len(shot_batch) > 1 and not repair_field:
                            # A smaller response is both faster and less likely
                            # to strand unrelated shots behind one dead stream.
                            raise _SplitEnrichmentRequest(error, request_budget, prior_attempts) from error
                if completed:
                    break
            if completed:
                record_batch_attempts(shot_batch, prior_attempts + request_budget.used)
                return enrichment
            if last_error:
                raise ProductionEnrichmentError(last_error, batch=batch_index + 1,
                    field=repair_field, attempts=prior_attempts + request_budget.used) from last_error
            raise RuntimeError(
                f"Compatible API canvas enrichment batch {batch_index + 1} failed without an error"
            )

        def request_with_splits(
            source_plan: StoryPlan,
            shot_batch: list[Any],
            batch_index: int,
            batch_count: int,
            *,
            first_batch: bool,
            remaining_attempts: int | None = None,
            prior_attempts: int = 0,
        ) -> list[dict[str, Any]]:
            try:
                return [
                    request_batch(
                        source_plan,
                        shot_batch,
                        batch_index,
                        batch_count,
                        first_batch=first_batch,
                        remaining_attempts=remaining_attempts,
                        prior_attempts=prior_attempts,
                    )
                ]
            except _SplitEnrichmentRequest as split:
                if not split.remaining or len(shot_batch) <= 1:
                    raise ProductionEnrichmentError(split.cause, batch=batch_index + 1,
                        field='batch', attempts=split.spent) from split.cause
                midpoint = max(1, len(shot_batch) // 2)
                left = shot_batch[:midpoint]
                right = shot_batch[midpoint:]
                print(
                    "[planner] canvas enrichment batch response was truncated or timed out; "
                    f"splitting {len(shot_batch)} shots into {len(left)}+{len(right)}",
                    flush=True,
                )
                if not first_batch:
                    # Non-first batches share an already validated global
                    # contract and touch disjoint shot IDs. Their split
                    # branches are therefore independent; execute both now
                    # while the shared semaphore preserves the configured
                    # global request cap. Return in left/right order so merge
                    # and callback order stay deterministic.
                    with ThreadPoolExecutor(
                        max_workers=2,
                        thread_name_prefix="canvas-enrichment-split",
                    ) as split_executor:
                        left_future = split_executor.submit(
                            request_with_splits,
                            source_plan,
                            left,
                            batch_index,
                            batch_count,
                            first_batch=False,
                            remaining_attempts=split.remaining,
                            prior_attempts=split.spent,
                        )
                        right_future = split_executor.submit(
                            request_with_splits,
                            source_plan,
                            right,
                            batch_index,
                            batch_count,
                            first_batch=False,
                            remaining_attempts=split.remaining,
                            prior_attempts=split.spent,
                        )
                        return [*left_future.result(), *right_future.result()]
                left_results = request_with_splits(
                    source_plan,
                    left,
                    batch_index,
                    batch_count,
                    first_batch=first_batch,
                    remaining_attempts=split.remaining,
                    prior_attempts=split.spent,
                )
                right_source = StoryPlan.from_dict(source_plan.to_dict())
                for enrichment in left_results:
                    self._merge_canvas_enrichment(right_source, enrichment)
                right_results = request_with_splits(
                    right_source,
                    right,
                    batch_index,
                    batch_count,
                    first_batch=False,
                    remaining_attempts=split.remaining,
                    prior_attempts=split.spent,
                )
                return [*left_results, *right_results]

        def missing_dialogue_targets(shot_batch: list[Any]) -> list[dict[str, Any]]:
            """Return only spoken lines whose production metadata is incomplete."""
            targets: list[dict[str, Any]] = []
            for shot in shot_batch:
                for index, dialogue in enumerate(shot.dialogues):
                    if not str(dialogue.text or "").strip():
                        continue
                    performance = (
                        dialogue.performance
                        if isinstance(dialogue.performance, dict)
                        else {}
                    )
                    detailed_complete = all(
                        str(performance.get(field) or "").strip()
                        and has_latin_text(performance.get(field))
                        for field in ("emotion_start", "emotion_turn", "emotion_end", "pace")
                    ) and bool(str(performance.get("energy") or "").strip())
                    complete = (
                        bool(str(dialogue.text_en or "").strip())
                        and has_latin_text(dialogue.text_en)
                        and has_cjk_text(dialogue.text_zh or dialogue.text)
                        and (
                            not native_dialogue
                            or (
                                bool(str(dialogue.intent or "").strip())
                                and len(dialogue.performance_tags or []) >= 2
                                and detailed_complete
                            )
                        )
                    )
                    if not complete:
                        targets.append(
                            {
                                "shot_id": shot.id,
                                "index": index,
                                "speaker": dialogue.speaker,
                                "text": dialogue.text,
                            }
                        )
            return targets

        def request_missing_dialogue_fields(
            targets: list[dict[str, Any]],
            repair_batch: list[Any],
            *, remaining_attempts: int, prior_attempts: int, batch_index: int,
        ) -> dict[str, Any]:
            """Ask for a minimal exact-index repair instead of re-emitting a shot."""
            target_keys = {
                (str(item["shot_id"]), int(item["index"])) for item in targets
            }
            context_shots: list[dict[str, Any]] = []
            for shot in repair_batch:
                if not any(key[0] == shot.id for key in target_keys):
                    continue
                context_shots.append(
                    {
                        "id": shot.id,
                        "description": shot.description,
                        "dialogues": [
                            {
                                "index": index,
                                "speaker": line.speaker,
                                "text": line.text,
                                "text_en": line.text_en,
                                "text_zh": line.text_zh,
                                "spoken_language": line.spoken_language,
                                "intent": line.intent,
                                "performance_tags": list(line.performance_tags or []),
                                "performance": dict(
                                    line.performance
                                    if isinstance(line.performance, dict)
                                    else {}
                                ),
                                "repair_required": (shot.id, index) in target_keys,
                            }
                            for index, line in enumerate(shot.dialogues)
                        ],
                    }
                )
            voice_bible = [
                {
                    "id": subject.id,
                    "name": subject.name,
                    "voice_profile": dict(
                        subject.voice_profile
                        if isinstance(subject.voice_profile, dict)
                        else {}
                    ),
                }
                for subject in plan.subjects
            ]
            output_schema = {
                "shots": [{
                    "id": "exact existing shot id",
                    "dialogues": [{
                        "index": "exact requested zero-based integer",
                        "text_en": "complete English subtitle; retain an already English original verbatim",
                        "text_zh": "Chinese subtitle translation if the original contains foreign speech; otherwise omit",
                        "spoken_language": "actual original language code or mixed; omit for ordinary Chinese lines",
                        "intent": "brief dramatic purpose in English",
                        "performance_tags": ["starting emotion", "landing emotion"],
                        "performance": {
                            "emotion_start": "English starting emotion",
                            "emotion_turn": "English emotional response, or how the emotion is held",
                            "emotion_end": "English landing emotion",
                            "pace": "brief English delivery movement",
                            "emphasis": ["one", "or two", "spoken words"],
                            "pause": "brief English pause direction",
                            "energy": "brief natural-language delivery intensity; may remain steady",
                            "pitch": "subtle contour within the fixed voice register",
                            "volume": "safe volume movement tied to the thought",
                        },
                    }],
                }],
            }
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You repair missing production metadata for locked short-drama dialogue. "
                        "Never rewrite original dialogue in any language or any story fact. Output valid JSON only."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "只补 targets 中列出的对白，shots/dialogues 必须与 targets 一一对应；"
                        "不得返回未请求的 index，不得合并或遗漏。原文 text 已锁定，只补英文字幕；"
                        "原文含外语时另补完整中文字幕 text_zh 与原文实际语言代码 spoken_language（混说填 mixed），不能翻译或音译原文。另补"
                        "戏剧意图和逐句可表演曲线。表演不得改变 Voice Bible 的年龄、性别呈现、"
                        "口音、音色纹理或基础音域。情绪可以稳定保持，有变化时说明触发；"
                        "energy用自然语言描述力度，不造数值曲线。\n"
                        f"targets={json.dumps(targets, ensure_ascii=False, separators=(',', ':'))}\n"
                        f"voice_bible={json.dumps(voice_bible, ensure_ascii=False, separators=(',', ':'))}\n"
                        f"shot_context={json.dumps(context_shots, ensure_ascii=False, separators=(',', ':'))}\n"
                        "只输出："
                        + json.dumps(output_schema, ensure_ascii=False, separators=(",", ":"))
                    ),
                },
            ]
            repair_options = dict(options)
            repair_tokens = min(
                max(2400, 900 * len(targets)),
                int(options.get("max_tokens_cap", self.max_tokens_cap)),
            )
            repair_options["max_tokens"] = repair_tokens
            repair_options["max_tokens_cap"] = repair_tokens
            repair_options["reasoning_effort"] = "low"
            repair_options["_stream_override"] = bool(
                options.get(
                    "canvas_enrichment_stream",
                    getattr(self, "config", {}).get(
                        "canvas_enrichment_stream", True
                    ),
                )
            )
            if shared_enrichment_model_override:
                repair_options["_model_override"] = shared_enrichment_model_override
            last_error: Exception | None = None
            request_budget = RequestAttemptBudget(remaining_attempts)
            for request_attempt in range(1, remaining_attempts + 1):
                if not request_budget.remaining:
                    break
                for request_format in (self._planner_formats()[min(request_attempt - 1, len(self._planner_formats()) - 1)],):
                    self._raise_if_cancelled(options)
                    try:
                        data = post_enrichment_json(
                            self._planner_payload(messages, repair_options, request_format),
                            budget=request_budget,
                        )
                        self._record_api_usage(
                            data,
                            "planner_canvas_enrichment_dialogue_repair",
                            repair_options,
                        )
                        result = parse_json_object(_extract_text(data).strip())
                        returned_keys = {
                            (str(shot_item.get("id") or ""), int(line.get("index", -1)))
                            for shot_item in result.get("shots", [])
                            if isinstance(shot_item, dict)
                            for line in shot_item.get("dialogues", [])
                            if isinstance(line, dict)
                        }
                        if not target_keys.issubset(returned_keys):
                            missing_keys = sorted(target_keys - returned_keys)
                            raise ValueError(
                                "dialogue repair omitted exact targets: "
                                + json.dumps(missing_keys, ensure_ascii=False)
                            )
                        record_batch_attempts(repair_batch, prior_attempts + request_budget.used)
                        return result
                    except Exception as error:
                        if getattr(error, "_shortdrama_control", False) or retries_exhausted(error):
                            raise
                        last_error = error
                        print(
                            "[planner] exact dialogue-field repair "
                            f"attempt {request_attempt}/{remaining_attempts} failed for format={request_format}: "
                            f"{error}",
                            flush=True,
                        )
            raise ProductionEnrichmentError(last_error or ValueError('no exact dialogue fields'),
                batch=batch_index + 1, field='shots', attempts=prior_attempts + request_budget.used) from last_error

        def validate_publish_with_targeted_repair(
            shot_batch: list[Any],
            batch_index: int,
            *,
            first_batch: bool,
        ) -> None:
            """Repair only shots whose production fields were omitted.

            A syntactically valid enrichment response can still omit the last
            dialogue entry in a batch.  Replanning the story or failing every
            already-ready asset is wasteful; request the same production-only
            schema once more for the incomplete shot IDs and keep all locked
            Chinese dialogue and story nodes untouched.
            """
            shot_ids = [shot.id for shot in shot_batch]
            try:
                repair_attempts = max(
                    1,
                    min(int(options.get("canvas_enrichment_repair_attempts") or 2), 3),
                )
            except (TypeError, ValueError):
                repair_attempts = 2
            for repair_attempt in range(1, repair_attempts + 1):
                missing_text = ""
                try:
                    validate_and_publish_batch(shot_ids)
                    return
                except ValueError as error:
                    if "planner output omitted required generated fields:" not in str(error):
                        raise
                    missing_text = str(error)
                incomplete: list[Any] = []
                for shot in shot_batch:
                    probe = StoryPlan.from_dict(plan.to_dict())
                    probe.shots = [item for item in probe.shots if item.id == shot.id]
                    try:
                        validate_generated_plan_fields(
                            probe,
                            require_bilingual_narration=not native_dialogue,
                            require_detailed_performance=native_dialogue,
                        )
                    except ValueError as shot_error:
                        if "planner output omitted required generated fields:" in str(shot_error):
                            incomplete.append(shot)
                repair_batch = incomplete or list(shot_batch)
                repair_remaining, repair_prior = remaining_batch_attempts(repair_batch)
                if not repair_remaining:
                    error = ValueError(missing_text)
                    raise ProductionEnrichmentError(error, batch=batch_index + 1,
                        field='shots', attempts=repair_prior) from error
                print(
                    "[planner] canvas enrichment omitted production fields; "
                    f"targeted repair {repair_attempt}/{repair_attempts} for shots "
                    + ",".join(shot.id for shot in repair_batch),
                    flush=True,
                )
                repair_source = StoryPlan.from_dict(plan.to_dict())
                global_repair_required = first_batch and any(
                    marker in missing_text
                    for marker in (
                        "perspective_plan.mode",
                        "intro.narration_en",
                        "subtitle_language",
                        "voiceover_language",
                    )
                )
                dialogue_targets = missing_dialogue_targets(repair_batch)
                if (
                    dialogue_targets
                    and not global_repair_required
                    and all(str(shot.perspective or "").strip() for shot in repair_batch)
                ):
                    print(
                        "[planner] repairing exact missing dialogue indices: "
                        + ",".join(
                            f"{item['shot_id']}[{item['index']}]"
                            for item in dialogue_targets
                        ),
                        flush=True,
                    )
                    self._merge_canvas_enrichment(
                        plan,
                        request_missing_dialogue_fields(
                            dialogue_targets,
                            repair_batch,
                            remaining_attempts=repair_remaining,
                            prior_attempts=repair_prior,
                            batch_index=batch_index,
                        ),
                    )
                    continue
                for enrichment in request_with_splits(
                    repair_source,
                    repair_batch,
                    batch_index,
                    len(shot_batches),
                    # A missing global first-batch field requires the full
                    # first-batch schema; shot-only omissions use the smaller
                    # schema even when they happen in batch zero.
                    first_batch=global_repair_required,
                    remaining_attempts=repair_remaining,
                    prior_attempts=repair_prior,
                ):
                    self._merge_canvas_enrichment(plan, enrichment)
            # Validate once more after the final targeted merge.  Earlier
            # iterations validate at the top of the next loop; the final one
            # has no next iteration.
            try:
                validate_and_publish_batch(shot_ids)
            except ValueError as error:
                _, spent = remaining_batch_attempts(shot_batch)
                raise ProductionEnrichmentError(error, batch=batch_index + 1,
                    field='shots', attempts=spent) from error

        # The first batch establishes the global viewpoint, voice bible and
        # intro contract. All later batches read that same immutable contract
        # and touch disjoint shot IDs, so they can safely run in parallel.
        first_results = request_with_splits(
            plan,
            shot_batches[0],
            0,
            len(shot_batches),
            first_batch=True,
        )
        for enrichment in first_results:
            self._merge_canvas_enrichment(plan, enrichment)
        validate_publish_with_targeted_repair(
            shot_batches[0],
            0,
            first_batch=True,
        )

        remaining = list(enumerate(shot_batches[1:], start=1))
        if remaining:
            source_plan = StoryPlan.from_dict(plan.to_dict())
            workers = max(1, min(len(remaining), configured_workers, 8))
            with ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="canvas-enrichment",
            ) as executor:
                futures = {
                    executor.submit(
                        request_with_splits,
                        source_plan,
                        shot_batch,
                        batch_index,
                        len(shot_batches),
                        first_batch=False,
                    ): (batch_index, [shot.id for shot in shot_batch])
                    for batch_index, shot_batch in remaining
                }
                for future in as_completed(futures):
                    _batch_index, batch_shot_ids = futures[future]
                    for enrichment in future.result():
                        self._merge_canvas_enrichment(plan, enrichment)
                    batch_id_set = set(batch_shot_ids)
                    validate_publish_with_targeted_repair(
                        [shot for shot in plan.shots if shot.id in batch_id_set],
                        _batch_index,
                        first_batch=False,
                    )

        plan.validate()
        validate_generated_plan_fields(
            plan,
            require_bilingual_narration=not native_dialogue,
            require_detailed_performance=native_dialogue,
        )
        self._validate_native_dialogue_coverage(plan, options)
        if locked_dialogue_hash:
            _assert_dialogue_script_lock(plan, locked_dialogue_hash)
        return plan

    @staticmethod
    def _merge_canvas_enrichment(plan: StoryPlan, enrichment: dict[str, Any]) -> None:
        perspective_plan = enrichment.get("perspective_plan")
        if isinstance(perspective_plan, dict):
            merged_perspective = dict(plan.perspective_plan or {})
            for field in ("mode", "narration_person", "narrator_identity", "pronoun_policy", "switch_policy"):
                value = str(perspective_plan.get(field) or "").strip()
                if value:
                    merged_perspective[field] = value
            plan.perspective_plan = merged_perspective

        intro = enrichment.get("intro") if isinstance(enrichment.get("intro"), dict) else {}
        if str(intro.get("narration") or "").strip():
            plan.intro.narration = str(intro["narration"]).strip()
        if str(intro.get("narration_en") or "").strip():
            plan.intro.narration_en = str(intro["narration_en"]).strip()
        beats = intro.get("beats") if isinstance(intro.get("beats"), list) else []
        if beats and not plan.intro.beats_edited:
            intro_payload = plan.to_dict().get("intro", {})
            intro_payload["beats"] = beats
            plan.intro = type(plan.intro).from_dict(intro_payload)

        art_style = enrichment.get("art_style") if isinstance(enrichment.get("art_style"), dict) else {}
        for field in ("prompt_prefix", "i2v_description_en", "negative_prompt"):
            value = str(art_style.get(field) or "").strip()
            if value:
                setattr(plan.art_style, field, value)

        subjects = {subject.id: subject for subject in plan.subjects}
        for item in enrichment.get("subjects", []):
            if not isinstance(item, dict):
                continue
            subject = subjects.get(str(item.get("id") or "").strip())
            profile = item.get("voice_profile")
            if subject is not None and isinstance(profile, dict):
                subject.voice_profile = cast_bound_voice_profile(subject, profile)

        shots = {shot.id: shot for shot in plan.shots}
        for item in enrichment.get("shots", []):
            if not isinstance(item, dict):
                continue
            shot = shots.get(str(item.get("id") or "").strip())
            if shot is None:
                continue
            visual = dict(shot.visual_directive or {})
            if isinstance(item.get("reference_views"), dict):
                visual["reference_views"] = {
                    str(k): v for k, v in item["reference_views"].items()
                    if v in {"front", "side", "back"}
                }
            if isinstance(item.get("concealed_prop_ids"), list):
                visual["concealed_prop_ids"] = list(item["concealed_prop_ids"])
            if isinstance(item.get("interaction_focus"), bool):
                visual["interaction_focus"] = item["interaction_focus"]
            if isinstance(item.get("pov_subject_id"), str):
                visual["pov_subject_id"] = item["pov_subject_id"].strip()
            shot.visual_directive = visual
            perspective = str(item.get("perspective") or "").strip()
            if perspective:
                shot.perspective = perspective
            narration_en = str(item.get("narration_en") or "").strip()
            if narration_en:
                shot.narration_en = narration_en
            if isinstance(item.get("i2v_direction_en"), dict):
                shot.i2v_direction_en = {
                    str(key): str(value).strip()
                    for key, value in item["i2v_direction_en"].items()
                    if str(key).strip() and str(value).strip()
                }
                # One geometry contract must drive both the storyboard first
                # frame and H3 motion. Previously these fields were retained
                # only for I2V while storyboard hydration fell back to a fixed
                # wide/medium/close cycle, so the two stages could disagree.
                composition = str(shot.i2v_direction_en.get("composition") or "").strip()
                camera = str(shot.i2v_direction_en.get("camera") or "").strip()
                if composition:
                    shot.composition = composition
                if camera:
                    shot.camera = camera
            if isinstance(item.get("sound_cue_en"), dict):
                shot.sound_cue_en = dict(item["sound_cue_en"])
            if isinstance(item.get("transition_to_next"), dict):
                shot.transition_to_next = dict(item["transition_to_next"])
            for dialogue_item in item.get("dialogues", []):
                if not isinstance(dialogue_item, dict):
                    continue
                try:
                    index = int(dialogue_item.get("index", -1))
                except (TypeError, ValueError):
                    continue
                if index < 0 or index >= len(shot.dialogues):
                    continue
                dialogue = shot.dialogues[index]
                for field in ("text_en", "text_zh", "spoken_language", "intent"):
                    value = str(dialogue_item.get(field) or "").strip()
                    if value:
                        setattr(dialogue, field, value)
                tags = dialogue_item.get("performance_tags")
                if isinstance(tags, list):
                    clean_tags = [
                        str(value).strip() for value in tags if str(value).strip()
                    ]
                    if clean_tags:
                        dialogue.performance_tags = clean_tags
                performance_update = dialogue_item.get("performance")
                if isinstance(performance_update, dict):
                    merged_performance = dict(
                        dialogue.performance
                        if isinstance(dialogue.performance, dict)
                        else {}
                    )
                    for key, value in performance_update.items():
                        if isinstance(value, list):
                            clean_value = [
                                str(item).strip()
                                for item in value
                                if str(item).strip()
                            ]
                            if clean_value:
                                merged_performance[str(key)] = clean_value
                        elif str(value or "").strip():
                            merged_performance[str(key)] = value
                    if merged_performance:
                        dialogue.performance = merged_performance
        subject_voices: dict[str, tuple[str, str]] = {}
        for subject in plan.subjects:
            profile = subject.voice_profile if isinstance(subject.voice_profile, dict) else {}
            voice_en = "; ".join(
                str(profile.get(field) or "").strip()
                for field in ("casting_en", "sound_en", "delivery_en", "range_en")
                if str(profile.get(field) or "").strip()
            )
            voice_zh = str(profile.get("voice_zh") or voice_en).strip()
            for identity in (subject.id, subject.name):
                key = str(identity or "").strip().casefold()
                if key:
                    subject_voices[key] = (voice_zh, voice_en)
        for shot in plan.shots:
            for dialogue in shot.dialogues:
                voice_pair = subject_voices.get(str(dialogue.speaker or "").strip().casefold())
                if voice_pair is None:
                    continue
                dialogue.voice, dialogue.voice_en = voice_pair
        stabilize_dialogue_coverage_geometry(plan)
        ProductionEnrichmentMixin._synchronize_enriched_coverage(plan)
        # Resolve declared identities after enrichment. Composition prose can
        # describe characters who remain off-screen throughout this shot.
        _repair_visible_interlocutor_subjects(plan.subjects, plan.shots)
        if plan.shots:
            plan.shots[-1].transition_to_next = {}

    @staticmethod
    def _synchronize_enriched_coverage(plan: StoryPlan) -> None:
        """Project authored geometry without classifying shot intent from prose."""
        for shot in plan.shots:
            composition = str((shot.i2v_direction_en or {}).get("composition") or shot.composition or "").strip()
            if not composition:
                continue
            visual = dict(shot.visual_directive or {})
            visual["composition"] = composition
            shot.visual_directive = visual
