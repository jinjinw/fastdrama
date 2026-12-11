"""Planner provider entry points, payload configuration, usage, and binding validation."""
from __future__ import annotations

import json
import math
import re
import threading

from pathlib import Path
from shortdrama_pipeline.core.io_utils import ensure_dir
from shortdrama_pipeline.core.models import (
    StoryPlan,
    is_nonverbal_insert_shot,
    spoken_dialogue_text,
)
from shortdrama_pipeline.core.usage import (
    api_usage_from_response,
    append_run_usage_calls,
    write_run_usage,
)
from shortdrama_pipeline.planning.context import (
    apply_planning_context_to_plan,
    recalculate_planned_shot_durations,
)
from shortdrama_pipeline.planning.planner import (
    PLANNER_SYSTEM_PROMPT,
    build_single_pass_planner_prompt,
    parse_json_object,
    parse_plan_json,
    validate_cover_title_contract,
    validate_subject_casting_fields,
)
from shortdrama_pipeline.production.asset_policy import dialogue_subject_coverage_issues
from shortdrama_pipeline.providers.base import PlannerProvider
from shortdrama_pipeline.providers.llm_protocols import llm_api_style
from typing import Any
from .canvas import CanvasCompilerMixin
from .cover import CoverTitleMixin
from .dialogue_direction import DialogueDirectionMixin
from .dialogue_review import DialogueReviewMixin
from .media import (
    _image_path_to_data_url,
    _is_usable_reference_image_path,
    _normalized_dialogue_identity,
)
from .planning_support import (
    _planner_model_supports_sampling_controls,
    _planner_reasoning_effort_for_model,
)
from .production import ProductionEnrichmentMixin
from .screenplay import ScreenplayMixin
from .transport import CompatibleAPIClient, _configured_endpoint, _extract_text, _response_summary


class CompatibleResponsesPlannerProvider(
    ScreenplayMixin,
    CanvasCompilerMixin,
    DialogueDirectionMixin,
    DialogueReviewMixin,
    CoverTitleMixin,
    ProductionEnrichmentMixin,
    PlannerProvider,
):
    provider_name = "openai_compatible_planner"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.endpoint = _configured_endpoint(config, "planning")
        self.model = str(config.get("model", "openai/openai/gpt-6.1-sol"))
        self.max_tokens = int(config.get("max_tokens", 16000))
        self.base_shot_count = int(config.get("base_shot_count", min(int(config.get("shot_count", 6)), 22)))
        self.max_tokens_cap = int(config.get("max_tokens_cap", max(self.max_tokens, 120000)))
        self.temperature = config.get("temperature")
        self.top_p = config.get("top_p")
        self.reasoning_effort = str(config.get("reasoning_effort") or "").strip()
        self.api_style = llm_api_style(config.get("api_style") or config.get("request_format"), self.endpoint)
        self.request_format = "messages" if self.api_style == "anthropic" else self.api_style
        self.stream = bool(config.get("stream", False))
        self.response_format_json = bool(config.get("response_format_json", False))
        self.response_format_json_schema = self.api_style != "anthropic" and bool(
            config.get("response_format_json_schema", self.response_format_json)
        )
        self.client = CompatibleAPIClient(config)
        self.last_api_usage: dict[str, Any] | None = None
        self.last_api_usage_calls: list[dict[str, Any]] = []
        self._usage_lock = threading.Lock()

    def create_plan(self, request: str, options: dict[str, Any] | None = None) -> StoryPlan:
        options = options or {}
        self.last_api_usage = None
        self.last_api_usage_calls = []
        if bool(options.get("incremental_canvas_planning", False)):
            draft = self._create_canvas_draft(request, options)
            callback = options.get("_canvas_draft_callback")
            if callable(callback):
                callback(draft)
            return draft
        return self._create_plan_single(request, options)

    def prepare_plan_for_production(
        self,
        plan: StoryPlan,
        options: dict[str, Any] | None = None,
    ) -> StoryPlan:
        """Lazily add model-specific fields after the editable plan is approved."""
        return self._enrich_canvas_draft(plan, options or {})

    def analyze_reference_voice_casting(
        self,
        image_path: Path,
        *,
        subject_name: str = "",
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Describe broad audible casting implied by a user reference image.

        This does not claim the person's gender identity.  It only selects a
        voice presentation and approximate audible age that will not visibly
        contradict the supplied character reference.
        """
        if not _is_usable_reference_image_path(image_path):
            raise ValueError(f"reference image is unavailable: {image_path}")
        options = options or {}
        model = str(
            options.get("reference_voice_casting_model")
            or options.get("canvas_compiler_model")
            or self.config.get("canvas_compiler_model")
            or self.model
        ).strip()
        prompt = (
            "This is a fictional screen-casting task. Inspect the attached character reference only for "
            "broad casting compatibility. Do not identify the person and do not claim their gender identity. "
            "Classify the character's visible styling/presentation as masculine, feminine, or androgynous, "
            "then choose the matching broad apparent age band. This label controls only a fictional voice actor. "
            "Return JSON only with exactly these fields: "
            '{"presentation":"masculine|feminine|androgynous|unknown",'
            '"age":"child|teenage|young-adult|adult|middle-aged|older-adult|unknown",'
            '"confidence":0.0,"reason":"one short visual reason"}. '
            "Use unknown only when the character is absent, too small, or obscured; do not infer identity."
        )
        if subject_name:
            prompt += f" The target character label is {subject_name!r}."
        request_format = str(options.get("request_format") or self.request_format).strip().lower()
        image_url = _image_path_to_data_url(image_path)
        if request_format == "messages":
            payload: dict[str, Any] = {
                "model": model,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }],
                "max_tokens": 300,
            }
        else:
            payload = {
                "model": model,
                "input": [{
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_image", "image_url": image_url},
                    ],
                }],
                "max_output_tokens": 300,
                "reasoning": {"effort": "low"},
            }
        data = self.client.post_json(self.endpoint, payload)
        result = parse_json_object(_extract_text(data))
        presentation = str(
            result.get("presentation") or result.get("gender") or "unknown"
        ).strip().lower()
        gender = {
            "masculine": "male",
            "feminine": "female",
            "androgynous": "gender-neutral",
            "male": "male",
            "female": "female",
            "gender-neutral": "gender-neutral",
            "unknown": "unknown",
        }.get(presentation, "unknown")
        age = str(result.get("age") or "unknown").strip().lower()
        if gender not in {"male", "female", "gender-neutral", "unknown"}:
            gender = "unknown"
        if age not in {
            "child", "teenage", "young-adult", "adult",
            "middle-aged", "older-adult", "unknown",
        }:
            age = "unknown"
        try:
            confidence = max(0.0, min(1.0, float(result.get("confidence") or 0.0)))
        except (TypeError, ValueError):
            confidence = 0.0
        usage_options = {**options, "_model_override": model}
        self._record_api_usage(data, "planner_reference_voice_casting", usage_options)
        return {
            "gender": gender,
            "age": age,
            "confidence": confidence,
            "reason": str(result.get("reason") or "").strip()[:240],
            "model": model,
        }

    def _create_plan_single(self, request: str, options: dict[str, Any]) -> StoryPlan:
        shot_count = int(options.get("shot_count", 6))
        planning_context = options.get("planning_context") if isinstance(options.get("planning_context"), dict) else {}
        native_dialogue = bool(
            options.get("veo_native_dialogue")
            or options.get("native_dialogue")
            or planning_context.get("i2v_native_dialogue")
        )
        base_prompt = build_single_pass_planner_prompt(
            request,
            shot_count,
            target_aspect_ratio=self._target_aspect_ratio(options),
            native_dialogue=native_dialogue,
        )
        messages = [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": base_prompt
                + "\n\n"
                + self._native_dialogue_planning_instruction(options),
            },
        ]
        formats = self._planner_formats()
        last_error: Exception | None = None
        for request_format in formats:
            self._raise_if_cancelled(options)
            payload = self._planner_payload(messages, options, request_format)
            try:
                data = self.client.post_json(self.endpoint, payload)
                self._record_api_usage(data, "planner", options)
            except Exception as error:
                if getattr(error, "_shortdrama_control", False):
                    raise
                last_error = error
                print(f"[planner] Compatible API planner request failed for format={request_format}: {error}", flush=True)
                continue
            try:
                text = _extract_text(data).strip()
            except ValueError as error:
                last_error = error
                print(f"[planner] {error}", flush=True)
                continue
            if not text:
                last_error = ValueError(
                    "Compatible API planner returned empty text "
                    f"for format={request_format}; response={_response_summary(data)}"
                )
                print(f"[planner] {last_error}", flush=True)
                continue
            try:
                plan = parse_plan_json(text, dialogue_driven=native_dialogue)
                apply_planning_context_to_plan(plan, options)
                plan.validate()
                validate_subject_casting_fields(plan)
                validate_cover_title_contract(plan)
                if native_dialogue:
                    self._direct_dialogue_story(plan, request, options)
                    recalculate_planned_shot_durations(plan, options)
                    plan.validate()
                self._validate_request_fidelity(plan, request, options)
                self._validate_native_dialogue_coverage(plan, options)
                if native_dialogue:
                    self._validate_dialogue_story_quality(plan, request, options)
                self._polish_cover_title(plan, options)
                return plan
            except (json.JSONDecodeError, ValueError) as error:
                last_error = ValueError(
                    "Compatible API planner did not return a valid JSON plan "
                    f"for format={request_format}; error={error}; first_text={text[:500]!r}"
                )
                print(f"[planner] {last_error}", flush=True)
                continue
        if last_error:
            raise last_error
        raise RuntimeError("Compatible API planner failed without an error")

    def _validate_native_dialogue_coverage(
        self,
        plan: StoryPlan,
        options: dict[str, Any] | None,
    ) -> None:
        options = options or {}
        context = (
            options.get("planning_context")
            if isinstance(options.get("planning_context"), dict)
            else {}
        )
        required = bool(
            options.get("require_spoken_line_every_shot")
            or context.get("i2v_require_spoken_line_every_shot")
        )
        if not required:
            return
        max_spoken_lines = max(
            0,
            int(
                options.get("max_spoken_lines_per_shot")
                or context.get("i2v_max_spoken_lines_per_shot")
                or 0
            ),
        )
        voiceover_language = str(plan.voiceover_language or "zh").strip().lower()
        max_spoken_units = max(
            1,
            int(
                context.get(
                    "i2v_max_english_words_per_shot"
                    if voiceover_language == "en"
                    else "i2v_max_chinese_chars_per_shot"
                )
                or 10_000
            ),
        )
        spoken_unit_label = "English words" if voiceover_language == "en" else "Chinese characters"
        try:
            spoken_unit_tolerance = float(
                options.get("spoken_unit_validation_tolerance_ratio")
                or context.get("i2v_spoken_unit_validation_tolerance_ratio")
                or 1.25
            )
        except (TypeError, ValueError):
            spoken_unit_tolerance = 1.25
        spoken_unit_tolerance = max(1.0, min(1.5, spoken_unit_tolerance))
        absolute_max_spoken_units = max(
            max_spoken_units,
            int(max_spoken_units * spoken_unit_tolerance + 0.999999),
        )
        max_duration_seconds = float(context.get("i2v_max_duration_seconds") or 0.0)
        missing: list[str] = []
        for issue in dialogue_subject_coverage_issues(plan):
            missing.append(
                f"{issue['shot_id']}.{issue['speaker']}: {issue['code']}"
            )
        speaker_voices: dict[str, str] = {}
        for shot in plan.shots:
            spoken = [line for line in shot.dialogues if str(line.text or "").strip()]
            if not spoken:
                if not is_nonverbal_insert_shot(shot):
                    missing.append(f"{shot.id}.dialogues")
                continue
            if max_spoken_lines and len(spoken) > max_spoken_lines:
                missing.append(
                    f"{shot.id}.dialogues has more than "
                    f"{max_spoken_lines} spoken lines"
                )
            localized_text = " ".join(
                spoken_dialogue_text(line, voiceover_language)
                for line in spoken
            )
            spoken_units = (
                len(re.findall(r"\b[\w']+\b", localized_text))
                if voiceover_language == "en"
                else len(re.findall(r"[\u3400-\u9fff]", localized_text))
            )
            if spoken_units > absolute_max_spoken_units:
                missing.append(
                    f"{shot.id}.dialogues has {spoken_units} {spoken_unit_label}; "
                    f"maximum is {absolute_max_spoken_units}"
                )
            elif spoken_units > max_spoken_units and max_duration_seconds > 0:
                # The planning budget is a conservative naturalness target, not
                # a reason to delete dialogue that still fits a brisk delivery.
                # Preserve the authored line and spend the user's allowed shot
                # duration before asking the planner to shorten any content.
                shot.duration_seconds = max(
                    float(shot.duration_seconds or 0.0),
                    max_duration_seconds,
                )
            for index, line in enumerate(spoken, start=1):
                if str(line.delivery or "").strip().lower() not in {"dialogue", "monologue"}:
                    missing.append(f"{shot.id}.dialogues[{index}].delivery")
                if not str(line.speaker or "").strip():
                    missing.append(f"{shot.id}.dialogues[{index}].speaker")
                speaker_key = _normalized_dialogue_identity(line.speaker)
                voice = str(line.voice or "").strip()
                if speaker_key and voice:
                    previous_voice = speaker_voices.setdefault(speaker_key, voice)
                    if previous_voice != voice:
                        missing.append(
                            f"{shot.id}.dialogues[{index}].voice changes {line.speaker}'s voice"
                        )
        if missing:
            preview = ", ".join(missing[:12])
            suffix = "" if len(missing) <= 12 else f", ... +{len(missing) - 12}"
            raise ValueError(
                "Native-dialogue I2V requires a voiced dialogue or monologue in every shot: "
                f"{preview}{suffix}"
            )

    def _validate_compiled_dialogue_bindings(
        self,
        plan: StoryPlan,
        options: dict[str, Any] | None,
    ) -> None:
        """Validate only production fields added by the canvas compiler."""
        options = options or {}
        context = (
            options.get("planning_context")
            if isinstance(options.get("planning_context"), dict)
            else {}
        )
        required = bool(
            options.get("require_spoken_line_every_shot")
            or context.get("i2v_require_spoken_line_every_shot")
        )
        if not required:
            return
        issues = [
            f"{issue['shot_id']}.{issue['speaker']}: {issue['code']}"
            for issue in dialogue_subject_coverage_issues(plan)
        ]
        speaker_voices: dict[str, str] = {}
        for shot in plan.shots:
            spoken = [line for line in shot.dialogues if str(line.text or "").strip()]
            if not spoken:
                if not is_nonverbal_insert_shot(shot):
                    issues.append(f"{shot.id}.frame_type must mark a nonverbal insert")
                continue
            for index, line in enumerate(spoken, start=1):
                if str(line.delivery or "").strip().lower() not in {
                    "dialogue", "monologue"
                }:
                    issues.append(f"{shot.id}.dialogues[{index}].delivery")
                speaker_key = _normalized_dialogue_identity(line.speaker)
                voice = str(line.voice or "").strip()
                if speaker_key and voice:
                    previous_voice = speaker_voices.setdefault(speaker_key, voice)
                    if previous_voice != voice:
                        issues.append(
                            f"{shot.id}.dialogues[{index}].voice changes "
                            f"{line.speaker}'s voice"
                        )
        if issues:
            preview = ", ".join(issues[:12])
            suffix = "" if len(issues) <= 12 else f", ... +{len(issues) - 12}"
            raise ValueError(
                f"Compiled dialogue binding contract failed: {preview}{suffix}"
            )

    def _raise_if_cancelled(self, options: dict[str, Any] | None) -> None:
        cancel_check = (options or {}).get("_cancel_check")
        if callable(cancel_check):
            try:
                cancel_check()
            except Exception as error:
                setattr(error, "_shortdrama_control", True)
                raise

    def _record_api_usage(self, data: dict[str, Any], stage: str, options: dict[str, Any] | None = None) -> None:
        usage_model = str((options or {}).get("_model_override") or self.model).strip()
        usage = api_usage_from_response(
            data,
            stage=stage,
            provider=self.provider_name,
            model=usage_model,
        )
        if usage:
            usage_lock = getattr(self, "_usage_lock", None)
            if usage_lock is None:
                usage_lock = threading.Lock()
                self._usage_lock = usage_lock
            with usage_lock:
                self.last_api_usage = usage
                self.last_api_usage_calls.append(usage)
                # Production enrichment is deliberately concurrent with asset
                # generation and semantic image QA.  Writing usage.json here
                # puts every completed LLM request behind the process-wide
                # Lustre usage lock, so an already-finished canvas batch can
                # remain unpublished for minutes while image workers append
                # their own telemetry.  The pipeline sets this flag for the
                # enrichment phase and flushes the accumulated calls once,
                # after all batches have released their DAG dependants.
                if not bool((options or {}).get("_defer_usage_write")):
                    self._write_partial_usage(options)

    def _write_partial_usage(self, options: dict[str, Any] | None) -> None:
        if not self.last_api_usage_calls:
            return
        run_dir_value = (options or {}).get("_run_dir")
        if not run_dir_value:
            return
        try:
            run_dir = Path(str(run_dir_value)).resolve()
            ensure_dir(run_dir)
            usage_config = (options or {}).get("_usage_config")
            config = usage_config if isinstance(usage_config, dict) else self.config
            if bool((options or {}).get("_append_usage")):
                append_run_usage_calls(run_dir, self.last_api_usage_calls[-1:], config)
            else:
                write_run_usage(run_dir, self.last_api_usage_calls, config)
        except Exception as error:
            print(f"[usage] failed to write partial planner usage: {error}", flush=True)

    def _target_aspect_ratio(self, options: dict[str, Any] | None) -> str:
        options = options or {}
        context = options.get("planning_context") if isinstance(options.get("planning_context"), dict) else {}
        value = options.get("target_aspect_ratio") or context.get("target_aspect_ratio") or "16:9"
        return str(value or "16:9").strip() or "16:9"

    def _default_output_language(self, options: dict[str, Any] | None) -> str:
        options = options or {}
        context = options.get("planning_context") if isinstance(options.get("planning_context"), dict) else {}
        value = (
            options.get("default_output_language")
            or options.get("default_language")
            or context.get("default_output_language")
            or "zh"
        )
        return "en" if str(value).strip().lower() == "en" else "zh"

    def _native_dialogue_planning_instruction(self, options: dict[str, Any] | None) -> str:
        options = options or {}
        context = options.get("planning_context") if isinstance(options.get("planning_context"), dict) else {}
        enabled = bool(
            options.get("veo_native_dialogue")
            or options.get("native_dialogue")
            or context.get("i2v_native_dialogue")
        )
        if not enabled:
            return ""
        max_spoken_lines = max(
            0,
            int(
                options.get("max_spoken_lines_per_shot")
                or context.get("i2v_max_spoken_lines_per_shot")
                or 0
            ),
        )
        line_limit = f"若显式配置台词条数上限则最多 {max_spoken_lines} 条；" if max_spoken_lines else ""
        output_language = self._default_output_language(options)
        max_spoken_units = max(
            1,
            int(
                context.get(
                    "i2v_max_english_words_per_shot"
                    if output_language == "en"
                    else "i2v_max_chinese_chars_per_shot"
                )
                or (44 if output_language == "en" else 60)
            ),
        )
        spoken_budget = (
            f"整镜所有 text_en 合计最多 {max_spoken_units} 个英文单词"
            if output_language == "en"
            else f"整镜所有 text 合计最多 {max_spoken_units} 个中文汉字"
        )
        if bool(options.get("compact_native_dialogue_contract", True)):
            return f"""
I2V 原生对白模式：
- dialogue_strategy.mode 固定为 dialogue_driven；正文 narration/narration_en 留空，剧情只由可见动作和 dialogues 推进。
- 先写一条能被普通观众复述的 story_spine，再按 setup、pressure、choice、failure、counter、payoff 形成递增事件；每镜只承担一个动作或新事实，下一镜直接承接上一镜结果。
- intro 用 2-4 句自然口语交代主角、眼前目标、可见事故和失败代价，只隐藏事故原因；正文从事故余波或明确闪回自然进入。
- 每个 shot 是不超过15秒的 H3 单镜头连续拍摄，最多一个说话人，换人接话另起 shot；听者可同框闭嘴反应，保持站位、动作结果与道具归属连续。禁止段内切镜、正反打和突然重构图，允许平滑运镜。{line_limit}{spoken_budget}，按自然语速与反应余量分段，不删字或加速硬塞。允许无对白反应片段；有人交流用 dialogue，没有对象才用主角 monologue。
- 台词像真人当场说话：问题必须得到回应或回避，警告必须改变选择，揭露必须造成可见反应；禁止履历播报、策划摘要、孤立金句和同义复述。
- 新人物、规则、数字或物件要在观众需要理解前，通过有知识差的追问、争执、交易或眼前后果说明；禁止熟人互相朗读共同背景。
- 先按 2-5 镜设计一条完整交谈链，再拆成 shots：刺激 -> 回应或回避 -> 追问或加码 -> 决定或后果。清晰度由整条交谈链承担，不要求每句都像摘要一样自带全部背景。
- 中文对白按人物当下的意思说完整，长短自然交错，不固定每句字数，也不为凑回合硬拆解释。人物可以商量、犹豫和消化情绪；整轮交流应带来回应或结果，不要求每句话都新增事实。
- 先为主要角色确定不同的 verbal engine，也就是其惯用的逼问、回避、交换、拆穿或决策策略。角色靠策略和措辞被认出，不靠每句重复同一种情绪，也不靠改变年龄、性别、音高、音色纹理或口音。
- 任何能原样粘进进度邮件、审计报告或新闻摘要的台词都要重写。账目、规则和结论按“异常 -> 追问 -> 只回答被问到的部分 -> 改变选择”展开，禁止一句同时汇报状态、数字、期限和结论。
- 允许停顿、改口、打断、短反应和不完整句；角色先服务自己的当下目的，再让观众顺带听懂事实。信息型配角说出一个关键事实后，必须有人产生质疑、误解、拒绝或行动，不能继续播报下一条资料。
- 每条 dialogue 只输出 speaker、text、text_en、delivery、intent、performance_tags。performance_tags 用两个英文短标签表达起始与落点情绪；稳定音色来自 subject.voice_profile，不在每句重复 voice。
- subject.voice_profile 只锁定声纹、音域、咬字和辨识度，并明确可覆盖的情绪反差；不要把 calm、restrained、even rhythm、level endings 或 low energy 写成所有台词的永久限制。
- art_style 只描述画面媒介、材质、色彩和光线，不得混入 acting、delivery、pace 或声音情绪。
- 每镜只输出 description、composition、camera、dialogues、sound_cue_en、transition_to_next、duration_seconds 和 frame_type。不要重复输出 image_prompt、video_prompt、visual_directive、i2v_direction_en、editorial_beat、music_cue 或 montage_beats；这些生产字段由后端结合相邻镜头生成。
- sound_cue_en 只写一条环境底噪和至多两个与可见动作同步的物理声音；声音不得写进台词。transition_to_next 只写 type 和 reason。
- 全片至少包含一个建立全景和一个反应或证据特写；这些不露脸的构图用于无对白镜头。正文说话人说话时必须露脸，若原动作包含入场或显现，则先入画再开口，不提前出现在首帧，也不使用画外独白。
- 手机、屏幕、广播、扬声器、纯文字 UI、系统提示和无实体声音只能是 prop 或场景信息，不能成为 subject 或原生对白 speaker。屏幕只静态呈现关键证据，由可见人物追问、复述必要结论或据此行动；允许短暂无对白证据镜，不要强迫设备开口。
- 电话和远程通话必须按真实说话人交叉切镜：谁说话就显示谁本人所在空间并把该人物放入本镜 subjects，听者的反应放到相邻镜。禁止让手机本体说话、让不可见远端声音占据整镜，或把远端音色/口型转移给近端人物。
- 需要持续说话的 AI 必须具身化成有固定脸、身体和动作的虚拟人、全息助手或机器人，使用 physical_nonhuman 并在说话镜头清晰出镜；不具身的 AI 必须保持为静默界面。
- 纯台词顺序朗读时，陌生观众必须能说清主角是谁、想完成什么、谁在阻止、每次决定为何发生以及结局改变了什么。
""".strip()
        shot_turn_strategy = (
            "一个 shot 是一次不超过15秒的 H3 单镜头连续拍摄，最多一个说话人；"
            "换人接话另起 shot，听者可同框闭嘴表演，禁止内部切镜和正反打，允许平滑运镜。"
            + line_limit + "同一人可连续说多句完整口语，保持同场站位，时间不够再拆分；不重复开场动作，不增加填充台词。"
        )
        if bool(context.get("i2v_dialogue_audio_override")):
            audio_strategy = (
                "最终视频使用 ElevenLabs 按稳定角色音色重新合成 dialogues，"
                "并替换 I2V 模型原生语音"
            )
        elif bool(context.get("i2v_dialogue_audio_reference")):
            if str(context.get("i2v_dialogue_audio_reference_mode") or "").strip() in {
                "character_voice",
                "voice",
                "voice_sample",
            }:
                audio_strategy = (
                    "ElevenLabs 只为每个角色生成一次固定音色样本；样本不包含本镜台词，"
                    "I2V 模型必须按 dialogues 逐字生成对白并保留原生同步音轨"
                )
            else:
                audio_strategy = (
                    "ElevenLabs dialogues 只作为 I2V 模型的参考音频，"
                    "最终视频保留 I2V 模型生成的原生同步音轨"
                )
        else:
            audio_strategy = "最终视频保留 I2V 模型生成的原生同步音轨"
        return f"""
I2V 原生对白模式：
- {audio_strategy}；剧情信息必须通过现场动作、人物反应和 dialogues 推进。
- 只有 intro 可以使用画外旁白。所有正文 shot.narration 和 shot.narration_en 必须是空字符串；正文不得出现逐镜解说、事后复盘或“旁白先解释、角色再重复”的双重表达。场景转换必须由角色现场说出的时间/地点锚点、通话双方的交叉切镜、到达动作或主角 monologue 承担。
- 正文可朗读内容只能来自 dialogues：有对话对象时使用 dialogue，没有自然对象时才使用主角第一人称 monologue。monologue 是角色此刻正在想或说的一句现场话，不是第三方旁白，也不能连续使用三镜。
- 不要把原始散文逐段塞进 narration。先把说明性文字改编成“谁在什么现场想得到什么、对方如何阻止、人物当场说什么、动作造成什么结果”的短剧场景；保留原文事实和因果，但允许把叙述改成自然问答、争执、报价、电话、会议和自言自语。
- outline 必须输出 dialogue_strategy：列出稳定角色声线、各幕由哪些现场关系承载信息、没有自然对话时由谁承担第一人称短自白，以及台词如何从铺垫、试探、冲突、决定推进到反转。scene_beats 不能只写主题摘要；每段连续场景都要写清 entry_pressure、turn_sequence、exit_decision 和 next_scene_consequence，让后续分镜知道第一句接什么、最后一句把剧情推到哪里。
- dialogue_strategy 还必须先设计 dramatic_engine 和 reveal_ladder。dramatic_engine 写清主角坚信但可能错误的判断、阻碍者真正想保住的利益、暂时隐藏的事实、观众持续追看的核心问题，以及结尾如何回收一句话/物件/选择。reveal_ladder 按顺序规定每次只揭露哪一层、观众在该点应当知道什么和仍不知道什么；冷开场或闪回只展示异常结果，不得提前说破后续核心反转的原因。
- dialogue_strategy 还必须设计 opening_contract，把 intro 与正文开头当成同一个连续段落。intro 只展示一个异常结果或最尖锐的瞬间，不解释完整原因。opening_contract.body_entry_mode 必须在 aftermath 与 explicit_rewind 中选择：只有观众凭 intro 已能理解人物、目标、关键物和代价的简单故事才用 aftermath，从结果后的新动作或余波开始；涉及公司/项目、技术或制度、融资/合同、多个时间点等背景知识的故事必须用 explicit_rewind。explicit_rewind 的时间桥由 intro.narration 最后一句自然说出，例如“要知道为什么，得回到十个月前”；shot_001 的角色不再口播“十个月前”，而是直接从当时正在发生的动作、失败、期限或争执开口。随后用 6-10 镜按“人物与日常 -> 具体目标 -> 关键物的普通解释 -> 期限/代价 -> 诱人捷径 -> 被忽视的警告”逐步建立背景，再按时间线抵达片头事件。两种模式都禁止机械重播 intro 的同一句台词或完整动作；后文抵达片头事件时只展示此前没看到的选择、责任和后果。
- native-dialogue 的 intro 不是一句神秘金句。它要让第一次刷到视频的观众在进入 shot_001 前，听懂主角姓名或身份、他刚押上的具体东西、这次公开行动原本要证明什么、眼前出了什么可见事故；用 2-4 个自然口语句完成，允许稍长，但只隐藏事故原因和责任。禁止只说“我抓住未来/门开了/屏幕红了”而不解释“我是谁、什么东西、为什么重要”。opening_contract.audience_knows_after_intro 必须列出这些已知事实。
- shot_001 是故事的第一场，不是会议纪要的第二页。默认只安排两个主要说话者；第一轮台词必须自然包含当前地点/活动、刚发生的事故、主角与对方的关系或资金责任、眼前可能失去什么，以及一个必须当场回答的问题。不要连续写三句只有熟悉原稿才懂的追责短句；一条台词可以有两个紧密相关的口语句子，把事实和压力说完整。若 intro 没有交代某个名词、数字或人物，shot_001 第一次使用时必须立即解释。
- 上述信息由 intro 与 shot_001 在配置允许的台词轮数内共同承担，不准塞进第一句形成履历播报。intro 已明确交代的姓名、金额、数量和公开目标，shot_001 只回钩当前冲突真正需要的 1-2 项，不逐项复述。最多两句时，第一句用现场余波、受影响的关系和明确问题建立压力；第二句必须同时给出此前依据或误判，并落到补救、拒绝或下一行动。需要继续拆穿漏洞时移到 shot_002，并直接回应 shot_001 的结尾。
- dialogue_strategy 必须先写 story_spine 和 5-8 个 escalation_ladder 事件，再把每个事件落实为一个连续 scene_flow，最后才拆 shots。story_spine 要用普通人能复述的因果链写清“主角原本怎样 -> 什么打破日常 -> 眼前必须完成什么 -> 第一个办法为何看似可行 -> 隐患是什么 -> 哪个选择让事情不可回头 -> 失败如何发生 -> 主角怎样补救 -> 最终得到或失去什么”。scene_flow 不是说明章节：每场的 plain_scene_logline 必须是“谁采取什么行动，却造成什么新结果”，并对应一个 escalation_step；不能连续两场只回答同一个问题，也不能按原稿段落或知识点机械分页。
- 写 story_spine 前先执行 dramatic_compression：先选定唯一 central_mechanism，再写 trigger、tempting_shortcut、ignored_warning、failure、direct_consequence 五个 causal_roles，确保故事始终围绕同一个核心困境。随后必须把主线展开为 5-8 个 escalation_ladder 事件，而不是把五个事实反复讨论到片尾。每个事件必须由上一事件的决定或可见后果触发，并完整包含“人物采取具体行动 -> 行动遭遇阻碍/反转 -> 立刻出现可见结果 -> 目标、资源、关系、期限或退路发生变化 -> 产生下一个问题”。另选 1-3 个 character_context_facts 说明人物为什么急和关系为何受损。character_action 不能写“继续讨论、再次解释、继续调查”；同一个文件、规则或技术结论最多承担一个主要场景，后续再出现时必须已经变成处罚、损失、反击、交易、关系破裂或补救行动。允许同一核心机制产生多种递增后果，但禁止引入无关的第二谜题或万能解法。草拟后必须逐项做反事实检查：如果移除 central_mechanism，该事件的主要阻碍或结果仍会独立发生，它就是第二主线，必须删除或改写成 central_mechanism 的直接后果；例如核心是场地供电，就不能中途改用模型质量、数据缺陷或另一项技术失败制造高潮。结局只能回收 direct_consequence 与人物认知变化，不得靠此前未铺垫的替代方案、另一个产品或旁支成功抢走主线结局。
- 每个 scene_flow 开头必须可朗读地锚定必要的时间、地点、在场人物关系和眼前目标，结尾必须产生 decision、visible_consequence 与 next_scene_bridge。冷开场后若进入闪回，第一句必须明确说出时间变化，并立即说明当时的主角是谁、拥有什么、正想完成什么；跨越数月/数年、换城市/公司/项目也一样，不能只靠画面猜。
- scene_beats 必须是权力变化，不是内容目录：补充 protagonist_want、opponent_want、hidden_information、tactic_shifts、leverage_change 和 button。双方目标不能完全相同；turn_sequence 至少出现一次策略变化，例如试探失败后交换条件、回避被证据截断、威胁被反将、恳求变成最后通牒。button 是最后一个动作或短句，必须改变选择、关系或观众预期，不能总结本场主题。
- 每个 shot 的 dialogues 必须至少包含 1 条可朗读台词，不能是空数组。有人现场交流时 delivery=dialogue；没有自然对话对象的空镜、物件特写、纯动作或转场镜头，必须由当前主角用 delivery=monologue 说一句与当下动作紧密相关的第一人称短自白。
- 不要把“每镜至少一句”误写成许多彼此独立的说明句。先按 2-5 个连续镜头组织一个 dialogue thread：上一句提出问题、施压、误解或选择，下一句必须直接回应、躲闪、反驳、加码或用动作结果打断它，再抛出新的压力。相邻镜头的第一句不能无视上一镜，跨场景时新场景必须由上一场的决定、电话、到达、证据或后果触发。
- {shot_turn_strategy}。
- 严格遵守模型可朗读预算：{spoken_budget}，这是同一镜所有角色台词的总量，不是每句的额度。先保留因果、问题、回应和决定，再删履历复述、同义解释和重复数字；绝不能把超额台词交给渲染端加速、截断或跳过。
- 将同场完整交锋组织成不超过15秒的 H3 片段；A -> B -> A 可在同段内完成，用有动机的多镜头展示说话与反应，而非逐人拆成独立生成。换机位不重演开场动作、不交换世界站位或道具归属。不要压成口号，也不要连续自我解释。
- 全片必须同时包含建立全景和反应/证据特写。首个连续场景的前 1-4 镜中至少一镜无台词动作镜的 visual_directive.shot_size 明确写 establishing wide shot/建立全景，用于交代人物、地点和眼前活动；有 dialogue 的镜头禁止兼任建立全景，必须从稳定中景或中近景开始，避免 H3 在说话时自行推镜。后续再用近景推进对白，不能让整片只有近景和中景。
- 先建立 audience knowledge chain，再写漂亮台词。每镜 dialogue_continuity 必须记录观众开镜前已经知道什么、本镜只增加哪个必要事实、这个事实为什么立刻影响人物选择，以及镜尾观众能够用普通话复述出的新状态。不能依赖原始脚本、标题、narration 或专业常识替观众补课。
- 同时执行逐镜 local comprehension audit：把本镜所有 dialogue.text_en 单独复制到一张空白纸上，遮住画面、标题、原始 request 和前后镜。第一次看到故事的人只读这张纸，应能回答“眼下出了什么具体情况、人物采取了什么态度或行动、这一镜结束后什么变了”。这里要求当下局势自足，不要求每镜重新介绍姓名、职位、公司和完整历史；熟人绝不能互相朗读双方早已知道的履历。it/this/that/they 等代词只要在本镜问答中有自然先行词即可。若两句预算仍讲不清，就缩小本镜只承载的事件范围，把下一事实移到新镜头，而不是把背景压成角色说明书。
- 再执行 spoken-naturalness audit：遮住所有策划字段，只把台词想象成真人当面说话。熟人不会说“你创办了某公司”“我是负责某工作的合伙人”“正如你知道的，我们有四十张卡”；角色也不会为了观众主动报出自己的职位、完整目标和历史。必要背景必须借助真实知识差产生，例如陌生人第一次追问、投资人质询数字、工程师纠正误解、合同条款被读出、电话另一端不知道现场情况，或人物用具体后果逼对方选择。每句先服务说话者此刻的目的，再顺带让观众获得一个事实。允许自然缩写、停顿、反问、接话和两个相关口语句，但禁止演讲腔、策划摘要、新闻播报和连续完整定义。
- 台词必须先按“真人完整交谈”创作，再拆成 shots。对每个 scene_unit，先在内部写出一段不间断的自然对话：人物会听见上一句并作出真实反应，会确认、迟疑、打断、误解、改口、追问、沉默或把话题拉回眼前任务；然后才按照动作、视线、证据和主动权变化切成 3-6 个镜头。不要输出这份内部全文，但拆分后的相邻台词必须仍像同一场谈话，不能每个 shot 重新起范、重新介绍问题或各说一句独立金句。
- 真人不会句句都使用对仗、比喻、反问和“not X, Y / 不是 X，而是 Y”的漂亮结构。同一个 4-6 镜 dialogue thread 最多保留一句真正值得强调的修辞句，其余使用朴素、具体、带现场指向的说法。连续两镜不得复用相同句法；连续三句不得都以结论、警告或口号收尾。短反应如“Wait.”、“You’re serious?”、“That’s not what I asked.”、“Give me a second.”可以在确有情绪和回应作用时出现，但不能作为无信息填充。
- 人物口吻服从关系和场合：熟人可省略称呼与共同背景；第一次见面的陌生人只说明对当前交易必要的身份；会议可以专业，但仍使用真人会说的句子，不朗读职位说明；危机现场允许断句、抢问和改口；情绪回收要通过具体事实和动作说出来，不连续安排三镜文学化独白总结主题。
- 新人物、新机构、新地点、新技术词、新规则或关键数字第一次进入可朗读台词时，必须在同句或紧邻问答中用普通人的语言交代“它是什么、与谁有关、为什么现在重要”中的必要部分。不要突然抛出名字、缩写、型号、许可证、合同或过去事件，再期待观众自行猜测。
- “每镜一个主要新信息”不等于“每句只说半个意思”。首次解释关键概念时，连续问答必须完成三步：它是什么或在做什么；人物为什么此刻在乎；它会怎样改变眼前选择或后果。可以把三步分给同镜 2-3 句或相邻两镜，但在解释完成前不得跳到下一个新概念。只有依赖行业常识才能理解的短句、比喻、反问或口号都要补成自足表达。
- 场景建立镜、时间跳转镜和关键因果解释镜允许一条台词包含两个紧密相关的口语句子。第一句给事实或上下文，第二句说明影响、追问或决定；不要为了追求“短”而省掉主语、对象、时间、原因或后果。转折落锤、表情反应和可见结果镜才优先使用极短句。
- 技术或商业故事必须安排“普通观众代理”：由现场最合理的角色问出观众会问的问题，回答者用具体动作和后果解释，不堆定义。例如不要只说“它不是护城河”，而要说明“现有设备一次训练要多久/为什么投资人因此不投/换成更多设备能改变什么”。解释必须服务当场争执，不能像旁白百科。
- 每个 scene_unit 开始时先让观众听懂人物在哪里、眼下要做什么、失败会失去什么；随后才允许加速、隐瞒和反转。场景切换必须由上一场的决定或后果触发，并用一句自然承接明确时间、地点或目标变化，不能像剪掉了中间一页。
- 完成 shots 后执行“纯台词通读”：暂时忽略画面、标题、description 和 narration，只顺序朗读 dialogues。一个不了解原稿的普通观众必须能回答主角是谁、想完成什么、谁在阻止、关键规则是什么、每次决定为何发生以及结局解决了什么。任何答案只能靠猜的地方，都要在首次需要它之前补成自然问答或现场自白；任何像孤立金句、宣传口号或结论列表的台词都要重写。
- 对白不是把 narration 拆成引号。每个连续场景先确定双方此刻各自想得到什么，再让每句产生动作与反作用：问话必须得到具体回应或回避，警告必须改变选择，报价必须引出加价或退出，揭露必须触发表情、动作或决定。删除不改变关系、信息或选择的寒暄和同义复述。
- 台词要靠“筹码”推进，而不是靠角色轮流说明情况。每句说完后，至少发生一项变化：某人获得/失去证据、期限、资源、信任、退路、身份优势或决定权；否则改成带潜台词的试探、遮掩、交换、拆穿、打断、反问、让步或逼选。角色不要主动完整解释对自己不利的信息，让真相从漏洞、限定词、物件反应和对方追问中被挤出来。
- 避免连续使用同一种冲突句式。不能让三镜连续都是“专家警告风险 -> 主角说来不及 -> 专家再次警告”；第二次相似冲突必须升级为新证据、新代价、关系破裂、不可逆选择或观众预期反转。已经由画面和前文讲清的信息不再复述，台词优先暴露人物想隐藏什么、误判什么或愿意拿什么交换。
- 关键台词要有可回收性：在前段自然埋下一句承诺、嘲讽、限定词或物件含义，高潮时让它改变意义。回收不是反复喊口号；同一句完整措辞全片最多自然出现两次。角色辨识度主要来自固定声纹、节奏、咬字和当场目的，禁止把“Listen”“Show me”“Here is the line”或同类开场白写成每场重复的模板。
- duration_seconds 只给出初始视觉节奏估计；启用对白时长策略后，pipeline 会根据实际朗读语言、台词长度、标点停顿、句间间隔和结尾反应时间重新计算。极短单句通常 4-5 秒，两句按实际长度约 6-10 秒，三句交锋约 9-15 秒；最后一句之后至少留 1 秒无对白反应时间，不能靠极端加速塞入长台词，也不要为了填满镜头重复台词。
- 台词不能替观众朗读人物简历、世界设定或画面说明。身份和背景优先通过称呼、对方的质问、价签、合同、动作后果和带潜台词的回应自然显露；intro 已交代的信息，第一镜不要再次自我介绍。
- 禁止角色口述只有摄影机或策划者才会描述的信息，例如“我跪在某处、我穿着某种衣服、镜头里有人按着我、现在是黄昏”。人物只能说自己当场会说的话；地点、服装和站位交给画面，台词负责目标、疑问、选择和后果。
- 每条台词最多引入两个彼此紧密相关的新事实。涉及账目、证据、技术判断或规则反转时，必须拆成“先发现异常 -> 对方质疑或辩解 -> 再给可复述的验证 -> 权力或选择改变”至少三个连续镜头，禁止从开始操作直接跳到最终结论。
- 每句填写 intent，说明它在当前对话中的功能，例如 probe、deflect、pressure、refuse、reveal、decide、regret、punchline。相邻台词的 intent 应形成动作与反作用，不要连续使用相同功能。
- 每句填写 1-2 个 performance_tags，只能描述本句表演，例如 conversational、cautious、dry、worried、tense、surprised、firm、urgent、decisive、relieved、regretful、reflective。相邻句不能全部使用同一组标签；要根据刺激与反应形成可听见的变化，例如克制试探 -> 意外停顿 -> 坚决反击。它们控制情绪起伏，不得混入开门、爆炸、手机震动等音效文字。
- 每句还必须填写结构化 performance 对象：emotion_start、emotion_turn、emotion_end、pace、emphasis、pause、energy、pitch、volume、breath。除纯数字 energy 外，子字段统一使用自然英文。emotion_start/turn/end 至少出现一次真实变化；pace 指明句内何处加速或放慢；emphasis 是 1-3 个英文重读词组成的数组；pause 指明停顿位置和作用；energy 使用 `2/5 -> 4/5 -> 3/5` 三节点；pitch 固定写成在 Voice Bible 基础音域内的轻微语调轮廓，volume 和 breath 只描述不会改变共鸣与声纹的安全表演。逐句 performance 禁止新增年龄、性别呈现、口音、音色纹理、音域、声部、假声、尖声或沙哑声等身份描述，也不得覆盖 subject.voice_profile。performance 不能写成一段字符串，不能把角色长期音色、动作音效或 BGM 混入其中。
- 声音要像有辨识度的动画短剧配音，不像新闻播报或有声书。每个连续 dialogue thread 至少安排一次清楚的情绪转折：压住情绪后突然加快、快嘴追问后骤停、冷淡回应后咬重最后一个词等。高能不等于全程吼叫；同一角色只在 subject.voice_profile 的固定声纹与基础音域内切换轻重、速度和停顿，角色之间靠各自固定的节奏与咬字形成区别。
- subject.voice_profile 只定义跨镜稳定声纹，不得把 calm、restrained、even rhythm、level endings 或 low energy 设为所有台词的永久表演方式；art_style 只写视觉属性，不得夹带 acting 或 delivery。
- 台词完成后做“可表演性检查”：删掉舞台指令只读引号内容，仍应自然产生重读、停顿、打断或反击。若一句只能匀速念完，必须改写为带具体压力、对方措辞或决定落点的口语句；不要依靠感叹号假装有激情。
- 代价、判决、分配方案和高潮选择不能写成公文式并列清单或省略主语的结论（例如“先还甲，再付乙，丙放弃”）。至少把最后一个代价改成角色亲口承担的第一人称决定，并用停顿、转折词或称呼形成可表演的情绪铰链；事实数量不变，不额外扩写剧情。
- 台词不得为了“短”而只剩结论或口号。参考成熟情景短剧的对话密度：关键场景允许角色用两三个连续口语句完成具体例子、个人利害和反击，再由对方抓住其中一个词追问或讽刺。增加的是同一冲突的表演层次，不是新的技术名词和剧情分支。
- 每句必须能在单镜头时长内自然说完，像真人当场开口，不写长篇解释、不复述 narration。dialogues 需要承担质问、回应、拒绝、报价、警告、选择或爆点中的一个明确功能。
- 每个正文 shot 的对白说话人（含 monologue）在开口时必须露脸且嘴部清晰无遮挡；原动作要求稍后入场或显现的角色，先按动作入画再开口，不能为露脸而提前进入首帧。禁止用画外音、背影、第一视角或嵌入屏幕代替说话人。只有无对白镜头可以采用不露脸的反应或道具插入构图。delivery=monologue 时 speaker 必须是当前主角。同一角色跨镜严格保持同一 speaker 和 voice，让 ElevenLabs 能复用同一 voice_id。
- 手机、电脑屏幕、广播、扬声器、纯文字 UI、系统提示和无实体声音不是角色，不得创建 subject、角色图、角色音色或原生对白。屏幕只作为静态证据；由可见人物追问、概括必要信息或看见结果后行动，必要时允许短暂无对白证据镜。
- 电话或远程对话按说话人交叉切镜：远端人物开口时切到远端人物所在的真实空间，近端人物开口时再切回；每镜 speaker 必须在 shot.subjects 中。禁止让设备本体说话、让不可见远端声音占据长镜头，或让近端人物继承远端口型和音色。
- AI 只有具身化为固定外貌的虚拟人、全息助手或机器人时才可说话，并使用 physical_nonhuman、独立角色图和独立音色；纯界面 AI 必须静默。不要把界面形态伪装成 human subject。
- dialogues[].text 默认写自然中文，text_en 写对应的完整英文字幕；默认按 outline.voiceover_language 朗读。用户要求保留的外语或混说原文仍写 text，另给 text_zh 完整中文字幕，spoken_language 记录原文实际语言代码（混说填 mixed），按原文朗读而不翻译或音译。video_prompt 必须写清开口者、说话前后的表情/动作、另一人的可见反应以及自然口型同步；有对白的 frame_type 使用 lip_sync。
- 每个对白镜头都要让说话者在短暂自然动作后尽早开口，并在镜头结束至少 1 秒前说完，结尾只保留可见反应或环境声；不要把关键台词拖到最后一秒。禁止同一句在同镜或相邻镜重复两遍，即使换了说法也不行。
- 每镜都填写 sound_cue 和 sound_cue_en：ambience 只写场景中可持续听见的非人声底噪；effects 最多三个，每项使用 {{event, after_dialogue_turn, speech_free_beat}}，event 用自然句描述与画面可见动作同步的具体物理声音，after_dialogue_turn=0 表示第一句对白前，=1 表示第一句说完后，依此类推。重要的冲击、开门、爆炸、机械启动或反转提示声可将 speech_free_beat 设为 true，让角色短暂停顿、声音独立响完；普通细碎动作设为 false。按真实播放顺序安排，不写时间码、响度百分比或混音命令。intensity 写 low/mid/high，dialogue_priority 明确对白清楚。音效不得放进 dialogue、performance_tags 或 <d> 台词，也不得写成角色会朗读的拟声词或制作说明。
- narration 字段在原生对白 I2V 正文中必须留空。策划理解使用 description、dialogue_continuity 和 editorial_beat；任何观众必须知道的信息，都必须落实到可见动作、道具结果、dialogue 或 monologue 中。
- 不要把角色名、voice 描述、delivery、舞台指令或引号读出来。
""".strip()

    def _planner_payload(
        self,
        messages: list[dict[str, str]],
        options: dict[str, Any],
        request_format: str,
    ) -> dict[str, Any]:
        max_tokens = self._planner_max_tokens(options)
        model = str(options.get("_model_override") or self.model).strip()
        if request_format == "messages":
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
            }
        else:
            input_messages: list[dict[str, Any]] = [dict(message) for message in messages]
            split_marker = str(
                options.get("_prompt_cache_split_marker") or ""
            )
            if split_marker:
                static_prefix = ""
                dynamic_found = False
                for message in input_messages:
                    content = message.get("content")
                    if (
                        str(message.get("role") or "") == "user"
                        and isinstance(content, str)
                        and split_marker in content
                    ):
                        static_prefix, dynamic_suffix = content.split(
                            split_marker,
                            1,
                        )
                        message["content"] = dynamic_suffix.lstrip()
                        dynamic_found = True
                        break
                if dynamic_found and static_prefix.strip():
                    for message in input_messages:
                        if (
                            str(message.get("role") or "") in {"system", "developer"}
                            and isinstance(message.get("content"), str)
                        ):
                            message["content"] = (
                                str(message["content"]).rstrip()
                                + "\n\n"
                                + static_prefix.strip()
                                + "\n"
                                + split_marker
                            )
                            break
            if bool(options.get("_prompt_cache_static_prefix")):
                for message in input_messages:
                    if (
                        str(message.get("role") or "") in {"system", "developer"}
                        and isinstance(message.get("content"), str)
                        and str(message.get("content") or "").strip()
                    ):
                        message["content"] = [
                            {
                                "type": "input_text",
                                "text": str(message["content"]),
                                "prompt_cache_breakpoint": {"mode": "explicit"},
                            }
                        ]
                        break
            payload = {
                "model": model,
                "input": input_messages,
                "max_output_tokens": max_tokens,
            }
            if bool(options.get("_prompt_cache_static_prefix")):
                cache_options: dict[str, Any] = {"mode": "explicit"}
                cache_ttl = str(options.get("_prompt_cache_ttl") or "").strip()
                if cache_ttl:
                    cache_options["ttl"] = cache_ttl
                payload["prompt_cache_options"] = cache_options
                cache_key = str(options.get("_prompt_cache_key") or "").strip()
                if cache_key:
                    payload["prompt_cache_key"] = cache_key
        request_temperature = options.get("temperature", self.temperature)
        if _planner_model_supports_sampling_controls(model):
            if request_temperature is not None:
                payload["temperature"] = float(request_temperature)
            if self.top_p is not None:
                payload["top_p"] = float(options.get("top_p", self.top_p))
        reasoning_effort = _planner_reasoning_effort_for_model(
            model,
            options.get("reasoning_effort") or self.reasoning_effort,
        )
        if reasoning_effort:
            if request_format == "messages":
                payload["reasoning_effort"] = reasoning_effort
            else:
                payload["reasoning"] = {"effort": reasoning_effort}
        structured_schema = options.get("_structured_output_schema")
        structured_name = str(
            options.get("_structured_output_name") or "shortdrama_response"
        ).strip() or "shortdrama_response"
        supports_schema = self.api_style != "anthropic" and self.config.get("response_format_json_schema") is not False
        if isinstance(structured_schema, dict) and supports_schema:
            if request_format == "messages":
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": structured_name,
                        "strict": bool(options.get("_structured_output_strict", True)),
                        "schema": structured_schema,
                    },
                }
            else:
                payload["text"] = {
                    "format": {
                        "type": "json_schema",
                        "name": structured_name,
                        "strict": bool(options.get("_structured_output_strict", True)),
                        "schema": structured_schema,
                    }
                }
        elif bool(getattr(self, "response_format_json", False)):
            if request_format == "messages":
                payload["response_format"] = {"type": "json_object"}
            else:
                payload["text"] = {"format": {"type": "json_object"}}
        verbosity = str(options.get("verbosity") or "").strip().lower()
        if request_format == "responses" and verbosity:
            payload.setdefault("text", {})["verbosity"] = verbosity
        stream_enabled = bool(options.get("_stream_override", self.stream))
        if stream_enabled:
            payload["stream"] = True
            if request_format == "messages":
                payload["stream_options"] = {"include_usage": True}
        return payload

    def _planner_max_tokens(self, options: dict[str, Any]) -> int:
        configured = int(options.get("max_tokens", self.max_tokens))
        shot_count = max(1, int(options.get("shot_count", self.base_shot_count)))
        base_shot_count = max(1, int(options.get("base_shot_count", self.base_shot_count)))
        if shot_count <= base_shot_count:
            return configured
        scaled = math.ceil(configured * (shot_count / base_shot_count) * 1.15)
        return min(max(configured, scaled), int(options.get("max_tokens_cap", self.max_tokens_cap)))

    def _planner_formats(self) -> list[str]:
        if self.api_style == "anthropic" or self.config.get("api_style"):
            return [self.request_format]
        endpoint = self.endpoint.rstrip("/")
        if endpoint.endswith("/responses"):
            return ["responses"]
        if endpoint.endswith("/chat/completions"):
            return ["messages"]
        formats = [self.request_format]
        for request_format in ("responses", "messages"):
            if request_format not in formats:
                formats.append(request_format)
        return formats
