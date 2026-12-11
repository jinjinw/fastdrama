"""Cover-title generation and presentation."""
from __future__ import annotations

import re

from pathlib import Path
from shortdrama_pipeline.core.io_utils import ensure_dir, write_json
from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.planning.prompts import cover_prop_designs
from shortdrama_pipeline.planning.planner import (
    COVER_TITLE_MAX_CHARS,
    parse_json_object,
    validate_cover_title_contract,
)
from typing import Any
from .planning_support import (
    _build_cover_title_prompt,
    _cover_title_grounding_text,
    _cover_title_source_presentation,
    _dialogue_script_hash,
    _repair_cover_title_evidence_fragments,
    _repair_cover_title_source_punctuation,
    _scoped_prompt_cache_key,
)
from .transport import _extract_text


class CoverTitleMixin:

    def _polish_cover_title(
        self,
        plan: StoryPlan,
        options: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Select one publishable cover line without changing story content.

        This small call runs beside the existing dialogue review.  Keeping it
        separate from the large JSON draft prevents a good story from being
        resampled merely because its first title was flat or over-compressed.
        """
        if not bool(options.get("cover_title_polish_enabled", True)):
            return
        old_title = str(plan.intro.cover_title or plan.title or "").strip()
        opening = []
        for shot in plan.shots[:6]:
            opening.append({
                "shot_id": shot.id,
                "event": str(shot.description or "").strip(),
                "lines": [
                    f"{line.speaker}：{line.text}"
                    for line in shot.dialogues
                    if str(line.text or "").strip()
                ],
            })
        # The strongest truthful cover hook is often the first escalation,
        # not the setup in the first six shots.  Give the same lightweight
        # title call a sparse view only through the opening 45%; later beats
        # tend to contain concessions, reveals, or solutions and made weaker
        # (and more spoiler-heavy) cover copy in replay evaluation.  This adds
        # no API round trip and only a small prompt cost.
        conflict_end = max(6, int(len(plan.shots) * 0.45))
        conflict_candidates = list(plan.shots[6:conflict_end])
        if len(conflict_candidates) > 8:
            sample_indices = list(dict.fromkeys(
                round(index * (len(conflict_candidates) - 1) / 7)
                for index in range(8)
            ))
            conflict_candidates = [
                conflict_candidates[index] for index in sample_indices
            ]
        conflict_shots = [
            {
                "shot_id": shot.id,
                "event": str(shot.description or "").strip(),
                "lines": [
                    f"{line.speaker}：{line.text}"
                    for line in shot.dialogues
                    if str(line.text or "").strip()
                ],
            }
            for shot in conflict_candidates
        ]
        full_story_contract = (
            plan.dialogue_strategy.get("story_contract")
            if isinstance(plan.dialogue_strategy, dict)
            and isinstance(plan.dialogue_strategy.get("story_contract"), dict)
            else {}
        )
        story_contract = {
            key: full_story_contract[key]
            for key in ("protagonist_want", "obstacle")
            if str(full_story_contract.get(key) or "").strip()
        }
        title_input = {
            "language": plan.voiceover_language,
            "aspect_ratio": str(plan.art_style.aspect_ratio or "4:3"),
            "visual_style": {"base_style": plan.art_style.base_style,
                             "visual_description": plan.art_style.visual_description},
            "current_cover_title": old_title,
            "opening_premise": str(
                plan.intro.hook
                or (plan.shots[0].description if plan.shots else "")
            ).strip(),
            "story_contract": story_contract,
            "cover_visual_contract": {
                "hook": str(plan.intro.hook or "").strip(),
                "cold_open_action": str(plan.intro.cold_open_action or "").strip(),
                "cold_open_shot_id": str(plan.intro.cold_open_shot_id or "").strip(),
                "first_visible_action": str(
                    plan.shots[0].description if plan.shots else ""
                ).strip(),
            },
            "characters": [
                {"name": subject.name, "role": subject.role}
                for subject in plan.subjects
            ],
            "prop_designs": cover_prop_designs(plan),
            "opening_shots": opening,
            "conflict_shots": conflict_shots,
        }
        quantity_grounding_text = _cover_title_grounding_text(plan)
        title_prompt_version = "compact"
        prompt = _build_cover_title_prompt(title_input)
        title_options = dict(options)
        title_options["shot_count"] = 1
        title_options["base_shot_count"] = 1
        title_options["max_tokens"] = int(
            options.get("cover_title_max_tokens")
            or self.config.get("cover_title_max_tokens")
            # The answer has only four compact fields. Leave room for a small
            # amount of reasoning without carrying the former scoring rubric's
            # two-thousand-token budget.
            or 1600
        )
        title_options["max_tokens_cap"] = title_options["max_tokens"]
        title_options["_structured_output_name"] = "cover_title_polish"
        title_options["_structured_output_schema"] = {
            "type": "object",
            "properties": {
                "cover_title": {"type": "string"},
                "cover_image_prompt": {"type": "string", "minLength": 1, "maxLength": 500},
                "evidence": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "maxItems": 3,
                },
                "emphasis": {"type": "string"},
                "lines": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 2,
                },
            },
            "required": [
                "cover_title",
                "cover_image_prompt",
                "evidence",
                "emphasis",
                "lines",
            ],
            "additionalProperties": False,
        }
        title_options["reasoning_effort"] = str(
            options.get("cover_title_reasoning_effort")
            or self.config.get("cover_title_reasoning_effort")
            # The rubric already performs the candidate comparison explicitly.
            # Low reasoning is materially faster and passed the same six-genre
            # grounding/clarity audits without adding another model call.
            or "low"
        )
        # The editorial rubric is stable across projects while only the
        # locked story JSON changes. Responses requests split at this marker
        # and cache the long prefix; chat payloads retain their old shape.
        title_options["_prompt_cache_static_prefix"] = bool(
            options.get("cover_title_prompt_cache", True)
        )
        title_options["_prompt_cache_split_marker"] = "<locked_story_json>"
        title_options["_prompt_cache_key"] = _scoped_prompt_cache_key(
            str(
                options.get("cover_title_prompt_cache_key")
                or f"shortdrama-cover-title-{title_prompt_version}"
            ),
            plan.title,
            _dialogue_script_hash(plan),
        )
        title_options["_prompt_cache_ttl"] = str(
            options.get("cover_title_prompt_cache_ttl") or "30m"
        )
        title_model = str(
            options.get("cover_title_model")
            or self.config.get("cover_title_model")
            or ""
        ).strip()
        if title_model:
            title_options["_model_override"] = title_model
        messages = [
            {
                "role": "system",
                "content": "你编辑忠于正文、自然顺口的短视频封面标题及与之一致的封面绘图指令，不改故事，只输出合法 JSON。",
            },
            {"role": "user", "content": prompt},
        ]
        last_error: Exception | None = None
        failure_attempts: list[dict[str, Any]] = []
        run_dir_value = options.get("_run_dir")
        for request_format in self._planner_formats():
            self._raise_if_cancelled(options)
            response_text = ""
            report: dict[str, Any] = {}
            try:
                data = self.client.post_json(
                    self.endpoint,
                    self._planner_payload(messages, title_options, request_format),
                )
                self._record_api_usage(data, "planner_cover_title", title_options)
                response_text = ""
                incomplete = str(data.get("status") or "").strip().lower() == "incomplete"
                try:
                    response_text = _extract_text(data).strip()
                    if incomplete:
                        # An incomplete Responses result can contain a prefix
                        # of the JSON. Accept it only when it is already a
                        # complete object; otherwise retry with more room.
                        parse_json_object(response_text)
                except ValueError:
                    # Responses reasoning models can consume the entire small
                    # output budget before emitting JSON, or stop midway
                    # through it. Retry only that explicit incomplete case,
                    # so successful polishing remains one concurrent API call.
                    if not incomplete:
                        raise
                    retry_options = dict(title_options)
                    retry_max_tokens = min(
                        2048,
                        max(1792, int(title_options.get("max_tokens") or 768) * 2),
                    )
                    retry_options["max_tokens"] = retry_max_tokens
                    retry_options["max_tokens_cap"] = retry_max_tokens
                    data = self.client.post_json(
                        self.endpoint,
                        self._planner_payload(messages, retry_options, request_format),
                    )
                    self._record_api_usage(
                        data,
                        "planner_cover_title_retry",
                        retry_options,
                    )
                    response_text = _extract_text(data).strip()
                report = parse_json_object(response_text)
                candidate = str(report.get("cover_title") or "").strip()
                punctuation_repaired = False
                compact = re.sub(r"\s+", "", candidate)
                if len(compact) < 6 or len(compact) > COVER_TITLE_MAX_CHARS:
                    raise ValueError(
                        f"cover title length must be 6-{COVER_TITLE_MAX_CHARS}: {candidate!r}"
                    )
                if "\n" in candidate or "\r" in candidate:
                    raise ValueError("cover title must be one line")
                def audit_fragment(value: Any) -> str:
                    return re.sub(
                        r"[\s，,。！？!?；;：:\"“”'‘’]+",
                        "",
                        str(value or ""),
                    )

                compact_for_audit = re.sub(
                    r"[\s，,。！？!?；;：:\"“”'‘’]+",
                    "",
                    candidate,
                )
                format_only_repair = (
                    candidate != old_title
                    and audit_fragment(candidate) == audit_fragment(old_title)
                )
                raw_evidence = report.get("evidence")
                if not isinstance(raw_evidence, list):
                    raise ValueError("cover title evidence is missing")
                grounding_compact = re.sub(r"\s+", "", quantity_grounding_text)
                evidence, evidence_repaired = (
                    _repair_cover_title_evidence_fragments(
                        raw_evidence,
                        quantity_grounding_text,
                        candidate,
                    )
                )
                if evidence_repaired:
                    report["evidence"] = evidence
                if not 2 <= len(evidence) <= 3:
                    raise ValueError("cover title needs two or three distinct evidence excerpts")
                if any(not 4 <= len(fragment) <= 24 for fragment in evidence):
                    raise ValueError("cover title evidence excerpts must contain 4-24 characters")
                if any(fragment not in grounding_compact for fragment in evidence):
                    raise ValueError("cover title evidence is not copied from the story")
                emphasis = str(report.get("emphasis") or "").strip()
                emphasis_repaired = False
                compact_emphasis = audit_fragment(emphasis)
                if not 2 <= len(compact_emphasis) <= 6:
                    raise ValueError("cover title emphasis must contain 2-6 visible characters")
                if compact_emphasis not in compact_for_audit:
                    raise ValueError("cover title emphasis is absent from the title")
                raw_lines = report.get("lines")
                if not isinstance(raw_lines, list) or not 1 <= len(raw_lines) <= 2:
                    raise ValueError("cover title layout must contain one or two lines")
                title_lines = [str(line or "") for line in raw_lines]
                layout_repaired = False
                if (
                    not any(not line for line in title_lines)
                    and "".join(title_lines) != candidate
                ):
                    # Layout is presentation metadata. Models often treat the
                    # visual line break as the comma already present in the
                    # title and omit that punctuation from ``lines``. If all
                    # lexical characters still match exactly, derive the two
                    # lines deterministically from the accepted candidate;
                    # never alter the candidate text itself.
                    strip_layout_punctuation = lambda value: re.sub(
                        r"[\s，,：:；;！？!?。]",
                        "",
                        str(value or ""),
                    )
                    if strip_layout_punctuation("".join(title_lines)) == (
                        strip_layout_punctuation(candidate)
                    ):
                        title_lines, _derived_emphasis = (
                            _cover_title_source_presentation(candidate)
                        )
                        layout_repaired = "".join(title_lines) == candidate
                if any(not line for line in title_lines) or "".join(title_lines) != candidate:
                    raise ValueError("cover title layout does not reproduce the exact title")
                if not any(emphasis in line for line in title_lines):
                    raise ValueError("cover title layout splits the emphasis phrase")
                visible_line_lengths = [
                    len(re.sub(r"\s+", "", line)) for line in title_lines
                ]
                if len(title_lines) == 1 and visible_line_lengths[0] > 11:
                    raise ValueError(
                        "cover title longer than 11 characters must use two lines"
                    )
                if any(length > 14 for length in visible_line_lengths):
                    raise ValueError(
                        "cover title layout contains a line longer than 14 characters"
                    )
                if len(title_lines) == 2 and any(
                    length < 4 for length in visible_line_lengths
                ):
                    raise ValueError("cover title layout contains an unreadably short line")
                previous = plan.intro.cover_title
                from shortdrama_pipeline.planning.image_prompts import checked_image_prompt
                cover_prompt = (checked_image_prompt(report['cover_image_prompt'])
                                if report.get('cover_image_prompt') else '')
                plan.intro.cover_title = candidate
                try:
                    validate_cover_title_contract(plan)
                except Exception:
                    plan.intro.cover_title = previous
                    raise
                plan.intro.cover_image_prompt = cover_prompt
                validated_report = {
                    "source_title": old_title,
                    "cover_title": candidate,
                    "cover_image_prompt": cover_prompt,
                    "changed": candidate != old_title,
                    "prompt_version": title_prompt_version,
                    "input_scope": "opening_45pct_without_summary_or_outcome",
                    "punctuation_repaired": punctuation_repaired,
                    "format_only_repair": format_only_repair,
                    "emphasis_repaired": emphasis_repaired,
                    "layout_repaired": layout_repaired,
                    "evidence": evidence,
                    "evidence_repaired": evidence_repaired,
                    "emphasis": emphasis,
                    "lines": title_lines,
                }
                if run_dir_value:
                    report_path = (
                        Path(str(run_dir_value)).resolve()
                        / "reports"
                        / "cover_title_polish.json"
                    )
                    ensure_dir(report_path.parent)
                    write_json(report_path, validated_report)
                    report_path.with_name("cover_title_polish_failure.json").unlink(
                        missing_ok=True
                    )
                return validated_report
            except Exception as error:
                if getattr(error, "_shortdrama_control", False):
                    raise
                last_error = error
                failure_attempts.append({
                    "request_format": request_format,
                    "error": f"{type(error).__name__}: {error}",
                    "response_text": response_text[:4000],
                    "parsed": report,
                })
                if run_dir_value:
                    failure_path = (
                        Path(str(run_dir_value)).resolve()
                        / "reports"
                        / "cover_title_polish_failure.json"
                    )
                    ensure_dir(failure_path.parent)
                    write_json(failure_path, {
                        "source_title": old_title,
                        "attempts": failure_attempts,
                    })
        print(
            "[planner] cover title polish unavailable; preserving draft title: "
            f"{last_error}",
            flush=True,
        )
        (
            fallback_title,
            fallback_lines,
            fallback_emphasis,
            fallback_repaired,
        ) = _repair_cover_title_source_punctuation(old_title)
        presentation_lines, presentation_emphasis = (
            _cover_title_source_presentation(fallback_title)
        )
        if not fallback_repaired:
            fallback_lines = presentation_lines
        if not fallback_emphasis:
            fallback_emphasis = presentation_emphasis
        if fallback_title and fallback_lines and fallback_emphasis:
            previous = plan.intro.cover_title
            if fallback_repaired:
                plan.intro.cover_title = fallback_title
            try:
                validate_cover_title_contract(plan)
            except Exception:
                plan.intro.cover_title = previous
                return None
            fallback_report = {
                "source_title": old_title,
                "cover_title": fallback_title,
                "changed": fallback_title != old_title,
                "prompt_version": title_prompt_version,
                "input_scope": "opening_45pct_without_summary_or_outcome",
                "punctuation_repaired": fallback_repaired,
                "format_only_repair": fallback_repaired,
                "emphasis_repaired": False,
                "evidence": [],
                "emphasis": fallback_emphasis,
                "lines": fallback_lines,
                "fallback_after_model_failure": True,
            }
            if run_dir_value:
                report_path = (
                    Path(str(run_dir_value)).resolve()
                    / "reports"
                    / "cover_title_polish.json"
                )
                ensure_dir(report_path.parent)
                write_json(report_path, fallback_report)
            return fallback_report
        return None
