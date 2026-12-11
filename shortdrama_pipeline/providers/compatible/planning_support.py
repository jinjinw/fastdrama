"""Shared screenplay data transformations and planning contract helpers."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re

from difflib import SequenceMatcher
from pathlib import Path
from shortdrama_pipeline.core.io_utils import ensure_dir, write_json
from shortdrama_pipeline.core.models import DialogueLine, StoryPlan
from shortdrama_pipeline.planning.cover_title import cover_title_source_presentation
from typing import Any


DEFAULT_STORY_DIALOGUE_SKILL_PATH = (
    Path(__file__).resolve().parents[2]
    / "skills"
    / "shortdrama-dialogue-action-engine"
    / "SKILL.md"
)


DEFAULT_DIALOGUE_TABLE_READ_SKILL_PATH = (
    DEFAULT_STORY_DIALOGUE_SKILL_PATH.parent / "runtime-table-read.md"
)


def stabilize_dialogue_coverage_geometry(plan: StoryPlan) -> bool:
    """Keep all native dialogue owners visible without changing world blocking.

    Silent inserts retain their original framing. This adds neither a model
    request nor an H3 shot and applies to fresh and cached production plans.
    """

    changed = False
    subject_ids: dict[str, str] = {}
    for subject in plan.subjects:
        for identity in (subject.id, subject.name):
            key = str(identity or "").strip().casefold()
            if key:
                subject_ids[key] = str(subject.id)
    for shot in plan.shots:
        if not shot.dialogues:
            continue
        # Validate ownership without replacing the cinematographer's framing.
        # Speaker coverage does not imply a medium shot or full cast portraits.
        speaker_ids = list(dict.fromkeys(
            subject_ids.get(str(line.speaker or "").strip().casefold(), "")
            for line in shot.dialogues if str(line.text or line.text_en or "").strip()
        ))
        if "" in speaker_ids:
            raise ValueError(f"shot:{shot.id}: dialogue speaker has no registered character")
        if speaker_ids:
            missing = [sid for sid in speaker_ids if sid not in shot.subjects]
            if missing:
                raise ValueError(
                    f"shot:{shot.id}: dialogue speakers missing from the visible cast: {missing}; "
                    "replan this shot with visible speakers instead of off-screen dialogue"
                )
            opening_frame = (shot.visual_directive or {}).get("opening_frame")
            if isinstance(opening_frame, dict) and set(speaker_ids).intersection(opening_frame.get("absent_subject_ids", [])):
                # An authored entrance precedes speech. Do not force that
                # speaker into the time-zero image to satisfy face coverage.
                continue
            face_contract = (
                "all speaking characters have clearly visible frontal "
                "or three-quarter faces and unobscured mouths in the same frame: "
                + ", ".join(f"exact subject:{sid}" for sid in speaker_ids)
                + "; preserve world_blocking, landmarks and physical relationships; "
                "choose the camera angle without moving characters; no off-screen dialogue"
            )
            direction = dict(shot.i2v_direction_en or {})
            opening_composition = (opening_frame or {}).get("composition")
            if not isinstance(opening_composition, dict):
                opening_composition = {}
            authored_framing = (
                shot.composition or direction.get("composition")
                or opening_composition.get("framing")
            )
            framing = authored_framing or face_contract
            if not shot.composition:
                shot.composition = framing
                changed = True
            if not direction.get("composition"):
                direction["composition"] = framing
                shot.i2v_direction_en = direction
                changed = True
            continue

    return changed


_COVER_TITLE_QUANTITY_SUFFIXES = (
    "工资", "欠款", "存款", "房租", "铺租", "首付", "赔款",
    "小时", "分钟", "个月", "元", "块", "角", "分钱", "天", "日",
    "夜", "秒", "年", "岁", "月", "周", "点", "人", "名", "个",
    "位", "条", "口", "扇", "道", "处", "句", "行", "页", "封", "枚",
    "只", "双", "碗", "桌", "箱", "车", "户", "家", "间", "部", "段",
    "场", "轮", "趟", "层", "颗", "瓶", "杯", "本", "次", "张", "件",
    "套", "份", "把", "辆", "折", "成", "%", "％",
)


def _cover_title_grounding_text(plan: StoryPlan) -> str:
    """Return story-only text that may legitimately support a cover title."""
    story_contract = (
        plan.dialogue_strategy.get("story_contract")
        if isinstance(plan.dialogue_strategy, dict)
        and isinstance(plan.dialogue_strategy.get("story_contract"), dict)
        else {}
    )
    return json.dumps({
        "summary": str(plan.summary or "").strip(),
        "story_contract": story_contract,
        "intro": {
            "hook": str(plan.intro.hook or "").strip(),
            "cold_open_action": str(plan.intro.cold_open_action or "").strip(),
        },
        "characters": [
            {"name": subject.name, "role": subject.role}
            for subject in plan.subjects
        ],
        "shots": [{
            "event": str(shot.description or "").strip(),
            "narration": str(shot.narration or "").strip(),
            "lines": [
                (
                    f"{str(line.speaker or '').strip()}：{str(line.text or '').strip()}"
                    if str(line.speaker or "").strip()
                    else str(line.text or "").strip()
                )
                for line in shot.dialogues
                if str(line.text or "").strip()
            ],
        } for shot in plan.shots],
    }, ensure_ascii=False, separators=(",", ":"))


def _cover_title_report_still_grounded(
    plan: StoryPlan,
    report: dict[str, Any] | None,
) -> bool:
    """Check whether a parallel title audit still cites the repaired plan.

    A title audit deliberately cites two or three independent snippets.  A
    scoped dialogue repair may replace one cited sentence while leaving the
    other two (and the title's factual basis) untouched.  Keep those surviving
    citations instead of paying for a second title generation and blind judge;
    fewer than two surviving citations still forces a fresh audit.
    """
    if not isinstance(report, dict) or not report:
        return True
    if str(report.get("cover_title") or "").strip() != str(
        plan.intro.cover_title or plan.title or ""
    ).strip():
        return False
    evidence = report.get("evidence")
    if not isinstance(evidence, list) or not 2 <= len(evidence) <= 3:
        return False
    grounding_compact = re.sub(r"\s+", "", _cover_title_grounding_text(plan))
    surviving_evidence = [
        str(fragment).strip()
        for fragment in evidence
        if bool(str(fragment or "").strip())
        and re.sub(r"\s+", "", str(fragment)) in grounding_compact
    ]
    if len(surviving_evidence) < 2:
        return False
    if len(surviving_evidence) != len(evidence):
        report["evidence"] = surviving_evidence
        report["evidence_pruned_after_dialogue_repair"] = True
    return True


def _build_cover_title_prompt(title_input: dict[str, Any]) -> str:
    """Build the single supported, evidence-grounded cover-title brief."""
    locked_story = json.dumps(
        title_input,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    language_rule = (
        "使用自然英语，少用套话。标题应短而易读，换行保留完整英文单词。"
        if title_input.get("language") == "en" else
        "使用自然中文，不用“震惊、没想到、真相、反转、看哭了、全网”等套话，不压缩成公文词或生造简称。"
    )
    drawing_length = "用简洁英语" if title_input.get("language") == "en" else "用300字以内的中文"
    return f"""编辑封面标题、排版及对应绘图指令，不改故事。

目标：从开场已经成立的冲突中，写一句忠于正文、自然口语、陌生人一眼能懂并想点开的标题。它不是作品名、剧情摘要或新闻导语。

规则：
- 8-15个可见字符最佳，硬上限20；一句话，最多一个逗号或问号。
- 优先写具体人物/关系、反常动作、不可能事实、迫近代价或倒计时；机器、文件和屏幕通常只是证据。
- 标题只说最狠的一件已发生事实，保留原因、施事者、选择或即时后果中的一个未解问题。
- 不泄露最终证据、反击办法、输赢或结局，不增加正文没有的人物、因果、数字和损失。
- {language_rule}
- current_cover_title 已经更准确有力时可以原样保留，不要为了改而改。
- evidence 必须从输入正文逐字复制2-3段，每段4-24字，共同证明标题里的主语、动作和代价；不得引用 current_cover_title。
- emphasis 必须是标题中逐字出现的2-6字冲突重词。
- lines 为1-2行，顺序拼接必须逐字等于 cover_title；超过11字使用两行，每行最多14字，不拆开 emphasis。
- cover_image_prompt {drawing_length}写可直接绘图的完整指令，不凑字数：明确使用输入 aspect_ratio，构图铺满该画幅，不另嵌不同画幅的海报或外框。沿用画风与已发生的一个冲突瞬间，人物身份依参考图；出现的物件沿用prop_designs，简写必要辨识特征，不重设计、不为用全素材添物。标题按lines逐字出现一次，注明位置、强调色和留白，不遮脸或关键动作。不列检查清单，不重复信息。

只输出合法 JSON：{{"cover_title":"最终标题","evidence":["正文证据1","正文证据2"],"emphasis":"高亮重词","lines":["第一行","第二行（如有）"],"cover_image_prompt":"完整封面绘图指令"}}

<locked_story_json>
{locked_story}
</locked_story_json>
只输出 JSON。"""


def _cover_title_source_presentation(title: str) -> tuple[list[str], str]:
    return cover_title_source_presentation(title)


def _repair_cover_title_source_punctuation(title: str) -> tuple[str, list[str], str, bool]:
    """Preserve authored text; presentation may split lines but never rewrite semantics."""
    title = str(title or "").strip()
    lines, emphasis = cover_title_source_presentation(title)
    return title, lines, emphasis, False


def _repair_cover_title_evidence_fragments(
    evidence: Any,
    grounding_text: str,
    candidate: str,
) -> tuple[list[str], bool]:
    """Trim overlong literal evidence without weakening grounding.

    Structured story input occasionally makes the model copy across a compact
    JSON field boundary, producing a correct but 25+ character excerpt.  The
    excerpt is audit metadata, not creative output.  Keep only a contiguous
    4-24 character substring that still occurs verbatim in the story, favors
    title overlap, and avoids serialization punctuation.  Short or
    ungrounded fragments are never invented or expanded.
    """
    if not isinstance(evidence, list):
        return [], False
    grounding = re.sub(r"\s+", "", str(grounding_text or ""))
    title = re.sub(r"\s+", "", str(candidate or ""))
    title_bigrams = {
        title[index:index + 2]
        for index in range(max(0, len(title) - 1))
    }
    repaired: list[str] = []
    changed = False
    for value in evidence:
        original = re.sub(r"\s+", "", str(value or ""))
        fragment = original
        if len(fragment) > 24:
            # Prefer the field value after an accidentally copied JSON key.
            if '":"' in fragment:
                tail = fragment.rsplit('":"', 1)[-1].strip('"},，,')
                if len(tail) >= 4 and tail in grounding:
                    fragment = tail
            if len(fragment) > 24:
                windows = [
                    fragment[index:index + 24]
                    for index in range(len(fragment) - 23)
                ]

                def window_score(window: str) -> tuple[int, int, int]:
                    bigram_score = sum(
                        window[index:index + 2] in title_bigrams
                        for index in range(max(0, len(window) - 1))
                    )
                    syntax_penalty = sum(
                        window.count(token) for token in ('"', '{', '}', ':')
                    )
                    return bigram_score, -syntax_penalty, -len(window)

                fragment = max(windows, key=window_score)
            fragment = fragment.strip('"{},，,：:')
        if not 4 <= len(fragment) <= 24 or fragment not in grounding:
            # Preserve the original invalid fragment so the caller retains
            # the precise old diagnosis (too short/long versus ungrounded).
            # Only a literal grounded excerpt is eligible for repair.
            fragment = original
        if fragment not in repaired:
            repaired.append(fragment)
        changed = changed or fragment != original
    # The audit contract needs two or three grounded excerpts, not every
    # optional third excerpt.  If the model supplies two fully valid literals
    # plus one redundant three-character fragment, retaining that invalid
    # extra used to reject an otherwise stronger, fully grounded title and
    # fall back to the weak source.  Drop invalid extras only when at least two
    # independent valid excerpts remain; otherwise preserve the old diagnosis
    # so the caller still fails closed.
    valid_fragments = [
        fragment
        for fragment in repaired
        if 4 <= len(fragment) <= 24 and fragment in grounding
    ]
    if len(valid_fragments) >= 2:
        deduplicated = list(dict.fromkeys(valid_fragments))[:3]
        return deduplicated, changed or deduplicated != repaired
    return repaired, changed


def _duration_aware_source_shot_bounds(
    target_duration_seconds: Any,
    configured_minimum: int,
    configured_maximum: int,
) -> tuple[int, int]:
    """Intersect auto-shot bounds with observed H3 source-clip wall duration.

    Stable H3 source clips in this pipeline occupy about 4.9 seconds in the
    final timeline even when a 3-second editorial beat was requested. Reserve
    a short dynamic intro, then allow one fewer or two more clips around the
    midpoint target. Explicit user duration wins when it does not overlap the
    generic configured range.
    """
    if not isinstance(target_duration_seconds, dict):
        return configured_minimum, configured_maximum
    try:
        low_seconds = float(target_duration_seconds.get("min"))
        high_seconds = float(target_duration_seconds.get("max"))
    except (TypeError, ValueError):
        return configured_minimum, configured_maximum
    if not math.isfinite(low_seconds) or not math.isfinite(high_seconds):
        return configured_minimum, configured_maximum
    low_seconds, high_seconds = sorted((low_seconds, high_seconds))
    if low_seconds < 10.0 or high_seconds > 3600.0:
        return configured_minimum, configured_maximum
    midpoint = (low_seconds + high_seconds) / 2.0
    intro_seconds = min(9.0, max(5.0, midpoint * 0.08))
    target_sources = max(4, int(round(max(5.0, midpoint - intro_seconds) / 4.9)))
    duration_minimum = max(4, target_sources - 1)
    duration_maximum = max(duration_minimum, target_sources + 2)
    intersected_minimum = max(configured_minimum, duration_minimum)
    intersected_maximum = min(configured_maximum, duration_maximum)
    if intersected_minimum <= intersected_maximum:
        return intersected_minimum, intersected_maximum
    return duration_minimum, duration_maximum


def _prompt_skill_body(path: Path) -> str:
    value = path.read_text(encoding="utf-8").strip()
    if value.startswith("---"):
        parts = value.split("---", 2)
        if len(parts) == 3:
            return parts[2].strip()
    return value


def _dialogue_quality_error_report(error: Exception | None) -> dict[str, Any] | None:
    prefix = "Dialogue-only story quality gate failed: "
    message = str(error or "")
    if prefix not in message:
        return None
    with contextlib.suppress(TypeError, ValueError, json.JSONDecodeError):
        value = json.loads(message.split(prefix, 1)[1])
        return value if isinstance(value, dict) else None
    return None


_DIALOGUE_PRODUCTION_WARNING_CODES = {
    "awkward_spoken_line",
    "forced_callback",
    "generic_payoff_line",
    "listener_load_violations",
    "low_climax_pressure",
    "opponent_collapse",
    "predictable_resolution",
    "repetitive_callback",
    "theme_statement_dialogue",
    "therapy_circle",
}


def _dialogue_review_allows_production_with_warnings(error: Exception) -> bool:
    """Accept a coherent first draft without turning taste scores into retries."""
    report = _dialogue_quality_error_report(error)
    if not isinstance(report, dict):
        return False
    scores = report.get("scores") if isinstance(report.get("scores"), dict) else {}
    score_floors = {
        "comprehension": 5,
        "progressive_comprehension": 5,
        "dramatic_energy": 3,
        "natural_dialogue": 3,
        "exchange_cohesion": 4,
        "character_voice": 4,
        "climax_payoff": 3,
    }
    if any(float(scores.get(key) or 0) < floor for key, floor in score_floors.items()):
        return False
    required_true = (
        "prefix_checks_complete",
        "evidence_complete",
        "relationship_turn_complete",
        "protagonist_agency_complete",
        "written_lines_complete",
        "relationship_anchors_complete",
        "causal_bridges_complete",
    )
    if any(report.get(key) is not True for key in required_true):
        return False
    listener_load = report.get("listener_load_violations")
    if not isinstance(listener_load, list) or listener_load:
        return False
    if int(report.get("pressure_shift_count") or 0) < int(
        report.get("required_pressure_shift_count") or 0
    ):
        return False
    issues = report.get("issues")
    if not isinstance(issues, list) or not issues:
        return False
    if any(
        not isinstance(item, dict) or not str(item.get("code") or "").strip()
        for item in issues
    ):
        return False
    issue_codes = {
        _canonical_dialogue_issue_code(item.get("code")) for item in issues
    }
    return bool(issue_codes <= _DIALOGUE_PRODUCTION_WARNING_CODES)


def _merge_dialogue_quality_errors(
    primary: Exception | None,
    spoken_naturalness: Exception | None,
) -> Exception | None:
    """Merge independent dialogue critics so one scoped repair sees both."""
    if primary is None:
        return spoken_naturalness
    if spoken_naturalness is None:
        return primary
    primary_report = _dialogue_quality_error_report(primary)
    naturalness_report = _dialogue_quality_error_report(spoken_naturalness)
    if primary_report is None or naturalness_report is None:
        return primary
    merged = dict(primary_report)
    merged_scores = dict(merged.get("scores") or {})
    natural_scores = naturalness_report.get("scores") or {}
    if "natural_dialogue" in natural_scores:
        current = float(merged_scores.get("natural_dialogue") or 5)
        merged_scores["natural_dialogue"] = min(
            current,
            float(natural_scores["natural_dialogue"]),
        )
    merged["scores"] = merged_scores
    merged_issues = [
        item for item in merged.get("issues", []) if isinstance(item, dict)
    ]
    seen = {
        (
            str(item.get("code") or ""),
            tuple(str(value) for value in item.get("shot_ids", [])),
        )
        for item in merged_issues
    }
    for item in naturalness_report.get("issues", []):
        if not isinstance(item, dict):
            continue
        key = (
            str(item.get("code") or ""),
            tuple(str(value) for value in item.get("shot_ids", [])),
        )
        if key not in seen:
            merged_issues.append(item)
            seen.add(key)
    merged["issues"] = merged_issues
    merged["spoken_naturalness_review"] = naturalness_report.get(
        "spoken_naturalness_review", {}
    )
    return ValueError(
        "Dialogue-only story quality gate failed: "
        + json.dumps(merged, ensure_ascii=False, separators=(",", ":"))
    )


def _apply_exact_spoken_naturalness_repair(
    plan: StoryPlan,
    error: Exception,
    options: dict[str, Any],
) -> bool:
    """Apply a critic-supplied full-line correction without creative resampling.

    This fast path is intentionally limited to the independent, high-confidence
    native-language pass.  It cannot repair story, intent, rhythm, or style
    findings.  Every cited source line must still exist exactly, and the
    replacement must be a near-length edit of that line; otherwise the normal
    speaker/shot-locked dialogue director remains authoritative.
    """
    report = _dialogue_quality_error_report(error)
    if not isinstance(report, dict) or not isinstance(
        report.get("spoken_naturalness_review"), dict
    ):
        return False
    scores = report.get("scores") if isinstance(report.get("scores"), dict) else {}
    if any(
        float(scores.get(key) or 0) < 4
        for key in (
            "comprehension",
            "progressive_comprehension",
            "dramatic_energy",
            "exchange_cohesion",
            "character_voice",
            "climax_payoff",
        )
    ):
        return False
    issues = report.get("issues") if isinstance(report.get("issues"), list) else []
    if not 1 <= len(issues) <= 9:
        return False
    shots_by_id = {str(shot.id): shot for shot in plan.shots}
    patches: list[tuple[DialogueLine, str, dict[str, Any]]] = []
    for issue in issues:
        if not isinstance(issue, dict):
            return False
        if _canonical_dialogue_issue_code(issue.get("code")) not in {
            "awkward_spoken_line",
            "written_dialogue",
            "unestablished_jargon",
            "repetitive_address_or_term",
        }:
            return False
        if float(issue.get("confidence") or 0) < 0.85:
            return False
        shot_ids = issue.get("shot_ids")
        if not isinstance(shot_ids, list) or len(shot_ids) != 1:
            return False
        quote = str(issue.get("quote") or "").strip()
        replacement = str(issue.get("replacement") or "").strip()
        if not quote or not replacement or quote == replacement or "\n" in replacement:
            return False
        old_compact = re.sub(r"[\s，。！？、；：…—“”‘’\"']+", "", quote)
        new_compact = re.sub(r"[\s，。！？、；：…—“”‘’\"']+", "", replacement)
        if not old_compact or not new_compact:
            return False
        length_ratio = len(new_compact) / len(old_compact)
        if not 0.5 <= length_ratio <= 1.6:
            return False
        if SequenceMatcher(None, old_compact, new_compact).ratio() < 0.45:
            return False
        shot = shots_by_id.get(str(shot_ids[0]).strip())
        if shot is None:
            return False
        matching_lines = [
            line for line in shot.dialogues if str(line.text or "").strip() == quote
        ]
        if len(matching_lines) != 1:
            return False
        patches.append((matching_lines[0], replacement, issue))
    for line, replacement, _issue in patches:
        line.text = replacement
        if getattr(line, "text_en", ""):
            line.text_en = ""
        line.text_zh = ""
        line.spoken_language = ""
    run_dir_value = options.get("_run_dir")
    if run_dir_value:
        report_path = (
            Path(str(run_dir_value)).resolve()
            / "reports"
            / "dialogue_director_exact_naturalness_repair.json"
        )
        ensure_dir(report_path.parent)
        write_json(
            report_path,
            {
                "repair_type": "deterministic_exact_native_line",
                "rewrite_count": len(patches),
                "rewrites": [
                    {
                        "shot_ids": issue.get("shot_ids"),
                        "quote": issue.get("quote"),
                        "replacement": replacement,
                        "confidence": issue.get("confidence"),
                    }
                    for _line, replacement, issue in patches
                ],
            },
        )
    return True


def _dialogue_review_needs_evidence_only_retry(error: Exception) -> bool:
    """Distinguish a critic citation defect from an authored story defect.

    A reviewer can score every dimension as passing, return no issues, yet
    paraphrase one causal quote instead of copying it verbatim.  The
    deterministic evidence gate must not accept that unsupported citation,
    but the correct recovery is to ask the critic for exact evidence once—not
    to rewrite an already passing story.
    """

    report = _dialogue_quality_error_report(error)
    if report is None:
        return False
    scores = report.get("scores") if isinstance(report.get("scores"), dict) else {}
    required_scores = (
        "comprehension",
        "progressive_comprehension",
        "dramatic_energy",
        "natural_dialogue",
        "exchange_cohesion",
        "character_voice",
        "climax_payoff",
    )
    issues = report.get("issues") if isinstance(report.get("issues"), list) else None
    return bool(
        issues == []
        and report.get("premium_quality_gap") is False
        and all(float(scores.get(key) or 0) >= 4 for key in required_scores)
        and report.get("prefix_checks_complete") is True
        and report.get("evidence_complete") is True
        and report.get("relationship_turn_complete") is True
        and report.get("payoff_callback_complete") is True
        and report.get("memorable_line_complete") is True
        and report.get("protagonist_agency_complete") is True
        and report.get("voice_contrast_complete") is True
        and report.get("written_lines_complete") is True
        and report.get("relationship_anchors_complete") is True
        and report.get("causal_bridges_complete") is False
        and not report.get("listener_load_violations")
        and int(report.get("pressure_shift_count") or 0)
        >= int(report.get("required_pressure_shift_count") or 0)
    )


_DIALOGUE_ISSUE_CODE_ALIASES = {
    # Reviewers use both labels for the same surface defect: a character
    # recites the theme as a neat slogan instead of pursuing an in-scene
    # action.  Canonicalizing the vocabulary keeps orchestration decisions
    # stable without teaching the writer anything about a particular story.
    "theme_slogan_dialogue": "theme_statement_dialogue",
    # Both labels describe a missing audible bridge between two already
    # authored locations or time blocks; neither requires a new story.
    "unclear_scene_transition": "scene_transition_gap",
}


def _canonical_dialogue_issue_code(value: Any) -> str:
    """Normalize critic labels before they control repair orchestration."""
    code = str(value or "").strip().lower().replace("-", "_")
    return _DIALOGUE_ISSUE_CODE_ALIASES.get(code, code)


def _dialogue_review_allows_local_repair(
    error: Exception,
    *,
    shot_count: int | None = None,
) -> bool:
    prefix = "Dialogue-only story quality gate failed: "
    message = str(error)
    if prefix not in message:
        return False
    try:
        report = json.loads(message.split(prefix, 1)[1])
    except (TypeError, ValueError, json.JSONDecodeError):
        return False
    scores = report.get("scores") if isinstance(report.get("scores"), dict) else {}
    issues = report.get("issues") if isinstance(report.get("issues"), list) else []
    if str(report.get("review_mode") or "").strip() == "atomic_v1":
        target_shots = {
            str(shot_id).strip()
            for issue in issues
            if isinstance(issue, dict) and isinstance(issue.get("shot_ids"), list)
            for shot_id in issue["shot_ids"]
            if str(shot_id).strip()
        }
        allowed_codes = {
            "comprehension_gap",
            "causal_bridge_missing",
            "exchange_disconnect",
            "missing_goal_or_stakes",
            "missing_relationship_context",
            "unclear_reference",
            "awkward_spoken_line",
            "written_dialogue",
            "unestablished_jargon",
            "repetitive_address_or_term",
            "semantic_repetition",
            "repetitive_tactic_loop",
        }
        issue_codes = {
            _canonical_dialogue_issue_code(issue.get("code"))
            for issue in issues
            if isinstance(issue, dict)
        }
        return bool(
            1 <= len(issues) <= 6
            and 1 <= len(target_shots) <= 8
            and issue_codes
            and issue_codes <= allowed_codes
            and all(
                isinstance(issue, dict)
                and str(issue.get("quote") or "").strip()
                and str(issue.get("repair_goal") or "").strip()
                for issue in issues
            )
        )
    # A premium miss caused only by one or two precisely located wording/payoff
    # lines is still a line defect, not a broken 20-shot story.  Let the
    # speaker/shot-locked director replace those lines, then require the
    # existing post-repair blind audit.  Re-sampling the whole story previously
    # discarded sound setup, spent another 1-2 minutes, and could introduce
    # unrelated evidence bugs.  Structural premium issues remain ineligible.
    premium_line_codes = {
        "awkward_spoken_line",
        "written_dialogue",
        "written_lines",
        "wording",
        "theme_statement_dialogue",
        "generic_payoff_line",
        "forced_callback",
        "repetitive_callback",
        "listener_load",
        "listener_load_overflow",
        "listener_load_violations",
        "information_bundle",
        "compressed_evidence_dump",
        "evidence_bundle",
        "exposition_bundle",
        "exposition_dump",
        "overloaded_line",
        "unsupported_knowledge_reveal",
        "relationship_anchor_missing",
        "causal_bridge_missing",
        "missing_causal_bridge",
        "scene_transition_gap",
        "unclear_reference",
    }
    premium_issue_codes = {
        _canonical_dialogue_issue_code(item.get("code"))
        for item in issues
        if isinstance(item, dict)
    }
    premium_target_shots = {
        str(shot_id).strip()
        for item in issues
        if isinstance(item, dict) and isinstance(item.get("shot_ids"), list)
        for shot_id in item["shot_ids"]
        if str(shot_id).strip()
    }
    premium_listener_load_codes = {
        "listener_load",
        "listener_load_overflow",
        "listener_load_violations",
        "information_bundle",
        "compressed_evidence_dump",
        "evidence_bundle",
        "exposition_bundle",
        "exposition_dump",
        "overloaded_line",
    }
    premium_line_target_limit = (
        6 if premium_issue_codes & premium_listener_load_codes else 2
    )
    # A table read can confirm the complete story spine while finding that a
    # small cluster of already-authored lines introduces evidence too quickly.
    # That is an audible exposition defect, not a reason to discard and sample
    # a second screenplay.  Keep the repair bounded to the cited shots and
    # speakers, require every structural score to be competent, and let the
    # caller run a fresh blind review before accepting it.  This deliberately
    # does not admit vague "make it more exciting" feedback.
    evidence = report.get("evidence") if isinstance(report.get("evidence"), dict) else {}
    listener_load_violations = report.get("listener_load_violations")
    if not isinstance(listener_load_violations, list):
        listener_load_violations = evidence.get("listener_load_violations")
    audible_comprehension_codes = {
        "comprehension_gap",
        "listener_load",
        "listener_load_overflow",
        "listener_load_violations",
        "information_bundle",
        "compressed_evidence_dump",
        "evidence_bundle",
        "exposition_bundle",
        "exposition_dump",
        "overloaded_line",
        "written_dialogue",
        "written_lines",
        "awkward_spoken_line",
        "wording",
        "unclear_reference",
        "unsupported_knowledge_reveal",
        "causal_bridge_missing",
        "missing_causal_bridge",
    }
    bounded_audible_comprehension_gap = bool(
        1 <= len(issues) <= 5
        and premium_issue_codes
        and premium_issue_codes <= audible_comprehension_codes
        and bool(
            premium_issue_codes
            & {
                "comprehension_gap",
                "listener_load",
                "listener_load_overflow",
                "listener_load_violations",
            }
        )
        and 1 <= len(premium_target_shots) <= 8
        and all(
            isinstance(item, dict)
            and isinstance(item.get("shot_ids"), list)
            and 1 <= len(item["shot_ids"]) <= 4
            and str(item.get("repair_goal") or "").strip()
            for item in issues
        )
        and not report.get("hard_failures")
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("progressive_comprehension") or 0),
            float(scores.get("dramatic_energy") or 0),
            float(scores.get("exchange_cohesion") or 0),
            float(scores.get("character_voice") or 0),
            float(scores.get("climax_payoff") or 0),
        ) >= 4
        and float(scores.get("natural_dialogue") or 0) >= 3
        and isinstance(listener_load_violations, list)
        and len(listener_load_violations) <= 1
        and (
            all(
                report.get(key) is True
                for key in (
                    "prefix_checks_complete",
                    "evidence_complete",
                    "relationship_turn_complete",
                    "payoff_callback_complete",
                    "memorable_line_complete",
                    "protagonist_agency_complete",
                    "voice_contrast_complete",
                    "written_lines_complete",
                    "relationship_anchors_complete",
                    "causal_bridges_complete",
                )
            )
            or all(
                evidence.get(key)
                for key in (
                    "hook",
                    "pressure_shifts",
                    "relationship_turn",
                    "payoff",
                    "memorable_line",
                    "protagonist_agency",
                    "voice_contrast",
                    "relationship_anchors",
                    "causal_bridges",
                )
            )
        )
    )
    if bounded_audible_comprehension_gap:
        return True
    localized_line_only_premium_gap = bool(
        report.get("premium_quality_gap")
        and 1 <= len(issues) <= 3
        and premium_issue_codes
        and premium_issue_codes <= premium_line_codes
        and 1 <= len(premium_target_shots) <= premium_line_target_limit
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("progressive_comprehension") or 0),
            float(scores.get("dramatic_energy") or 0),
            float(scores.get("exchange_cohesion") or 0),
            float(scores.get("character_voice") or 0),
        ) >= 4
        and float(scores.get("natural_dialogue") or 0) >= 3
        and float(scores.get("climax_payoff") or 0) >= 3
        and (
            float(report.get("premium_quality_score") or 0) >= 12
            or premium_issue_codes == {"generic_payoff_line"}
        )
    )
    if localized_line_only_premium_gap:
        return True
    # A reviewer may give an otherwise strong draft a 12/15 premium score
    # solely because one participant's delayed disclosure lacks a spoken
    # reason.  That is an arc bridge, but it does not require resampling every
    # shot: the line director can clarify the already-implied pressure in the
    # cited exchanges while speakers, events, evidence and actions stay
    # locked.  Keep this deliberately narrow and require a fresh blind audit
    # below; broader motivation failures still take the structural path.
    localized_motivation_bridge_gap = bool(
        report.get("premium_quality_gap")
        and len(issues) == 1
        and premium_issue_codes == {"motivation_gap"}
        and 1 <= len(premium_target_shots) <= 4
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("progressive_comprehension") or 0),
            float(scores.get("dramatic_energy") or 0),
            float(scores.get("natural_dialogue") or 0),
            float(scores.get("exchange_cohesion") or 0),
            float(scores.get("character_voice") or 0),
            float(scores.get("climax_payoff") or 0),
        ) >= 4
        and float(report.get("premium_quality_score") or 0) >= 12
    )
    if localized_motivation_bridge_gap:
        return True
    premium_target_positions = {
        int(match.group(1))
        for shot_id in premium_target_shots
        if (match := re.fullmatch(r"shot_(\d+)", shot_id))
    }
    # Prefer topology over the reviewer's wording.  After the event graph is
    # sound, a critic may name a localized closing defect with a new code we
    # have never seen.  If every issue is confined to the final 30%, all
    # comprehension/cohesion/voice scores already pass, and the weaker scores
    # are still at least competent, a speaker/shot-locked line repair is safer
    # and faster than sampling a new complete story.  The caller always runs a
    # fresh blind audit because at least one structural score is below four;
    # if the missing action truly requires a new event, that audit remains
    # fail-closed.  Requiring the real shot count avoids inferring "tail" from
    # only the critic's cited ids.
    resolved_shot_count = max(0, int(shot_count or 0))
    hard_failures = report.get("hard_failures")
    tail_start = max(1, math.ceil(resolved_shot_count * 0.7))
    generic_localized_tail_gap = bool(
        resolved_shot_count >= 3
        and 1 <= len(issues) <= 4
        and 1 <= len(premium_target_positions) <= 6
        and all(1 <= position <= resolved_shot_count for position in premium_target_positions)
        and min(premium_target_positions) >= tail_start
        and all(
            isinstance(item, dict)
            and isinstance(item.get("shot_ids"), list)
            and 1 <= len(item["shot_ids"]) <= 4
            and str(item.get("repair_goal") or "").strip()
            for item in issues
        )
        and not hard_failures
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("progressive_comprehension") or 0),
            float(scores.get("exchange_cohesion") or 0),
            float(scores.get("character_voice") or 0),
        ) >= 4
        and min(
            float(scores.get("dramatic_energy") or 0),
            float(scores.get("natural_dialogue") or 0),
            float(scores.get("climax_payoff") or 0),
        ) >= 3
        and any(
            float(scores.get(key) or 0) < 4
            for key in ("dramatic_energy", "climax_payoff")
        )
        and float(report.get("premium_quality_score") or 0) >= 10
    )
    if generic_localized_tail_gap:
        return True
    # A critic can score an otherwise sound story 3 on payoff because the
    # existing final exchange does not explicitly say who executes the choice,
    # what it acts on, or what the protagonist loses.  The scoped director
    # already has dedicated climax_action_gap rules and cannot add shots,
    # people, evidence, assets, or speakers.  Allow one tail-only patch, then
    # require the normal post-repair blind review; failure still escalates to
    # the full structural rewrite, so this saves time without lowering the bar.
    localized_climax_execution_gap = bool(
        report.get("premium_quality_gap")
        and 1 <= len(issues) <= 2
        and premium_issue_codes
        and premium_issue_codes <= {
            "climax_action_gap",
            "unresolved_immediate_goal",
        }
        # Reviewers commonly cite the complete five- or six-shot closing exchange
        # even when only the final promise/confirmation line is missing.  The
        # director remains speaker/shot locked and a blind delta audit is
        # mandatory, so this is still a bounded expression repair rather than
        # permission to invent a new climax.
        and 1 <= len(premium_target_positions) <= 6
        and min(premium_target_positions)
        >= max(1, math.ceil(max(premium_target_positions) * 0.7))
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("progressive_comprehension") or 0),
            float(scores.get("dramatic_energy") or 0),
            float(scores.get("natural_dialogue") or 0),
            float(scores.get("exchange_cohesion") or 0),
            float(scores.get("character_voice") or 0),
        ) >= 4
        and float(scores.get("climax_payoff") or 0) >= 3
        and float(report.get("premium_quality_score") or 0) >= 11
    )
    if localized_climax_execution_gap:
        return True
    # Reviewers sometimes cite the complete seven-shot closing exchange for a
    # single missing execution confirmation, then the spoken-language critic
    # adds one exact wording defect elsewhere. The authored climax is already
    # present; the audience merely cannot hear that the protagonist personally
    # completed it. Treat this as one bounded tail patch rather than a full
    # story resample. Only the climax targets (not the companion wording line)
    # must be in the closing 30%, and a fresh post-repair review remains
    # mandatory because climax_payoff scored below four.
    tail_execution_wording_codes = {
        "climax_action_gap",
        "unresolved_immediate_goal",
        "awkward_spoken_line",
        "written_dialogue",
        "written_lines",
        "wording",
    }
    tail_execution_positions = {
        int(match.group(1))
        for item in issues
        if isinstance(item, dict)
        and str(item.get("code") or "").strip().lower()
        in {"climax_action_gap", "unresolved_immediate_goal"}
        and isinstance(item.get("shot_ids"), list)
        for shot_id in item["shot_ids"]
        if (match := re.fullmatch(r"shot_(\d+)", str(shot_id).strip()))
    }
    localized_tail_execution_and_wording_gap = bool(
        report.get("premium_quality_gap")
        and 1 <= len(issues) <= 3
        and "climax_action_gap" in premium_issue_codes
        and premium_issue_codes <= tail_execution_wording_codes
        and 1 <= len(tail_execution_positions) <= 7
        and min(tail_execution_positions)
        >= max(1, math.ceil(max(tail_execution_positions) * 0.7))
        and 1 <= len(premium_target_positions) <= 8
        and all(
            isinstance(item, dict)
            and isinstance(item.get("shot_ids"), list)
            and any(str(shot_id).strip() for shot_id in item["shot_ids"])
            and str(item.get("repair_goal") or "").strip()
            for item in issues
        )
        and not report.get("hard_failures")
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("progressive_comprehension") or 0),
            float(scores.get("dramatic_energy") or 0),
            float(scores.get("exchange_cohesion") or 0),
            float(scores.get("character_voice") or 0),
        ) >= 4
        and float(scores.get("natural_dialogue") or 0) >= 3
        and float(scores.get("climax_payoff") or 0) >= 3
        and float(report.get("premium_quality_score") or 0) >= 11
    )
    if localized_tail_execution_and_wording_gap:
        return True
    # Do not make the reviewer's evolving vocabulary decide whether a clearly
    # bounded closing execution defect resamples the whole story.  If the
    # critic locates every issue in one closing block, explicitly includes a
    # climax action gap, and all comprehension/cohesion/voice scores already
    # pass, the line director may make the existing executor and cost audible.
    # This covers labels such as protagonist_displaced without hard-coding
    # each future synonym. It remains fail-closed for early/cross-story gaps,
    # hard failures, missing targets, or a failed fresh post-repair audit.
    localized_premium_tail_execution_gap = bool(
        report.get("premium_quality_gap")
        and 1 <= len(issues) <= 3
        and "climax_action_gap" in premium_issue_codes
        and 1 <= len(premium_target_positions) <= 6
        and min(premium_target_positions)
        >= max(1, math.ceil(max(premium_target_positions) * 0.7))
        and all(
            isinstance(item, dict)
            and isinstance(item.get("shot_ids"), list)
            and 1 <= len(item["shot_ids"]) <= 4
            and str(item.get("repair_goal") or "").strip()
            for item in issues
        )
        and not report.get("hard_failures")
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("progressive_comprehension") or 0),
            float(scores.get("exchange_cohesion") or 0),
            float(scores.get("character_voice") or 0),
        ) >= 4
        and min(
            float(scores.get("dramatic_energy") or 0),
            float(scores.get("natural_dialogue") or 0),
            float(scores.get("climax_payoff") or 0),
        ) >= 3
        and float(report.get("premium_quality_score") or 0) >= 10
    )
    if localized_premium_tail_execution_gap:
        return True
    # A complete, understandable story can still phrase the closing decision
    # as though an unestablished person has authority to execute it.  When the
    # critic simultaneously locates the missing executor/permission bridge and
    # only surface-language defects in one bounded closing block, this is a
    # dialogue repair rather than grounds to discard the whole screenplay.
    # The scoped director may only rewrite the cited speakers/lines, and the
    # normal blind post-repair review must still pass before production.
    authority_execution_wording_codes = {
        "unsupported_authority",
        "climax_action_gap",
        "unresolved_immediate_goal",
        "awkward_spoken_line",
        "written_dialogue",
        "written_lines",
        "wording",
        "theme_statement_dialogue",
        "generic_payoff_line",
    }
    authority_execution_positions = {
        int(match.group(1))
        for item in issues
        if isinstance(item, dict)
        and _canonical_dialogue_issue_code(item.get("code"))
        in {"unsupported_authority", "climax_action_gap", "unresolved_immediate_goal"}
        and isinstance(item.get("shot_ids"), list)
        for shot_id in item["shot_ids"]
        if (match := re.fullmatch(r"shot_(\d+)", str(shot_id).strip()))
    }
    localized_authority_execution_and_wording_gap = bool(
        report.get("premium_quality_gap")
        and 2 <= len(issues) <= 6
        and {"unsupported_authority", "climax_action_gap"} <= premium_issue_codes
        and premium_issue_codes <= authority_execution_wording_codes
        and 1 <= len(authority_execution_positions) <= 6
        and 1 <= len(premium_target_positions) <= 8
        and min(authority_execution_positions)
        >= max(1, math.ceil(max(premium_target_positions) * 0.65))
        and all(
            isinstance(item, dict)
            and isinstance(item.get("shot_ids"), list)
            and 1 <= len(item["shot_ids"]) <= 4
            and str(item.get("repair_goal") or "").strip()
            for item in issues
        )
        and not report.get("hard_failures")
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("progressive_comprehension") or 0),
            float(scores.get("dramatic_energy") or 0),
            float(scores.get("exchange_cohesion") or 0),
            float(scores.get("character_voice") or 0),
        ) >= 4
        and float(scores.get("natural_dialogue") or 0) >= 3
        and float(scores.get("climax_payoff") or 0) >= 3
        and float(report.get("premium_quality_score") or 0) >= 10
        and all(
            report.get(key) is True
            for key in (
                "prefix_checks_complete",
                "evidence_complete",
                "relationship_turn_complete",
                "payoff_callback_complete",
                "protagonist_agency_complete",
                "relationship_anchors_complete",
                "causal_bridges_complete",
            )
        )
    )
    if localized_authority_execution_and_wording_gap:
        return True
    # After the execution bridge is repaired, a blind re-review may correctly
    # clear climax_action_gap while retaining one localized authority sentence
    # plus nearby spoken-language defects.  Keep that second pass scoped to the
    # cited lines as well; requiring the already-complete story spine prevents
    # this from masking a genuinely missing role or event.
    authority_wording_codes = authority_execution_wording_codes - {
        "climax_action_gap",
        "unresolved_immediate_goal",
    }
    localized_authority_and_wording_gap = bool(
        report.get("premium_quality_gap")
        and 1 <= len(issues) <= 5
        and "unsupported_authority" in premium_issue_codes
        and premium_issue_codes <= authority_wording_codes
        and 1 <= len(premium_target_positions) <= 6
        and all(
            isinstance(item, dict)
            and isinstance(item.get("shot_ids"), list)
            and 1 <= len(item["shot_ids"]) <= 4
            and str(item.get("repair_goal") or "").strip()
            for item in issues
        )
        and not report.get("hard_failures")
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("progressive_comprehension") or 0),
            float(scores.get("dramatic_energy") or 0),
            float(scores.get("exchange_cohesion") or 0),
            float(scores.get("character_voice") or 0),
        ) >= 4
        and float(scores.get("natural_dialogue") or 0) >= 3
        and float(scores.get("climax_payoff") or 0) >= 3
        and float(report.get("premium_quality_score") or 0) >= 10
        and all(
            report.get(key) is True
            for key in (
                "prefix_checks_complete",
                "evidence_complete",
                "relationship_turn_complete",
                "payoff_callback_complete",
                "protagonist_agency_complete",
                "relationship_anchors_complete",
                "causal_bridges_complete",
            )
        )
    )
    if localized_authority_and_wording_gap:
        return True
    # A complete closing action can be present on screen while the spoken
    # chain omits one practical link: who triggers the alert/payment/access,
    # why it can take effect inside the deadline, and who confirms the result.
    # The story critic then reports both climax_action_gap and
    # deadline_mechanism_gap, while the parallel native-language pass may add
    # several exact wording defects elsewhere.  None of those defects requires
    # resampling the cast, event graph or twenty-four shots.  Permit one
    # speaker/shot-locked patch when the mechanism targets are confined to the
    # closing 40%, all other structure already scores four, and every issue is
    # concretely located.  A fresh post-repair blind audit remains mandatory;
    # if the event itself is missing, that audit fails and the existing single
    # structural rewrite still runs.
    deadline_action_wording_codes = {
        "climax_action_gap",
        "deadline_mechanism_gap",
        "unresolved_immediate_goal",
        "awkward_spoken_line",
        "written_dialogue",
        "written_lines",
        "wording",
        "theme_statement_dialogue",
        "generic_payoff_line",
    }
    deadline_action_positions = {
        int(match.group(1))
        for item in issues
        if isinstance(item, dict)
        and str(item.get("code") or "").strip().lower()
        in {"climax_action_gap", "deadline_mechanism_gap", "unresolved_immediate_goal"}
        and isinstance(item.get("shot_ids"), list)
        for shot_id in item["shot_ids"]
        if (match := re.fullmatch(r"shot_(\d+)", str(shot_id).strip()))
    }
    localized_deadline_action_chain_and_wording = bool(
        report.get("premium_quality_gap")
        and 2 <= len(issues) <= 8
        and {"climax_action_gap", "deadline_mechanism_gap"}
        <= premium_issue_codes
        and premium_issue_codes <= deadline_action_wording_codes
        and 1 <= len(deadline_action_positions) <= 6
        and 1 <= len(premium_target_positions) <= 8
        and min(deadline_action_positions)
        >= max(1, math.ceil(max(premium_target_positions) * 0.6))
        and all(
            isinstance(item, dict)
            and isinstance(item.get("shot_ids"), list)
            and 1 <= len(item["shot_ids"]) <= 3
            and str(item.get("repair_goal") or "").strip()
            for item in issues
        )
        and not report.get("hard_failures")
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("progressive_comprehension") or 0),
            float(scores.get("dramatic_energy") or 0),
            float(scores.get("exchange_cohesion") or 0),
            float(scores.get("character_voice") or 0),
        ) >= 4
        and float(scores.get("natural_dialogue") or 0) >= 3
        and float(scores.get("climax_payoff") or 0) >= 3
        and float(report.get("premium_quality_score") or 0) >= 11
    )
    if localized_deadline_action_chain_and_wording:
        return True
    # A strong draft can have one bounded setup/execution chain that the
    # reviewer describes with several issue records: an early character uses
    # knowledge before its source is spoken, a mid-story line fails to name
    # the executable action, and one or two cited lines are still written
    # rather than spoken.  Those records can cover six or seven shots even
    # though the story, cast, evidence and shot graph are already sound.  A
    # complete 20-24 shot resample cost 1-3 minutes in this situation and
    # introduced unrelated changes.  Let the shot/speaker-locked director
    # repair the cited bridge, then require the existing fresh blind audit.
    # Keep this deliberately narrower than a generic climax exception: the
    # critic must identify both ends of the same knowledge-to-action bridge,
    # every issue must have exact targets, the action setup cannot reach back
    # into the opening premise, and all unaffected structural scores must
    # already pass.  If the delta audit still fails, the caller retains the
    # one full critic-guided rewrite fallback.
    bounded_setup_execution_codes = {
        "unsupported_knowledge_reveal",
        "climax_action_gap",
        "awkward_spoken_line",
        "written_dialogue",
        "written_lines",
        "wording",
    }
    climax_action_positions = {
        int(match.group(1))
        for item in issues
        if isinstance(item, dict)
        and str(item.get("code") or "").strip().lower() == "climax_action_gap"
        and isinstance(item.get("shot_ids"), list)
        for shot_id in item["shot_ids"]
        if (match := re.fullmatch(r"shot_(\d+)", str(shot_id).strip()))
    }
    bounded_setup_execution_bridge = bool(
        report.get("premium_quality_gap")
        and 2 <= len(issues) <= 6
        and {
            "unsupported_knowledge_reveal",
            "climax_action_gap",
        } <= premium_issue_codes
        and premium_issue_codes <= bounded_setup_execution_codes
        and 1 <= len(premium_target_positions) <= 7
        and climax_action_positions
        and min(climax_action_positions)
        >= max(1, math.ceil(max(premium_target_positions) * 0.3))
        and all(
            isinstance(item, dict)
            and isinstance(item.get("shot_ids"), list)
            and 1 <= len(item["shot_ids"]) <= 3
            and str(item.get("repair_goal") or "").strip()
            for item in issues
        )
        and not report.get("hard_failures")
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("dramatic_energy") or 0),
            float(scores.get("exchange_cohesion") or 0),
            float(scores.get("character_voice") or 0),
        ) >= 4
        and min(
            float(scores.get("progressive_comprehension") or 0),
            float(scores.get("natural_dialogue") or 0),
            float(scores.get("climax_payoff") or 0),
        ) >= 3
        and float(report.get("premium_quality_score") or 0) >= 11
    )
    if bounded_setup_execution_bridge:
        return True
    # A single tail-only pressure miss can be an expression defect rather than
    # a broken story: the authored action already transfers custody, access,
    # allegiance, or control, but the spoken exchange does not make the
    # chooser's immediate loss legible. Let the shot/speaker-locked director
    # sharpen only that existing choice, then require a fresh blind audit.
    # Multiple issues, an early target, or weaker comprehension still demand
    # the structural rewrite path.
    localized_tail_pressure_expression_gap = bool(
        report.get("premium_quality_gap")
        and len(issues) == 1
        and premium_issue_codes <= {
            "low_climax_pressure",
            "generic_payoff_line",
        }
        and 1 <= len(premium_target_positions) <= 5
        and min(premium_target_positions)
        >= max(1, math.ceil(max(premium_target_positions) * 0.75))
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("progressive_comprehension") or 0),
            float(scores.get("natural_dialogue") or 0),
            float(scores.get("exchange_cohesion") or 0),
            float(scores.get("character_voice") or 0),
        ) >= 4
        and float(scores.get("dramatic_energy") or 0) >= 3
        and float(scores.get("climax_payoff") or 0) >= 3
        and float(report.get("premium_quality_score") or 0) >= 10
    )
    if localized_tail_pressure_expression_gap:
        return True
    # The same tail expression defect is sometimes reported as one structural
    # pressure code plus one or two wording codes on the closing line.  The
    # authored shots already contain the irreversible action; the table read
    # merely fails to say what the protagonist just surrendered.  Keep the
    # whole repair inside one contiguous closing block and require the usual
    # post-repair audit instead of discarding all twenty shots.
    tail_pressure_wording_codes = {
        "low_climax_pressure",
        "generic_payoff_line",
        "awkward_spoken_line",
        "written_dialogue",
        "written_lines",
        "wording",
        "theme_statement_dialogue",
    }
    localized_tail_pressure_and_wording_gap = bool(
        report.get("premium_quality_gap")
        and 1 <= len(issues) <= 3
        and "low_climax_pressure" in premium_issue_codes
        and premium_issue_codes <= tail_pressure_wording_codes
        and 1 <= len(premium_target_positions) <= 6
        and min(premium_target_positions)
        >= max(1, math.ceil(max(premium_target_positions) * 0.7))
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("progressive_comprehension") or 0),
            float(scores.get("exchange_cohesion") or 0),
            float(scores.get("character_voice") or 0),
        ) >= 4
        and min(
            float(scores.get("dramatic_energy") or 0),
            float(scores.get("natural_dialogue") or 0),
            float(scores.get("climax_payoff") or 0),
        ) >= 3
        and float(report.get("premium_quality_score") or 0) >= 10
    )
    if localized_tail_pressure_and_wording_gap:
        return True
    # Some first drafts already contain the complete event graph, causal
    # anchors, protagonist action and payoff, but the table read cannot infer
    # those facts from speech alone because several existing lines fail to say
    # where evidence came from or who performs the closing action.  A bounded
    # speaker/shot-locked dialogue pass can make those authored actions audible
    # without sampling a new screenplay.  Require a fully evidenced spine,
    # exact repair targets, competent (>=3) scores, and a mandatory blind audit
    # after repair.  Pure taste notes and missing-event reports remain outside
    # this path.
    complete_spine_fields = (
        "prefix_checks_complete",
        "evidence_complete",
        "relationship_turn_complete",
        "payoff_callback_complete",
        "memorable_line_complete",
        "protagonist_agency_complete",
        "voice_contrast_complete",
        "written_lines_complete",
        "relationship_anchors_complete",
        "causal_bridges_complete",
    )
    audible_spine_repair_codes = {
        "comprehension_gap",
        "unsupported_knowledge_reveal",
        "unclear_evidence_source",
        "evidence_meaning_delayed",
        "unclear_reference",
        "causal_bridge_missing",
        "missing_causal_bridge",
        "scene_transition_gap",
        "late_role_establishment",
        "listener_load",
        "listener_load_overflow",
        "listener_load_violations",
        "climax_action_gap",
        "unresolved_immediate_goal",
        "written_dialogue",
        "written_lines",
        "awkward_spoken_line",
        "wording",
    }
    resolved_shot_count = max(1, int(shot_count or 0))
    locked_audible_spine_gap = bool(
        report.get("premium_quality_gap")
        and 1 <= len(issues) <= 5
        and premium_issue_codes
        and premium_issue_codes <= audible_spine_repair_codes
        and premium_issue_codes
        & {
            "unsupported_knowledge_reveal",
            "comprehension_gap",
            "unclear_evidence_source",
            "evidence_meaning_delayed",
            "unclear_reference",
            "causal_bridge_missing",
            "missing_causal_bridge",
            "scene_transition_gap",
            "late_role_establishment",
            "listener_load",
            "listener_load_overflow",
            "listener_load_violations",
            "climax_action_gap",
            "unresolved_immediate_goal",
        }
        and 1 <= len(premium_target_shots) <= min(14, resolved_shot_count)
        and all(
            isinstance(item, dict)
            and isinstance(item.get("shot_ids"), list)
            and 1 <= len(item["shot_ids"]) <= 8
            and str(item.get("repair_goal") or "").strip()
            for item in issues
        )
        and not report.get("hard_failures")
        and all(report.get(field) is True for field in complete_spine_fields)
        and (
            not isinstance(report.get("listener_load_violations"), list)
            or len(report.get("listener_load_violations") or []) <= 1
        )
        and int(report.get("pressure_shift_count") or 0)
        >= int(report.get("required_pressure_shift_count") or 0)
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("progressive_comprehension") or 0),
            float(scores.get("dramatic_energy") or 0),
            float(scores.get("natural_dialogue") or 0),
            float(scores.get("climax_payoff") or 0),
        ) >= 3
        and min(
            float(scores.get("exchange_cohesion") or 0),
            float(scores.get("character_voice") or 0),
        ) >= 3
    )
    if locked_audible_spine_gap:
        return True
    # A merely competent 4/4/4 story needs a new sequence of actions, not a
    # handful of synonym swaps. Keep this out of the line-only repair path so
    # the caller can perform one critic-guided structural rewrite.
    if bool(report.get("premium_quality_gap")):
        return False
    # After a structural pass, a reviewer can find that the story now makes
    # sense but the final exchange still spends too many lines explaining the
    # answer or fails to state the already-authored change of custody/choice.
    # This is safely repairable in dialogue when it is confined to the tail:
    # the director may compress and sharpen those exact lines, but cannot add
    # shots, actions, evidence, speakers, or assets.  The caller requires a
    # fresh post-repair blind audit because both energy and payoff scored 3.
    tail_resolution_codes = {
        "predictable_resolution",
        "low_climax_pressure",
        "unresolved_immediate_goal",
        "generic_payoff_line",
    }
    premium_target_positions = {
        int(match.group(1))
        for shot_id in premium_target_shots
        if (match := re.fullmatch(r"shot_(\d+)", shot_id))
    }
    localized_tail_resolution_gap = bool(
        1 <= len(issues) <= 3
        and premium_issue_codes
        and premium_issue_codes <= tail_resolution_codes
        and 1 <= len(premium_target_positions) <= 6
        and min(premium_target_positions)
        >= max(1, math.ceil(max(premium_target_positions) * 0.7))
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("progressive_comprehension") or 0),
            float(scores.get("natural_dialogue") or 0),
            float(scores.get("exchange_cohesion") or 0),
            float(scores.get("character_voice") or 0),
        ) >= 4
        and float(scores.get("dramatic_energy") or 0) >= 3
        and float(scores.get("climax_payoff") or 0) >= 3
        and float(report.get("premium_quality_score") or 0) >= 10
    )
    if localized_tail_resolution_gap:
        return True
    hard_failures = report.get("hard_failures")
    if isinstance(hard_failures, list) and 1 <= len(hard_failures) <= 2:
        locally_repairable_hard_codes = {"dialogue_dominated_by_long_exposition"}
        hard_codes = {
            str(item.get("code") or "").strip().lower()
            for item in hard_failures
            if isinstance(item, dict)
        }
        hard_failures_localized = all(
            isinstance(item, dict)
            and isinstance(item.get("shot_ids"), list)
            and any(str(shot_id).strip() for shot_id in item["shot_ids"])
            for item in hard_failures
        )
        if (
            hard_codes
            and hard_codes <= locally_repairable_hard_codes
            and hard_failures_localized
        ):
            return True
    # A local line pass cannot repair a missing story spine, broken exchange,
    # weak dramatic progression, or an unearned climax.
    structural_scores = (
        "comprehension",
        "progressive_comprehension",
        "dramatic_energy",
        "exchange_cohesion",
        "climax_payoff",
    )
    localized_issues = bool(
        isinstance(issues, list)
        and 1 <= len(issues) <= 5
        and all(
            isinstance(issue, dict)
            and isinstance(issue.get("shot_ids"), list)
            and any(str(shot_id).strip() for shot_id in issue["shot_ids"])
            for issue in issues
        )
    )
    if any(float(scores.get(key) or 0) < 4 for key in structural_scores):
        # Missing relationship anchors, an adjacent causal bridge, or one
        # overloaded exchange can lower comprehension even when the story
        # spine and payoff are sound. Those are line-level defects: repair the
        # critic's explicit shots instead of regenerating the complete plan.
        locally_repairable_codes = {
            "relationship_anchor_missing",
            "forced_relationship_exposition",
            "causal_bridge_missing",
            "listener_load",
            "listener_load_overflow",
            "evidence_meaning_delayed",
            "impossible_evidence_mechanism",
            "unclear_reference",
        }
        issue_codes = {
            _canonical_dialogue_issue_code(issue.get("code"))
            for issue in issues
            if isinstance(issue, dict)
        } if isinstance(issues, list) else set()
        story_spine_scores = ("dramatic_energy", "exchange_cohesion", "climax_payoff")
        known_line_level_repair = bool(
            localized_issues
            and issue_codes
            and issue_codes <= locally_repairable_codes
            and all(float(scores.get(key) or 0) >= 4 for key in story_spine_scores)
        )
        if known_line_level_repair:
            return True
        # These defects can lower dramatic energy even when the event spine is
        # sound: the early line says too much, an exchange repeats one tactic,
        # or a delayed disclosure lacks its already-implied present pressure.
        # They are repairable only when the critic supplies bounded shot ids
        # and every other structural score still passes. This preserves the
        # no-resampling path while preventing a semantic critic from merely
        # rejecting an otherwise usable draft.
        bounded_dramatic_repair_codes = {
            "premature_core_reveal",
            "repetitive_tactic_loop",
            "motivation_gap",
        }
        bounded_companion_codes = locally_repairable_codes | {
            "listener_load_violations",
            "written_dialogue",
            "written_lines",
            "therapy_circle",
        }
        if (
            localized_issues
            and issue_codes & bounded_dramatic_repair_codes
            and issue_codes <= (bounded_dramatic_repair_codes | bounded_companion_codes)
            and float(scores.get("dramatic_energy") or 0) >= 3
            and min(
                float(scores.get("comprehension") or 0),
                float(scores.get("progressive_comprehension") or 0),
                float(scores.get("exchange_cohesion") or 0),
                float(scores.get("climax_payoff") or 0),
            ) >= 4
        ):
            return True
        # Reviewers invent useful, story-specific issue codes (for example
        # unsupported_audio_verification or forced_confession). Do not make
        # code-name vocabulary the reason an otherwise localized defect
        # triggers a fresh 20-shot sample. Exact critic shot ids plus a sound
        # dramatic engine are a safer general boundary: the director may edit
        # only those lines, while speaker/shot/event structure stays frozen.
        repair_shot_ids = _dialogue_repair_target_shot_ids(message)
        return bool(
            localized_issues
            and repair_shot_ids
            and float(scores.get("dramatic_energy") or 0) >= 4
            and min(
                float(scores.get("comprehension") or 0),
                float(scores.get("progressive_comprehension") or 0),
                float(scores.get("exchange_cohesion") or 0),
                float(scores.get("climax_payoff") or 0),
            ) >= 2
        )
    if localized_issues:
        return True
    # A reviewer can mark a functional/expository line in the protected
    # opening or climax while leaving its generic issues array empty. The
    # deterministic gate already supplies exact shot ids in that case, so it
    # is still a safe local dialogue repair, not a reason to regenerate the
    # complete story and every asset dependency.
    protected_functional_ids = report.get("functional_lines_in_opening_or_climax")
    return bool(
        isinstance(issues, list)
        and not issues
        and isinstance(protected_functional_ids, list)
        and 1 <= len(protected_functional_ids) <= 3
        and all(str(shot_id).strip() for shot_id in protected_functional_ids)
    )


def _dialogue_review_requires_post_repair_review(
    error: Exception,
    *,
    shot_count: int,
) -> bool:
    """Re-audit semantic repairs; only known surface wording may skip it."""
    prefix = "Dialogue-only story quality gate failed: "
    message = str(error)
    if prefix not in message:
        return False
    try:
        report = json.loads(message.split(prefix, 1)[1])
    except (TypeError, ValueError, json.JSONDecodeError):
        return False
    scores = report.get("scores") if isinstance(report.get("scores"), dict) else {}
    structural_keys = (
        "comprehension",
        "progressive_comprehension",
        "dramatic_energy",
        "exchange_cohesion",
        "climax_payoff",
    )
    structural_failure = any(
        key in scores and float(scores.get(key) or 0) < 4
        for key in structural_keys
    )
    issues = report.get("issues") if isinstance(report.get("issues"), list) else []
    targeted_shots = set(_dialogue_repair_target_shot_ids(message))
    issue_codes = {
        _canonical_dialogue_issue_code(issue.get("code"))
        for issue in issues
        if isinstance(issue, dict)
    }
    target_positions = {
        int(match.group(1))
        for shot_id in targeted_shots
        if (match := re.fullmatch(r"shot_(\d+)", shot_id))
    }
    surface_wording_codes = {
        "awkward_spoken_line",
        "written_dialogue",
        "written_lines",
        "theme_statement_dialogue",
        "wording",
    }
    premium_semantic_bridge_codes = {
        "unsupported_knowledge_reveal",
        "relationship_anchor_missing",
        "causal_bridge_missing",
        "missing_causal_bridge",
        "unclear_reference",
        "motivation_gap",
    }
    touches_protected_story_edge = any(
        position <= 2 or position > max(2, int(shot_count * 0.75))
        for position in target_positions
    )
    broad_repair = bool(
        len(issues) >= 2
        and len(targeted_shots) > max(3, max(1, int(shot_count)) // 4)
    )
    # Unknown critic labels must fail closed here. They may still use the
    # bounded shot/speaker-locked repair path, but unlike an obvious typo or
    # bookish phrase they can encode relationship, knowledge, causality, or
    # payoff semantics (for example ``relationship_setup_late``). Accepting
    # such a patch without a fresh blind listen left the canonical report in
    # a failed state and made quality depend on luck. Evolving reviewer
    # vocabulary is therefore a reason to verify, not to resample the story.
    semantic_or_unclassified_repair = bool(
        issue_codes and not issue_codes <= surface_wording_codes
    )
    protected_functional_repair = bool(
        not issue_codes and targeted_shots and touches_protected_story_edge
    )
    return (
        structural_failure
        or broad_repair
        or semantic_or_unclassified_repair
        or protected_functional_repair
        or bool(
            report.get("premium_quality_gap")
            and issue_codes & premium_semantic_bridge_codes
        )
        or bool(issue_codes & surface_wording_codes and touches_protected_story_edge)
    )


def _dialogue_post_review_allows_final_line_repair(error: Exception) -> bool:
    """Allow one last scoped wording patch after a broad-repair delta audit."""
    prefix = "Dialogue-only story quality gate failed: "
    message = str(error)
    if prefix not in message:
        return False
    try:
        report = json.loads(message.split(prefix, 1)[1])
    except (TypeError, ValueError, json.JSONDecodeError):
        return False
    if str(report.get("review_mode") or "").strip() == "atomic_v1":
        scores = report.get("scores") if isinstance(report.get("scores"), dict) else {}
        issues = report.get("issues") if isinstance(report.get("issues"), list) else []
        localized_codes = {
            "awkward_spoken_line",
            "written_dialogue",
            "unestablished_jargon",
            "repetitive_address_or_term",
        }
        issue_codes = {
            _canonical_dialogue_issue_code(issue.get("code"))
            for issue in issues
            if isinstance(issue, dict)
        }
        target_ids = _dialogue_repair_target_shot_ids(message)
        return bool(
            1 <= len(issues) <= 6
            and 1 <= len(target_ids) <= 8
            and issue_codes
            and issue_codes <= localized_codes
            and float(scores.get("comprehension") or 0) >= 4
            and float(scores.get("exchange_cohesion") or 0) >= 4
        )
    if report.get("repair_stage") != "post_repair_delta_review":
        return False
    scores = report.get("scores") if isinstance(report.get("scores"), dict) else {}
    issues = report.get("issues") if isinstance(report.get("issues"), list) else []
    issue_codes = {
        _canonical_dialogue_issue_code(issue.get("code"))
        for issue in issues
        if isinstance(issue, dict)
    }
    target_ids = _dialogue_repair_target_shot_ids(message)
    localized_line_codes = {
        "awkward_spoken_line",
        "information_bundle",
        "compressed_evidence_dump",
        "evidence_bundle",
        "exposition_bundle",
        "exposition_dump",
        "overloaded_line",
        "listener_load",
        "listener_load_overflow",
        "listener_load_violations",
        "written_dialogue",
        "written_lines",
        "wording",
        "unclear_reference",
    }
    listener_load_codes = {
        "information_bundle",
        "compressed_evidence_dump",
        "evidence_bundle",
        "exposition_bundle",
        "exposition_dump",
        "overloaded_line",
        "listener_load",
        "listener_load_overflow",
        "listener_load_violations",
    }
    target_positions = sorted(
        int(match.group(1))
        for shot_id in target_ids
        if (match := re.fullmatch(r"shot_(\d+)", shot_id))
    )
    contiguous_listener_block = bool(
        target_positions
        and len(target_positions) == len(target_ids)
        and all(
            right == left + 1
            for left, right in zip(target_positions, target_positions[1:])
        )
    )
    local_target_limit = (
        5
        if issue_codes and issue_codes <= listener_load_codes and contiguous_listener_block
        else 3
    )
    # A delta audit may lower naturalness/exchange to 3 solely because one
    # surviving line still carries two or three facts.  That is not a broken
    # story spine and must not trigger another complete 16-shot draft.  Allow
    # one speaker/shot-locked wording patch when comprehension and payoff are
    # already sound; the director still cannot change events or speakers.
    if (
        issue_codes
        and issue_codes <= localized_line_codes
        and 1 <= len(issues) <= 2
        and 1 <= len(target_ids) <= local_target_limit
        and float(scores.get("comprehension") or 0) >= 4
        and float(scores.get("climax_payoff") or 0) >= 4
        and float(scores.get("natural_dialogue") or 0) >= 3
        and float(scores.get("exchange_cohesion") or 0) >= 3
        and all(
            isinstance(issue, dict)
            and isinstance(issue.get("shot_ids"), list)
            and issue.get("shot_ids")
            for issue in issues
        )
    ):
        return True
    # Reviewers may coin a precise line-level label such as
    # ``term_inconsistency``. Do not make an evolving code vocabulary trigger
    # a complete story rewrite. Exact source quote + shot ids + repair goal is
    # the safer general contract. Unknown codes accepted here receive one
    # additional delta verification after the line patch below.
    evidence_backed_line_issues = bool(
        1 <= len(issues) <= 2
        and 1 <= len(target_ids) <= 3
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("climax_payoff") or 0),
        ) >= 4
        and min(
            float(scores.get("natural_dialogue") or 0),
            float(scores.get("exchange_cohesion") or 0),
        ) >= 3
        and all(
            isinstance(issue, dict)
            and isinstance(issue.get("shot_ids"), list)
            and issue.get("shot_ids")
            and str(issue.get("quote") or "").strip()
            and str(issue.get("repair_goal") or "").strip()
            for issue in issues
        )
    )
    if evidence_backed_line_issues:
        return True
    coupled_deadline_codes = {"deadline_mechanism_gap", "unresolved_immediate_goal"}
    if (
        issue_codes
        and "deadline_mechanism_gap" in issue_codes
        and issue_codes <= coupled_deadline_codes
        and 1 <= len(issues) <= 2
        and 1 <= len(target_ids) <= 6
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("natural_dialogue") or 0),
        ) >= 4
        and float(scores.get("exchange_cohesion") or 0) >= 3
        and float(scores.get("climax_payoff") or 0) >= 3
    ):
        return True
    if any(
        float(scores.get(key) or 0) < 4
        for key in ("comprehension", "exchange_cohesion", "climax_payoff")
    ):
        return False
    allowed_codes = {
        "awkward_spoken_line",
        "forced_callback",
        "repetitive_callback",
        "unclear_reference",
        "written_dialogue",
        "written_lines",
        "wording",
        "theme_statement_dialogue",
    }
    return bool(
        1 <= len(issues) <= 2
        and 1 <= len(target_ids) <= 3
        and all(
            isinstance(issue, dict)
            and str(issue.get("code") or "").strip().lower() in allowed_codes
            and isinstance(issue.get("shot_ids"), list)
            and issue.get("shot_ids")
            for issue in issues
        )
    )


def _dialogue_review_allows_local_outcome_event_repair(
    error: Exception,
    *,
    shot_count: int | None = None,
) -> bool:
    """Allow one transactional tail-event patch for an otherwise sound story.

    This is deliberately narrower than dialogue-only repair.  It covers the
    common case where every authored causal/relationship/payoff invariant has
    passed, but the final exchange still promises to complete the immediate
    goal later (for example, "tonight") instead of showing it completed now.
    The caller may edit only critic-named shots and must rerun the complete
    fidelity and blind-review suite before accepting the candidate.
    """

    prefix = "Dialogue-only story quality gate failed: "
    message = str(error)
    if prefix not in message:
        return False
    try:
        report = json.loads(message.split(prefix, 1)[1])
    except (TypeError, ValueError, json.JSONDecodeError):
        return False
    scores = report.get("scores") if isinstance(report.get("scores"), dict) else {}
    issues = report.get("issues") if isinstance(report.get("issues"), list) else []
    codes = {
        str(item.get("code") or "").strip().lower()
        for item in issues
        if isinstance(item, dict)
    }
    target_ids = {
        str(shot_id).strip()
        for item in issues
        if isinstance(item, dict) and isinstance(item.get("shot_ids"), list)
        for shot_id in item["shot_ids"]
        if str(shot_id).strip()
    }
    positions = {
        int(match.group(1))
        for shot_id in target_ids
        if (match := re.fullmatch(r"shot_(\d+)", shot_id))
    }
    outcome_positions = {
        int(match.group(1))
        for item in issues
        if isinstance(item, dict)
        and str(item.get("code") or "").strip().lower()
        == "unresolved_immediate_goal"
        and isinstance(item.get("shot_ids"), list)
        for shot_id in item["shot_ids"]
        if (match := re.fullmatch(r"shot_(\d+)", str(shot_id).strip()))
    }
    surface_codes = {
        "awkward_spoken_line",
        "written_dialogue",
        "written_lines",
        "wording",
        "uniform_dialogue_rhythm",
    }
    resolved_shot_count = max(0, int(shot_count or 0))
    tail_start = max(1, math.ceil(resolved_shot_count * 0.7))
    # A post-rewrite delta review intentionally returns a compact report and
    # may name the early setup shot together with the unresolved tail shot.
    # It does not repeat the premium/structural booleans from the full review.
    # Salvage one evidence-backed, explicitly named consequence gap with the
    # same transactional local patch instead of discarding the whole story or
    # drawing another full draft.  Keep this narrow: one issue, an
    # ``unresolved_*_consequence`` code, and at least one target in the tail.
    localized_consequence_codes = {
        code
        for code in codes
        if code.startswith("unresolved_") and code.endswith("_consequence")
    }
    if (
        resolved_shot_count >= 3
        and len(issues) == 1
        and codes == localized_consequence_codes
        and len(codes) == 1
        and 1 <= len(target_ids) <= 3
        and len(positions) == len(target_ids)
        and all(1 <= position <= resolved_shot_count for position in positions)
        and positions
        and max(positions) >= tail_start
        and isinstance(issues[0], dict)
        and str(issues[0].get("reason") or "").strip()
        and str(issues[0].get("repair_goal") or "").strip()
        and float(scores.get("comprehension") or 0) >= 3
        and float(scores.get("natural_dialogue") or 0) >= 4
        and float(scores.get("exchange_cohesion") or 0) >= 4
        and float(scores.get("climax_payoff") or 0) >= 3
    ):
        return True
    structural_evidence_keys = (
        "prefix_checks_complete",
        "evidence_complete",
        "relationship_turn_complete",
        "payoff_callback_complete",
        "memorable_line_complete",
        "protagonist_agency_complete",
        "voice_contrast_complete",
        "relationship_anchors_complete",
        "causal_bridges_complete",
    )
    # A full structural rewrite can leave two or three precisely located
    # event deltas: for example, one already-authored clue is not made audible
    # before a character uses it, while the closing opponent yields without
    # one explicit change of condition.  These are not reasons to discard a
    # second complete 20-30 shot plan.  When every story-spine invariant has
    # already passed, let the event-capable local director patch only the
    # critic-cited shots and then rerun fidelity plus the complete blind
    # review.  The boundary is topology- and score-based rather than tied to a
    # title, genre, role, or particular reviewer vocabulary.
    bounded_event_target_limit = max(4, math.ceil(resolved_shot_count * 0.35))
    bounded_multi_issue_event_delta = bool(
        resolved_shot_count >= 6
        and 2 <= len(issues) <= 3
        and codes
        and bool(codes - surface_codes)
        and 1 <= len(target_ids) <= bounded_event_target_limit
        and len(positions) == len(target_ids)
        and all(1 <= position <= resolved_shot_count for position in positions)
        and all(
            isinstance(item, dict)
            and isinstance(item.get("shot_ids"), list)
            and 1 <= len(item["shot_ids"]) <= 4
            and str(item.get("repair_goal") or "").strip()
            for item in issues
        )
        and not report.get("hard_failures")
        and all(report.get(key) is True for key in structural_evidence_keys)
        and not report.get("listener_load_violations")
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("progressive_comprehension") or 0),
            float(scores.get("exchange_cohesion") or 0),
            float(scores.get("character_voice") or 0),
        ) >= 4
        and min(
            float(scores.get("dramatic_energy") or 0),
            float(scores.get("natural_dialogue") or 0),
            float(scores.get("climax_payoff") or 0),
        ) >= 3
        and float(report.get("premium_quality_score") or 0) >= 10
    )
    if bounded_multi_issue_event_delta:
        return True
    # A full review can cite the opening shot only to identify the promise
    # that the closing block failed to cash (for example, a character is
    # locked in at shot 1 but the final exchange never says that the door was
    # actually opened).  That topology is still one bounded climax delta, not
    # a cross-story rewrite.  Permit exactly the paired action/outcome defect,
    # plus optional surface wording issues, when every event target lies in
    # either the opening setup or the final 30%.  The event-capable director
    # remains shot/speaker locked and the caller reruns fidelity plus the full
    # blind audit, so an invented key, permission, witness, or mechanism will
    # still fail closed.
    opening_end = max(1, math.ceil(resolved_shot_count * 0.25))
    event_codes = {"climax_action_gap", "unresolved_immediate_goal"}
    event_positions = {
        int(match.group(1))
        for item in issues
        if isinstance(item, dict)
        and str(item.get("code") or "").strip().lower() in event_codes
        and isinstance(item.get("shot_ids"), list)
        for shot_id in item["shot_ids"]
        if (match := re.fullmatch(r"shot_(\d+)", str(shot_id).strip()))
    }
    opening_promise_tail_execution_delta = bool(
        resolved_shot_count >= 8
        and 2 <= len(issues) <= 4
        and event_codes <= codes
        and codes <= (event_codes | surface_codes)
        and 1 <= len(target_ids) <= max(8, math.ceil(resolved_shot_count * 0.4))
        and len(positions) == len(target_ids)
        and event_positions
        and max(event_positions) >= tail_start
        and all(
            position <= opening_end or position >= tail_start
            for position in event_positions
        )
        and all(
            isinstance(item, dict)
            and isinstance(item.get("shot_ids"), list)
            and 1 <= len(item["shot_ids"]) <= 6
            and str(item.get("repair_goal") or "").strip()
            for item in issues
        )
        and not report.get("hard_failures")
        and all(
            report.get(key) is True
            for key in (
                "prefix_checks_complete",
                "evidence_complete",
                "relationship_turn_complete",
                "payoff_callback_complete",
                "protagonist_agency_complete",
                "causal_bridges_complete",
            )
        )
        and not report.get("listener_load_violations")
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("progressive_comprehension") or 0),
            float(scores.get("exchange_cohesion") or 0),
            float(scores.get("character_voice") or 0),
        ) >= 4
        and min(
            float(scores.get("dramatic_energy") or 0),
            float(scores.get("natural_dialogue") or 0),
            float(scores.get("climax_payoff") or 0),
        ) >= 3
        and float(report.get("premium_quality_score") or 0) >= 10
    )
    if opening_promise_tail_execution_delta:
        return True
    # The story audit may cite the setup line immediately before the final
    # 30% together with the closing shots, while the language audit adds one
    # exact wording defect elsewhere.  If every story-spine invariant passes,
    # this remains one bounded closing execution repair.  Use the real shot
    # count (not the maximum cited id) and a 35% closing window so a 23-shot
    # story does not become a global rewrite merely because shot 16 is 0.4%
    # before the rounded 70% boundary.
    climax_positions = {
        int(match.group(1))
        for item in issues
        if isinstance(item, dict)
        and str(item.get("code") or "").strip().lower() == "climax_action_gap"
        and isinstance(item.get("shot_ids"), list)
        for shot_id in item["shot_ids"]
        if (match := re.fullmatch(r"shot_(\d+)", str(shot_id).strip()))
    }
    localized_climax_event_and_surface_delta = bool(
        resolved_shot_count >= 8
        and 2 <= len(issues) <= 3
        and "climax_action_gap" in codes
        and bool(codes & surface_codes)
        and codes <= ({"climax_action_gap"} | surface_codes)
        and 1 <= len(climax_positions) <= 6
        and min(climax_positions)
        >= max(1, math.ceil(resolved_shot_count * 0.65))
        and 1 <= len(target_ids) <= 8
        and len(positions) == len(target_ids)
        and all(
            isinstance(item, dict)
            and isinstance(item.get("shot_ids"), list)
            and 1 <= len(item["shot_ids"]) <= 6
            and str(item.get("repair_goal") or "").strip()
            for item in issues
        )
        and not report.get("hard_failures")
        and all(report.get(key) is True for key in structural_evidence_keys)
        and not report.get("listener_load_violations")
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("progressive_comprehension") or 0),
            float(scores.get("dramatic_energy") or 0),
            float(scores.get("exchange_cohesion") or 0),
            float(scores.get("character_voice") or 0),
        ) >= 4
        and float(scores.get("natural_dialogue") or 0) >= 3
        and float(scores.get("climax_payoff") or 0) >= 3
        and float(report.get("premium_quality_score") or 0) >= 11
    )
    if localized_climax_event_and_surface_delta:
        return True
    return bool(
        resolved_shot_count >= 3
        and report.get("premium_quality_gap") is True
        and float(report.get("premium_quality_score") or 0) >= 11
        and not report.get("hard_failures")
        and all(report.get(key) is True for key in structural_evidence_keys)
        and not report.get("listener_load_violations")
        and 1 <= len(issues) <= 6
        and codes
        and "unresolved_immediate_goal" in codes
        and codes <= (surface_codes | {"unresolved_immediate_goal"})
        and 1 <= len(target_ids) <= 6
        and len(positions) == len(target_ids)
        and all(1 <= position <= resolved_shot_count for position in positions)
        and outcome_positions
        and min(outcome_positions) >= tail_start
        and all(
            isinstance(item, dict)
            and isinstance(item.get("shot_ids"), list)
            and item.get("shot_ids")
            and str(item.get("repair_goal") or "").strip()
            for item in issues
        )
        and min(
            float(scores.get("comprehension") or 0),
            float(scores.get("progressive_comprehension") or 0),
            float(scores.get("dramatic_energy") or 0),
            float(scores.get("exchange_cohesion") or 0),
            float(scores.get("character_voice") or 0),
        ) >= 4
        and float(scores.get("natural_dialogue") or 0) >= 3
        and float(scores.get("climax_payoff") or 0) >= 3
    )


def _expand_compact_dialogue_review_report(report: dict[str, Any]) -> dict[str, Any]:
    """Expand the token-light reviewer wire format into the readable report schema."""
    if not isinstance(report.get("s"), list):
        return report

    def rows(value: Any, width: int) -> list[list[Any]]:
        return [row for row in value if isinstance(row, list) and len(row) >= width] \
            if isinstance(value, list) else []

    def shot_ids(value: Any) -> list[str]:
        if isinstance(value, list):
            return list(dict.fromkeys(
                str(item).strip() for item in value if str(item).strip()
            ))
        text = str(value or "").strip()
        found = re.findall(r"shot_(\d+)", text)
        if len(found) == 2 and re.search(r"[-—–~至到]", text):
            start, end = (int(found[0]), int(found[1]))
            if 0 <= end - start <= 12:
                width = max(len(found[0]), len(found[1]), 3)
                return [f"shot_{index:0{width}d}" for index in range(start, end + 1)]
        return list(dict.fromkeys(f"shot_{value}" for value in found))

    score_names = (
        "comprehension",
        "progressive_comprehension",
        "dramatic_energy",
        "natural_dialogue",
        "exchange_cohesion",
        "character_voice",
        "climax_payoff",
    )
    scores = list(report.get("s") or [])
    stage_names = {"o": "opening", "q": "quarter", "m": "midpoint"}
    hook = list(report.get("h") or [])
    relationship_turn = list(report.get("r") or [])
    payoff = list(report.get("p") or [])
    memorable = list(report.get("m") or [])
    protagonist_agency = list(report.get("g") or [])
    expanded = {
        "pass": bool(report.get("ok")),
        "scores": {
            name: scores[index]
            for index, name in enumerate(score_names)
            if index < len(scores)
        },
        "checkpoints": [
            {
                "stage": stage_names.get(str(row[0]), str(row[0])),
                "through_shot": row[1],
                "situation": row[2],
                "change": row[3],
            }
            for row in rows(report.get("c"), 4)
        ],
        "evidence": {
            "hook": {
                "quote": hook[0] if len(hook) > 0 else "",
                "shot_ids": shot_ids(hook[1]) if len(hook) > 1 else [],
            },
            "pressure_shifts": [
                {"from_shot": row[0], "to_shot": row[1], "change": row[2]}
                for row in rows(report.get("x"), 3)
            ],
            "relationship_turn": {
                "before": relationship_turn[0] if len(relationship_turn) > 0 else "",
                "after": relationship_turn[1] if len(relationship_turn) > 1 else "",
                "shot_ids": shot_ids(relationship_turn[2]) if len(relationship_turn) > 2 else [],
            },
            "payoff": {
                "callback_quote": payoff[0] if len(payoff) > 0 else "",
                "setup_shot_ids": shot_ids(payoff[1]) if len(payoff) > 1 else [],
                "payoff_shot_ids": shot_ids(payoff[2]) if len(payoff) > 2 else [],
                "adds_new_solution_fact": payoff[3] if len(payoff) > 3 else None,
            },
            "memorable_line": {
                "quote": memorable[0] if len(memorable) > 0 else "",
                "shot_ids": shot_ids(memorable[1]) if len(memorable) > 1 else [],
                "callback_setup_shot_ids": shot_ids(memorable[2]) if len(memorable) > 2 else [],
                "story_specific": memorable[3] if len(memorable) > 3 else None,
                "why_only_this_character": memorable[4] if len(memorable) > 4 else "",
            },
            "protagonist_agency": {
                "character": protagonist_agency[0] if len(protagonist_agency) > 0 else "",
                "choice_shot_ids": shot_ids(protagonist_agency[1]) if len(protagonist_agency) > 1 else [],
                "irreversible_action": protagonist_agency[2] if len(protagonist_agency) > 2 else "",
                "paid_cost_or_changed_control": protagonist_agency[3] if len(protagonist_agency) > 3 else "",
            },
            "voice_contrast": [
                {
                    "characters": row[0], "difference": row[1],
                    "quote_a": row[2], "quote_b": row[3], "shot_ids": shot_ids(row[4]),
                }
                for row in rows(report.get("v"), 5)
            ],
            "written_lines": [
                {"shot_id": row[0], "quote": row[1], "reason": row[2]}
                for row in rows(report.get("w"), 3)
            ],
            "confession_clusters": [
                {"shot_ids": shot_ids(row[0]), "reason": row[1]}
                for row in rows(report.get("f"), 2)
            ],
            "relationship_anchors": [
                {
                    "character": row[0], "relation": row[1],
                    "quote": row[2], "shot_ids": shot_ids(row[3]),
                }
                for row in rows(report.get("a"), 4)
            ],
            "causal_bridges": [
                {
                    "change": row[0], "cause_quote": row[1],
                    "effect_quote": row[2], "shot_ids": shot_ids(row[3]),
                }
                for row in rows(report.get("b"), 4)
            ],
            "listener_load_violations": [
                {"shot_ids": shot_ids(row[0]), "reason": row[1]}
                for row in rows(report.get("l"), 2)
            ],
        },
        "issues": [
            {"code": row[0], "shot_ids": shot_ids(row[1]), "repair_goal": row[2]}
            for row in rows(report.get("i"), 3)
        ],
    }
    return expanded


def _dialogue_repair_target_shot_ids(feedback: str) -> list[str]:
    """Extract only the critic's repair scope, not every audit citation.

    Story-review errors also contain hook, payoff, relationship-turn and
    pressure-shift evidence.  A regex over the complete JSON accidentally
    promoted all of those citations into editable targets, expanding a
    one-line repair across much of the story.  Prefer the structured issue
    scope and retain the regex only for legacy/free-text failures.
    """
    text = str(feedback or "").strip()
    report: dict[str, Any] | None = None
    candidates = [text]
    if "Dialogue-only story quality gate failed: " in text:
        candidates.insert(
            0,
            text.split("Dialogue-only story quality gate failed: ", 1)[1],
        )
    for candidate in candidates:
        with contextlib.suppress(TypeError, ValueError, json.JSONDecodeError):
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                report = parsed
                break
    if report is not None:
        structured_ids: list[str] = []
        issues = report.get("issues")
        if isinstance(issues, list) and issues:
            structured_ids.extend(
                str(shot_id).strip()
                for issue in issues
                if isinstance(issue, dict)
                and isinstance(issue.get("shot_ids"), list)
                for shot_id in issue["shot_ids"]
                if re.fullmatch(r"shot_\d+", str(shot_id).strip())
            )
        for key in ("repair_shot_ids", "functional_lines_in_opening_or_climax"):
            values = report.get(key)
            if isinstance(values, list):
                structured_ids.extend(
                    str(shot_id).strip()
                    for shot_id in values
                    if re.fullmatch(r"shot_\d+", str(shot_id).strip())
                )
        if not structured_ids:
            hard_failures = report.get("hard_failures")
            if isinstance(hard_failures, list):
                structured_ids.extend(
                    str(shot_id).strip()
                    for failure in hard_failures
                    if isinstance(failure, dict)
                    and isinstance(failure.get("shot_ids"), list)
                    for shot_id in failure["shot_ids"]
                    if re.fullmatch(r"shot_\d+", str(shot_id).strip())
                )
        if structured_ids:
            return list(dict.fromkeys(structured_ids))
    return list(dict.fromkeys(re.findall(r"\bshot_\d+\b", text)))


def _dialogue_repair_issue_codes(feedback: str) -> list[str]:
    """Extract reviewer issue codes so a repair must answer every diagnosis."""
    text = str(feedback or "").strip()
    candidates = [text]
    if "Dialogue-only story quality gate failed: " in text:
        candidates.insert(
            0,
            text.split("Dialogue-only story quality gate failed: ", 1)[1],
        )
    for candidate in candidates:
        with contextlib.suppress(TypeError, ValueError, json.JSONDecodeError):
            report = json.loads(candidate)
            if not isinstance(report, dict):
                continue
            issues = report.get("issues")
            if isinstance(issues, list) and issues:
                codes = [
                    _canonical_dialogue_issue_code(issue.get("code"))
                    for issue in issues
                    if isinstance(issue, dict)
                    and str(issue.get("code") or "").strip()
                ]
                if codes:
                    return list(dict.fromkeys(codes))
    return list(
        dict.fromkeys(
            _canonical_dialogue_issue_code(value)
            for value in re.findall(
                r'"code"\s*:\s*"([a-zA-Z0-9_.-]+)"', text
            )
        )
    )


def _dialogue_repair_issue_scopes(
    feedback: str,
) -> list[tuple[str, set[str]]]:
    """Return each structured critic issue with its own shot scope.

    A single code may occur on several independent lines.  Treating one edited
    occurrence as proof that every occurrence was repaired allowed a director
    to remove one repeated address while silently preserving the same defect
    later in the table read.
    """

    text = str(feedback or "").strip()
    candidates = [text]
    if "Dialogue-only story quality gate failed: " in text:
        candidates.insert(
            0,
            text.split("Dialogue-only story quality gate failed: ", 1)[1],
        )
    for candidate in candidates:
        with contextlib.suppress(TypeError, ValueError, json.JSONDecodeError):
            report = json.loads(candidate)
            if not isinstance(report, dict):
                continue
            issues = report.get("issues")
            if not isinstance(issues, list):
                continue
            scopes: list[tuple[str, set[str]]] = []
            for issue in issues:
                if not isinstance(issue, dict):
                    continue
                code = _canonical_dialogue_issue_code(issue.get("code"))
                shot_ids = {
                    str(shot_id).strip()
                    for shot_id in issue.get("shot_ids", [])
                    if re.fullmatch(r"shot_\d+", str(shot_id).strip())
                }
                if code and shot_ids:
                    scopes.append((code, shot_ids))
            return scopes
    return []


def _targeted_dialogue_repair_rules(issue_codes: list[str]) -> str:
    """Return only the craft rules needed by a critic-scoped line patch."""
    codes = {_canonical_dialogue_issue_code(code) for code in issue_codes}
    rules = [
        "每句对白必须是当场行动：回答、回避、逼问、否认、交换、让步或决定；不用摘要腔。",
        "只改审稿点名镜头及其相邻承接；人物、说话人、事件、镜头数、每镜台词数和画面动作全部锁定。",
        "不得新增人物、证据、规则、权限、资产或幕后事实；改后必须能与前后句直接接上。",
    ]
    if codes & {
        "awkward_spoken_line", "written_dialogue", "written_lines",
        "wording", "uniform_dialogue_rhythm", "theme_statement_dialogue",
        "term_inconsistency", "unestablished_jargon",
        "repetitive_address_or_term",
    }:
        rules.append(
            "口语问题：修正错词、残句、生造搭配、报告腔、工整口号，以及没有关系动作的重复称呼或术语；"
            "保留原事实和句子功能，用角色会脱口而出的自然说法。重复问题只删本句不必要的重复，"
            "不能删除首次建立事实所需的名称，也不能把所有句子机械压短。"
        )
    if codes & {
        "listener_load", "listener_load_overflow", "listener_load_violations",
        "information_bundle", "compressed_evidence_dump", "evidence_bundle",
        "exposition_bundle", "exposition_dump", "overloaded_line",
    }:
        rules.append(
            "听觉过载：删掉或合并第三项同类材料，让下一句先说清前一事实造成的后果；不能把相同信息量挪到邻句。"
        )
    if codes & {
        "unclear_reference", "unclear_audio_reference", "relationship_anchor_missing",
        "forced_relationship_exposition", "causal_bridge_missing",
        "evidence_meaning_delayed", "request_fidelity_dialogue_anchor",
    }:
        rules.append(
            "听觉锚点：用有动机的称呼、追问或反击明确当前所指的人/物和因果；观众不能靠画面或后文补课。"
        )
    if codes & {
        "unsupported_climax_inference", "unsupported_global_reversal",
        "unsupported_knowledge_reveal", "impossible_evidence_mechanism",
        "new_climax_evidence", "climax_action_gap", "unsupported_authority",
        "protagonist_displaced",
    }:
        rules.append(
            "证据与高潮：结论只能使用前文已建立且人物有权取得的事实；局部证据只支持局部结论，"
            "明确哪位既有角色亲手执行什么、作用到什么目标、直接造成什么，并说清已经发生的个人代价。"
        )
    if codes & {
        "premature_core_reveal", "repetitive_tactic_loop", "motivation_gap",
        "semantic_repetition",
        "therapy_circle", "opponent_collapse", "predictable_resolution",
    }:
        rules.append(
            "攻防问题：保留第一次建立事实或诉求的台词；后续语义重复必须删除旧信息，改成对该事实造成的"
            "新后果、选择、站队或决定作出反应。重复回合必须改条件、筹码、公开范围、站队或决定，"
            "不能用近义改写、更凶语气或再次点名假装升级；不得为制造升级凭空新增证据。"
        )
    if "motivation_gap" in codes:
        rules.append(
            "动机桥必须形成两点闭环：改 reviewer 点名的最早铺垫镜，说清人物自己为何此前愿意忍/暂时不说；再改一个后段点名镜，说清眼前哪次逼问、越界或条件变化迫使其现在翻脸。仅写“某人让我等到某时”、顾着大局、怕影响或为了你好，都不是人物动机。可以把 characters.role、既有台词和事件已经明确的合作边界、期限或利益说实，但不得新增幕后交易、证人、资产或背景事实。"
        )
    if codes & {
        "forced_callback", "repetitive_callback", "generic_payoff_line",
        "low_climax_pressure", "unresolved_immediate_goal",
    }:
        rules.append(
            "回扣与结尾：反用前文真实说过的具体称呼、物件、规则或羞辱，并落到已经发生的行动、代价或控制权变化。"
        )
    if codes & {"deadline_mechanism_gap"}:
        rules.append(
            "现实机制：明确倒计时内谁执行、通过什么已建立的即时通道、先完成哪一步并由谁确认；"
            "报警/申请/签字/呼叫本身不等于救援抵达、到账或正式生效。只能使用已有角色、权限、设备和事件，"
            "否则把结果收窄到当场确实能完成的动作。"
        )
    return "\n".join(f"- {rule}" for rule in rules)


def _dialogue_script_hash(plan: StoryPlan) -> str:
    """Hash only the user-visible spoken source of truth."""
    payload = [
        {
            "shot_id": shot.id,
            "lines": [
                {"speaker": line.speaker, "text": line.text}
                for line in shot.dialogues
            ],
        }
        for shot in plan.shots
    ]
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _canvas_draft_request_fingerprint(
    request: str,
    options: dict[str, Any],
) -> str:
    """Identify the authored request that a resumable canvas draft belongs to."""
    payload = {
        "request": re.sub(r"\s+", " ", str(request or "")).strip(),
        "shot_speaker_policy": "continuous-exchange-15s-v1",
        "dialogue_progression_policy": "scene-information-handoff-v1",
        "story_core_policy": "continuous-story-v4",
        "character_context_policy": "inline-minimal-cast-v6",
        "script_authoring_policy": "story-to-scene-script-v3",
        "production_compiler_policy": "asset-patch-continuous-performance-v7",
        "shot_count": options.get("shot_count"),
        "shot_count_mode": options.get("shot_count_mode"),
        "shot_count_min": options.get("shot_count_min"),
        "shot_count_max": options.get("shot_count_max"),
        "target_duration_seconds": options.get("target_duration_seconds"),
        "native_dialogue": bool(
            options.get("veo_native_dialogue")
            or options.get("native_dialogue")
            or (
                options.get("planning_context", {}).get("i2v_native_dialogue")
                if isinstance(options.get("planning_context"), dict)
                else False
            )
        ),
    }
    if str(options.get("screenplay_planning_mode") or "").lower() == "scene_first":
        payload["screenplay_planning_mode"] = "scene_first-v1"
    if options.get("series_context"):
        payload["series_context"] = options["series_context"]
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _scoped_prompt_cache_key(namespace: str, *dynamic_parts: Any) -> str:
    """Keep provider prompt caches isolated between concurrent stories.

    OpenAI-compatible gateways do not all implement ``prompt_cache_key`` with
    identical routing semantics. A short content scope preserves cache reuse
    for retries and beat-local calls inside one story while ensuring concurrent
    projects never depend on one shared cache namespace.
    """

    encoded = json.dumps(
        dynamic_parts,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    scope = hashlib.sha256(encoded).hexdigest()[:16]
    key = f"{namespace}-{scope}"
    if len(key) <= 64:
        return key
    # Compatible providers commonly cap this field at 64 characters. Hash
    # the full namespace too so truncating its label cannot merge caches.
    scope = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return f"{namespace[:47]}-{scope}"


def _lock_dialogue_script(plan: StoryPlan) -> str:
    digest = _dialogue_script_hash(plan)
    plan.dialogue_strategy["dialogue_script_hash"] = digest
    plan.dialogue_strategy["dialogue_locked"] = True
    return digest


def _assert_dialogue_script_lock(plan: StoryPlan, expected: str | None = None) -> str:
    locked = str(
        expected
        or plan.dialogue_strategy.get("dialogue_script_hash")
        or ""
    ).strip()
    actual = _dialogue_script_hash(plan)
    if locked and actual != locked:
        raise ValueError(
            "production enrichment changed locked Chinese dialogue: "
            f"expected={locked}, actual={actual}"
        )
    return actual


def _canvas_failure_needs_semantic_repair(error: Exception) -> bool:
    message = str(error)
    return any(
        marker in message
        for marker in (
            "Dialogue-only story quality gate failed",
            "Request fidelity gate failed",
            "Cover title contract failed",
        )
    )


def _request_fidelity_allows_dialogue_only_repair(error: Exception) -> bool:
    """Return whether fidelity failed only because an existing event is unspoken.

    This boundary is intentionally fail-closed.  A missing character, event,
    location, style, outcome, or changed mechanism still requires a complete
    story rewrite.  Local repair is allowed only when the independent reviewer
    explicitly says the requested fact already exists in the event graph and
    supplies the exact existing shots whose dialogue can state it.
    """
    prefix = "Request fidelity gate failed: "
    message = str(error)
    if prefix not in message:
        return False
    try:
        report = json.loads(message.split(prefix, 1)[1])
    except (TypeError, ValueError, json.JSONDecodeError):
        return False
    if str(report.get("repair_scope") or "").strip().lower() != "dialogue_only":
        return False
    if str(report.get("code") or "").strip().lower() != "request_fidelity_dialogue_anchor":
        return False
    shot_ids = report.get("repair_shot_ids")
    if not isinstance(shot_ids, list) or not 1 <= len(shot_ids) <= 3:
        return False
    return all(re.fullmatch(r"shot_\d+", str(shot_id or "").strip()) for shot_id in shot_ids)


def _request_fidelity_dialogue_repair_feedback(
    plan: StoryPlan,
    error: Exception,
) -> str | None:
    """Honor the reviewer's structured scope and target IDs, never infer from prose."""
    if _request_fidelity_allows_dialogue_only_repair(error):
        return str(error)
    return None


def _screenplay_requires_request_fidelity(screenplay: dict[str, Any]) -> bool:
    """Return whether the user supplied semantic anchors worth auditing."""
    contract = screenplay.get("request_contract")
    if not isinstance(contract, dict):
        return False
    adaptation_mode = str(contract.get("adaptation_mode") or "").strip()
    anchors = contract.get("required_anchors")
    return adaptation_mode in {"inspired_original", "explicit_adaptation"} or bool(
        contract.get("ending_beat") or isinstance(anchors, list)
        and any(
            isinstance(anchor, dict) and str(anchor.get("value") or "").strip()
            for anchor in anchors
        )
    )


def _compact_stage_feedback(value: Any, *, limit: int = 2400) -> str:
    """Bound retry context instead of nesting a previous stage artifact."""
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _collect_shot_subject_ids(shots: list[dict[str, Any]] | None) -> list[str]:
    if not shots:
        return []
    return sorted(
        {
            str(subject_id).strip()
            for shot in shots
            if isinstance(shot, dict)
            for subject_id in (shot.get("subjects") or [])
            if str(subject_id).strip()
        }
    )


def _repair_outline_payload(outline: dict[str, Any], request: Any) -> dict[str, Any]:
    repaired = dict(outline) if isinstance(outline, dict) else {}
    request_text = str(request or repaired.get("request") or "").strip()
    if request_text and not str(repaired.get("request") or "").strip():
        repaired["request"] = request_text
    repaired["narration_arc"] = _repair_outline_narration_arc(
        repaired.get("narration_arc"),
        request_text,
        title=str(repaired.get("title") or "").strip(),
        summary=str(repaired.get("summary") or "").strip(),
    )
    repaired["perspective_plan"] = _repair_outline_perspective_plan(
        repaired.get("perspective_plan"),
        request_text,
    )
    compression = repaired.get("compression_contract")
    if isinstance(compression, dict) and compression:
        strategy = (
            dict(repaired.get("dialogue_strategy"))
            if isinstance(repaired.get("dialogue_strategy"), dict)
            else {}
        )
        strategy["dramatic_compression"] = dict(compression)
        repaired["dialogue_strategy"] = strategy
    return repaired


def _intro_sentence_count(text: str, *, language: str) -> int:
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    if not value:
        return 0
    if language == "en":
        parts = re.split(r"(?<=[.!?])\s+", value)
    else:
        parts = re.split(r"[。！？!?]+", value)
    return len([part for part in parts if part.strip()])


def _estimated_intro_speech_seconds(text: str, *, language: str) -> float:
    """Estimate normal expressive delivery for visual-coverage validation."""
    value = str(text or "")
    if language == "en":
        units = len(re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", value))
        return units / 3.0
    units = len(re.findall(r"[\u3400-\u9fff]", value))
    return units / 5.0


def _repair_outline_narration_arc(value: Any, request: str, *, title: str, summary: str) -> dict[str, Any]:
    arc = dict(value) if isinstance(value, dict) else {}
    story_label = title or request or summary or "这个故事"
    story_label = re.split(r"[。！？!?；;\n]", story_label, maxsplit=1)[0].strip(" ，,。！？!?；;：:")
    story_label = story_label[:28] or "这个故事"
    defaults: dict[str, Any] = {
        "setup": "前段按顺序交代主角是谁、平时处境、关键物或规则、重要关系、眼前危机和失败后果。",
        "rise": "中段让压力逐步升级，每次选择都带来可看见的后果。",
        "turn": "反转段必须接住前文露出的误判、证据或底牌，让局面发生观众能理解的变化。",
        "payoff": "结尾回收前文伏笔，交代最初危机的结果，并留下一个短钩子。",
        "core_goal": "主角从头到尾最想完成的一件具体事。",
        "core_obstacle": "持续挡住主角目标的主要阻碍。",
        "core_stakes": "失败会造成的具体后果。",
        "antagonist_stakes": "阻碍者会因为主角成功而失去名额、奖励、职位、证据、脸面或资源。",
        "anchor_terms": ["主角", "目标", "关键物", "阻碍", "代价"],
        "continuity_rule": "每句旁白在因果、动作、未解问题或情绪上接住上一镜，再推进新的变化；无需重复上一镜原词，尤其不要用上一句结尾给下一句做机械接龙。",
        "setup_ladder": ["主角是谁", "平时处境", "关键物/规则的普通解释", "重要关系", "眼前危机", "失败后果"],
        "plain_terms": {"专有名词": "第一次出现时用普通话解释它是什么、有什么用、为什么影响主角目标。"},
        "relationship_beats": {"重要关系": "用一个具体旧恩、承诺、旧物或共同经历说明主角为什么在乎。"},
        "rule_reveal_plan": ["规则、奖励和惩罚必须通过动作、物件反应或现场结果显现。"],
        "dramatic_question": f"观众要一直想知道：主角能不能在《{story_label}》的危机里守住目标，并看清真正的危险。",
        "mini_turns": ["期待出现", "做出选择或发生误判", "证据/代价反过来压住主角", "留下新的具体问题"],
        "emotion_ladder": ["压低处境", "出现希望", "犹豫", "慌张", "清醒", "反击", "回收"],
        "sensory_motifs": ["手心出汗", "屏幕或灯光变色", "旧物被攥紧", "门口或手机突然响起"],
        "cliffhanger_rule": "每镜结尾尽量留下一个具体问题、危险、误会或下一步动作，不把这一镜讲成封闭总结。",
    }
    for key, default in defaults.items():
        existing = arc.get(key)
        if existing in (None, "", [], {}):
            arc[key] = default
    return arc


def _repair_outline_perspective_plan(value: Any, request: str) -> dict[str, Any]:
    perspective = dict(value) if isinstance(value, dict) else {}
    generated_mode = _normalize_perspective_mode(perspective.get("mode"))
    narration_mode = _normalize_perspective_mode(perspective.get("narration_person"))
    mode = generated_mode or narration_mode or "first_person"
    reset_contract = bool(
        (generated_mode and generated_mode != mode)
        or (narration_mode and narration_mode != mode)
    )
    perspective["mode"] = mode
    if mode == "first_person":
        defaults: dict[str, Any] = {
            "narration_person": "first_person",
            "pov_subject_hint": "主角/叙述者",
            "narrator_identity": "由同一个 POV 主角从头到尾讲述",
            "pronoun_policy": "正文用“我”指 POV 主角；不得突然用“你”或第三人称名称改称主角；引号内对白除外。",
            "switch_policy": "intro、正文和结尾禁止切换叙述人称。",
            "visual_rules": [
                "镜头代表主角视线，画面常看到自己的手、袖口、影子、持有道具和对方反应。",
                "只有镜子、倒影、屏幕、照片、封面或短暂反打允许看到主角正脸/全身。",
            ],
            "continuity_rules": [
                "保持同一个我、同一套手部/服装/道具线索和同一组主线称呼。",
                "相邻镜头的目光方向、手上道具和空间位置要能连续起来。",
            ],
            "allowed_exceptions": ["封面海报", "镜中倒影", "短暂反打"],
        }
    else:
        defaults = {
            "narration_person": "third_person",
            "pov_subject_hint": "",
            "narrator_identity": "固定的第三人称故事旁白",
            "pronoun_policy": "正文用角色名或他/她指主角；不得突然用“我”冒充主角或用“你”改成第二人称；引号内对白除外。",
            "switch_policy": "intro、正文和结尾禁止切换叙述人称。",
            "visual_rules": ["默认第三人称电影镜头，按剧情选择景别和机位。"],
            "continuity_rules": ["相邻镜头的空间位置、道具状态和角色目标要能连续起来。"],
            "allowed_exceptions": [],
        }
    for key, default in defaults.items():
        if reset_contract or perspective.get(key) in (None, "", [], {}):
            perspective[key] = default
    return perspective


def _normalize_perspective_mode(value: Any) -> str:
    mode = str(value or "").strip().lower()
    if mode in {"first_person", "first-person", "first person", "pov", "point of view", "主观视角", "第一人称", "第一视角"}:
        return "first_person"
    if mode in {"third_person", "third-person", "third person", "第三人称", "普通视角"}:
        return "third_person"
    return ""


def _minimum_dialogue_turns_per_scene(expected_turns: int, scene_count: int) -> int:
    """Require event coverage without imposing an arbitrary scene duration."""
    del expected_turns, scene_count
    return 1


def _story_event_count_range(shot_count: int) -> tuple[int, int]:
    """Scale causal events with available shots without turning every shot into a scene."""
    turns = max(1, int(shot_count))
    minimum = min(turns, 16, max(3, math.ceil(turns / 4)))
    maximum = min(turns, 16, max(minimum, math.ceil(turns / 2.5)))
    return minimum, maximum


def _spoken_line_units(value: Any) -> int:
    """Estimate audience-perceived line length without counting punctuation."""
    text = str(value or "")
    cjk = re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", text)
    if cjk:
        return len(cjk)
    return len(re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", text))


def _is_content_filter_error(error: Exception) -> bool:
    """Recognize gateway-wrapped provider policy rejections."""

    text = str(error or "").casefold()
    return any(
        marker in text
        for marker in (
            "content_filter",
            "content management policy",
            '"filtered": true',
            "response was filtered",
        )
    )


def _planner_reasoning_effort_for_model(model: str, requested: Any) -> str:
    """Return the lowest valid reasoning setting for the selected model.

    GPT-6 endpoints reject ``none`` instead of silently treating it as their
    minimum effort.  Normalizing at payload construction keeps model overrides
    from spending a full planning attempt (and its retries) on a capability
    mismatch.  Other model families retain their configured value verbatim.
    """

    effort = str(requested or "").strip()
    normalized_model = str(model or "").strip().casefold()
    if effort.casefold() == "none" and re.search(
        r"(?:^|[/_-])gpt-6(?:[._-]|$)", normalized_model
    ):
        return "low"
    return effort


def _planner_model_supports_sampling_controls(model: str) -> bool:
    """Whether planner requests may include temperature/top-p controls."""

    normalized_model = str(model or "").strip().casefold()
    # The GPT-6 Responses endpoint exposes reasoning effort, not sampling
    # controls.  Keep this deliberately narrow so the established GPT-5.6
    # planning baseline is unchanged.
    return re.search(r"(?:^|[/_-])gpt-6(?:[._-]|$)", normalized_model) is None


def _character_pressure_engine(character: dict[str, Any]) -> str:
    """Read the compact character engine or migrate a legacy character card."""

    compact = str(character.get("pressure_engine") or "").strip()
    if compact:
        return compact
    legacy_parts = [
        str(character.get(key) or "").strip()
        for key in (
            "self_image",
            "hidden_need",
            "shame_trigger",
            "default_defense",
            "listening_bias",
        )
    ]
    return "；".join(part for part in legacy_parts if part)


class _CanvasOutputLimitError(ValueError):
    """A truncated response needs more output room, not a longer input prompt."""


class _CanvasOutputBudgetExhausted(_CanvasOutputLimitError):
    """The explicit output ceiling cannot accommodate this response."""


def _canvas_output_limit_retry(data: dict[str, Any], options: dict[str, Any], ceiling: int) -> bool:
    if (data.get('status') != 'incomplete'
            or (data.get('incomplete_details') or {}).get('reason') != 'max_output_tokens'):
        return False
    current = int(options['max_tokens'])
    increased = min(ceiling, math.ceil(current * 1.5))
    if increased <= current:
        raise _CanvasOutputBudgetExhausted('Production JSON exceeds the configured output-token ceiling')
    options['max_tokens'] = options['max_tokens_cap'] = increased
    return True
