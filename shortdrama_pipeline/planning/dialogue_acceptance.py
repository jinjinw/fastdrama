"""Small, evidence-based acceptance contract for a blind dialogue read."""
from __future__ import annotations

import hashlib
import json
from typing import Any


QUESTIONS = ("goal", "conflict", "turning_point", "outcome")
ISSUE_KINDS = ("clarity", "cohesion", "naturalness", "repetition")


def dialogue_fingerprint(screenplay: dict[str, Any]) -> str:
    rows = [
        [shot["id"], line.get("speaker"), line.get("text")]
        for shot in screenplay.get("shots", [])
        for line in shot.get("dialogues", [])
    ]
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()


def blind_transcript(screenplay: dict[str, Any]) -> list[dict[str, str]]:
    """Expose only spoken turns with anonymous speakers and stable line IDs."""
    aliases: dict[str, str] = {}
    names: dict[str, str] = {}
    for character in screenplay.get("characters", []):
        speaker = str(character["id"])
        aliases[speaker] = f"P{len(aliases) + 1}"
        name = str(character.get("name") or "").strip()
        if len(name) > 1:
            names[name] = aliases[speaker]
    rows = []
    for shot in screenplay.get("shots", []):
        for index, line in enumerate(shot.get("dialogues", []), 1):
            speaker = str(line.get("speaker") or "")
            if speaker not in aliases:
                aliases[speaker] = f"P{len(aliases) + 1}"
            text = str(line.get("text") or "").strip()
            if not text:
                continue
            for name in sorted(names, key=len, reverse=True):
                text = text.replace(name, names[name])
            rows.append({"line_id": f"{shot['id']}:line_{index:02d}",
                         "speaker": aliases[speaker], "text": text})
    return rows


def acceptance_prompt(rows: list[dict[str, str]]) -> str:
    return """只审下方匿名对白，不补背景、不改稿。P1/P2 仅标记人物。

先复述：谁在做或想弄清什么（goal）；遇到什么阻碍、疑问或分歧（conflict）；有何发现、反应或变化（turning_point）；结尾处于什么状态（outcome，不把打算当完成）。这些是理解视角，不是故事模板，不强求人际请求、争执、强转折或封闭结局。独处、自问、观察及悬疑留白均可成立。每项给一句 answer、answered 和证据 line_ids；某种结构未发生时如实说明并引用依据，不因此判不懂。只有理解不了当前关键事件或因果才 answered=false，不代作者补理由。

能概括四问不等于整段听得顺。沿回应检查 dialogue_pass：是否接住上一轮诉求，改变话题、理由或决定是否有来由；交流重点无来由地丢失，报 cohesion。允许打断、回避、笑话和有来由的转向，不要求每场只谈一个话题。

naturalness 检查普通接话是否突然变成书面汇报、概念堆叠或作者替人物讲道理，是否与对白呈现的关系和情境相冲突；给具体句子与理由，不按词表挑词。专业表达或有意风格化不一律判错，不能靠塞语气词或压短原话修复。

单独检查整轮意思重复，不只查相同词：已回应的诉求再次提出、同义理由重演、决定后再争一次。后接新动作或笑话不自动使旧理由有效；回扣应体现已有结果，而非重开旧问题。保留自然绕话、语气词、犹豫和情绪回应，不要求每句新信息，不奖励短句或高信息密度。

issues 最多3个，kind 为 clarity/cohesion/naturalness/repetition；给相关 line_ids、需修的单句编号 quote_line_id、具体 reason 和 repair_goal。quote_line_id 必须属于 line_ids，不抄写或拼接台词，程序按编号取原文。repetition 的 line_ids 须包含前后至少两处，quote_line_id 指向后面的冗余句，说明为何无推进；修复目标是合并或删除，不是换词、加背景或压成短句。

不报风格偏好。answered=false 须有 clarity 证据；dialogue_pass=false 须有非 clarity 证据。合格则 issues=[]。只输出约定 JSON。

<dialogue>
""" + json.dumps(rows, ensure_ascii=False, separators=(",", ":")) + "\n</dialogue>"


def acceptance_schema() -> dict[str, Any]:
    ids = {"type": "array", "items": {"type": "string"}}
    answer = {"type": "object", "properties": {
        "answered": {"type": "boolean"}, "answer": {"type": "string"}, "line_ids": ids,
    }, "required": ["answered", "answer", "line_ids"], "additionalProperties": False}
    issue = {"type": "object", "properties": {
        "kind": {"type": "string", "enum": list(ISSUE_KINDS)},
        "line_ids": ids, "quote_line_id": {"type": "string"}, "reason": {"type": "string"},
        "repair_goal": {"type": "string"},
    }, "required": ["kind", "line_ids", "quote_line_id", "reason", "repair_goal"],
       "additionalProperties": False}
    return {"type": "object", "properties": {
        "understanding": {"type": "object", "properties": {key: answer for key in QUESTIONS},
                          "required": list(QUESTIONS), "additionalProperties": False},
        "dialogue_pass": {"type": "boolean"},
        "issues": {"type": "array", "maxItems": 3, "items": issue},
    }, "required": ["understanding", "dialogue_pass", "issues"], "additionalProperties": False}


def validate_acceptance_report(raw: dict[str, Any], rows: list[dict[str, str]]) -> dict[str, Any]:
    """Validate citations and derive pass flags; never trust a model's total."""
    by_id = {row["line_id"]: row["text"] for row in rows}
    understanding = raw.get("understanding")
    if not isinstance(understanding, dict):
        raise ValueError("blind dialogue review omitted understanding")
    for key in QUESTIONS:
        answer = understanding.get(key)
        if not isinstance(answer, dict) or type(answer.get("answered")) is not bool:
            raise ValueError(f"invalid blind answer: {key}")
        ids = answer.get("line_ids")
        if not isinstance(ids, list) or any(value not in by_id for value in ids):
            raise ValueError(f"unsupported answer citations: {key}")
        if answer["answered"] and (not ids or not str(answer.get("answer") or "").strip()):
            raise ValueError(f"unsupported affirmative answer: {key}")
    raw_issues = raw.get("issues")
    if not isinstance(raw_issues, list) or len(raw_issues) > 3 or type(raw.get("dialogue_pass")) is not bool:
        raise ValueError("invalid blind dialogue issue contract")
    issues = []
    line_order = {line_id: i for i, line_id in enumerate(by_id)}
    for raw_issue in raw_issues:
        if not isinstance(raw_issue, dict) or raw_issue.get("kind") not in ISSUE_KINDS:
            raise ValueError("invalid blind dialogue issue kind")
        issue = dict(raw_issue)
        ids = issue.get("line_ids")
        if not isinstance(ids, list) or not ids or any(not isinstance(value, str) or value not in by_id for value in ids):
            raise ValueError("blind dialogue issue lacks supported evidence")
        if "quote_line_id" in issue:
            target = issue["quote_line_id"]
            if not isinstance(target, str) or target not in ids:
                raise ValueError("blind dialogue quote_line_id must name a cited line")
            # The model points to a line, never retypes it. Derive exact source
            # text for existing repair consumers without weakening validation.
            if "quote" in issue and issue["quote"] != by_id[target]:
                raise ValueError("blind dialogue quote does not match quote_line_id")
            issue["quote"] = by_id[target]
            if issue["kind"] == "repetition" and not any(line_order[value] < line_order[target] for value in ids):
                raise ValueError("repetition target must follow an earlier cited turn")
        quote = str(issue.get("quote") or "").strip()
        if (not quote or not any(quote in by_id[value] for value in ids)
                or not str(issue.get("reason") or "").strip()
                or not str(issue.get("repair_goal") or "").strip()):
            raise ValueError("blind dialogue issue lacks supported evidence")
        if issue["kind"] == "repetition" and len(set(ids)) < 2:
            raise ValueError("repetition needs citations for both the earlier turn and the redundant return")
        issues.append(issue)
    clarity = all(understanding[key]["answered"] for key in QUESTIONS)
    if not clarity and not any(issue["kind"] == "clarity" for issue in issues):
        raise ValueError("failed comprehension needs evidence")
    if not raw["dialogue_pass"] and not any(issue["kind"] != "clarity" for issue in issues):
        raise ValueError("failed dialogue needs evidence")
    clarity = clarity and not any(issue["kind"] == "clarity" for issue in issues)
    dialogue = raw["dialogue_pass"] and not any(issue["kind"] != "clarity" for issue in issues)
    return {"schema_version": 2, "review_scope": "anonymous_dialogue_only",
            "understanding": understanding, "clarity_pass": clarity,
            "dialogue_pass": dialogue, "pass": clarity and dialogue,
            "issues": issues, "turn_count": len(rows)}
