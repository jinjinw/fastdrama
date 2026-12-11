"""Small, addressable dialogue repairs with production structure kept read-only."""
from __future__ import annotations

import json
from typing import Any


def cohesion_repair_request(screenplay: dict[str, Any], shot_ids: list[str],
                            issues: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    selected = set(shot_ids)
    shots = [shot for shot in screenplay['shots'] if shot['id'] in selected]
    speakers = {line['speaker'] for shot in shots for line in shot['dialogues']}
    context = {
        'cast': [{k: character[k] for k in ('id', 'name', 'role', 'speech_logic') if k in character}
                 for character in screenplay['characters'] if character['id'] in speakers],
        'scene': [{'shot_id': shot['id'], 'action': shot.get('action', ''),
                   'dialogue': [{'line_id': f"{shot['id']}:line_{i:02d}", **line}
                                for i, line in enumerate(shot['dialogues'], 1)]}
                  for shot in shots],
        'issues': issues,
    }
    line_ids = [line['line_id'] for shot in context['scene'] for line in shot['dialogue']]
    item = {'type': 'object', 'properties': {
        'line_id': {'type': 'string', 'enum': line_ids},
        'text': {'type': 'string'}, 'emotion': {'type': 'string'}},
        'required': ['line_id', 'text', 'emotion'], 'additionalProperties': False}
    schema = {'type': 'object', 'properties': {
        'edits': {'type': 'array', 'minItems': 1, 'maxItems': len(line_ids), 'items': item}},
        'required': ['edits'], 'additionalProperties': False}
    prompt = """修好 issues 指出的对白断接，只返回需要替换的 edits，不重写整场。
scene 按发生顺序排列；action 是画面发生的事，不代表人物已说出。只听 dialogue 应能跟上关键因果。
区分亲眼所见、听人告知和推测，不把未说过的信息归为他人证词。删除无依据的断言或用已有事实自然承接，不能新造证据。
只改必要台词和紧邻回应，保留完整口语、语气词及有用的重复，不写总结。人物、动作、顺序及结局只读；不能改说话人。
line_id 定位原台词；text 是替换后的完整台词，emotion 是本句说法，不改音色。P编号只是审核匿名标记，正文仍用原人物称呼。
只输出符合 schema 的 JSON。
<input>""" + json.dumps(context, ensure_ascii=False, separators=(',', ':')) + '</input>'
    return prompt, schema


def apply_cohesion_repairs(screenplay: dict[str, Any], shot_ids: list[str],
                           result: dict[str, Any]) -> None:
    """Validate every address before applying text/emotion, never semantic guesses."""
    selected = set(shot_ids)
    lines = {f"{shot['id']}:line_{i:02d}": line
             for shot in screenplay['shots'] if shot['id'] in selected
             for i, line in enumerate(shot['dialogues'], 1)}
    edits = result.get('edits')
    if not isinstance(edits, list) or not edits or len(edits) > len(lines):
        raise ValueError('Dialogue repair needs a nonempty bounded edits array')
    seen: set[str] = set()
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {'line_id', 'text', 'emotion'}:
            raise ValueError('Dialogue repair may change only addressed text and emotion')
        line_id = edit['line_id']
        if not isinstance(line_id, str) or line_id not in lines or line_id in seen:
            raise ValueError('Dialogue repair has an unknown or duplicate line_id')
        if any(not isinstance(edit[key], str) or not edit[key].strip() for key in ('text', 'emotion')):
            raise ValueError('Dialogue repair text and emotion must be nonempty strings')
        seen.add(line_id)
    for edit in edits:
        lines[edit['line_id']].update(text=edit['text'], emotion=edit['emotion'])
