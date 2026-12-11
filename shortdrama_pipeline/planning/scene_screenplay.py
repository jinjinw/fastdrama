"""Author continuous scenes, then package their immutable dialogue for H3.

The script writer never receives shot IDs or per-shot line limits. Packaging
preserves the full dialogue stream, visible listeners and scene order, grouping
compatible units explicitly authored as one continuous take.
"""
from __future__ import annotations

import copy
import json
import math
import re
from typing import Any

from shortdrama_pipeline.planning.prompts import estimate_native_dialogue_seconds
from shortdrama_pipeline.planning.llm_context import DEFAULT_SPEAKING_CAST_GUIDANCE


class ReferenceBudgetExceeded(ValueError):
    """A specific performance unit needs splitting, not a new whole script."""

    def __init__(self, message: str, *, unit_index: int, budget: str,
                 required: int, limit: int):
        super().__init__(message)
        self.scene_index: int | None = None
        self.unit_index = unit_index
        self.budget = budget
        self.required = required
        self.limit = limit


INDEPENDENT_PROP_SCOPE = (
    "名单只列独立剧情物件，同物同名；人物基准衣着及其部件归人物，固定陈设归场景，物件自带部件归母物件，操作及状态仍须写清。"
    "部件实际分离成为独立物件或用户指定独立参考时，仍须单列。"
)

DIALOGUE_PERFORMANCE_GUIDANCE = (
    "按人物经历和关系接住刚才的话或动作，回应眼下想要、担心或不肯的具体事，不强迫句句对抗。"
    "解释只说影响当前选择的必要事实，落到谁会怎样、接下来怎么办，不把接话写成反复的概念辨析或替作者讲道理。"
    "已回应的问题不换词重讲，让新行动或信息推动回应。"
    "说完整的生活口语，保留合适的承接词、语气词、犹豫和改口，长短句自然交错，不压成电报句，也不机械添加口头禅。"
)

CONTINUOUS_SHOT_GUIDANCE = (
    "同机位的一次连续表演尽量写成一个 unit，拍到关键动作及其直接回应落定，可先沉默再开口。"
    "单镜容不下或需要独立反应镜时，切在动作起手前或结果落定后，用明显不同的角度或景别接住站位、持物、视线和动作结果。"
    "若本镜只为下一镜操作道具铺垫，用目光或反应交代意图，手留在当前动作。"
)


def reference_budget_instructions(reference_image_budget: int | None,
                                  video_reference_image_budget: int | None) -> str:
    lines = []
    if reference_image_budget is not None:
        lines.append(
            f"首帧绘图参考数＝1张场景图＋首态可见人物数＋首态独立道具数，上限{reference_image_budget}张。"
            "prop_names只列当时可见的独立剧情道具，同物同名。")
    if video_reference_image_budget is not None:
        lines.append(
            f"视频额外参考数＝整段入画或说话的人物并集数＋visible_prop_names中首态没有的道具数，上限{video_reference_image_budget}张；"
            "visible_prop_names列整段实际可见或操作的道具，包含中途出现又离开的，不含仅被提及或始终遮挡的库存。"
            "不含首帧，也不另加场景图。")
    if lines:
        lines.append(INDEPENDENT_PROP_SCOPE)
        lines.append("两项分别核算，超限就拆成连续unit；不删必要人物、道具或台词，不提前入画凑数。")
    return "\n".join(lines)


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}

def scene_dialogue_schema(*, include_reference_props: bool = False) -> dict[str, Any]:
    string = {"type": "string"}
    line = _object({"speaker": string, "text": string, "emotion": string})
    boundary_fields = {"description": string, "subject_ids": {"type": "array", "items": string}}
    if include_reference_props:
        boundary_fields["prop_names"] = {"type": "array", "items": string,
            "description": "当前可见的独立完整物件，同物同名；自身部件随所属主体描述。"}
    boundary = _object(boundary_fields)
    unit = _object({
        "action": string,
        "start_state": boundary,
        "end_state": boundary,
        "action_duration_seconds": {"type": "number", "minimum": 0.5, "maximum": 15},
        "visible_character_ids": {"type": "array", "items": string},
        "dialogues": {"type": "array", "items": line},
    })
    if include_reference_props:
        unit['properties']['visible_prop_names'] = {
            'type': 'array', 'items': string,
            'description': '整段实际可见或操作的独立完整物件，包含起止态；不拆主体自带部件，不按对白提及补库存。',
        }
        unit['required'].append('visible_prop_names')
    return _object({"units": {"type": "array", "items": unit, "minItems": 1}})


def complete_script_schema(*, include_characters: bool = False,
                           include_reference_props: bool = False) -> dict[str, Any]:
    """The writer returns the film itself, not another outline to expand."""
    properties = {"scenes": {"type": "array", "minItems": 1, "items": _object({
        "location": {"type": "string"}, "time": {"type": "string"},
        "units": scene_dialogue_schema(include_reference_props=include_reference_props)["properties"]["units"],
    })}}
    if include_characters:
        properties = {"characters": {"type": "array", "minItems": 1,
            "items": _object({key: {"type": "string"} for key in
                              ("id", "name", "role", "identity_id", "manifestation",
                               "lived_context", "current_want", "speech_logic")})},
            **properties}
    return _object(properties)


def validate_script_characters(characters: Any) -> set[str]:
    """Validate the minimal cast here, inside the writer's bounded retry."""
    if not isinstance(characters, list) or not characters:
        raise ValueError("complete script requires characters")
    ids: set[str] = set()
    for character in characters:
        if not isinstance(character, dict) or any(
            not isinstance(character.get(key), str) or not character[key].strip()
            or character[key] != character[key].strip()
            for key in ("id", "name", "role")
        ):
            raise ValueError("script character requires trimmed id, name and role")
        if character["id"] in ids:
            raise ValueError("script character ids must be unique")
        ids.add(character["id"])
    by_id = {character['id']: character for character in characters}
    for character in characters:
        identity = character.get('identity_id', character['id'])
        if (not isinstance(identity, str) or identity not in ids or by_id[identity].get('identity_id', identity) != identity
                or not isinstance(character.get('manifestation', ''), str)):
            raise ValueError("character identity_id must name a root character; manifestation must be text")
    if any('identity_id' in character for character in characters):
        if len({character['name'] for character in characters}) != len(characters):
            raise ValueError("character manifestations require distinct names as well as distinct IDs")
    return ids


def script_story_context(core: dict[str, Any]) -> dict[str, Any]:
    """Use the continuous story once, or project an older saved contract.

    Neither path recreates tactics, costs or foreshadowing checklists.
    """
    contract = core.get("story_contract") or {}
    if not contract:
        story = core.get("story") or core.get("summary")
        return {"story": story} if story else {}
    return {key: contract[key] for key in ("protagonist_want", "obstacle", "decisive_fact", "outcome")
            if contract.get(key)}


def complete_script_prompt(core: dict[str, Any], characters: list[dict[str, Any]], *,
                           verbatim_user_request: str = "",
                           spoken_scale: int = 0, language: str = "zh",
                           maximum_seconds: float = 15.0,
                           target_duration_seconds: float = 0,
                           reference_image_budget: int | None = None,
                           video_reference_image_budget: int | None = None) -> str:
    context = {
        "requirements": (core.get("request_contract") or {}).get("required_anchors", []),
        "genre_family": core.get("genre_family", "general"),
        "comedy_tone": core.get("comedy_tone", False),
    }
    if core.get("story"):
        context["story"] = core["story"]
    else:
        context.update(opening=core.get("summary", ""), story_direction=script_story_context(core))
    verbatim = str(verbatim_user_request or "").strip()
    source = f"\n<verbatim_user_request>\n{verbatim}\n</verbatim_user_request>" if verbatim else ""
    story_field = "story" if core.get("story") else "opening/story_direction"
    source_instruction = (
        f"global 中 requirements 为必留要求，{story_field} 是待展开故事，"
        "genre_family/comedy_tone 是题材及喜剧色彩。"
        + ("用户原话优先于提取信息和故事梗概；与原话冲突的新增情节不沿用。" if verbatim else "")
        + "用户指定收尾或结局时即收束，不追加尾声；未指定的部分可创作。"
    )
    cast_instruction = (
        "同时登记必要人物，保留已知身份、年龄和性别。lived_context/current_want/speech_logic 各用一句写生活依据、眼前诉求和接话方式，不另造支线。"
        "普通人物 identity_id 指向自身、manifestation 为空；同一人的不同形态关联根 ID，出场和说话使用实际形态 ID。"
        if not characters else "人物表只读，speaker 只用 cast.id。"
    )
    scale = (f"全剧口播合计约 {spoken_scale} 个口语单位（中文汉字／英文单词），是篇幅参考，不是每句限额。\n"
             if spoken_scale > 0 else "")
    if target_duration_seconds > 0:
        scale = (f"整片目标约{target_duration_seconds:g}秒，包含片头、停顿和无对白表演，不是纯台词时长。"
                 "按这个体量选择事件和交锋数量，整场对白与动作并行安排；不要先写长剧本再压缩每句人话。\n" + scale)
    cast_context = f"\n<cast>{_compact(_cast(characters))}</cast>" if characters else ""
    budgets = reference_budget_instructions(reference_image_budget, video_reference_image_budget)
    return f"""写完整场景剧本，按 schema 返回全部 scenes。{cast_instruction}
{DEFAULT_SPEAKING_CAST_GUIDANCE}
{source_instruction}
{scale}{DIALOGUE_PERFORMANCE_GUIDANCE}
只听台词能懂关系、诉求和变化；后文依赖的关键事实先自然带出，不必朗读所有画面。决定改变须有触发，允许停顿、闲笔及无对白表演，不要求句句塞信息或套剧情套路。
同一时空写成 scene，每个 unit 生成一段视频。{CONTINUOUS_SHOT_GUIDANCE}每段至多一人说话。action_duration_seconds 按自然节奏估算动作所需的0.5–{maximum_seconds:g}秒，给对白、停顿和反应留出空间。
action 写可见人物的行为与反应及画外声音来源，交代入画、离画、走位及交接，不重抄台词或静态画面。speaker可为已登记的画外人物，不因此加入visible_character_ids。emotion 写本句说法及变化，不改年龄、音色或口音，不安排咳嗽或额外人声。
start_state/end_state 各用一句静态画面写动作前后，只锁剧情必需状态，不固定普通姿势；subject_ids 列各时刻可见的人物形态，visible_character_ids 列整段可见人物。后段承接前段结果，不提前入画，不复制或重置物件；数字证据写实际读数，不将推断画成标签。
{budgets}
speaker 用人物 ID；text 写完整原话和普通句读，停顿放 action/emotion，不用连续省略号或装饰标点；逐字保留用户指定原文。自检接话与因果。输出语言：{language}。
<global>{_compact(context)}</global>{source}{cast_context}"""


def validate_complete_script(data: dict[str, Any], character_ids: set[str], *,
                             spoken_budget: int = 0, language: str = "zh",
                             require_boundaries: bool = False,
                             reference_image_budget: int | None = None,
                             video_reference_image_budget: int | None = None) -> None:
    scenes = data.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("complete script requires scenes")
    for scene_index, scene in enumerate(scenes):
        if not isinstance(scene, dict) or any(
            not isinstance(scene.get(key), str) or not scene[key].strip()
            for key in ("location", "time")
        ):
            raise ValueError("script scene requires location and time")
        try:
            validate_scene_dialogue(scene, character_ids, spoken_budget=spoken_budget, language=language,
                                    require_boundaries=require_boundaries,
                                    reference_image_budget=reference_image_budget,
                                    video_reference_image_budget=video_reference_image_budget)
        except ReferenceBudgetExceeded as error:
            error.scene_index = scene_index
            raise


def _compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _cast(characters: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = ("id", "name", "role", "identity_id", "manifestation", "lived_context", "current_want",
            "pressure_engine", "leverage", "speech_logic", "never_says", "physical_habit")
    return [{key: c[key] for key in keys if c.get(key)} for c in characters]

def validate_scene_dialogue(data: dict[str, Any], character_ids: set[str], *,
                            spoken_budget: int = 0, language: str = "zh",
                            require_boundaries: bool = False,
                            reference_image_budget: int | None = None,
                            video_reference_image_budget: int | None = None) -> None:
    units = data.get("units")
    if not isinstance(units, list) or not units:
        raise ValueError("scene dialogue requires units")
    for unit_index, unit in enumerate(units):
        if not isinstance(unit, dict) or not str(unit.get("action") or "").strip():
            raise ValueError("scene unit requires visible action")
        seconds = unit.get("action_duration_seconds", 0)
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or not 0 <= seconds <= 15:
            raise ValueError("scene action duration must be finite and within 0–15 seconds; split longer actions")
        visible = unit.get("visible_character_ids")
        if not isinstance(visible, list) or not set(visible) <= character_ids:
            raise ValueError("scene has invalid visible characters")
        visible_props = unit.get('visible_prop_names')
        if visible_props is not None or (require_boundaries and (
                reference_image_budget is not None or video_reference_image_budget is not None)):
            if (not isinstance(visible_props, list)
                    or any(not isinstance(name, str) or not name.strip() or name != name.strip()
                           for name in visible_props)
                    or len(set(visible_props)) != len(visible_props)):
                raise ValueError(f'units[{unit_index}].visible_prop_names must list unique actual visible props')
        boundaries = [unit.get(key) for key in ('start_state', 'end_state')]
        if require_boundaries and any(value is None for value in boundaries):
            raise ValueError("newly authored units require both start_state and end_state")
        if any(value is not None for value in boundaries):
            for boundary_key, value in zip(('start_state', 'end_state'), boundaries):
                if (not isinstance(value, dict) or not isinstance(value.get('description'), str)
                        or not value['description'].strip() or not isinstance(value.get('subject_ids'), list)
                        or any(not isinstance(sid, str) or sid not in visible for sid in value['subject_ids'])
                        or len(set(value['subject_ids'])) != len(value['subject_ids'])):
                    received_ids = value.get('subject_ids') if isinstance(value, dict) else None
                    raise ValueError(
                        'scene boundary requires a static description and unique visible manifestation IDs; '
                        f'units[{unit_index}].{boundary_key}.subject_ids={received_ids!r}; '
                        f'allowed visible_character_ids={visible!r}. '
                        'Use character IDs only and include every character visible during this unit '
                        'in visible_character_ids; do not change authored events to hide the mismatch.')
                if reference_image_budget is not None or (require_boundaries and video_reference_image_budget is not None):
                    props = value.get('prop_names')
                    if (not isinstance(props, list)
                            or any(not isinstance(name, str) or not name.strip() or name != name.strip()
                                   for name in props)
                            or len(set(props)) != len(props)):
                        raise ValueError(
                            f'units[{unit_index}].{boundary_key}.prop_names must list unique, '
                            'nonempty visible prop names, or [] when no story prop is visible.')
                    if visible_props is not None and not set(props) <= set(visible_props):
                        raise ValueError(f'units[{unit_index}].{boundary_key}.prop_names '
                                         'must be a subset of visible_prop_names')
            if reference_image_budget is not None:
                opening = unit['start_state']
                count = 1 + len(opening['subject_ids']) + len(opening['prop_names'])
                if count > reference_image_budget:
                    raise ReferenceBudgetExceeded(
                        f'units[{unit_index}].start_state needs {count}>{reference_image_budget} reference images: '
                        f"one scene, characters={opening['subject_ids']!r}, props={opening['prop_names']!r}. "
                        'Repair this performance unit before production: separate its visual focuses into '
                        'consecutive units or reframe passive support, preserving necessary dialogue, actions, '
                        'positions and prop states. Do not omit a visible prop from the inventory to pass the limit.',
                        unit_index=unit_index, budget='first_frame', required=count, limit=reference_image_budget)
        if video_reference_image_budget is not None:
            opening_props = set((unit.get('start_state') or {}).get('prop_names', []))
            # Older saved scripts lack this field. New writer schemas require
            # it, so transient props cannot disappear from the capacity check.
            all_props = visible_props if visible_props is not None else (unit.get('end_state') or {}).get('prop_names', [])
            later_props = set(all_props) - opening_props
            speakers = {line['speaker'] for line in unit.get('dialogues', [])
                        if isinstance(line, dict) and isinstance(line.get('speaker'), str)}
            required = len(set(visible) | speakers) + len(later_props)
            if required > video_reference_image_budget:
                raise ReferenceBudgetExceeded(
                    f'units[{unit_index}] needs {required}>{video_reference_image_budget} extra video references: '
                    f'visible or speaking characters={sorted(set(visible) | speakers)!r}, later props={sorted(later_props)!r}. '
                    'Author smaller consecutive units before production; '
                    'preserve necessary dialogue, actions, character identities and prop states. '
                    'Do not delete required references or move a later prop into the opening frame to pass the limit.',
                    unit_index=unit_index, budget='video_extra', required=required, limit=video_reference_image_budget)
        lines = unit.get("dialogues")
        if not isinstance(lines, list):
            raise ValueError("scene dialogues must be an array")
        for line in lines:
            if not isinstance(line, dict) or line.get("speaker") not in character_ids:
                raise ValueError("scene speaker must be a declared character; visibility is independent")
            text = line.get("text")
            if not isinstance(text, str) or not text.strip() or text != text.strip():
                raise ValueError("scene dialogue needs nonempty, trimmed text")
            if not isinstance(line.get("emotion"), str):
                raise ValueError("scene dialogue emotion must be text")
            if spoken_budget > 0:
                _split_turn(text, spoken_budget, language)


def unit_reference_repair_prompt(core: dict[str, Any], characters: list[dict[str, Any]],
                                 scene: dict[str, Any], unit_index: int,
                                 issue: ReferenceBudgetExceeded, *,
                                 reference_image_budget: int | None,
                                 video_reference_image_budget: int | None) -> str:
    """A small read-only context and one unit, not another whole-film request."""
    units = scene['units']
    source = units[unit_index]
    needed = set(source['visible_character_ids']) | {line['speaker'] for line in source['dialogues']}
    payload = {
        'global': {'story': script_story_context(core),
                   'cast': _cast([person for person in characters if person['id'] in needed])},
        'local': {'location': scene['location'], 'time': scene['time'], 'unit': source,
                  'previous_end_state': units[unit_index - 1].get('end_state') if unit_index else None,
                  'next_start_state': units[unit_index + 1].get('start_state') if unit_index + 1 < len(units) else None},
        'issue': {'budget': issue.budget, 'required': issue.required, 'limit': issue.limit},
    }
    return ("只把local.unit拆成至少两个、数量尽量少的连续units，返回units JSON，不返回整部剧本、人物表或其他片段。\n"
            + reference_budget_instructions(reference_image_budget, video_reference_image_budget)
            + "\n台词原字、说话人、顺序和emotion不变，可按自然语句分到各段。"
            "保留原动作、人物及道具的进出、交接和结果，不新增人物或物件。"
            "首段start_state与末段end_state接回原unit；原visible_character_ids与visible_prop_names每项至少在一个新段真实入画，不能全程移到画外删引用。"
            "只改变取景和动作分段，不把后来入画的人或物提前画入首态；"
            "画外人物仍保持原位和持物状态。相邻片段只读，不输出；新片段首尾接回原剧情。\n"
            "每段含action、动作秒数、整段人物、起止态及dialogues；一段围绕一个可拍重点。\n"
            + '<input>' + _compact(payload) + '</input>')


def validate_unit_split(source: dict[str, Any], replacements: list[dict[str, Any]]) -> None:
    """Losslessly replace one unit without silently deleting its references."""
    if not isinstance(replacements, list) or len(replacements) < 2:
        raise ValueError('reference repair must split the source into at least two units')

    def dialogue_stream(units):
        return [(line['speaker'], char, line['emotion']) for unit in units
                for line in unit['dialogues'] for char in line['text']]

    if dialogue_stream([source]) != dialogue_stream(replacements):
        raise ValueError('unit repair changed dialogue text, speaker, order or emotion')
    original_cast = set(source['visible_character_ids'])
    repaired_cast = {person for unit in replacements for person in unit['visible_character_ids']}
    if repaired_cast != original_cast:
        raise ValueError('unit repair added or removed an authored character')

    def props(units):
        return {name for unit in units for name in unit.get('visible_prop_names', [
            prop for state in ('start_state', 'end_state') for prop in unit[state].get('prop_names', [])])}

    if props([source]) != props(replacements):
        raise ValueError('unit repair added or removed an authored prop')
    for boundary, replacement in (('start_state', replacements[0]), ('end_state', replacements[-1])):
        for field in ('subject_ids', 'prop_names'):
            if not set(replacement[boundary].get(field, [])) <= set(source[boundary].get(field, [])):
                raise ValueError(f'unit repair changed the source {boundary} inventory')


def spoken_units(text: str, language: str) -> int:
    if language == "en":
        return len(re.findall(r"\b[\w']+\b", text))
    return len(re.findall(r"[\u3400-\u9fff]", text))


def _split_turn(text: str, ceiling: int, language: str) -> list[str]:
    """Split only at spoken phrase boundaries, preserving every character."""
    pieces: list[str] = []
    rest = text
    while spoken_units(rest, language) > ceiling:
        boundaries = [m.end() for m in re.finditer(r"[。！？!?；;，,：:](?:[”’\"']*)|\s+|\.(?=\s|$)", rest)]
        candidates = [i for i in boundaries if rest[:i].strip()
                      and 0 < spoken_units(rest[:i], language) <= ceiling]
        if not candidates:
            raise ValueError("one spoken phrase exceeds H3 capacity; author must repair this scene, not truncate dialogue")
        cut = max(candidates)
        pieces.append(rest[:cut])
        rest = rest[cut:]
    if rest:
        pieces.append(rest)
    if "".join(pieces) != text:
        raise AssertionError("dialogue packaging changed text")
    return pieces


def package_scene_dialogue(core: dict[str, Any], characters: list[dict[str, Any]],
                           outline: dict[str, Any], drafts: list[dict[str, Any]], *,
                           spoken_budget: int, max_lines: int = 0,
                           language: str = "zh", minimum_shots: int = 1,
                           maximum_seconds: float = 15.0,
                           timing_config: dict[str, Any] | None = None,
                           max_speakers: int = 1,
                           reference_image_budget: int | None = None,
                           video_reference_image_budget: int | None = None) -> dict[str, Any]:
    """Combine explicitly linked performances and enforce per-video capacity."""
    scenes = outline["scenes"]
    if len(scenes) != len(drafts):
        raise ValueError("scene drafts do not match outline")
    ceiling = spoken_budget if spoken_budget > 0 else 10**9
    max_lines = max(0, max_lines)  # Zero: no artificial turn-count limit.
    maximum_seconds = min(15.0, float(maximum_seconds))
    if maximum_seconds <= 0:
        raise ValueError("H3 segment duration must be positive")
    timing_config = timing_config or {}

    def fits(lines: list[dict[str, Any]]) -> bool:
        return (not max_lines or len(lines) <= max_lines) and (
            len({line["speaker"] for line in lines}) <= max_speakers
        ) and sum(spoken_units(line["text"], language) for line in lines) <= ceiling and estimate_native_dialogue_seconds(
            [line["text"] for line in lines], language=language, i2v_config=timing_config,
        ) <= maximum_seconds

    def performance_seconds(unit: dict[str, Any]) -> float:
        lines = unit["dialogues"]
        speech_seconds = estimate_native_dialogue_seconds(
            [line["text"] for line in lines], language=language, i2v_config=timing_config,
        ) if lines else 0.0
        return max(float(unit["action_duration_seconds"]), speech_seconds)

    def combine_take(left: dict[str, Any], right: dict[str, Any], character_ids: set[str]) -> dict[str, Any] | None:
        lines = left["dialogues"] + right["dialogues"]
        duration = performance_seconds(left) + performance_seconds(right)
        if duration > maximum_seconds or not fits(lines):
            return None
        joined = {
            "action": "\n".join((left["action"], right["action"])),
            "action_duration_seconds": duration,
            "dialogues": lines,
            "start_state": left["start_state"],
            "end_state": right["end_state"],
            "visible_character_ids": list(dict.fromkeys(left["visible_character_ids"] + right["visible_character_ids"])),
            "visible_prop_names": list(dict.fromkeys(left["visible_prop_names"] + right["visible_prop_names"])),
        }
        if left.get("dialogue_entry"):
            joined["dialogue_entry"] = left["dialogue_entry"]
        try:
            validate_scene_dialogue({"units": [joined]}, character_ids,
                                    reference_image_budget=reference_image_budget,
                                    video_reference_image_budget=video_reference_image_budget)
        except ReferenceBudgetExceeded:
            return None
        return joined

    def pieces_for(text: str) -> list[str]:
        pieces = []
        for rest in _split_turn(text, ceiling, language):
            while not fits([{"speaker": "current", "text": rest}]):
                boundaries = [m.end() for m in re.finditer(
                    r"[。！？!?；;，,：:](?:[”’\"']*)|\s+|\.(?=\s|$)", rest)]
                valid = [i for i in boundaries if rest[:i].strip() and fits([
                    {"speaker": "current", "text": rest[:i]}])]
                if not valid:
                    raise ValueError("one spoken phrase exceeds H3 duration; repair the scene, not speed up or truncate")
                cut = max(valid)
                pieces.append(rest[:cut])
                rest = rest[cut:]
            if rest:
                pieces.append(rest)
        if "".join(pieces) != text:
            raise AssertionError("duration packaging changed dialogue")
        return pieces
    groups: list[tuple[int, dict[str, Any]]] = []
    expected: list[tuple[str, str]] = []
    for scene_index, draft in enumerate(drafts):
        character_ids = set(scenes[scene_index]["character_ids"])
        validate_scene_dialogue(draft, character_ids,
                                reference_image_budget=reference_image_budget,
                                video_reference_image_budget=video_reference_image_budget)
        takes: list[tuple[dict[str, Any], bool | None]] = []
        for unit in draft["units"]:
            tail_link = unit.get("continues_previous_take") if takes else None
            if tail_link is True:
                previous, previous_link = takes[-1]
                ending, opening = previous.get("end_state"), unit.get("start_state")
                tail_link = bool(ending and opening and all(
                    set(ending.get(key, [])) == set(opening.get(key, []))
                    for key in ("subject_ids", "prop_names")
                ))
                if tail_link:
                    joined = combine_take(previous, unit, character_ids)
                    if joined is not None:
                        takes[-1] = (joined, previous_link)
                        continue
            takes.append((unit, tail_link))
        for unit, tail_link in takes:
            action_seconds = float(unit.get("action_duration_seconds", 0))
            if action_seconds > maximum_seconds:
                raise ValueError("action exceeds H3 duration; split it into separate scene units")
            current = {"action": unit["action"],
                       "action_duration_seconds": action_seconds,
                       "visible_character_ids": list(unit["visible_character_ids"]), "dialogues": []}
            if tail_link is not None:
                current["continues_previous_take"] = tail_link
            for key in ('start_state', 'end_state', 'visible_prop_names', 'dialogue_entry'):
                if key in unit:
                    current[key] = copy.deepcopy(unit[key])
            for line in unit["dialogues"]:
                expected.append((line["speaker"], line["text"]))
                pieces = pieces_for(line["text"])
                for piece in pieces:
                    if current["dialogues"] and not fits(current["dialogues"] + [{**line, "text": piece}]):
                        continuation = copy.deepcopy(current.get('end_state'))
                        groups.append((scene_index, current))
                        current = {"action": "延续当前表演，不重新开始已完成的动作。",
                                   "action_duration_seconds": 0.0,
                                   "visible_character_ids": list(unit["visible_character_ids"]), "dialogues": []}
                        if continuation is not None:
                            current.update(start_state=copy.deepcopy(continuation), end_state=continuation)
                            if 'visible_prop_names' in unit:
                                current['visible_prop_names'] = list(continuation.get('prop_names', []))
                    current["dialogues"].append({**line, "text": piece})
            groups.append((scene_index, current))
    if reference_image_budget is not None or video_reference_image_budget is not None:
        # A duration split starts from the authored end state. Check that new
        # opening as well, rather than accepting an unrenderable continuation.
        for scene_index, group in groups:
            validate_scene_dialogue({'units': [group]}, set(scenes[scene_index]['character_ids']),
                                    reference_image_budget=reference_image_budget,
                                    video_reference_image_budget=video_reference_image_budget)
    # Keep explicit cuts. A requested minimum may be reached by separating
    # real reply turns without inventing dialogue or padding with silent filler.
    while len(groups) < minimum_shots:
        # A merged authored action cannot be split at a dialogue boundary
        # without authoring its intermediate physical state. Do not invent it.
        index = next((i for i, (_, group) in enumerate(groups)
                      if len(group["dialogues"]) > 1 and 'start_state' not in group), None)
        if index is None:
            break
        scene_index, group = groups[index]
        tail = copy.deepcopy(group)
        tail["action"] = "延续当前表演，不重新开始已完成的动作。"
        tail["action_duration_seconds"] = 0.0
        if 'end_state' in group:
            tail['start_state'] = copy.deepcopy(group['end_state'])
        tail["dialogues"] = group["dialogues"][1:]
        group["dialogues"] = group["dialogues"][:1]
        groups.insert(index + 1, (scene_index, tail))
    shots: list[dict[str, Any]] = []
    beats = [{"id": f"beat_{i+1:02d}", **{k: scene[k] for k in
               ("objective", "move_and_countermove", "turn") if k in scene}, "shot_ids": []}
             for i, scene in enumerate(scenes)]
    for index, (scene_index, group) in enumerate(groups, 1):
        shot_id = f"shot_{index:03d}"
        if not beats[scene_index]["shot_ids"]:
            scene = scenes[scene_index]
            group["action"] = f"{scene['location']}，{scene['time']}。{group['action']}"
        shots.append({"id": shot_id, **group, "speech_mode":
                      ("silent_action" if not group["dialogues"] else "single_move"
                       if len(group["dialogues"]) == 1 else "immediate_exchange")})
        if group["dialogues"] and not fits(group["dialogues"]):
            raise AssertionError("dialogue packaging exceeded H3 segment capacity")
        beats[scene_index]["shot_ids"].append(shot_id)
    expected_stream = [(speaker, char) for speaker, text in expected for char in text]
    packaged_stream = [(line["speaker"], char) for shot in shots
                       for line in shot["dialogues"] for char in line["text"]]
    if expected_stream != packaged_stream:
        raise AssertionError("dialogue packaging changed order, speaker or text")
    return {**copy.deepcopy(core), "characters": copy.deepcopy(characters),
            "beat_ladder": beats, "shots": shots,
            "_scene_groups": [
                {"location": scene["location"], "time": scene["time"],
                 "shot_ids": list(beat["shot_ids"]),
                 "entry_state": list(scene.get("entry_state", [])),
                 "introduced_facts": list(scene.get("introduced_facts", []))}
                for scene, beat in zip(scenes, beats)
            ], "shot_count_decision": {
                "chosen_count": len(shots), "rhythm_profile": "standard",
                "decision_basis": (
                    f"在{maximum_seconds:g}秒和{max_speakers}位说话人的容量内合并明确标为同一镜的连续表演，"
                    "保留有意切镜和完整对白。"
                ),
                "short_pressure_line_shot_ids": [],
            }}


def repackage_scene_screenplay(screenplay: dict[str, Any], *,
                              scene_replacements: dict[tuple[str, ...], list[dict[str, Any]]] | None = None,
                              **capacity: Any) -> dict[str, Any]:
    """Reapply the same lossless timing contract after a writer edits dialogue.

    Only pre-production scene-first scripts carry these authored groups. No
    production assets exist yet, so regenerated segment IDs cannot orphan media.
    """
    shots = screenplay["shots"]
    groups = screenplay.get("_scene_groups") or []
    if set(scene_replacements or {}) - {tuple(group["shot_ids"]) for group in groups}:
        raise ValueError("Scene repair references an unknown authored scene")
    if [sid for group in groups for sid in group["shot_ids"]] != [s["id"] for s in shots]:
        raise ValueError("Scene packaging needs an exact ordered partition of the screenplay")
    by_id = {s["id"]: s for s in shots}
    scenes, drafts = [], []
    for index, group in enumerate(groups):
        ids = group["shot_ids"]
        beat = next((b for b in screenplay.get("beat_ladder", []) if b.get("shot_ids") == ids), None)
        if beat is None:
            raise ValueError("Scene packaging cannot lose its authored beat")
        scenes.append({"location": group["location"], "time": group["time"],
                       "entry_state": list(group.get("entry_state", [])),
                       "introduced_facts": list(group.get("introduced_facts", [])),
                       **{k: beat[k] for k in ("objective", "move_and_countermove", "turn") if k in beat}})
        replacement = (scene_replacements or {}).get(tuple(ids))
        units = (copy.deepcopy(replacement) if replacement is not None else
                 [copy.deepcopy({k: by_id[sid][k] for k in
                  ("action", "start_state", "end_state", "visible_prop_names", "action_duration_seconds",
                   "visible_character_ids", "dialogues", "continues_previous_take", "dialogue_entry")
                  if k in by_id[sid]}) for sid in ids])
        prefix = f"{group['location']}，{group['time']}。"
        if units and units[0]["action"].startswith(prefix):
            units[0]["action"] = units[0]["action"][len(prefix):]
        # Scene dialogue validation also needs the cast, not just current speakers.
        scenes[-1]["character_ids"] = list(dict.fromkeys(
            cid for sid in ids for cid in [*by_id[sid]["visible_character_ids"],
                *[line['speaker'] for line in by_id[sid]['dialogues']]]))
        drafts.append({"units": units})
    return package_scene_dialogue(screenplay, screenplay["characters"],
        {"scenes": scenes}, drafts, **capacity)


def scene_dialogue_repair_prompt(screenplay: dict[str, Any], group: dict[str, Any],
                                  issues: list[dict[str, Any]]) -> str:
    """Only one authored scene and cited context, never the full transcript."""
    ids = set(group["shot_ids"])
    groups = screenplay["_scene_groups"]
    index = groups.index(group)
    beat = next(b for b in screenplay["beat_ladder"] if b["shot_ids"] == group["shot_ids"])
    cited_ids = {lid for issue in issues for lid in issue["line_ids"]}
    context = [{"line_id": f"{shot['id']}:line_{i:02d}", **line}
               for shot in screenplay["shots"] if shot["id"] not in ids
               for i, line in enumerate(shot["dialogues"], 1)
               if f"{shot['id']}:line_{i:02d}" in cited_ids]
    needed_cast = {cid for shot in screenplay["shots"] if shot["id"] in ids
                   for cid in [*shot["visible_character_ids"],
                       *[line['speaker'] for line in shot['dialogues']]]} | {line["speaker"] for line in context}
    data = {"global": {"cast": _cast([c for c in screenplay["characters"] if c["id"] in needed_cast]),
                       "prior_facts": [fact for g in groups[:index] for fact in g.get("introduced_facts", [])]},
            "scene": {k: group.get(k, []) for k in ("entry_state", "introduced_facts")},
            "scene_progression": {k: beat[k] for k in ("objective", "move_and_countermove", "turn") if k in beat},
            "units": [{"source_shot_id": shot["id"],
                       **{k: shot[k] for k in ("action", "start_state", "end_state", "action_duration_seconds", "visible_character_ids") if k in shot},
                       "dialogues": [{"line_id": f"{shot['id']}:line_{i:02d}", **line}
                                     for i, line in enumerate(shot["dialogues"], 1)]}
                      for shot in screenplay["shots"] if shot["id"] in ids],
            "read_only_cited_dialogue": context, "issues": issues}
    # In direct-script mode the actual boundary performances, not a second
    # prose outline, define continuity for a bounded local repair.
    if screenplay.get("_authoring_mode") == "complete_script":
        data.pop("scene_progression")
        data.pop("scene")
        data["read_only_boundary"] = [
            {k: shot[k] for k in ("action", "visible_character_ids", "dialogues")}
            for neighbour in groups[max(0, index - 1):index] + groups[index + 1:index + 2]
            for shot in screenplay["shots"]
            if shot["id"] == (neighbour["shot_ids"][-1] if groups.index(neighbour) < index
                              else neighbour["shot_ids"][0])
        ]
    return f"""只修订当前一场的断接或重复交锋，输出 units JSON，不重写整部故事。
- {CONTINUOUS_SHOT_GUIDANCE}给出正常速度演完所需的 action_duration_seconds（0.5–15秒）。
- 每段给出 start_state、end_state，各含静态 description 和当时可见形态 subject_ids；只锁因果必需的实体状态，普通站姿和朝向留给生产调度。首态不预演结果，末态接到后段。保留各人物形态 id，不合并现实与回忆、镜像等独立出场形态。
- 先看 issues 指出的前后话题：把回应接回眼下未处理的问题，删去不影响选择的岔话，保留有因果依据的转移、揭露和改口。不是仅换同义词，也不强求每场只谈一个话题。
- 可以合并或删除发言和重复行动，不锁定原台词条数；保留首次听众理解所必需的前提、人物动机和本场结果。其他场对白只读，不输出。
- 只凭当前输入修改：不增加背景、人物、证据、条件或新支线来冒充推进；不改变进入状态与既定结果。prior_facts 是规划交代，实际是否已说过以只读对白及引用证据为准。
- 按 source_shot_id/line_id 定位 issues，只改问题及必要承接。区分亲见、获告知与推断；动作中知道不等于已在对白交代，不能把未说出的信息写成“某人说过”。可删去无依据的断言，不靠新增证据补漏洞。定位编号只读，不输出。
- 保留有意义的回声，不强求每句新信息。text用普通句读；停顿写在action或emotion，不用连续省略号或装饰标点，用户要求逐字保留的原文不改。
- 人物做出选择后用行动及对方反应继续，不再逐项复述理由或总结主题。保留必要的在场人物、站位与动作结果；无对白表演可以留下。
- issues 中的 P 编号只是审核匿名标记，speaker 仍只用 cast.id，不添加或改名人物。
""" + DIALOGUE_PERFORMANCE_GUIDANCE + "\n<input>" + _compact(data) + "</input>"
