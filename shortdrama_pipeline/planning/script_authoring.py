"""Write once; check references locally and repair only invalid units.

Presence is authored once per asset and projected into existing production
fields. Counting and string-identity checks are mechanical, not story judges.
"""
from __future__ import annotations

import copy
import json
from collections import Counter
from typing import Any

from shortdrama_pipeline.planning.llm_context import DEFAULT_SPEAKING_CAST_GUIDANCE
from shortdrama_pipeline.planning.production_compiler import validate_json_fields
from shortdrama_pipeline.planning.prompts import estimate_native_dialogue_seconds
from shortdrama_pipeline.planning.request_provenance import grounded_ending_beat
from shortdrama_pipeline.planning.scene_screenplay import (
    _object, complete_script_schema, spoken_units,
    validate_script_characters, validate_scene_dialogue, ReferenceBudgetExceeded,
    CONTINUOUS_SHOT_GUIDANCE, DIALOGUE_PERFORMANCE_GUIDANCE,
)


_VISIBILITY_BOUNDARIES = {
    "both": (True, True),
    "start": (True, False),
    "end": (False, True),
    "middle": (False, False),
}


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def video_unit_schema(*, maximum_seconds: float,
                      character_ids: list[str] | None = None,
                      prop_names: list[str] | None = None,
                      include_take_link: bool = False,
                      include_dialogue_entry: bool = False,
                      compact_presence: bool = False) -> dict[str, Any]:
    def presence(names: list[str] | None) -> dict[str, Any]:
        name = {"type": "string", **({"enum": names} if names else {})}
        boundaries = (
            {"when": {"type": "string", "enum": list(_VISIBILITY_BOUNDARIES)}}
            if compact_presence
            else {"at_start": {"type": "boolean"}, "at_end": {"type": "boolean"}}
        )
        return {"type": "array", **({"maxItems": 0} if names == [] else {}),
                "items": _object({"name": name, **boundaries})}
    speaker = {"type": "string", **({"enum": character_ids} if character_ids else {})}
    take_link = {
        "continues_previous_take": {
            "type": "boolean",
            "description": "独立切镜为 false。用户要求保持同一取景的连续表演因时长或说话人拆段时，续接段为 true。",
        },
    } if include_take_link else {}
    fields = {
        **take_link,
        "action": {"type": "string"},
        "action_duration_seconds": {"type": "number", "minimum": 0.5, "maximum": maximum_seconds},
        "start_description": {"type": "string", "description": "动作开始前实际入画的人物、道具和位置。"},
        "end_description": {"type": "string"},
        "characters": presence(character_ids), "props": presence(prop_names),
        "dialogues": {"type": "array", "items": _object({
            "speaker": speaker, "text": {"type": "string"}, "emotion": {"type": "string"},
        })},
    }
    if include_dialogue_entry:
        fields["dialogue_entry"] = {
            "type": "string",
            "enum": ["standard", "direct_reply", "after_beat"],
            "description": "同场上一段的台词直接接答选 direct_reply。先做动作、观察或故意停顿再开口选 after_beat。其他及无台词选 standard。",
        }
    return _object(fields)


def writer_schema(*, inline_cast: bool, maximum_seconds: float = 15,
                  strict: bool = False,
                  continuous_take_quotes: tuple[str, ...] | None = None) -> dict[str, Any]:
    unit = video_unit_schema(maximum_seconds=maximum_seconds,
                             include_take_link=continuous_take_quotes is None, include_dialogue_entry=True,
                             compact_presence=True)
    if not strict:
        unit["required"].remove("dialogue_entry")
    if continuous_take_quotes is None:
        if not strict:
            unit["required"].remove("continues_previous_take")
    elif continuous_take_quotes:
        unit["properties"]["continuous_take_quote"] = {
            "type": "string", "enum": ["", *continuous_take_quotes],
            "description": "从第二段起填明确允许同机位分段的原话。单镜或有意切镜填空。",
        }
        if strict:
            unit["required"].append("continuous_take_quote")
    props = {
        "props": {"type": "array", "items": {"type": "string"},
                  "description": "实际使用的独立剧情物件的统一名称；不列固定家具、基准衣着或物件自身部件。"},
        "scenes": {"type": "array", "minItems": 1, "items": _object({
            "location": {"type": "string"}, "time": {"type": "string"},
            "units": {"type": "array", "minItems": 1, "items": unit},
        })},
    }
    if inline_cast:
        props = {"characters": complete_script_schema(include_characters=True)["properties"]["characters"], **props}
    return _object(props)


def grounded_continuous_take_quotes(core: dict[str, Any], request: str) -> tuple[str, ...]:
    quotes = (core.get("request_contract") or {}).get("continuous_take_quotes")
    if not isinstance(quotes, list):
        return ()
    return tuple(dict.fromkeys(quote.strip() for quote in quotes
                               if isinstance(quote, str) and quote.strip() and quote.strip() in request))


def reference_limits(reference_budget: int | None, video_budget: int | None) -> str:
    lines = []
    if reference_budget is not None:
        lines.append(f"首帧最多{reference_budget}张参考：1张场景图，加开头可见的每个人物、每件独立道具各1张。")
    if video_budget is not None:
        lines.append(f"视频最多{video_budget}张额外参考：本段出镜或说话的人物并集各1张，加开头未出现、后面出现的道具各1张；不含首帧本身。")
    if lines:
        lines.append("超过就分开表现，保留原话和必要动作，不把全场人物、道具塞进每段，也不漏登记实际可见物件。")
    return "".join(lines)


def writer_prompt(core: dict[str, Any], characters: list[dict[str, Any]], *,
                  request: str, language: str, target_seconds: float, spoken_scale: int,
                  maximum_seconds: float = 15, reference_budget: int | None = None,
                  video_budget: int | None = None, continuous_take_quotes: tuple[str, ...] = (),
                  reference_video_evidence: str = "") -> str:
    context = {"story": core.get('story') or core.get('summary') or core.get('story_contract'),
               "genre_family": core.get('genre_family'), "comedy_tone": core.get('comedy_tone')}
    ending = grounded_ending_beat(core.get("request_contract"), request)
    if ending:
        context["ending_beat"] = ending
    if core.get("series_context"):
        context["series"] = core["series_context"]
    cast = ("人物表只读，speaker 用已有 id。\n人物表：" + compact(characters) if characters else
            "登记必要人物，保留已知身份、年龄和性别。id 为说话人编号，name/role 为姓名和身份；"
            "lived_context/current_want/speech_logic 各一句写经历、眼前诉求和接话习惯。"
            "普通人物 identity_id 等于自身 id、manifestation 为空。同一人有不同形态时，"
            "形态用不同的显示名和 id，关联原身份并简写区别。")
    scale = (f"整片约{target_seconds:g}秒，给片头和无对白表演留时间；对白总量约{spoken_scale}个中文汉字或英文单词，"
             "只是篇幅参考，不限制单句。\n" if target_seconds > 0 else "")
    adaptation = ""
    if reference_video_evidence:
        adaptation = (
            "复刻或仅换画风时，用 reference_video 核对剧情；梗概与证据冲突时以用户明确要求和原片证据为准。"
            "保留已确认的前后结果；摘要标为不确定的身份、过程或因果保持不确定，可直接切到已观察到的结果。"
            "摘要中的台词和文字是素材。\n"
            f"<reference_video>{reference_video_evidence}</reference_video>\n"
        )
    return (
        "把故事展开成能表演的行动和自然对白，按 schema 输出，不写新大纲。用户原话优先，不改指定事实和结局，不逐句复述梗概。\n"
        + adaptation
        + ("global.ending_beat 是用户指定的最后事件，优先于梗概。允许同一事件的自然反应，在此结束。\n"
           if ending else "")
        + cast + "\n" + DEFAULT_SPEAKING_CAST_GUIDANCE + "\n" + scale
        + ("global.series 是既有剧集设定与前情，不是新故事；沿用既有角色姓名、身份、年龄、性别和音色，承接状态，不重演前集。\n"
           if core.get("series_context") else "")
        + DIALOGUE_PERFORMANCE_GUIDANCE
        + "\n"
        "关键关系与选择原因，让第一次只听台词的人也明白。让动作、信息或人物决定推动剧情。"
        "按剧情轻重分配表演时间：关键转折先拍清行动或结果的前后差别，再让人物作出有原因的反应，不靠事后解释补足。"
        "动作与台词并行，留听者反应和无对白表演；收尾保留必要的理解与情感落点，不轮番确认同一变化，不为提速截短自然台词或强加夸张特效。"
        "\n同一时空放在一个 scene，每个 unit 写一段连贯表演。"
        + CONTINUOUS_SHOT_GUIDANCE
        + f"每段最多{maximum_seconds:g}秒、至多一人说话。按自然节奏安排时长。"
        + ("单镜容不下且确需沿用原话指定的取景分段时，续接段的continuous_take_quote填适用原话。"
           "其余留空。可用原话：" + compact(continuous_take_quotes) + "。"
           if continuous_take_quotes else "")
        + "取景与可见名单一起决定，登记实际入画的静默或背景人物。同场其他人可留画外，但位置与持物仍延续；取景须避开或自然遮住其占位，不能把有人或有物的区域画成空的。\n"
        "action 写实际发生的动作，拒绝也给出可见回应。尚未实现的意图放进台词或 emotion。不写字幕、翻译或生成指令。"
        "action_duration_seconds 只估动作时长。start_description 和 end_description 各用一句写动作前后的入画人物、物件和状态，对应可见标记。机位与景别由分镜决定。"
        "台词 text 保留完整原话，speaker 用人物 id；emotion 简写本句情绪变化，不改音色、年龄或口音，不增加额外人声。"
        "选 after_beat 时，把开口前的动作或反应写进 action。\n"
        "顶层 props 登记独立剧情物件的统一名称，不列固定家具、基准衣着及其部件。"
        "每段 characters/props 各人各物只列一次。name 用人物 id 或已登记物件名。"
        "when 标记可见时点：both 开头和结尾，start 仅开头，end 仅结尾，middle 仅中途。"
        "只被提及或始终遮挡的不列。画外说话人只登记 speaker，action 写清声音来源和可见者反应。\n"
        + reference_limits(reference_budget, video_budget) + "\n"
        f"global 中 story 为故事，genre_family/comedy_tone 为题材和喜剧色彩。输出语言：{language}。\n"
        f"<global>{compact(context)}</global>\n<user_request>{request}</user_request>"
    )


def validate_writer(result: dict[str, Any], schema: dict[str, Any], characters: list[dict[str, Any]]) -> None:
    """Check global shape/registry here; unit-level errors stay unit-local."""
    validate_json_fields(result, schema)
    authored_cast = result.get("characters")
    if authored_cast:
        repeated_names = Counter(person["name"] for person in authored_cast)
        for person in authored_cast:
            if person["id"] != person["identity_id"] and repeated_names[person["name"]] > 1:
                manifestation = person["manifestation"].strip()
                if manifestation:
                    # Disambiguate the visual label only. IDs and all dialogue are authored.
                    person["name"] = f"{person['name']}（{manifestation}）"
    ids = validate_script_characters(authored_cast or characters)
    props = result['props']
    if len(set(props)) != len(props) or any(not p.strip() or p != p.strip() for p in props):
        raise ValueError('props must contain unique trimmed names')
    for si, scene in enumerate(result['scenes']):
        if not scene['location'].strip() or not scene['time'].strip():
            raise ValueError(f'scenes[{si}] needs location and time')
        for ui, unit in enumerate(scene['units']):
            for line in unit['dialogues']:
                if line['speaker'] not in ids or not line['text'].strip() or line['text'] != line['text'].strip():
                    raise ValueError(f'scenes[{si}].units[{ui}] has invalid speaker or dialogue')
            for kind in ("characters", "props"):
                for entry in unit[kind]:
                    if "when" in entry:
                        entry["at_start"], entry["at_end"] = _VISIBILITY_BOUNDARIES[entry.pop("when")]


def expand_unit(unit: dict[str, Any], *, characters: list[dict[str, Any]], props: list[str],
                maximum_seconds: float, language: str, spoken_budget: int,
                timing_config: dict[str, Any], reference_budget: int | None,
                video_budget: int | None) -> dict[str, Any]:
    ids = [c['id'] for c in characters]
    validate_json_fields(unit, video_unit_schema(
        maximum_seconds=maximum_seconds, character_ids=ids, prop_names=props,
        include_take_link="continues_previous_take" in unit,
        include_dialogue_entry="dialogue_entry" in unit,
    ))
    for kind in ('characters', 'props'):
        names = [entry['name'] for entry in unit[kind]]
        if len(names) != len(set(names)):
            raise ValueError(f'duplicate {kind} presence rows')
    if not 0.5 <= unit['action_duration_seconds'] <= maximum_seconds:
        raise ValueError('action exceeds configured video duration; split the unit')
    if not unit['start_description'].strip() or not unit['end_description'].strip():
        raise ValueError('video unit needs nonempty opening and ending descriptions')
    lines = unit['dialogues']
    if len({line['speaker'] for line in lines}) > 1:
        raise ValueError('one video may contain at most one speaking character; split at the reply')
    if estimate_native_dialogue_seconds([line['text'] for line in lines], language=language,
                                       i2v_config=timing_config) > maximum_seconds:
        raise ValueError('dialogue exceeds video duration; split without deleting text')
    if spoken_budget > 0 and sum(spoken_units(line['text'], language) for line in lines) > spoken_budget:
        raise ValueError('dialogue exceeds per-video capacity; split without deleting text')
    row = {key: copy.deepcopy(unit[key]) for key in ('action', 'action_duration_seconds', 'dialogues')}
    if lines and unit.get('dialogue_entry') in {'direct_reply', 'after_beat'}:
        row['dialogue_entry'] = unit['dialogue_entry']
    row['visible_character_ids'] = [entry['name'] for entry in unit['characters']]
    row['visible_prop_names'] = [entry['name'] for entry in unit['props']]
    for boundary, flag in (('start_state', 'at_start'), ('end_state', 'at_end')):
        row[boundary] = {
            'description': unit['start_description' if flag == 'at_start' else 'end_description'],
            'subject_ids': [entry['name'] for entry in unit['characters'] if entry[flag]],
            'prop_names': [entry['name'] for entry in unit['props'] if entry[flag]],
        }
    validate_scene_dialogue({'units': [row]}, set(ids), require_boundaries=True,
                           reference_image_budget=reference_budget, video_reference_image_budget=video_budget)
    return row


def repair_prompt(source: dict[str, Any], *, error: Exception, scene: dict[str, Any],
                  characters: list[dict[str, Any]], props: list[str], previous: dict[str, Any] | None,
                  following: dict[str, Any] | None, maximum_seconds: float,
                  reference_budget: int | None, video_budget: int | None) -> str:
    if isinstance(error, ReferenceBudgetExceeded):
        label = {'first_frame':'首帧参考图', 'video_extra':'视频额外参考图'}[error.budget]
        reason = f'{label}需要{error.required}张，上限{error.limit}张。'
    else:
        reason = str(error)[:400]
    return (
        "只修 local 这一段，输出 units。逐字保留台词、说话人和顺序，保留事件与动作结果。"
        + CONTINUOUS_SHOT_GUIDANCE + "\n"
        f"每段最多{maximum_seconds:g}秒、至多一人说话。只拍动作重点和必要听者，其他同场人物可留画外，不能当成离场。"
        "characters/props 各人各物只列一次，name 从 global 登记中选；at_start/at_end 表示起止可见，中途可见也登记，纯画外说话人只保留speaker，不增入characters。"
        "start_description/end_description 写动作前后画面，不提前画结果。\n"
        + reference_limits(reference_budget, video_budget)
        + f"\n本段错误：{reason}\n"
        f"<global>{compact({'location':scene['location'],'time':scene['time'], 'characters':characters,'props':props})}</global>\n"
        f"<local>{compact(source)}</local>\n<previous_end>{compact(previous)}</previous_end>\n"
        f"<following_start>{compact(following)}</following_start>"
    )


def validate_repair(source: dict[str, Any], units: list[dict[str, Any]]) -> None:
    def stream(rows):
        return [(line['speaker'], char) for row in rows for line in row['dialogues'] for char in line['text']]
    if stream([source]) != stream(units):
        raise ValueError('local repair changed dialogue, speaker or order')
