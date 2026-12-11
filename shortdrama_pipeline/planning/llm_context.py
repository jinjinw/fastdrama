"""Task-specific LLM inputs; the complete plan stays on the server.

Projection is lossless for selected fields: no prose summarizer, character
limit, or heuristic deletion of dialogue, identity, or physical state.
"""
from __future__ import annotations

from copy import deepcopy
import json
from typing import Any

from shortdrama_pipeline.core.models import StoryPlan


DEFAULT_SPEAKING_CAST_GUIDANCE = (
    "默认让18岁及以上的角色承担对白，包括续集和改编。"
    "保留儿童角色的年龄、关键行动和剧情作用，用动作、表情或书面信息呈现，必要时由在场成年人自然接话。"
    "仅在用户明确要求该儿童开口或保留其原台词时，为该角色安排对白，并沿用其年龄和身份。"
)


PRODUCTION_LOCAL_INSTRUCTIONS = """只补本批 local_context.shots，输入只读；previous_event 只作当前反应的刺激，不复述或重演。
按原顺序保留每句原话、说话人和 ID，index 从0开始；text_en 给完整英文字幕。原话含外语时补 text_zh、spoken_language（混说为 mixed），不音译；普通中文省略这两个字段。
opening_frame 是动作前第0秒，description 是随后动作。场景布局与站位编号释义见本批scenes，人物起止站位以本镜为准。保留衣着、物件数量和归属；稍后出现的人按原动作入场，不提前画出或迁就错误首帧。
依据 character_bibles 和当前刺激，用简短英文写可表演的动作、说话方式和听者无声反应。情绪可稳定保持，有变化时交代触发；energy用自然语言描述力度，不造数值曲线。节奏、重音和语调可变，基础音色、年龄、性别、口音及音域不变。
composition 用 subject:<id> 绑定所有出镜者，包括背影；subjects 是整镜名单，voice_cast 不代表入画。不增员、复制或匿名替换，说话时嘴部清楚，听者不抢口型；reference_views 选 front/side/back，concealed_prop_ids 只列首帧须隐藏物，interaction_focus 仅用于动作插入镜，pov_subject_id 仅用于光学主观镜头。
保留地标站位及 blocking_change，物件可达且不复制；转头不换位。每镜一个说话人、一个连续摄影机镜头，允许既定平滑运镜，不加内部切镜、突然重构图或机械念词动作。
只写既定现场声，环境声低于对白，不加额外人声或 BGM。局部特效不扩散至背景；仅 final_shot_id 的 transition_to_next 可空。
"""


PRODUCTION_GLOBAL_INSTRUCTIONS = """首批另补共享字段；后批沿用，不重定义：
perspective_plan 固定全片视角；art_style 只写媒介、材质、色彩和光线，不约束音色或表演。
每人只建一个跨镜voice_profile，age_en复制人物选角，gender复制voice_gender（旧策划未提供时复制gender），不重新选角，未知不猜。voice_zh是直接发给ElevenLabs的中文音色描述，220字以内，一两句写清录音语言、已定年龄和声音性别、人物特有的音质与自然说话节奏；不写字段标签或英文枚举。女性明确为女性音色，不只笼统写“成年、饱满、清晰”；不因职业、稳重或性别未提及改成中性，明确的中性设定仍保留。casting_en/sound_en为同一音色的H3英文描述，用至少两项共鸣、质地或咬字特征体现其年龄，不只靠音高、气声或语速，不统一老化；delivery_en/range_en只变节奏和情绪，不改变年龄质地及基础音色，不强制病弱、慢速或全片低能量。四个英文字段合计≤800字符；输出前核对中英文与同一选角一致，无标签、咳嗽或喘息。
"""

PRODUCTION_INTRO_BEATS_INSTRUCTION = """intro 用本批已有事件编排2–3个短视频节拍，首拍呈现故事钩子，不剧透。visual 是无叠字的动作前画面；标题仅在独立封面落版段显示，不写入节拍画面。subject_ids 列全在场者；action_subject_id 指操作者，prop_holders 记录动作前持有人。结合原事件自检动作与起始状态是否衔接：操作者可以接触他人持物，不必改持有人；不凭空新增交接或事件。
"""

PRODUCTION_INTRO_NARRATION_INSTRUCTION = (
    "narration 写2–4句口语，不念标题；中英文同事实、近时长，按中文5字/秒、英文2.7词/秒估算，结束距片头结束0.2–0.6秒。\n"
)


def production_global_instructions(first_batch: bool, *, generate_intro_beats: bool = True) -> str:
    if not first_batch:
        return "仅补本批 shots，沿用既定 perspective_plan 与人物音色，不输出共享字段。\n"
    beats = PRODUCTION_INTRO_BEATS_INSTRUCTION if generate_intro_beats else "保留用户编辑的片头节拍，只补片头旁白。\n"
    return PRODUCTION_GLOBAL_INSTRUCTIONS + beats + PRODUCTION_INTRO_NARRATION_INSTRUCTION


def production_enrichment_messages(
    task_context: dict[str, Any], schema: dict[str, Any], shot_ids: list[str], *,
    first_batch: bool, native_dialogue: bool, batch_index: int, batch_count: int,
) -> list[dict[str, str]]:
    """One read-only context, one output contract; no accumulated plan history."""
    global_instructions = production_global_instructions(
        first_batch, generate_intro_beats="beats" in schema.get("intro", {}),
    )
    return [
        {"role": "system", "content": (
            "你是短剧生产补全 agent。只输出 schema 中的生产字段，故事、正文原话、说话人和 ID 锁定。"
            "仅片头旁白可按时长重写。只返回合法 JSON。")},
        {"role": "user", "content": (
            f"本批 {batch_index+1}/{batch_count}，仅处理 {json.dumps(shot_ids, ensure_ascii=False)}；"
            "global_context 是共享事实，local_context 是局部输入，均只读。\n"
            f"任务输入：\n{json.dumps(task_context, ensure_ascii=False, separators=(',', ':'))}\n"
            f"{global_instructions}{PRODUCTION_LOCAL_INSTRUCTIONS}"
            f"模式：{'现场对白' if native_dialogue else '旁白'}。\n"
            f"输出结构：\n{json.dumps(schema, ensure_ascii=False, separators=(',', ':'))}")},
    ]


def production_field_repair_messages(
    task_context: dict[str, Any], candidate: dict[str, Any], schema: dict[str, Any],
    field: str, error: Exception,
) -> list[dict[str, str]]:
    """Repair one rejected field; accepted sibling outputs stay on the server."""
    shared = task_context["global_context"]
    if field == "subjects":
        context = {"global_context": _pick(shared, (
            "voiceover_language", "voice_cast",
        ))}
        instruction = (
            "为全部登记人物补齐subjects中的voice_profile，不重新选角。"
            "age_en复制人物选角，gender复制voice_gender（旧策划未提供时复制gender）；"
            "voice_zh用220字以内中文写清同一年龄、声音性别、音质和自然节奏，"
            "英文字段描述同一音色，不加入临时情绪。"
        )
    elif field == "intro":
        context = {"global_context": _pick(shared, (
            "title", "summary", "art_style", "intro", "available_shot_ids",
        )), "local_context": _pick(task_context["local_context"], (
            "shots", "props", "scenes",
        ))}
        instruction = (
            "只修正intro中报告的问题，结合原事件核对出场、操作者及动作前持有人。"
            "操作者可接触他人持物，不必改持有人；不凭空新增交接或故事事件。"
            "同步修正visual和image_prompt，使其仍是动作前的首帧。"
            "保留其余正确节拍与旁白，不念标题。"
        )
    else:
        raise ValueError(f"unsupported production repair field: {field}")
    return [
        {"role": "system", "content": "只修正指定生产字段，返回合法JSON，不重写其他字段。"},
        {"role": "user", "content": (
            f"检查未通过：{error}\n{instruction}\n"
            f"只读事实：{json.dumps(context, ensure_ascii=False, separators=(',', ':'))}\n"
            f"待修正字段：{json.dumps({field: candidate.get(field)}, ensure_ascii=False, separators=(',', ':'))}\n"
            f"仅返回：{json.dumps({field: schema[field]}, ensure_ascii=False, separators=(',', ':'))}"
        )},
    ]


def _pick(source: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: deepcopy(source[key]) for key in keys
            if source.get(key) not in (None, "", [], {})}


def asset_compiler_context(screenplay: dict[str, Any]) -> dict[str, Any]:
    """Asset discovery needs all authored actions, not story-engine analysis."""
    shared = _pick(screenplay, (
        "genre_family", "comedy_tone",
    ))
    shared["characters"] = [
        _pick(item, ("id", "name", "role", "identity_id", "manifestation", "age", "gender",
                     "identity", "appearance", "voice", "voice_profile", "reference_images"))
        for item in screenplay.get("characters", []) if isinstance(item, dict)
    ]
    groups = screenplay.get("_scene_groups")
    if isinstance(groups, list) and groups:
        # Authored continuous-scene boundaries, not the full beat analyses or
        # dialogue history. A change of speaker is not a change of location.
        shared["scene_groups"] = [
            _pick(group, ("location", "time", "shot_ids"))
            for group in groups if isinstance(group, dict)
        ]
    local_shots = []
    previous_cast = None
    starts = {group["shot_ids"][0] for group in groups or []
              if isinstance(group, dict) and group.get("shot_ids")}
    for item in screenplay.get("shots", []):
        if not isinstance(item, dict):
            continue
        row = _pick(item, ("id", "scene_id"))
        # This exact prefix is inserted by our scene packager, not a semantic
        # keyword filter. The continuation rule is supplied once in the prompt.
        action = str(item.get("action") or "").removeprefix(
            "延续当前表演，不重新开始已完成的动作。"
        ).strip()
        if action:
            row["action"] = action
        row.update(_pick(item, ("start_state", "end_state")))
        if 'visible_prop_names' in item:
            row['visible_prop_names'] = deepcopy(item['visible_prop_names'])
        cast = item.get("visible_character_ids", [])
        if previous_cast != cast or item.get("id") in starts:
            row["visible_character_ids"] = deepcopy(cast)
        previous_cast = deepcopy(cast)
        if item.get("dialogues"):
            row["dialogues"] = [[line["speaker"], line["text"]]
                                for line in item["dialogues"]]
        local_shots.append(row)
    return {"global_context": shared, "local_shots": local_shots}


def asset_compiler_brief(screenplay: dict[str, Any], *, include_binding_instructions: bool = True) -> str:
    """Readable, lossless brief for this task, without a JSON document wrapper."""
    context = asset_compiler_context(screenplay)
    shared = context["global_context"]

    def text(value: Any) -> str:
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    lines = [f"{key}：{text(shared[key])}" for key in ("genre_family", "comedy_tone") if key in shared]
    lines.append("人物（ID｜姓名｜身份；其余为既定事实）")
    for character in shared["characters"]:
        identity = "｜".join(text(character.get(key, "")) for key in ("id", "name", "role"))
        facts = [f"{key}={text(value)}" for key, value in character.items() if key not in {"id", "name", "role"}]
        lines.append(identity + ("；" + "；".join(facts) if facts else ""))
    # Put reset boundaries on the affected shot, not in a distant scene table.
    # A new authored scene can reuse the same physical scene asset.
    starts = {group["shot_ids"][0]: group for group in shared.get("scene_groups", [])
              if group.get("shot_ids")}
    if context["local_shots"]:
        starts.setdefault(context["local_shots"][0]["id"], {})
    lines.append("镜头（在场名单省略时继承上镜；动作省略时继续表演）")
    for shot in context["local_shots"]:
        header = shot["id"]
        if shot["id"] in starts:
            group = starts[shot["id"]]
            setting = "｜".join(text(group[key]) for key in ("location", "time") if key in group)
            header += " 新场起点" + ("[" + setting + "]" if setting else "")
            if include_binding_instructions:
                header += "：重填scene_id、props、整镜人物initial_positions及必要initial_state；不继承上一场状态。"
        if "scene_id" in shot:
            header += " 场景=" + text(shot["scene_id"])
        if "visible_character_ids" in shot:
            header += " 在场=" + "、".join(shot["visible_character_ids"])
        lines.append(header)
        if "action" in shot:
            lines.append("动作：" + shot["action"])
        if 'visible_prop_names' in shot:
            lines.append('整镜可见道具：' + text(shot['visible_prop_names']))
        for key, label in (("start_state", "动作前"), ("end_state", "动作后")):
            if key in shot:
                state = shot[key]
                # Asset registration needs the exact visible descriptions,
                # not another copy of each shot's already listed cast/props.
                # Binding compilation still receives the full state object.
                if not include_binding_instructions and isinstance(state, dict):
                    state = state.get('description', '')
                lines.append(label + "：" + text(state))
        lines.extend(f"{speaker}：{dialogue}" for speaker, dialogue in shot.get("dialogues", []))
    return "\n".join(lines)


def production_enrichment_context(
    plan: StoryPlan, shot_ids: list[str], *, include_global_outputs: bool,
) -> dict[str, Any]:
    """Small shared contract plus the current batch's exact production inputs.

    The first request also authors every character's Voice Bible. Keep its
    complete casting inputs, but not unrelated scene/prop inventories or all
    characters' private psychology. Later batches receive only local cast.
    """
    core = plan.to_core_dict(include_editable_fields=False)
    wanted = set(shot_ids)
    shots = [shot for shot in core["shots"] if shot["id"] in wanted]
    if {shot["id"] for shot in shots} != wanted:
        raise ValueError("production context references an unknown shot")
    subject_ids = {sid for shot in shots for sid in shot.get("subjects", [])}
    aliases = {alias: subject.id for subject in plan.subjects
               for alias in (subject.id, subject.name)}
    subject_ids.update(
        aliases.get(line.get("speaker"), line.get("speaker"))
        for shot in shots for line in shot.get("dialogues", []) if line.get("speaker")
    )
    prop_ids = {pid for shot in shots for pid in shot.get("props", [])}
    scene_ids = {shot["scene_id"] for shot in shots}
    profiles = {subject.id: subject.voice_profile for subject in plan.subjects}

    def cast_input(item: dict[str, Any]) -> dict[str, Any]:
        # Visual identity is already compacted by Subject.from_dict(). Keep
        # all its explicit facts: apparent age/gender must not be guessed.
        result = {key: deepcopy(value) for key, value in item.items()
                  if key not in {"reference_images", "image_description_zh", "image_prompt"}}
        if profiles.get(item["id"]):
            result["voice_profile"] = deepcopy(profiles[item["id"]])
            if "voice" in result and result["voice"] == result["voice_profile"].get("voice_zh"):
                result.pop("voice")
        return result

    scenes = {item['id']: _pick(item, ('id', 'name', 'description', 'layout', 'atmosphere'))
              for item in core.get('scenes', []) if item['id'] in scene_ids}
    for item in core.get('scenes', []):
        if item['id'] in scenes and any(
                'opening_positions' not in ((shot.get('visual_directive') or {}).get('spatial_state') or {})
                for shot in shots if shot['scene_id'] == item['id']):
            # Legacy plans without per-shot positions still need their sole
            # scene-level staging description. Modern batches use local state.
            scenes[item['id']].update(_pick(item, ('blocking',)))
    stations: dict[str, dict[str, Any]] = {}
    conflicting_station_scenes: set[str] = set()
    for shot in shots:
        scene_id = shot['scene_id']
        descriptions = ((shot.get('visual_directive') or {}).get('spatial_state') or {}).get('station_descriptions')
        if scene_id not in scenes or not isinstance(descriptions, dict):
            continue
        shared_stations = stations.setdefault(scene_id, {})
        for identity, description in descriptions.items():
            if identity in shared_stations and shared_stations[identity] != description:
                conflicting_station_scenes.add(scene_id)
            shared_stations[identity] = deepcopy(description)
    for scene_id, descriptions in stations.items():
        if descriptions and scene_id not in conflicting_station_scenes:
            scenes[scene_id]['stations'] = descriptions

    shared = _pick(core, (
        "title", "summary", "subtitle_language", "voiceover_language",
        "perspective_plan", "art_style",
    ))
    shared["final_shot_id"] = plan.shots[-1].id if plan.shots else ""

    def shot_input(shot: dict[str, Any]) -> dict[str, Any]:
        result = {key: deepcopy(value) for key, value in shot.items() if key != "reference_images"}
        visual = result.get("visual_directive") or {}
        opening = visual.get("opening_frame")
        if isinstance(opening, dict):
            # The drawing instruction is a downstream rendering of the
            # canonical opening below, not another source of performance facts.
            opening.pop('image_prompt', None)
            # Same canonical definitions already live in visual.subject_forms.
            # Keep the projection local: never mutate the saved first-frame contract.
            if opening.get("subject_forms") and all(
                (visual.get("subject_forms") or {}).get(sid) == form
                for sid, form in opening["subject_forms"].items()
            ):
                opening.pop("subject_forms")
            spatial = visual.get("spatial_state") or {}
            # Only geometry is independent of the authored time-zero state.
            # Do not resend inherited prop/pose prose alongside that state.
            for key in ("opening_facts", "ending_facts", "opening_state", "ending_state"):
                spatial.pop(key, None)
            positions = spatial.get("opening_positions") or {}
            spatial["opening_positions"] = {sid: pos for sid, pos in positions.items()
                                            if sid in opening.get("subject_ids", [])}
            scene = scenes.get(shot['scene_id'], {})
            # Exact deduplication only. A different authored layout or a
            # conflicting legacy station definition stays visible to the LLM.
            if scene.get('layout') and spatial.get('scene_layout') == scene['layout']:
                spatial.pop('scene_layout')
            if scene.get('stations') and isinstance(spatial.get('station_descriptions'), dict):
                spatial.pop('station_descriptions')
            result.pop("world_blocking", None)
            visual.pop("world_blocking", None)
            visual.pop("continuity_opening_state", None)
        return result

    local: dict[str, Any] = {
        "shots": [shot_input(shot) for shot in shots],
        "props": [_pick(item, ("id", "name", "role", "appearance"))
                  for item in core.get("props", []) if item["id"] in prop_ids],
        "scenes": list(scenes.values()),
    }
    if include_global_outputs:
        shared["intro"] = deepcopy(core.get("intro", {}))
        shared["intro"].pop('cover_image_prompt', None)
        shared["voice_cast"] = [cast_input(item) for item in core.get("subjects", [])]
        shared["available_shot_ids"] = [shot['id'] for shot in shots]
    else:
        local["subjects"] = [cast_input(item) for item in core.get("subjects", [])
                             if item["id"] in subject_ids]
    bibles = (plan.dialogue_strategy or {}).get("character_bibles", {})
    local["character_bibles"] = {
        sid: _pick(bible, ("name", "role", "lived_context", "current_want",
                          "pressure_engine", "speech_logic", "physical_habit"))
        for sid, bible in bibles.items() if sid in subject_ids and isinstance(bible, dict)
    }
    # One neighboring stimulus is enough to play an opening reaction; never
    # append preceding dialogue history or the rest of the screenplay.
    indices = [i for i, shot in enumerate(core["shots"]) if shot["id"] in wanted]
    if indices and min(indices) > 0:
        previous = core["shots"][min(indices) - 1]
        if previous["scene_id"] == core["shots"][min(indices)]["scene_id"]:
            local["previous_event"] = _pick(previous, ("id", "scene_id", "description"))
            if previous.get("dialogues"):
                local["previous_event"]["last_dialogue"] = deepcopy(previous["dialogues"][-1])
    return {"global_context": shared, "local_context": local}
