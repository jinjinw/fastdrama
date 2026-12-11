from __future__ import annotations

import math
import json
import re
from typing import Any
from shortdrama_pipeline.planning.storyboard_composition import (
    composition_prompt, spatial_layout_contract, movement_space_prompt,
)

from shortdrama_pipeline.production.asset_policy import (
    PROP_TEXT_RULE, SCENE_FOUR_VIEW_LAYOUT, SCENE_EMPTY_SCOPE, SCENE_TEXT_RULE,
    should_promote_asset, subject_reference_metadata, subject_visual_form, scene_reference_layout,
    prop_reference_layout, WHITE_REFERENCE_BACKGROUND,
)
from shortdrama_pipeline.core.prompt_text import normalize_prompt_punctuation
from shortdrama_pipeline.planning.request_provenance import resolve_user_requirements
from shortdrama_pipeline.planning.reference_budget import video_reference_limit
from shortdrama_pipeline.production.image_contract import storyboard_requirements
from shortdrama_pipeline.core.models import (
    MontageBeat,
    PropAsset,
    SceneAsset,
    Shot,
    StoryPlan,
    Subject,
    is_nonverbal_insert_shot,
    dialogue_chinese_caption,
    spoken_dialogue_language,
    spoken_dialogue_text,
)


ASSET_NEGATIVE_TAIL = "禁止画外说明、视图标签、水印或界面元素；保留描述中明确指定的物内字样和标记，不自行添加。"
ASSET_EXPLICIT_TEXT_TAIL = (
    "物内字样按描述原文绘制，清楚、完整、方向正确；不加画外说明、视图标签、水印或界面。"
)
FULL_BODY_REFERENCE_RULE = (
    "取景检查：头部、头发、肩部、可见的双手、完整双腿、脚踝和双脚都必须在画面内；"
    "头顶和脚底各保留 8-12% 干净边距；宁可拉远，也不要裁切身体。"
)
PRODUCT_REFERENCE_RULE = (
    "取景检查：完整物体轮廓和所有身份标记都必须在画面内；"
    "物体四周保留 8-12% 干净边距；宁可拉远，也不要裁切边缘、链条、把手、封面、屏幕或角落。"
)
REFERENCE_AS_SOURCE_RULE = (
    "参考图只作为身份、材质、颜色和空间来源；最终画风以统一风格为准，且必须是新的单张成品图，"
    "不要复制参考图的白底、多视图分栏、标签、边框或设定表布局。"
)
VIDEO_NEGATIVE_TAIL = "禁止出现：BGM、文字字幕、水印。"
_SUBJECT_ANCHOR_KEYS = (
    "age_en",
    "manifestation",
    "visual_treatment_en",
    "gender",
    "appearance",
    "wardrobe",
    "features",
    "identity",
    "face_hair",
    "palette",
    "markers",
    "visual_tone",
    "body_shape",
    "face",
    "hair",
    "eyes",
    "clothing_or_material",
    "clothing",
    "colors",
    "unique_marks",
)
# Manifestation/render treatment already has its own explicit opening-frame
# field. Do not let that boilerplate consume the identity summary before the
# character's appearance and clothing have been included.
_STORYBOARD_SUBJECT_IDENTITY_KEYS = tuple(dict.fromkeys(
    key for key in ("appearance", "wardrobe", "face_hair", "features", *_SUBJECT_ANCHOR_KEYS)
    if key not in {"manifestation", "visual_treatment_en"}
))
_PROP_ANCHOR_KEYS = (
    "shape",
    "appearance",
    "material",
    "clothing_or_material",
    "colors",
    "unique_marks",
)
_SCENE_ANCHOR_KEYS = (
    "layout",
    "space_layout",
    "lighting",
    "palette",
    "materials",
    "environment_props",
    "atmosphere",
)
MAX_HARD_STORYBOARD_IDS = 5


def build_asset_image_contract(
    plan: StoryPlan, asset: Subject | PropAsset | SceneAsset, *, kind: str, view: str = "",
) -> dict[str, Any]:
    """Keep asset requirements as data shared by generation and candidate edits.

    These fields come from the declared asset type and plan, never from a
    keyword summary of the rendered prompt. A retry must not lose a requirement
    merely because its prose heading changed.
    """
    constraints: dict[str, str] = {}
    if kind == "subject":
        ensemble = subject_reference_metadata(asset)["reference_layout"] == "ensemble_reference_board"
        if view:
            constraints["layout"] = (
                f"单张{_reference_view_label(_normalize_reference_view(view))}全身图，白底，头顶到脚底完整可见。"
            )
        elif ensemble:
            constraints["layout"] = "横向白底阵容图，用一个连续画面展示描述中的群体，不分格、不复制成员。"
        else:
            constraints["layout"] = (
                "横向白底四视图设定板：左侧约1/3是正面面部特写，右侧依次为正面、左侧面、背面全身。"
            )
        if view:
            constraints["identity"] = "保持参考人物的外貌和服装，只改变观察角度，空手自然站立。"
        elif ensemble:
            constraints["identity"] = "人数和成员差异符合描述，保持统一服装制式；每人完整显示头脚，空手自然站立。"
        else:
            constraints["identity"] = "各视图保持同一人物的外貌和服装；全身视图完整显示头脚，空手自然站立。"
        constraints["scope"] = "使用均匀光照，不加入其他角色、道具或场景。"
    elif kind == "prop":
        pose = (asset.visual_spec or {}).get("reference_pose")
        if isinstance(pose, str) and pose.strip():
            constraints["presentation"] = "六格固定摆放：" + pose.strip()
        constraints["layout"] = (
            f"单张{_reference_view_label(_normalize_reference_view(view))}物体图，白底，完整轮廓可见。"
            if view else
            prop_reference_layout(asset)
        )
        constraints["identity"] = (
            "固定道具的摆放姿态和开合状态，只改变观察角度；外观和标记位置不变。"
        )
        constraints["scope"] = "不加入人物、手、环境或其他道具。"
    elif kind == "scene":
        context = "，".join(value for value in (asset.time_of_day.strip(), asset.location.strip()) if value)
        # Scene QA reads this immutable contract instead of the drawing prose.
        # Omitting the description made explicitly requested signs and room
        # features appear unspecified to the inspector.
        description = _clip_image_prompt_text(asset.description, 320)
        constraints['description'] = f"{context + '。' if context else ''}{description}"
        reference_state = (asset.visual_spec or {}).get('reference_state')
        if reference_state:
            constraints['presentation'] = '四格固定展示状态：' + reference_state
        constraints["layout"] = scene_reference_layout(asset)
        if asset.visual_spec:
            space = _render_visual_spec_text(_scene_visual_spec_for_prompt(asset.visual_spec))
            if space:
                constraints["space"] = _clip_image_prompt_text(space, 360)
            fixed = _scene_fixed_prop_anchor_text(asset)
            if fixed:
                constraints["fixed_fixtures"] = "固定装置：" + _clip_image_prompt_text(fixed, 160)
        constraints["scope"] = SCENE_EMPTY_SCOPE
    else:
        raise ValueError(f"unsupported asset image kind: {kind}")
    if kind in {"subject", "prop"}:
        constraints["background"] = WHITE_REFERENCE_BACKGROUND
    constraints["text"] = (
        SCENE_TEXT_RULE if kind == "scene" else
        ASSET_EXPLICIT_TEXT_TAIL if kind == "prop" and _prop_has_explicit_story_text(asset)
        else PROP_TEXT_RULE if kind == "prop"
        else ASSET_NEGATIVE_TAIL
    )
    if asset.prompt:
        constraints["extra"] = _clip_image_prompt_text(asset.prompt, 180)
    contract: dict[str, Any] = {"kind": kind, "constraints": constraints,
        "visual_style": (_reference_style_text(plan) if kind in {"subject", "prop"}
                         else _clip_image_prompt_text(_plan_style_text(plan), 90)),
        # Asset sheets and scenes share drawing technique, not their lighting.
        # Keep a common key without rewriting either generation requirement.
        "drawing_style": _reference_style_text(plan)}
    from shortdrama_pipeline.production.image_review import story_review_context
    contract['story_context'] = story_review_context(plan)
    contract['downstream_uses'] = [{'shot_id': shot.id, 'action': shot.description,
        **({'visually_present': asset.id not in (shot.visual_directive or {}).get('audio_only_subject_ids', []),
            'speaks': any(line.speaker in {asset.id, asset.name} for line in shot.dialogues)}
           if kind == 'subject' else {})}
        for shot in plan.shots if (asset.id == shot.scene_id if kind == 'scene' else
            asset.id in (shot.subjects if kind == 'subject' else shot.props)) and shot.description]
    if not view and getattr(asset, 'image_prompt', ''):
        contract['image_prompt'] = asset.image_prompt
    if kind == 'scene' and asset.user_requirement_ids is not None:
        contract['user_requirements'] = resolve_user_requirements(
            asset.user_requirement_ids, (plan.dialogue_strategy or {}).get('request_contract'))
    if kind == 'scene':
        # Physical uses are local to this location. The inspector needs to
        # distinguish a required route/interaction from an invented wall
        # orientation, without receiving dialogue or the rest of the story.
        contract['scene_uses'] = [{'shot_id': shot.id, 'action': shot.description}
            for shot in plan.shots if shot.scene_id == asset.id and shot.description]
    if kind == 'subject':
        contract['identity'] = _subject_reference_description(plan, asset)
    if kind == "prop":
        # Persist immutable design/style as data. Retry QA must not use its
        # short edit delta as a replacement for the original generation brief.
        contract["appearance"] = _render_asset_visual_spec_text(asset.visual_spec, _PROP_ANCHOR_KEYS, limit=320)
        if (asset.visual_spec or {}).get('reference_views'):
            contract['reference_views'] = list(asset.visual_spec['reference_views'])
            contract['reference_pose'] = str(asset.visual_spec.get('reference_pose') or '')
    elif kind == 'scene' and (asset.visual_spec or {}).get('reference_views'):
        contract['reference_views'] = list(asset.visual_spec['reference_views'])
        contract['reference_state'] = str(asset.visual_spec.get('reference_state') or '')
        independent = set(asset.visual_spec.get('independent_prop_ids') or [])
        # QA needs the actual story-prop identities. Do not turn every normal
        # background furnishing into a forbidden prop or a long drawing list.
        contract['excluded_story_props'] = [prop.name or prop.id for prop in plan.props if prop.id in independent]
    return contract


def _subject_reference_description(plan: StoryPlan, subject: Subject) -> str:
    """Use the planner's image-specific prose, not a serialization of casting.

    New asset registries require this Chinese description. Legacy saved plans
    remain readable without guessing translations or silently discarding their
    casting fields; a fresh plan supplies the new description in the existing
    registration call.
    """
    visual = subject.visual_spec
    # Read the current shared medium, rather than freezing it into every
    # character description before config/user style overrides are applied.
    style = _reference_style_text(plan).rstrip("。；;.")
    description = str(visual.get("image_description_zh") or "").strip()
    if description:
        return _join_prompt_parts([
            f"画风：{style}。" if style else "",
            description.rstrip("。；;.") + "。",
        ])
    identity = {key: value for key, value in visual.items() if value is not None}
    keys = (_SUBJECT_ANCHOR_KEYS if subject_visual_form(subject) == "nonphysical_presence"
            else _STORYBOARD_SUBJECT_IDENTITY_KEYS)
    # Only the medium belongs on a white reference sheet. Story-location
    # lighting remains in scene and storyboard prompts, not portrait lighting.
    return _join_prompt_parts([
        f"画风：{style}。" if style else "",
        _render_asset_visual_spec_text(identity, keys, limit=360),
    ])


def build_subject_prompt(plan: StoryPlan, subject: Subject) -> str:
    from .image_prompts import asset_image_prompt
    if authored := asset_image_prompt(subject):
        return authored
    contract = build_asset_image_contract(plan, subject, kind="subject")
    return _join_prompt_parts([
        f"画一张{subject.name or '该角色'}的角色参考图。",
        _subject_reference_description(plan, subject),
        *contract["constraints"].values(),
    ])


def build_subject_view_prompt(plan: StoryPlan, subject: Subject, view: str) -> str:
    view_text = _normalize_reference_view(view)
    contract = build_asset_image_contract(plan, subject, kind="subject", view=view_text)
    return _join_prompt_parts([
        f"根据参考图，为{subject.name or '该角色'}画一张{_reference_view_label(view_text)}全身图。",
        _subject_reference_description(plan, subject),
        *contract["constraints"].values(),
    ])


def build_prop_prompt(plan: StoryPlan, prop: PropAsset) -> str:
    from .image_prompts import asset_image_prompt
    if authored := asset_image_prompt(prop):
        return authored
    contract = build_asset_image_contract(plan, prop, kind="prop")
    return _join_prompt_parts([
        f"画一张{prop.name or prop.id}的道具参考图。",
        f"画风：{contract['visual_style']}。",
        _render_asset_visual_spec_text(prop.visual_spec, _PROP_ANCHOR_KEYS, limit=320),
        *contract["constraints"].values(),
    ])


def build_prop_view_prompt(plan: StoryPlan, prop: PropAsset, view: str) -> str:
    view_text = _normalize_reference_view(view)
    contract = build_asset_image_contract(plan, prop, kind="prop", view=view_text)
    return _join_prompt_parts([
        f"根据参考图，为{prop.name or prop.id}画一张{_reference_view_label(view_text)}道具参考图。",
        f"画风：{contract['visual_style']}。",
        _render_asset_visual_spec_text(prop.visual_spec, _PROP_ANCHOR_KEYS, limit=220),
        *contract["constraints"].values(),
    ])


def build_scene_prompt(plan: StoryPlan, scene: SceneAsset) -> str:
    from .image_prompts import asset_image_prompt
    if authored := asset_image_prompt(scene):
        return authored
    contract = build_asset_image_contract(plan, scene, kind="scene")
    constraints = contract["constraints"]
    parts = [
        f"画一张{scene.name}的场景参考图。" if scene.name else "画一张场景参考图。",
        f"画风：{_clip_image_prompt_text(_plan_style_text(plan), 180)}。",
        constraints.get('description', ''),
        constraints.get("space", ""),
        constraints.get("fixed_fixtures", ""),
        *(value for key, value in constraints.items() if key not in {"description", "space", "fixed_fixtures"}),
    ]
    return _join_prompt_parts(parts)


def _prop_has_explicit_story_text(prop: PropAsset) -> bool:
    visual = prop.visual_spec if isinstance(prop.visual_spec, dict) else {}
    return any(visual.get(key) for key in ("text_content", "readable_text", "inscription"))



def build_cover_prompt(
    plan: StoryPlan,
    *,
    subject_ids: list[str] | None = None,
    title_emphasis: str = "",
    title_lines: list[str] | None = None,
) -> str:
    if plan.intro.cover_image_prompt:
        from .image_prompts import checked_image_prompt
        return checked_image_prompt(plan.intro.cover_image_prompt)
    cover_title = plan.intro.cover_title or plan.title
    emphasis = str(title_emphasis or "").strip()
    if emphasis not in cover_title or not 2 <= len(re.sub(r"\s+", "", emphasis)) <= 6:
        emphasis = ""
    requested_lines = [str(line or "") for line in (title_lines or [])]
    if (
        not 1 <= len(requested_lines) <= 2
        or any(not line for line in requested_lines)
        or "".join(requested_lines) != cover_title
        or (emphasis and not any(emphasis in line for line in requested_lines))
    ):
        requested_lines = []
    if len(requested_lines) == 2:
        layout_rule = (
            f"必须按连续的两行排版：第一行“{requested_lines[0]}”，第二行“{requested_lines[1]}”。"
            "不得交换两行，不得在其他位置重复标题。"
        )
    elif len(requested_lines) == 1:
        layout_rule = f"优先保持单行“{requested_lines[0]}”，不得在其他位置重复标题。"
    else:
        layout_rule = "可在逗号或自然语义停顿处排成一至两行，但所有字符只能出现一次，不能把标题拆散到多个区域。"
    intro_hook = plan.intro.hook or plan.intro.narration
    subjects_by_id = {subject.id: subject for subject in plan.subjects}
    selected_subjects = [
        subjects_by_id[subject_id]
        for subject_id in (subject_ids or [subject.id for subject in plan.subjects[:2]])
        if subject_id in subjects_by_id
    ]
    subject_names = "、".join(subject.name or subject.id for subject in selected_subjects)
    parts = [
        f"任务：生成单张短剧封面海报，只表现一个最强冲突瞬间。",
        (
            f"标题：必须由你在画面内直接生成唯一的剧名“{cover_title}”，"
            f"严格逐字写成“{cover_title}”，不得增字、减字、改字或打乱顺序。"
            f"{layout_rule}"
        ),
        (
            "排版：采用高点击竖屏短剧封面的冲击式视觉语气，不做含蓄文艺电影海报，不做普通剧名排版。剧名置于画面下半部居中的干净暗部区域，"
            "使用超粗黑体、紧凑行距、黑色粗描边和轻微投影，整组标题占画面宽度约65%-82%；两行时要形成一个大标题块，不得缩成细小字幕。只能用一处鲜亮黄色或鲜红色强调标题中的"
            + (
                f"冲突重词“{emphasis}”，这几个字保持连续且只强调一次；"
                if emphasis
                else "冲突重词，"
            )
            + "重词可比其他字大约10%-15%，其他字保持统一的白色或浅色，手机小图也必须逐字完整可读。"
        ),
        (
            "构图：主角大脸或半身为视觉中心，危险、对手或关键物件只保留一个次要层级；手机小图也能看清表情和冲突。"
            "必须在生成画面时就为标题预留一块无人物、无手、无关键道具的干净深色负空间，标题只能进入这块区域；"
            "不得把标题压在主要人物的脸、执行动作的手、关键物件或冲突对象上。"
        ),
    ]
    style = _plan_style_text(plan)
    if style:
        parts.append(f"风格：{_clip_image_prompt_text(style, 160)}")
    if intro_hook:
        parts.append(f"冲突：{_clip_image_prompt_text(intro_hook, 100)}")
    elif plan.summary:
        parts.append(f"冲突：{_clip_image_prompt_text(plan.summary, 100)}")
    if subject_names:
        parts.append(f"参考角色：{subject_names}。保持输入图的脸型、发型、服装配色、年龄和身体比例。")
    for subject in selected_subjects:
        visual_identity = _clip_image_prompt_text(
            _render_visual_spec_text(subject.visual_spec),
            100,
        )
        parts.append(f"subject:{subject.id}：{visual_identity}")
    cover_action = cover_visual_action_contract(plan)
    if cover_action:
        parts.append(
            f"唯一主动作：{_clip_image_prompt_text(cover_action, 120)}。"
            "封面只能放大这个已经写入剧情的动作；对手用站位、距离、视线和表情形成压力。"
            "动作终态检查：主动作中每个并列分句都是必须同时成立的画面合同，不是任选其一；"
            "凡写明关门、反锁、打开、坐下、站起、放下、拿走、撕开等状态变化，必须表现全部动作完成后的明确终态，"
            "不得同时画出与合同矛盾的开门、未锁、仍在原位或尚未完成状态。"
            "证据中人物不得实体化：标题若通过录音、电话、照片、视频、文件、消息或屏幕提到某个人，"
            "而唯一主动作没有明确写该人物在场，他只能作为证据内容被暗示，严禁把真人、替身、倒影或剪影画在门口、背景或主角身边。"
            "标题里的我、你、他只代表文案叙述视角，绝不能据此交换施动者和承受者；谁做动作只以上述唯一主动作为准。"
            "除非这句动作本身明确写出人物接触，否则严禁另加抓脸、捏下巴、掐脖子、搂抱、推搡、"
            "拖拽、压制身体或持械威胁等肢体行为。即使主动作允许某一处接触，也只能出现合同逐字写明的施动者、承受者、"
            "手势、身体部位/物件和方向；“挡住伸向物件的手”不得升级成推胸、抓手臂、推脸、推肩或压制对方身体。"
            "动作时相必须冻结在合同写明的那一瞬间：“停在/站在/走到”不得画成已经坐下或离开，“伸向/正要/准备”不得画成已经拿到、打开、签完或完成后的状态。"
        )
    cover_support = cover_visual_support_contract(plan)
    if cover_support:
        parts.append(
            f"标题辅助事实：{_clip_image_prompt_text(cover_support, 100)}。"
            "在同一连续场景中以次要视觉事实呈现，不增添第二个主动作或分屏。"
        )

    parts.extend(
        [
            "剧情忠实：封面可以强化表情、机位、光线和空间压迫感，但不得编造冲突、证据、武器或人物接触；"
            "任何抓、捏、推、搂、拖拽、殴打等肢体动作，只有在上述冲突或唯一主动作明确写出时才允许出现。",
            f"约束：单张海报；除剧名“{cover_title}”外，不要生成任何其他文字、字母、数字、副标题、口号、拼贴、多格漫画、logo、水印、二维码、UI、字幕条、边框或畸形角色。",
        ]
    )
    return _join_prompt_parts(parts)


def _static_cover_action_contract(action: str) -> str:
    return str(action or "").strip()


def cover_visual_action_contract(plan: StoryPlan) -> str:
    """Review the same authored visual brief used to draw the cover.

    An introduction's cold-open action is not a second cover requirement.
    Plans without a cover brief retain their legacy action anchor.
    """
    if plan.intro.cover_image_prompt:
        from .image_prompts import checked_image_prompt
        return checked_image_prompt(plan.intro.cover_image_prompt)
    if str(plan.intro.cold_open_action or "").strip():
        return str(plan.intro.cold_open_action).strip()
    by_id = {shot.id: shot for shot in plan.shots}
    shot = by_id.get(str(plan.intro.cold_open_shot_id or ""))
    if shot is None:
        shot = next(iter(plan.shots), None)
    return str(shot.description or "").strip() if shot else ""


def cover_visual_support_contract(plan: StoryPlan) -> str:
    return str(getattr(plan.intro, "cover_support_action", "") or "").strip()


def cover_prop_designs(plan: StoryPlan) -> list[dict[str, str]]:
    """Give the cover author existing designs, not another asset-design task."""
    shot = next((item for item in plan.shots
                 if item.id == str(plan.intro.cold_open_shot_id or '')), None)
    if shot is None:
        shot = next(iter(plan.shots), None)
    ids = set(shot.props) if shot is not None else set()
    return [{'id': item.id, 'name': item.name,
             **({'role': item.role} if item.role else {}),
             'appearance': str((item.visual_spec or {}).get('appearance') or item.description)}
            for item in plan.props if item.id in ids]



def _storyboard_spatial_facts(shot: Shot) -> str:
    """Keep concrete blocking intact, rather than clipping its rule preamble.

    The generated continuity contract can be much longer than the image-prompt
    budget. Its actual seat/landmark facts used to land after that budget.
    Prefer the authoritative facts directly; keep the legacy fallback only for
    plans without world blocking. This adds no previous-image dependency.
    """
    visual = shot.visual_directive if isinstance(shot.visual_directive, dict) else {}
    opening_frame = visual.get("opening_frame")
    spatial = visual.get("spatial_state") or {}
    if isinstance(opening_frame, dict) and isinstance(spatial, dict):
        visible = set(opening_frame.get("subject_ids", []))
        stations = spatial.get("station_descriptions") or {}
        positions = spatial.get("opening_positions") or {}
        parts = [f"subject:{sid}@{station}（{stations.get(station, station)}）"
                 for sid, station in positions.items() if sid in visible]
        return "；".join(parts)
    world = str(visual.get("world_blocking") or "").strip()
    if world:
        change = str(visual.get("blocking_change") or "").strip()
        facts = (
            f"世界站位（不是画面左右）={world}；"
            + (f"本镜画内换位={change}" if change else "本镜无换位；只换机位，不换座位或相互位置")
        )
        incoming = str(visual.get("continuity_opening_state") or "").strip()
        if incoming:
            facts += f"；切入时继承上一镜结束状态={incoming}"
        return facts
    legacy = _stringify_visibility_parts([
        visual.get("visible_subject_positions") or visual.get("subject_positions")
    ]).strip()
    return _clip_image_prompt_text(legacy, 460)


def build_storyboard_prompt(plan: StoryPlan, shot: Shot) -> str:
    opening = (shot.visual_directive or {}).get("opening_frame")
    if isinstance(opening, dict) and opening.get('image_prompt'):
        from .image_prompts import checked_image_prompt
        return checked_image_prompt(opening['image_prompt'], limit=450)
    if isinstance(opening, dict) and str(opening.get("description") or "").strip():
        return _build_opening_frame_prompt(plan, shot, opening)
    scenes_by_id = {scene.id: scene for scene in plan.scenes}
    scene = scenes_by_id.get(shot.scene_id)
    scene_hint = _storyboard_scene_summary(scene) if scene else shot.scene_id
    contract = build_storyboard_generation_contract(plan, shot)
    required_reference_ids = _string_list(contract.get("required_reference_ids"))
    visible_subject_ids = "，".join(
        item.split(":", 1)[1] for item in required_reference_ids if item.startswith("subject:")
    ) or "无"
    # `required_reference_ids` is deliberately budgeted so that every visible
    # character (including a rear/shoulder witness) keeps an identity slot.
    # Props that overflow that hard-ID budget still remain registered shot
    # props and may be the whole point of the action.  Calling them "none"
    # contradicted the action text and caused phones, seals, letters, etc. to
    # disappear even though their context reference was supplied.
    registered_prop_ids = _dedupe_preserve_order(
        [
            *shot.props,
            *[
                item.split(":", 1)[1]
                for item in required_reference_ids
                if item.startswith("prop:")
            ],
        ]
    )
    visible_prop_ids = "，".join(registered_prop_ids) or "无"
    embedded_reference_ids = _string_list(contract.get("embedded_reference_ids"))
    speaking_subject_ids = _string_list(contract.get("speaking_subject_ids"))
    hard_visible_subject_refs = [
        item for item in required_reference_ids if item.startswith("subject:")
    ]
    context_subject_refs = [
        item
        for item in _string_list(contract.get("context_reference_ids"))
        if item.startswith("subject:")
    ]
    interaction_focus = _storyboard_interaction_focus(shot)
    # Spoken shots use visible performers, never an off-screen/insert escape
    # hatch. Silent inserts still retain their original composition.
    if speaking_subject_ids:
        interaction_focus = False
    opening_frame = (shot.visual_directive or {}).get("opening_frame")
    explicit_opening = isinstance(opening_frame, dict) and bool(opening_frame.get("description"))
    visible_event = opening_frame["description"] if explicit_opening else shot.description
    composition = shot.composition
    if speaking_subject_ids:
        composition = (
            "稳定中景，同一张画面内清楚展示说话人的可见面部与无遮挡嘴部，允许自然侧脸："
            + "、".join(f"subject:{sid}" for sid in speaking_subject_ids)
            + "。沿用既定世界站位，调整机位而非让人物换位；不得用背影、画外音或单人特写代替任何说话人。"
        )

    parts = [
        f"任务：shot:{shot.id}，单张 {plan.art_style.aspect_ratio} 动画首帧。",
        f"风格：{_storyboard_style_text(plan)}",
        f"{'首帧静态画面' if explicit_opening else '画面'}：{visible_event if explicit_opening else _clip_image_prompt_text(visible_event, 135)}",
        f"构图：{composition if speaking_subject_ids else _clip_image_prompt_text(composition, 100)}",
        "只画上述第0秒的静态状态，不把后续人物入场、显现或物件变化提前画出来。"
        if explicit_opening else
        "首帧时序：画动作发生前的第0秒状态，不把动作过程或结束结果提前画入首帧。",
    ]
    if explicit_opening and opening_frame.get("absent_subject_ids"):
        parts.append("首帧尚未出现的人物：" + "，".join(opening_frame["absent_subject_ids"])
                     + "；此刻不得画出本人、替身、倒影或幻影。")
    perspective_rule = _shot_perspective_rule(plan, shot)
    if perspective_rule and not speaking_subject_ids and not explicit_opening:
        parts.append(f"视角：{_clip_image_prompt_text(perspective_rule, 75)}")
    if shot.visual_directive:
        visual_detail = _compact_storyboard_visual_detail(shot.visual_directive)
        if visual_detail and not speaking_subject_ids and not explicit_opening:
            parts.append(f"表演：{_clip_image_prompt_text(visual_detail, 90)}")
        subject_positions = _storyboard_spatial_facts(shot)
        if subject_positions:
            parts.append(
                "角色站位硬约束："
                f"{subject_positions}。"
                "其中的动作发出者、动作/视线目标、左右方向、移动路径和道具当前状态都是剧情事实，"
                "不得把 A 看向/伸向 B 画成 A 看向/伸向其他人，不得反转进门、离开或越过某人的方向，"
                "也不得把已打开、撕破、交出或移位的道具恢复成更早状态。"
                "这里提到的前景后脑、肩背、背影或过肩听者仍是指定角色，不是匿名路人；"
                "必须匹配其参考图的发型、服装、体型、性别呈现和标志物。"
            )
    risk_profile = contract.get("risk_profile") if isinstance(contract.get("risk_profile"), dict) else {}
    concealed_prop_ids = _storyboard_concealed_prop_ids(plan, shot)
    if "rear_identity_risk" in risk_profile:
        identity_anchors = contract.get("identity_anchors") if isinstance(contract.get("identity_anchors"), dict) else {}
        rear_anchor_parts: list[str] = []
        for ref_id in required_reference_ids:
            if not ref_id.startswith("subject:"):
                continue
            anchor = identity_anchors.get(ref_id) if isinstance(identity_anchors.get(ref_id), dict) else {}
            anchor_text = _clip_image_prompt_text(anchor.get("anchors"), 105)
            if anchor_text:
                rear_anchor_parts.append(f"{ref_id}={anchor_text}")
        if rear_anchor_parts:
            parts.append(
                "背面身份核对："
                + "；".join(rear_anchor_parts)
                + "。角色不露正脸时，至少保留其参考图对应的发型轮廓、服装配色/材质、体型和标志物；"
                "这只用于确认背面角色身份，不得把既定镜头改成正脸合照。"
            )
    if interaction_focus:
        parts.append(
            "关键动作构图硬约束：本镜首先要清楚呈现一个执行动作的手、一个目标道具，以及二者正在接触或即将接触的准确位置；"
            "景别必须近到动作因果一眼可读，不得改成多人并排的中景、合照或普通对话镜头。"
            + (
                "required 主体仍须按既定站位保留，可只露可辨认的肩背、后脑、侧背、手部或背景轮廓；"
                "不得删掉、换人、复制或改成匿名人物。"
                if hard_visible_subject_refs
                else "本镜没有必须露出完整人物身份的 required 主体，不得为了展示参考脸而扩成多人镜头。"
            )
            + (
                "context 主体仅用于动作归属和连续性；除非既定构图明确写其肩背、后脑或位置，否则保持画外。"
                if context_subject_refs
                else ""
            )
            + "任何陪衬身体都不得遮挡关键手部、道具和接触点。"
        )
        treatment_target = _storyboard_treatment_target_contract(plan, shot)
        if treatment_target:
            parts.append(treatment_target)
    if "connection_continuity_risk" in risk_profile:
        parts.append(
            "连接件物理关系硬约束：画面只保留一套符合文案的线缆、绳索、链条、软管或插头关系；"
            "必须能沿同一根连续、无遮挡的连接件，从执行动作的手追到登记道具的正确接口或明确端点。"
            "不得断在半空、接到场景占位物、凭空多出第二根，也不得把插头本体误画成整台道具。"
            "若文案明确是拔下、剪断或完全分离，则只表现该分离状态，不得重新接回。"
        )
    if "component_contact_risk" in risk_profile:
        parts.append(
            "精确部件动作硬约束：文案点名的按钮、按键、把手、背带、带扣、标签、印章、接口、"
            "抽屉或其他子部件，就是手部动作的唯一目标。必须让指尖或手掌准确接触该部件，"
            "不得改碰相邻部件，也不得用推动、抓取整个母道具替代对子部件的动作。"
            "为看清接触点可以裁切母道具，但画面内仍可见的材质、颜色、结构和连接位置必须与其参考图一致。"
        )
    if "text_ui_risk" in risk_profile:
        parts.append(
            "屏幕/文字载体硬约束：若本镜核心事件依赖消息、付款、文件、照片或设备状态已经到达，"
            "必须采用过肩、三分之四侧后方或载体前景插入构图，让屏幕或纸面朝向镜头并完整可见；"
            "绝不能只拍手机/设备背面、纸张背面或被手掌遮住的表面。若同时露出人物正脸会造成冲突，"
            "优先保证载体与即时反应可读，人物可只露肩背、侧脸或手。若人物正在指向载体内部的照片或状态，"
            "指尖必须明确落在或指向载体可见表面，不能指向背景中相似的现实物体。"
            "必须把结果转译成一眼可懂的非文字化证据：载体亮起或展开，使用非标准抽象色块、"
            "不可读缩略图、简单状态光，以及手指停顿、收紧或回缩等即时反应。"
            "故事要求出现某件物品的照片时，可保留该物品可辨认的轮廓，但所有文字和数字必须模糊不可读。"
            "不得画成纯黑屏、空白纸面或熄灭设备，也不得生成聊天列表、交易明细、姓名、金额、"
            "长文本、标准应用图标或可识别的真实 UI。若该载体只是背景陈设而非核心事件，不要擅自让它亮起。"
        )
    if concealed_prop_ids:
        props_by_id = {prop.id: prop for prop in plan.props}
        concealed_names = "、".join(
            str(props_by_id[prop_id].name or prop_id)
            if prop_id in props_by_id
            else prop_id
            for prop_id in concealed_prop_ids
        )
        parts.append(
            f"隐藏道具状态硬约束：{concealed_names}此刻仍藏在口袋、包、抽屉、柜体或其他容器内，"
            "不得为了核对参考图而把道具本体拿出或完整露出；只用手压住容器位置、布料轮廓、"
            "局部重量变化或容器状态证明它存在。参考图仅锁定后续露出时的身份。"
        )
    if speaking_subject_ids:
        subject_names = {
            subject.id: (subject.name or subject.id)
            for subject in plan.subjects
        }
        speaking_names = [subject_names.get(subject_id, subject_id) for subject_id in speaking_subject_ids]
        parts.append(
            f"对白出镜硬约束：{'、'.join(speaking_names)} 全部在首帧中露脸，嘴部无遮挡且足够清晰。"
            "不允许任何对白说话人留在画外或只露后脑；不说话的听者仍可保留既定肩背构图与身份。"
        )
    parts.append(
        f"出镜：主体={visible_subject_ids}；本镜登记道具={visible_prop_ids}。身份和造型服从对应参考图。"
        "登记道具若出现在画面描述、构图、动作、站位或连续性状态中，就必须在准确位置可见；"
        "但若上文明确规定道具仍被口袋、包、抽屉或容器遮蔽，则以隐藏状态硬约束为准，不得强行露出；"
        "即使它因参考图数量预算被归为 context reference，也不等于可以从剧情画面省略。"
        "只有这里登记的主体可以成为前景/中景剧情人物、说话者、听者或互动者；"
        "剧情中提到但未登记的人物必须留在画外，不得生成匿名替身、额外听者或重复身体。"
        "若场景本身是正常营业/工作中的办公区、街道、车站、餐厅、商场、学校、医院等公共或半公共空间，"
        "且本镜没有明确要求空场，只能用亮灯工位、车辆、开门、物件使用痕迹、光影或无法辨认成人形/动物角色的抽象虚化色块表现有人活动；"
        "不得生成任何未登记且仍能看出头、躯干或四肢轮廓的背景人物。H3 会把哪怕很小的背景人形补全成新角色，因此这条是视频首帧硬约束。"
    )
    if scene_hint:
        parts.append(f"环境：{_clip_image_prompt_text(scene_hint, 90)}")
    if embedded_reference_ids:
        parts.append(
            f"嵌入式参考：{'，'.join(embedded_reference_ids)} 只出现在屏幕、照片、投影、镜子或反射内部，不在现实空间重复出现。"
        )
    parts.append(
        "约束：单一完整画面；不交换角色；无画外字幕、UI、水印或多格拼贴，保留策划指定的物内字样。"
    )
    return _join_prompt_parts(parts)


def _build_opening_frame_prompt(plan: StoryPlan, shot: Shot, opening: dict[str, Any]) -> str:
    """Describe the requested image, not the internal verification contract."""
    by_id = {subject.id: subject for subject in plan.subjects}
    present = list(opening.get("subject_ids", []))
    absent = list(opening.get("absent_subject_ids", []))
    speakers = _visible_dialogue_subject_ids(plan, shot)
    spatial = (shot.visual_directive or {}).get("spatial_state") or {}
    scopes = spatial.get("subject_visibility") or {}
    geometry = _storyboard_layout_contract(plan, shot)
    positions = geometry.get("opening_positions") or spatial.get("opening_positions") or {}
    stations = geometry.get("station_descriptions") or spatial.get("station_descriptions") or {}
    asset_names: dict[str, set[str]] = {}
    for asset in [*plan.subjects, *plan.props, *plan.scenes]:
        asset_names.setdefault(asset.id, set()).add(asset.name or asset.id)
    labels = {key: next(iter(names)) for key, names in asset_names.items() if len(names) == 1}
    # Resolve only registered IDs. This is display formatting, never a
    # keyword-based decision about the story or its physical state.
    for related in plan.shots:
        if related.scene_id == shot.scene_id:
            labels.update(((related.visual_directive or {}).get("spatial_state") or {}).get("station_descriptions") or {})
    labels.update(stations)
    labels.update({station: f"{by_id[sid].name or sid}所在位置" for sid, station in positions.items() if sid in by_id})
    aliases = {key: value for key, value in labels.items() if key and not key.isdecimal() and key != value}
    # An ID can also be an ordinary word in its own description. Expanding
    # that self-reference repeatedly makes the prompt grow, not more precise.
    aliases = {key: value for key, value in aliases.items() if not re.search(
        r'(?<![A-Za-z0-9_])' + re.escape(key) + r'(?![A-Za-z0-9_])', str(value))}
    pattern = (re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(
        re.escape(key) for key in sorted(aliases, key=len, reverse=True)) + r")(?![A-Za-z0-9_])") if aliases else None)

    def display(value: Any) -> str:
        text = str(value or "").strip()
        if pattern:
            # A station description may refer to another registered station.
            for _ in range(2):
                text = pattern.sub(lambda match: str(aliases[match.group()]).rstrip("。；"), text)
        return text

    def phrase(value: Any) -> str:
        return display(value).rstrip("。；; \n")

    art = plan.art_style
    style = "；".join(dict.fromkeys(phrase(value) for value in
                                 (art.base_style, art.visual_description) if value and str(value).strip()))
    style = style or phrase(art.prompt_prefix or "沿用参考图画风")
    parts = [
        f"画一张{art.aspect_ratio}静态视频首帧，呈现下述开场状态，不画后续结果。",
        "首帧画面：" + phrase(opening["description"]) + "。",
    ]
    composition = opening.get("composition") or {}
    if composition.get("framing"):
        parts.append("取景：" + phrase(composition["framing"]) + "。")
    parts.append("画风：" + style + "。")
    if layout := geometry.get("scene_layout") or spatial.get("scene_layout"):
        parts.append("空间关系（不限定机位）：" + phrase(layout) + "。")
    elif not positions and (layout := (shot.visual_directive or {}).get("world_blocking")):
        parts.append(phrase(layout) + "。")
    for sid in present:
        details = []
        if station := positions.get(sid):
            details.append(phrase(stations.get(station, station)))
        if scopes.get(sid):
            details.append(phrase(scopes[sid]))
        elif sid in speakers:
            # The explicit visibility scope already describes the requested
            # face/mouth framing; do not append a second generic instruction.
            details.append("露脸，嘴部清楚")
        if state := (opening.get("subject_states") or {}).get(sid):
            details.append(phrase(state))
        label = by_id[sid].name or sid
        parts.append(label + ("：" + "；".join(dict.fromkeys(details)) if details else "") + "。")
    if not present:
        parts.append("画面中没有人物。")
    for pid, state in (opening.get("prop_states") or {}).items():
        parts.append(display(pid) + "：" + phrase(state) + "。")
    if composition.get("must_show"):
        parts.append("须保留：" + "；".join(dict.fromkeys(
            phrase(value) for value in composition["must_show"])) + "。")
    for move in geometry.get("moves") or []:
        parts.append(display(f"给{move['subject_id']}从{stations.get(move['from'], move['from'])}到"
                             f"{stations.get(move['to'], move['to'])}留出通行空间，不提前画移动结果。"))
    forms = opening.get("subject_forms") or {}
    if forms:
        treatments: dict[str, list[str]] = {}
        for sid in present:
            if form := forms.get(sid):
                if (not by_id[sid].visual_spec.get("manifestation")
                        and form == {"visual_treatment_en": by_id[sid].visual_spec.get("visual_treatment_en")}):
                    continue  # The dedicated character reference already supplies this rendering.
                text = str(form.get("visual_treatment_en") or "；".join(str(value) for value in form.values()))
                treatments.setdefault(text, []).append(sid)
        if treatments:
            parts.append("；".join(display("、".join(ids) + "：" + text) for text, ids in treatments.items()))
    if absent:
        parts.append("此时不画" + "、".join(display(sid) for sid in absent) + "，他们稍后才出现。")
    if opening.get('offscreen_subject_ids'):
        parts.append("、".join(display(sid) for sid in opening['offscreen_subject_ids'])
                     + "在场但处于画外，保持原位置，不另安排入场。")
    parts.append("按上述站位和状态绘制，不增员、不复制人物。无画外字幕、水印或拼贴。")
    return _join_prompt_parts(parts)


def build_montage_beat_prompt(plan: StoryPlan, shot: Shot, beat: MontageBeat) -> str:
    """Build a distinct editorial keyframe while preserving story continuity."""
    scenes_by_id = {scene.id: scene for scene in plan.scenes}
    scene = scenes_by_id.get(shot.scene_id)
    scene_hint = _storyboard_scene_summary(scene) if scene else shot.scene_id
    contract = build_storyboard_generation_contract(plan, shot)
    required_reference_ids = montage_beat_visible_reference_ids(plan, shot, beat)
    visible_subject_ids = "，".join(
        item.split(":", 1)[1]
        for item in required_reference_ids
        if item.startswith("subject:")
    ) or "无"
    visible_prop_ids = "，".join(
        item.split(":", 1)[1]
        for item in required_reference_ids
        if item.startswith("prop:")
    ) or "无"
    hard_identity_lines = _contract_identity_lines(contract)
    return _join_prompt_parts(
        [
            "旁白动画蒙太奇补充关键帧任务：",
            f"- 输出：单张 {plan.art_style.aspect_ratio} 电影感画面；不是多格漫画、分镜板、设定表或拼贴图。",
            f"- 统一风格（硬性）：{_storyboard_style_text(plan)}",
            f"- 所属分镜：{shot.id} / {shot.title}",
            f"- 本段剧情上下文：{shot.description}",
            f"- 节拍 ID：{beat.id}",
            f"- 当前旁白落点：{beat.emphasis or shot.narration}",
            f"- 这一瞬间唯一可见事件：{beat.description}",
            f"- 本帧可见主体：{visible_subject_ids}",
            f"- 本帧可见道具：{visible_prop_ids}",
            f"- 本帧指定构图：{beat.composition or '选择最能突出当前事件、且与本镜首帧明显不同的景别和视点'}",
            f"- 额外限制：{beat.image_prompt or '无'}",
            "",
            "硬性参考ID：",
            f"- 主体={visible_subject_ids}；道具={visible_prop_ids}",
            "- 上述主体和道具必须清楚可辨；未列为硬目标的上下文参考不必塞进画面。",
            "",
            "身份/物体锚点：",
            *(hard_identity_lines or ["- 无"]),
            "",
            "场景上下文：",
            f"- {scene_hint}",
            "- 场景只用于地点、光色和时间连续性；特写、插入镜或屏幕内部画面不必展示完整环境。",
            "",
            "编辑差异规则：",
            "- 这是同一剧情段内的一次明确剪切，不是上一张图的续动作或轻微变体。",
            "- 首帧参考只用于角色身份、服装、道具状态、场景色彩和时间连续性；不得沿用它的机位、人物站位、裁切和构图。",
            "- 必须按本帧指定构图改变至少两项：景别、视点、视觉主体、前后景关系、动作瞬间、证据焦点。",
            "- 优先使用叙事性特写、物件插入、过肩镜头、主观镜头、反应镜头或建立镜头，避免连续中景双人对站。",
            "- 保持角色身份、服装、地点、道具状态、时间和统一画风，不增加新角色或新剧情事实。",
            "- 严格按绑定 ID 使用参考图，不得交换人物身份；参考图只提供身份与连续性，不复制白底、多视图、标签或边框。",
            "- 输出单张无字幕、无边框、无拼贴的成片关键帧。",
        ]
    )


def montage_beat_visible_reference_ids(
    plan: StoryPlan,
    shot: Shot,
    beat: MontageBeat,
) -> list[str]:
    """Return beat-level visible IDs without inferring them from prose."""
    subject_ids = {subject.id for subject in plan.subjects}
    prop_ids = {prop.id for prop in plan.props}
    explicit_subjects = [item for item in beat.subjects if item in subject_ids]
    explicit_props = [item for item in beat.props if item in prop_ids]
    # Legacy beats may lack per-beat bindings. Keep the declared shot-level
    # assets rather than guessing which entities prose refers to.
    visible_subjects = explicit_subjects or [item for item in shot.subjects if item in subject_ids]
    visible_props = explicit_props or [item for item in shot.props if item in prop_ids]
    result: list[str] = []
    result.extend(f"subject:{item}" for item in visible_subjects)
    result.extend(f"prop:{item}" for item in visible_props)
    return result


def _storyboard_layout_contract(plan: StoryPlan, shot: Shot) -> dict[str, Any]:
    scene = next((scene for scene in plan.scenes if scene.id == shot.scene_id), None)
    layout = str((scene.visual_spec or {}).get("space_layout") or "") if scene else ""
    contract = spatial_layout_contract(shot.visual_directive or {}, layout)
    if contract and scene is not None and scene.user_requirement_ids is not None:
        contract['user_requirements'] = resolve_user_requirements(
            scene.user_requirement_ids, (plan.dialogue_strategy or {}).get('request_contract'))
    return contract


def build_storyboard_generation_contract(plan: StoryPlan, shot: Shot) -> dict[str, Any]:
    """Build a structured, shared contract for prompt generation and judging.

    This is intentionally derived from the plan rather than handwritten for one
    story. It separates creative context from verification targets so prompts,
    semantic judging, and retry repair can reason over the same contract.
    """
    subjects_by_id = {subject.id: subject for subject in plan.subjects}
    props_by_id = {prop.id: prop for prop in plan.props}
    required_reference_ids = storyboard_required_reference_ids(plan, shot)
    context_reference_ids = storyboard_context_reference_ids(plan, shot)
    if _first_person_pov_enabled(plan, shot) and not shot.dialogues:
        pov_subject_id = _pov_subject_id(plan, shot)
        pov_reference_id = f"subject:{pov_subject_id}" if pov_subject_id else ""
        if pov_reference_id and pov_reference_id in required_reference_ids:
            required_reference_ids = [
                ref_id for ref_id in required_reference_ids if ref_id != pov_reference_id
            ]
            context_reference_ids = _dedupe_preserve_order(
                [*context_reference_ids, pov_reference_id]
            )
    embedded_reference_ids = _embedded_storyboard_reference_ids(shot, required_reference_ids)
    speaking_subject_ids = _visible_dialogue_subject_ids(plan, shot)
    embedded_reference_ids = [ref for ref in embedded_reference_ids if ref not in {
        f"subject:{sid}" for sid in speaking_subject_ids
    }]
    embedded_set = set(embedded_reference_ids)
    physical_reference_ids = [
        ref_id
        for ref_id in required_reference_ids
        if ref_id not in embedded_set and not ref_id.startswith("scene:")
    ]
    identity_anchors: dict[str, dict[str, Any]] = {}
    for ref_id in required_reference_ids:
        kind, _, item_id = ref_id.partition(":")
        if kind == "subject" and (subject := subjects_by_id.get(item_id)):
            identity_anchors[ref_id] = {
                "name": subject.name,
                "role": subject.role,
                "anchors": _render_storyboard_anchor_text(subject.visual_spec, _STORYBOARD_SUBJECT_IDENTITY_KEYS, 180),
                "prompt": subject.prompt,
            }
        elif kind == "prop" and (prop := props_by_id.get(item_id)):
            identity_anchors[ref_id] = {
                "name": prop.name,
                "role": prop.role,
                "anchors": _render_storyboard_anchor_text(prop.visual_spec, _PROP_ANCHOR_KEYS, 140),
                "prompt": prop.prompt,
            }
    risk_profile = _storyboard_risk_profile(shot, required_reference_ids, embedded_reference_ids)
    subject_visibility_contracts = _storyboard_subject_visibility_contracts(
        plan,
        shot,
        required_reference_ids,
    )
    acceptance_criteria = _storyboard_acceptance_criteria(
        required_reference_ids,
        embedded_reference_ids,
        speaking_subject_ids,
        subject_visibility_contracts,
    )
    opening_frame = (shot.visual_directive or {}).get("opening_frame")
    if isinstance(opening_frame, dict):
        acceptance_criteria.insert(0, "首帧时序核验：只核对第0秒静态状态："
            + str(opening_frame.get("description") or "")
            + "。后续入场/显现人物及动作结果不得提前出现；不以缺少后续结果判失败。")
        if opening_frame.get("absent_subject_ids"):
            acceptance_criteria.insert(1, "此刻不得出现的角色ID："
                + "，".join(opening_frame["absent_subject_ids"]))
        if opening_frame.get("prop_states") or opening_frame.get("subject_forms"):
            acceptance_criteria.insert(0,
                "按 opening_frame.prop_states 核对当前道具状态、位置与持有人，按 subject_forms 核对人物形态；"
                "参考图只提供外观，不能重置开合/损坏状态或把影像变实体；矛盾标记 opening_state_mismatch。")
    world_blocking = _storyboard_spatial_facts(shot)
    if world_blocking:
        acceptance_criteria.insert(0,
            "核对世界站位：" + world_blocking
            + "。同侧并排不能画成隔桌相对，反之亦然；换机位不能改变人物与地标的关系。")
    concealed_prop_ids = _storyboard_concealed_prop_ids(plan, shot)
    if concealed_prop_ids:
        acceptance_criteria.append(
            "明确仍藏在口袋、包、抽屉、柜体或容器内的道具不得被强行拿出或完整露出；"
            "只核对手与容器位置、轮廓或状态是否准确，不因看不到道具本体而判失败。"
        )
    if "rear_identity_risk" in risk_profile:
        acceptance_criteria.append(
            "过肩、后脑、肩背或背面人物也必须匹配其 required subject ID：按发型、服装、体型、"
            "性别呈现、标志物和指定站位核验；缺失、换人或用匿名人物代替均判失败。"
        )
    if "interaction_focus_risk" in risk_profile:
        acceptance_criteria.append(
            "动作插入镜必须清楚显示执行动作的手、目标道具和接触点，不得改成多人并排中景；"
            "其他 required subject 仍须以可核验身份的肩背、后脑、侧背、手部或背景位置留在画面内。"
        )
    if "connection_continuity_risk" in risk_profile:
        acceptance_criteria.append(
            "涉及线缆、绳索、链条、软管或插头时，只允许一套符合文案的物理连接关系；"
            "同一根连接件须连续连接手部动作、端点和登记道具的正确接口，不得悬空、错接或复制。"
        )
    if "component_contact_risk" in risk_profile:
        acceptance_criteria.append(
            "若动作点名按钮、按键、把手、背带、带扣、标签、印章、接口、抽屉或其他子部件，"
            "必须核验手部确实接触该精确子部件，不能接触相邻部件或以移动整个母道具代替。"
            "既定子部件特写允许母道具被构图裁切；只要可见部分与参考一致，不得仅因完整琴键、按钮或全貌未同时出现而判失败。"
        )
    if "text_ui_risk" in risk_profile:
        acceptance_criteria.append(
            "若本镜核心事件依赖消息、付款、文件或设备状态已经到达，载体必须以亮屏/展开、"
            "非标准抽象色块、不可读缩略图、状态光或人物即时动作清楚证明事件已发生；"
            "屏幕或纸面必须朝向镜头且完整可见，不得只露载体背面；若动作指向载体内部内容，"
            "指尖必须明确落在该可见表面，不能错误指向背景里的相似实物；"
            "不得用纯黑屏、空白纸面或熄灭设备省略核心事件，也不得生成可读姓名、金额、"
            "长文本或可识别的真实应用界面。"
        )
    return {
        "version": 1,
        "visual_style": _storyboard_style_text(plan),
        "opening_frame": opening_frame if isinstance(opening_frame, dict) else None,
        "action_context": shot.description,
        "spatial_layout": _storyboard_layout_contract(plan, shot),
        "shot_id": shot.id,
        "scene_id": shot.scene_id,
        "scene_context": next((scene.description for scene in plan.scenes if scene.id == shot.scene_id), ""),
        "required_reference_ids": required_reference_ids,
        "physical_reference_ids": physical_reference_ids,
        "embedded_reference_ids": embedded_reference_ids,
        "speaking_subject_ids": speaking_subject_ids,
        "context_reference_ids": context_reference_ids,
        "identity_anchors": identity_anchors,
        "subject_visibility_contracts": subject_visibility_contracts,
        "reference_views": {
            reference_id: _desired_reference_view(
                shot, kind="subject", reference_id=reference_id.split(":", 1)[1]
            )
            for reference_id in required_reference_ids
            if reference_id.startswith("subject:")
        },
        "risk_profile": risk_profile,
        "acceptance_criteria": acceptance_criteria,
    }

def storyboard_required_reference_ids(plan: StoryPlan, shot: Shot) -> list[str]:
    """Return reference IDs that should be hard-visible in a storyboard frame."""
    required: list[str] = []
    if shot.scene_id and should_promote_asset(plan, "scene", shot.scene_id):
        required.append(f"scene:{shot.scene_id}")
    subjects_by_id = {subject.id: subject for subject in plan.subjects}
    # An ensemble board defines a population type, era, wardrobe system, and
    # story function; it is not a cast of individually trackable identities.
    # Keep ensembles in context_reference_ids so the image prompt still uses
    # their visual contract, but reserve hard identity slots for individual
    # foreground subjects. Pairwise QA otherwise tends to demand exact faces
    # and clothing from arbitrary background crowd members.
    dialogue_subject_ids = _visible_dialogue_subject_ids(plan, shot)
    opening_frame = (shot.visual_directive or {}).get("opening_frame")
    candidates = opening_frame["subject_ids"] if isinstance(opening_frame, dict) else shot.subjects
    promoted_subject_ids = _dedupe_preserve_order(dialogue_subject_ids + [
        subject_id
        for subject_id in candidates
        if should_promote_asset(plan, "subject", subject_id)
        and subject_visual_form(subjects_by_id.get(subject_id)) != "ensemble"
    ])
    # A visible speaker is never optional: the storyboard must wait for and
    # carry that speaker's identity asset even when a crowded shot exhausts
    # the hard-reference budget.  Otherwise the image model is asked to draw
    # an unreferenced talking character and commonly copies one of the other
    # supplied identities into that role.
    speaking_subject_ids = [
        subject_id
        for subject_id in _visible_dialogue_subject_ids(plan, shot)
        if subject_id in promoted_subject_ids
    ]
    hard_visible_subject_ids = _storyboard_hard_visible_subject_ids(
        plan,
        shot,
        promoted_subject_ids=promoted_subject_ids,
        speaking_subject_ids=speaking_subject_ids,
    )
    hard_visible_subject_ids = _dedupe_preserve_order(speaking_subject_ids + hard_visible_subject_ids)
    # Authored visible props are requirements, not a first-item preference.
    # The image selector enforces the configured budget without dropping them.
    subject_ids = _dedupe_preserve_order(speaking_subject_ids + hard_visible_subject_ids)
    concealed_prop_ids = set(_storyboard_concealed_prop_ids(plan, shot))
    opening_props = opening_frame.get("prop_ids", shot.props) if isinstance(opening_frame, dict) else shot.props
    prop_ids = [
        prop_id
        for prop_id in opening_props
        if should_promote_asset(plan, "prop", prop_id) and prop_id not in concealed_prop_ids
    ]
    required.extend(f"subject:{item}" for item in subject_ids)
    required.extend(f"prop:{item}" for item in prop_ids)
    return _dedupe_preserve_order(required)


def _storyboard_hard_visible_subject_ids(
    plan: StoryPlan, shot: Shot, *, promoted_subject_ids: list[str],
    speaking_subject_ids: list[str],
) -> list[str]:
    """Use the planner's declared visible cast, not prose/role-word inference."""
    visual = shot.visual_directive if isinstance(shot.visual_directive, dict) else {}
    opening_frame = visual.get("opening_frame")
    explicit = opening_frame.get("subject_ids") if isinstance(opening_frame, dict) else visual.get("visible_subject_ids")
    ids = explicit if isinstance(explicit, list) else promoted_subject_ids
    valid = {subject.id for subject in plan.subjects}
    return _dedupe_preserve_order([s for s in [*ids, *speaking_subject_ids] if s in valid])



def storyboard_context_reference_ids(plan: StoryPlan, shot: Shot) -> list[str]:
    all_reference_ids = [f"scene:{shot.scene_id}"] if shot.scene_id else []
    explicit_solo_subject_id = _storyboard_explicit_solo_subject_id(
        shot,
        list(shot.subjects),
    )
    opening_frame = (shot.visual_directive or {}).get("opening_frame")
    candidate_ids = opening_frame["subject_ids"] if isinstance(opening_frame, dict) else shot.subjects
    all_reference_ids.extend(
        f"subject:{item}"
        for item in candidate_ids
        if not explicit_solo_subject_id or item == explicit_solo_subject_id
    )
    prop_ids = opening_frame.get("prop_ids", shot.props) if isinstance(opening_frame, dict) else shot.props
    all_reference_ids.extend(f"prop:{item}" for item in prop_ids)
    required = set(storyboard_required_reference_ids(plan, shot))
    return [item for item in _dedupe_preserve_order(all_reference_ids) if item not in required]


def storyboard_visible_subject_ids(plan: StoryPlan, shot: Shot) -> list[str]:
    """Return physical identities visible in the storyboard at time zero.

    ``shot.subjects`` can be broader than the opening composition (later
    arrivals, offscreen listeners or a hand-only insert). This function is
    for image generation only; video_reference_subject_ids controls H3's
    identity references without requiring early presence in the image.
    """

    return [
        item.split(":", 1)[1]
        for item in storyboard_required_reference_ids(plan, shot)
        if item.startswith("subject:")
    ]


def video_reference_subject_ids(plan: StoryPlan, shot: Shot) -> list[str]:
    """Keep the full authored video cast separate from first-frame visibility.

    Older solo/insert shots have no explicit temporal contract, so retain
    their established storyboard visibility behavior. New shots explicitly
    partition their video cast into present and later-appearing identities.
    """
    opening = (shot.visual_directive or {}).get("opening_frame")
    if not isinstance(opening, dict):
        return storyboard_visible_subject_ids(plan, shot)
    ids = _dedupe_preserve_order([
        *shot.subjects, *opening.get("subject_ids", []),
        *opening.get("absent_subject_ids", []),
    ])
    valid = {subject.id for subject in plan.subjects}
    unknown = set(ids) - valid
    if unknown:
        raise ValueError(f"{shot.id}: unknown video character identities: {sorted(unknown)}")
    return ids


def _storyboard_explicit_solo_subject_id(shot: Shot, candidate_subject_ids: list[str]) -> str:
    visual = shot.visual_directive if isinstance(shot.visual_directive, dict) else {}
    ids = visual.get("visible_subject_ids")
    if isinstance(ids, list) and len(ids) == 1 and ids[0] in candidate_subject_ids:
        return ids[0]
    return candidate_subject_ids[0] if len(candidate_subject_ids) == 1 else ""


def _storyboard_interaction_focus(shot: Shot) -> bool:
    return (shot.visual_directive or {}).get("interaction_focus") is True


def _storyboard_treatment_target_contract(plan: StoryPlan, shot: Shot) -> str:
    return str((shot.visual_directive or {}).get("treatment_target_contract") or "")


def _shot_has_concealed_prop_state(shot: Shot) -> bool:
    return bool((shot.visual_directive or {}).get("concealed_prop_ids"))


def _storyboard_concealed_prop_ids(plan: StoryPlan, shot: Shot) -> list[str]:
    valid = {prop.id for prop in plan.props}
    return [v for v in _string_list((shot.visual_directive or {}).get("concealed_prop_ids")) if v in valid]


def _storyboard_risk_profile(shot: Shot, required_reference_ids: list[str],
                             embedded_reference_ids: list[str]) -> dict[str, Any]:
    """Keep explicit risk assessments and objective reference-count limits."""
    value = (shot.visual_directive or {}).get("risk_profile")
    risks = dict(value) if isinstance(value, dict) else {}
    if len([v for v in required_reference_ids if v.startswith("subject:")]) >= 3:
        risks["identity_overload_risk"] = {"level": "medium", "reason": "三个或更多显式主体需要同时核对。"}
    if len(required_reference_ids) >= MAX_HARD_STORYBOARD_IDS:
        risks["hard_reference_budget_risk"] = {"level": "medium", "reason": "硬参考数量达到预算。"}
    return risks



def _storyboard_acceptance_criteria(
    required_reference_ids: list[str],
    embedded_reference_ids: list[str],
    speaking_subject_ids: list[str],
    subject_visibility_contracts: dict[str, str],
) -> list[str]:
    criteria = [
        "所有 required_reference_ids 必须按本镜既定可见范围出现并可核对；不得为了露脸而扩大景别、改变构图或补画本应在画外的身体。",
        "context_reference_ids 只是可选连续性线索，不应造成画面拥挤。",
        "图像必须是单张完成的电影感画面，不是拼贴、设定表、界面、字幕画面或多格图。",
        "按原动作核对背面角色身份、道具归属、可见部件接触点和连接关系；不可改变遮挡、藏匿或动作完成状态来凑齐参考物。",
    ]
    if subject_visibility_contracts:
        criteria.append(
            "subject_visibility_contracts 是每个角色在本镜应出现的完整范围；若只规定手、前臂、肩背、后脑、背影、"
            "过肩前景或其他局部，只核对该局部的位置、轮廓、可见服装/肤色/标志和道具归属；"
            "说话人同样按策划规定的首帧范围核对，不自动扩大取景。"
        )
    if embedded_reference_ids:
        criteria.append(
            "embedded_reference_ids 只能出现在承载表面内部，不能在现实空间中重复生成实体。"
        )
    return criteria


def _storyboard_subject_visibility_contracts(
    plan: StoryPlan,
    shot: Shot,
    required_reference_ids: list[str],
) -> dict[str, str]:
    """Keep each hard-visible role scoped to the composition actually planned.

    A required identity may deliberately be only a forearm, rear shoulder, or
    over-the-shoulder foreground.  Persisting that exact clause lets both the
    image generator and QA compare the visible evidence without silently
    widening the shot into a face lineup.
    """

    visual = shot.visual_directive if isinstance(shot.visual_directive, dict) else {}
    spatial = visual.get("spatial_state") if isinstance(visual.get("spatial_state"), dict) else {}
    visibility = spatial.get("subject_visibility") if isinstance(spatial.get("subject_visibility"), dict) else {}
    positions = spatial.get("opening_positions") if isinstance(spatial.get("opening_positions"), dict) else {}
    stations = spatial.get("station_descriptions") if isinstance(spatial.get("station_descriptions"), dict) else {}
    result: dict[str, str] = {}
    for ref_id in required_reference_ids:
        if not ref_id.startswith("subject:"):
            continue
        subject_id = ref_id.split(":", 1)[1]
        clauses = []
        scope = str(visibility.get(subject_id) or "").strip()
        if scope:
            clauses.append(scope)
        station_id = str(positions.get(subject_id) or "").strip()
        if station_id:
            station = str(stations.get(station_id) or "").strip()
            clauses.append("世界站位=" + station_id + ("（" + station + "）" if station else ""))
        compact = "；".join(clauses)
        if compact:
            result[ref_id] = compact[:600]
    return result


def _visible_dialogue_subject_ids(plan: StoryPlan, shot: Shot) -> list[str]:
    """All physical dialogue owners must be visible, regardless of old framing."""
    lookup: dict[str, Subject] = {}
    for subject in plan.subjects:
        for value in (subject.id, subject.name):
            key = str(value or "").strip().casefold()
            if key:
                lookup[key] = subject

    result: list[str] = []
    for line in shot.dialogues:
        if not str(line.text or line.text_en or "").strip():
            continue
        subject = lookup.get(str(line.speaker or "").strip().casefold())
        if (
            subject is None
            or subject_visual_form(subject) != "physical_character"
            or subject.id in result
        ):
            continue
        opening = (shot.visual_directive or {}).get("opening_frame")
        if isinstance(opening, dict) and subject.id not in opening.get("subject_ids", []):
            continue
        result.append(subject.id)
    return result


def _contract_identity_lines(contract: dict[str, Any]) -> list[str]:
    anchors = contract.get("identity_anchors") if isinstance(contract.get("identity_anchors"), dict) else {}
    lines: list[str] = []
    for ref_id in _string_list(contract.get("required_reference_ids")):
        item = anchors.get(ref_id) if isinstance(anchors.get(ref_id), dict) else {}
        anchor_text = str(item.get("anchors") or "").strip()
        prompt = str(item.get("prompt") or "").strip()
        if not anchor_text and not prompt:
            continue
        label = "身份锚点" if ref_id.startswith("subject:") else "物体锚点"
        anchor_limit = 110 if ref_id.startswith("subject:") else 90
        compact_anchor = _clip_image_prompt_text(anchor_text, anchor_limit)
        extra = f"；限制：{_clip_image_prompt_text(_localized_extra_prompt(prompt, 'storyboard'), 45)}" if prompt else ""
        lines.append(f"- {ref_id} {label}：{compact_anchor}{extra}")
    return lines


def _contract_risk_lines(contract: dict[str, Any]) -> list[str]:
    risk_profile = contract.get("risk_profile") if isinstance(contract.get("risk_profile"), dict) else {}
    lines: list[str] = []
    for key, value in risk_profile.items():
        if not isinstance(value, dict):
            continue
        level = str(value.get("level") or "").strip() or "medium"
        reason = str(value.get("reason") or "").strip()
        lines.append(f"- 风险：{key}={level}" + (f"（{reason}）" if reason else ""))
    return lines


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _shot_contract_text(shot: Shot) -> str:
    def visible_values(value: Any) -> str:
        if isinstance(value, dict):
            return " ".join(visible_values(item) for item in value.values())
        if isinstance(value, (list, tuple, set)):
            return " ".join(visible_values(item) for item in value)
        return str(value or "")

    parts = [
        shot.description,
        shot.composition,
        shot.camera,
        shot.image_prompt,
        shot.video_prompt,
        # Risk detection is about visible authored content, not schema field
        # labels such as ``spatial_continuity_contract`` or ``text_style``.
        visible_values(shot.visual_directive),
    ]
    return " ".join(str(part or "").lower() for part in parts)


def _embedded_storyboard_reference_ids(shot: Shot, required_reference_ids: list[str]) -> list[str]:
    """Trust declared embedded identities rather than screen/reflection keywords."""
    explicit = _string_list((shot.visual_directive or {}).get("embedded_subject_ids"))
    return [f"subject:{v}" for v in explicit if f"subject:{v}" in required_reference_ids]



def _hard_storyboard_identity_lines(
    required_reference_ids: list[str],
    subjects_by_id: dict[str, Subject],
    props_by_id: dict[str, PropAsset],
) -> list[str]:
    lines: list[str] = []
    for ref_id in required_reference_ids:
        kind, _, item_id = ref_id.partition(":")
        if kind == "subject" and (subject := subjects_by_id.get(item_id)):
            anchors = _render_storyboard_anchor_text(subject.visual_spec, _SUBJECT_ANCHOR_KEYS, 300)
            extra = f"；限制：{_clip_prompt_text(_localized_extra_prompt(subject.prompt, 'subject'), 140)}" if subject.prompt else ""
            lines.append(f"- subject:{subject.id} 必须保持身份锚点：{anchors}{extra}")
        elif kind == "prop" and (prop := props_by_id.get(item_id)):
            anchors = _render_storyboard_anchor_text(prop.visual_spec, _PROP_ANCHOR_KEYS, 240)
            extra = f"；限制：{_clip_prompt_text(_localized_extra_prompt(prop.prompt, 'prop'), 120)}" if prop.prompt else ""
            lines.append(f"- prop:{prop.id} 必须保持物体锚点：{anchors}{extra}")
    return lines


def annotate_storyboard_reference_requirements(
    plan: StoryPlan,
    shot: Shot,
    reference_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    required = set(storyboard_required_reference_ids(plan, shot))
    allowed_subject_references = {
        item
        for item in [
            *required,
            *storyboard_context_reference_ids(plan, shot),
        ]
        if item.startswith("subject:")
    }
    opening = (shot.visual_directive or {}).get("opening_frame")
    opening_props = set(opening["prop_ids"]) if isinstance(opening, dict) and "prop_ids" in opening else None
    annotated: list[dict[str, Any]] = []
    for record in reference_records:
        if not isinstance(record, dict):
            continue
        item = dict(record)
        kind = str(item.get("kind") or "").strip()
        reference_id = str(item.get("id") or "").strip()
        full_id = f"{kind}:{reference_id}" if kind and reference_id else reference_id
        if kind == "prop" and opening_props is not None and reference_id not in opening_props:
            continue
        # An explicit ``exact subject:X alone`` frame deliberately removes
        # broader continuity-cast identities from both required and context
        # contracts.  Do not still send those discarded portraits as optional
        # image references: a second similar character can pull the generator
        # toward the wrong face/wardrobe even when the text says X is alone.
        if (
            kind == "subject"
            and (allowed_subject_references or isinstance(opening, dict) and 'subject_ids' in opening)
            and full_id not in allowed_subject_references
        ):
            continue
        is_required = full_id in required
        item["required"] = is_required
        item["requirement"] = "required_visible" if is_required else "context_only"
        item["context"] = not is_required
        item["view"] = _normalize_reference_view(item.get("view") or item.get("reference_view") or "")
        item["view_relevance"] = _reference_view_relevance(
            kind,
            item["view"],
            shot,
            reference_id=reference_id,
        )
        annotated.append(item)
    return annotated


def _reference_view_relevance(
    kind: str,
    view: str,
    shot: Shot,
    *,
    reference_id: str = "",
) -> int:
    view_text = _normalize_reference_view(view)
    if not view_text:
        return 40
    if kind not in {"subject", "prop"}:
        return 50
    desired = _desired_reference_view(
        shot,
        kind=kind,
        reference_id=reference_id,
        default="front",
    )
    if view_text == desired:
        return 100
    if view_text in {"primary", "sheet"}:
        return 70
    if desired == "front" and view_text == "side":
        return 55
    if desired == "side" and view_text == "front":
        return 55
    if desired == "back" and view_text == "side":
        return 55
    return 30


def _desired_reference_view(shot: Shot, *, kind: str = "", reference_id: str = "",
                            default: str = "front") -> str:
    views = (shot.visual_directive or {}).get("reference_views")
    if not isinstance(views, dict):
        return default
    value = views.get(f"{kind}:{reference_id}", views.get(reference_id))
    return str(value) if value in {"front", "side", "back"} else default



def _normalize_reference_view(value: Any) -> str:
    text = str(value or "").strip().lower().replace("_", "-")
    aliases = {
        "front-view": "front",
        "frontal": "front",
        "face": "front",
        "portrait": "front",
        "primary": "primary",
        "main": "primary",
        "sheet": "sheet",
        "reference-sheet": "sheet",
        "side-view": "side",
        "profile": "side",
        "45": "side",
        "45-degree": "side",
        "three-quarter": "side",
        "3q": "side",
        "back-view": "back",
        "rear": "back",
        "behind": "back",
    }
    return aliases.get(text, text if text in {"front", "side", "back", "primary", "sheet"} else "")


def _reference_view_label(view: str) -> str:
    return {
        "front": "正面",
        "side": "侧面",
        "back": "背面",
        "primary": "主视角",
        "sheet": "设定",
    }.get(str(view or ""), "指定视角")


def _stringify_visibility_parts(parts: list[Any]) -> str:
    rendered: list[str] = []
    for part in parts:
        if part in (None, ""):
            continue
        if isinstance(part, (dict, list, tuple)):
            rendered.append(_render_visual_spec_text(part))
        else:
            rendered.append(str(part))
    return "\n".join(rendered)


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def append_reference_image_binding(prompt: str, reference_records: list[dict[str, Any]]) -> str:
    records = [record for record in reference_records if isinstance(record, dict)]
    if not records:
        return prompt
    if "首帧画面：" in prompt:
        bindings = []
        for index, record in enumerate(records, 1):
            name = str(record.get("name") or record.get("id") or f"素材{index}").strip()
            kind = {"subject": "人物", "scene": "场景", "prop": "道具", "style": "画风", "continuity": "空间参考"}.get(
                str(record.get("kind") or ""), "素材")
            usage = "（只参考固定地标与空间尺度，不沿用旧人物或物件状态）" if record.get("spatial_anchor") else ""
            bindings.append(f"{{{{Image {index}}}}}：{kind}「{name}」{usage}")
        return _join_prompt_parts([
            "参考图（按上传顺序）：", *bindings,
            "人物身份、未变服装和物件外观按参考图；当前状态和取景按下文，不复制设定板。",
            prompt,
        ])
    lines = ["资产图锚定："]
    for index, record in enumerate(records, start=1):
        kind = str(record.get("kind") or "素材").strip()
        label = {"subject": "角色", "scene": "场景", "prop": "道具"}.get(kind, "素材")
        name = str(record.get("name") or record.get("id") or f"素材{index}").strip()
        lines.append(f"{label} {name} 的参考图是 {{{{Image {index}}}}}")
        if record.get("spatial_anchor"):
            positions = json.dumps(record.get("anchor_positions") or {}, ensure_ascii=False, separators=(",", ":"))
            lines.append(f"此图原站位={positions}；固定地标及站位编号不变者保留原位置，指定换位按本镜首帧；不复制旧姿态、动作或道具状态，机位可变。")
    lines.extend(
        [
            "",
            "参考图使用规则：",
            "- 角色图只锚定人物身份、脸型、发型、体型和服装，不复制多视图布局；每个角色在成片中只出现一次。",
            "- 场景图只锚定空间结构、尺度、材质和固定陈设，不复制网格、镜像或参考机位。若场景图里碰巧出现了与独立剧情道具相似的占位物，它不定义道具身份。",
            "- 道具图只锚定形状、材质、比例和正反面结构，按当前镜头选择符合客观逻辑的角度。",
            "- 同一位置同时有场景占位物和独立道具参考时，独立道具图是唯一外形依据；保留场景位置并用独立道具替换占位物，不得混合两套结构。",
        ]
    )
    scene_indices = [
        index
        for index, record in enumerate(records, start=1)
        if str(record.get("kind") or "").strip() == "scene"
    ]
    prop_records = [
        (index, record)
        for index, record in enumerate(records, start=1)
        if str(record.get("kind") or "").strip() == "prop"
    ]
    if scene_indices and prop_records:
        scene_labels = "、".join(f"Image {index}" for index in scene_indices)
        for index, record in prop_records:
            name = str(record.get("name") or record.get("id") or f"道具{index}").strip()
            lines.append(
                f"- 英雄道具强绑定：Image {index} 的{name}是该道具唯一身份源；必须复刻它的轮廓、"
                f"结构、抽屉/把手/接口位置和材质比例。{scene_labels} 中任何同类家具或物体都只是背景陈设，"
                "不得拿来替代、拼接或重新设计该英雄道具；人物动作只能落在这个强绑定道具上。"
            )
    return _join_prompt_parts(["\n".join(lines), prompt])


def append_i2v_reference_binding(
    prompt: str, reference_records: list[dict[str, Any]], *, config: dict[str, Any] | None = None,
) -> str:
    """Describe the exact first-frame-plus-reference order used by I2V providers."""
    if video_reference_limit(config) is None:
        return prompt
    lines = [
        "资产图锚定：",
        "当前分镜的精确首帧是 {{Image 1}}",
    ]
    for index, record in enumerate(
        [item for item in reference_records if isinstance(item, dict)],
        start=2,
    ):
        kind = str(record.get("kind") or "素材").strip()
        label = {"subject": "角色", "scene": "场景", "prop": "道具"}.get(kind, "素材")
        name = str(record.get("name") or record.get("id") or f"素材{index}").strip()
        lines.append(f"{label} {name} 的参考图是 {{{{Image {index}}}}}")
    lines.extend(
        [
            "",
            "参考图使用规则：首帧决定开场构图；角色图只锚定身份，场景图只锚定空间，"
            "道具图只锚定结构。不得复制任何设定板网格，不得把同一角色或场景重复画入视频。",
        ]
    )
    return _join_prompt_parts(["\n".join(lines), prompt])


def _reference_binding_item(record: dict[str, Any], index: int) -> str:
    kind = str(record.get("kind") or "reference")
    reference_id = str(record.get("id") or f"ref_{index}")
    item = f"图{index}={kind}:{reference_id}"
    view = str(record.get("view") or "").strip()
    if view:
        item += f"({_reference_view_label(_normalize_reference_view(view) or view)})"
    name = str(record.get("name") or "").strip()
    if name and name != reference_id:
        item += f"/{_clip_image_prompt_text(name, 48)}"
    return item


def build_i2v_prompt(
    plan: StoryPlan,
    shot: Shot,
    *,
    config: dict[str, Any] | None = None,
) -> str:
    i2v_config = config.get("i2v", {}) if isinstance(config, dict) else {}
    if not isinstance(i2v_config, dict):
        i2v_config = {}
    native_dialogue = bool(i2v_config.get("native_dialogue", False))
    external_dialogue_postproduction = bool(
        i2v_config.get("external_dialogue_postproduction", False)
    )
    dialogue_lines = _localized_i2v_dialogues(plan, shot)
    dialogue_cues = build_native_dialogue_cues(plan, shot, config=config)
    resolved_duration = resolve_i2v_shot_duration(plan, shot, config=config)
    if (
        native_dialogue
        and bool(i2v_config.get("require_spoken_line_every_shot", False))
        and not dialogue_lines
        and not is_nonverbal_insert_shot(shot)
    ):
        raise ValueError(
            f"Native-dialogue I2V shot {shot.id} requires at least one dialogue or monologue line"
        )
    if external_dialogue_postproduction:
        visual_directive = (
            shot.visual_directive if isinstance(shot.visual_directive, dict) else {}
        )
        action = _clip_prompt_text(
            visual_directive.get("action_moment")
            or visual_directive.get("visible_subject_positions")
            or shot.camera,
            220,
        )
    else:
        action = _clip_prompt_text(shot.video_prompt or shot.description, 220)
    visual_directive = shot.visual_directive if isinstance(shot.visual_directive, dict) else {}
    visual = _clip_prompt_text(_render_visual_spec_text(visual_directive), 240)
    previous_description = _previous_shot_description(plan, shot)
    positions = _clip_prompt_text(visual_directive.get("visible_subject_positions"), 180)
    constraints = _clip_prompt_text(
        visual_directive.get("constraints")
        or visual_directive.get("negative_constraints")
        or visual_directive.get("avoid"),
        220,
    )
    camera_direction = _i2v_camera_direction(
        shot,
        duration=resolved_duration,
        dialogue_cues=dialogue_cues,
    )
    parts = [
        f"[Shot {shot.id}] 从输入首帧连续演出。",
    ]
    if previous_description:
        parts.extend(["前一个分镜描述：", previous_description])
    parts.extend(
        [
            "当前分镜的分段描述：",
            f"画面主线：{_clip_prompt_text(action or shot.description, 260)}",
            *_i2v_timeline_segments(
                shot,
                duration=resolved_duration,
                dialogue_cues=dialogue_cues,
                action=action,
            ),
            f"站位与朝向：{positions or '严格延续输入首帧中每个角色的位置、朝向和空间关系。'}",
            f"运镜：{camera_direction}",
        ]
    )
    if visual:
        parts.append(f"画面连续性：{visual}")
    perspective_rule = _shot_perspective_rule(plan, shot)
    if perspective_rule:
        parts.append(f"视角：{_clip_prompt_text(perspective_rule, 90)}")
    parts.append(
        "输出约束："
        + (constraints + "；" if constraints else "")
        + "保持人物身份、服装、比例、场景结构和统一画风不变；动作真实；不得增加角色、交换身份、重复人物、跳变或穿模；"
        "若首帧已有未登记的匿名氛围路人，只能保持远、小、虚化、无声、无互动且位置固定，"
        "不得靠近镜头、变清晰、成为听众或说话人、复制变形，或替代任何已登记角色。"
    )
    if native_dialogue:
        parts.append(
            _native_i2v_audio_prompt(
                plan,
                dialogue_lines,
                dialogue_cues,
                sound_cue=shot.sound_cue_en if str(getattr(plan, "voiceover_language", "")).lower() == "en" else shot.sound_cue,
            )
        )
    elif external_dialogue_postproduction:
        parts.append(
            "原生音频：只生成与可见动作同步的物理声音和自然环境底噪。"
            "不生成任何人声、画外音、含混发声或口型；可见人物只用眼神、手部和身体姿态反应，"
            "嘴唇与下颌全程静止闭合。精确对白将在后期加入。"
        )
    return append_video_negative_tail(_join_prompt_parts(parts))


def _i2v_camera_direction(
    shot: Shot,
    *,
    duration: float,
    dialogue_cues: list[dict[str, Any]],
) -> str:
    """Keep dialogue and listener reactions inside one camera take."""
    base = _clip_prompt_text(shot.camera, 110) or "稳定连续运镜"
    return (
        f"单镜头连续拍摄，禁止内部切镜、正反打或突然重构图。"
        f"原运镜意图：{base}，仅执行其中符合连续拍摄的平滑运动；"
        "说话人和听者在同一镜头内完成交流与反应，保持站位和道具归属。"
    )


def _previous_shot_description(plan: StoryPlan, shot: Shot) -> str:
    for index, candidate in enumerate(plan.shots):
        if candidate.id != shot.id:
            continue
        if index <= 0:
            return ""
        previous = plan.shots[index - 1]
        return _clip_prompt_text(
            previous.description or previous.video_prompt,
            260,
        )
    return ""


def _i2v_timeline_segments(
    shot: Shot,
    *,
    duration: float,
    dialogue_cues: list[dict[str, Any]],
    action: str,
) -> list[str]:
    """Render a short, chronological shot contract for any native I2V backend."""
    sound = shot.sound_cue if isinstance(shot.sound_cue, dict) else {}
    effects = sound.get("effects") if isinstance(sound.get("effects"), list) else []
    effect_text = "；".join(
        _clip_prompt_text(
            item.get("event") if isinstance(item, dict) else item,
            90,
        )
        for item in effects[:3]
        if _clip_prompt_text(item.get("event") if isinstance(item, dict) else item, 90)
    )
    if not dialogue_cues:
        return [
            f"- 时间段：0-{duration:.1f}秒。画面：{_clip_prompt_text(action or shot.description, 260)}。"
            + (f"音效：{effect_text}。" if effect_text else "")
        ]

    rows: list[str] = []
    direction = shot.i2v_direction_en if isinstance(shot.i2v_direction_en, dict) else {}
    concurrent_acting = _clip_prompt_text(direction.get("performance"), 240)
    ending_state = _clip_prompt_text(direction.get("ending_state"), 160)
    lead_end = float(dialogue_cues[0].get("start_seconds") or 0.0)
    if lead_end >= 0.25:
        rows.append(
            f"- 时间段：0-{lead_end:.1f}秒。画面：从首帧自然进入，角色先用眼神、呼吸和动作建立当下压力，不提前开口。"
        )
    for index, cue in enumerate(dialogue_cues, start=1):
        start = float(cue.get("start_seconds") or 0.0)
        end = min(duration, float(cue.get("end_seconds") or duration))
        speaker = str(cue.get("speaker") or "角色").strip()
        text = str(cue.get("text") or "").strip()
        performance = cue.get("performance") if isinstance(cue.get("performance"), dict) else {}
        tags = [str(value).strip() for value in (cue.get("performance_tags") or []) if str(value).strip()]
        emotion = " -> ".join(
            str(performance.get(key) or "").strip()
            for key in ("emotion_start", "emotion_turn", "emotion_end")
            if str(performance.get(key) or "").strip()
        ) or "、".join(tags[:2])
        emphasis = "、".join(
            str(value).strip()
            for value in (performance.get("emphasis") or [])
            if str(value).strip()
        )
        turn_detail = _clip_prompt_text(
            performance.get("pause") or performance.get("emotion_turn"),
            100,
        )
        rows.append(
            f"- 时间段：{start:.1f}-{end:.1f}秒。{speaker}一边持续完成当前目的性动作，一边自然说：“{text}”。"
            + (f"贯穿对白的可见表演：{concurrent_acting}。" if concurrent_acting else "动作与对白同时推进，不能站定念词。")
            + (f"情绪变化：{_clip_prompt_text(emotion, 120)}。" if emotion else "")
            + (f"说到“{emphasis}”时，让手、目光、距离或动作节奏发生一次清楚变化。" if emphasis else "")
            + (f"转折细节：{turn_detail}。" if turn_detail else "")
            + "说话时口型同步；听者以眼神、手部或姿态回应对方实际说的话，不另加人声。"
        )
    tail_start = float(dialogue_cues[-1].get("end_seconds") or duration)
    if duration - tail_start >= 0.25:
        rows.append(
            f"- 时间段：{tail_start:.1f}-{duration:.1f}秒。最后一句说完后所有人停止说话，以清楚的表情或动作结果收尾。"
            + (f"最终可见状态：{ending_state}。" if ending_state else "")
        )
    if effect_text:
        rows.append(f"- 音效：{effect_text}。音效只在对应可见动作发生时出现，不得被角色念出。")
    return rows


def build_native_dialogue_cues(
    plan: StoryPlan,
    shot: Shot,
    *,
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Create one timing contract shared by I2V dialogue and burned subtitles."""
    i2v_config = config.get("i2v", {}) if isinstance(config, dict) else {}
    if not isinstance(i2v_config, dict):
        i2v_config = {}
    duration = resolve_i2v_shot_duration(plan, shot, config=config)
    lines = _localized_i2v_dialogues(plan, shot)
    if not lines:
        return []
    spoken_lines = [
        line
        for line in shot.dialogues
        if spoken_dialogue_text(
            line, str(getattr(plan, "voiceover_language", "") or "zh").strip().lower()
        )
    ]

    lead = min(
        max(0.0, float(i2v_config.get("dialogue_lead_in_seconds", 0.65))),
        duration * 0.2,
    )
    joiner_config = config.get("joiner", {}) if isinstance(config, dict) else {}
    transition_config = (
        joiner_config.get("transition", {})
        if isinstance(joiner_config, dict)
        and isinstance(joiner_config.get("transition"), dict)
        else {}
    )
    transition_guard = (
        max(0.0, float(transition_config.get("duration_seconds", 0.0))) + 0.25
        if bool(transition_config.get("enabled", False))
        else 0.0
    )
    requested_tail = max(
        0.0,
        float(i2v_config.get("dialogue_tail_silence_seconds", 0.75)),
        transition_guard,
    )
    tail = min(requested_tail, duration * 0.25)
    configured_gap = max(
        0.0,
        float(i2v_config.get("dialogue_line_gap_seconds", 0.25)),
    )
    gap = min(configured_gap, duration * 0.06) if len(lines) > 1 else 0.0
    usable = max(0.4, duration - lead - tail - gap * (len(lines) - 1))
    weights = [_speech_weight(text) for _speaker, text, _voice in lines]
    total_weight = max(1.0, sum(weights))
    language = str(getattr(plan, "voiceover_language", "") or "zh").strip().lower()
    cursor = lead
    cues: list[dict[str, Any]] = []
    for index, ((speaker, text, voice), weight) in enumerate(zip(lines, weights)):
        line_duration = usable * weight / total_weight
        end = duration - tail if index == len(lines) - 1 else cursor + line_duration
        cues.append(
            {
                "speaker": speaker,
                "text": text,
                "text_zh": dialogue_chinese_caption(spoken_lines[index]),
                "text_en": str(getattr(spoken_lines[index], "text_en", "") or "").strip(),
                "voice": voice,
                "voice_en": (
                    str(getattr(spoken_lines[index], "voice_en", "") or "").strip()
                    if index < len(spoken_lines)
                    else ""
                ),
                "delivery": (
                    str(getattr(spoken_lines[index], "delivery", "dialogue") or "dialogue")
                    .strip()
                    .lower()
                    if index < len(spoken_lines)
                    else "dialogue"
                ),
                "intent": (
                    str(getattr(spoken_lines[index], "intent", "") or "").strip()
                    if index < len(spoken_lines)
                    else ""
                ),
                "performance_tags": (
                    [
                        str(tag).strip()
                        for tag in (
                            getattr(spoken_lines[index], "performance_tags", None) or []
                        )
                        if str(tag).strip()
                    ][:2]
                    if index < len(spoken_lines)
                    else []
                ),
                "performance": (
                    dict(getattr(spoken_lines[index], "performance", None) or {})
                    if index < len(spoken_lines)
                    else {}
                ),
                "language": spoken_dialogue_language(spoken_lines[index], language),
                "start_seconds": round(cursor, 3),
                "end_seconds": round(max(cursor + 0.25, end), 3),
            }
        )
        cursor = end + gap
    return cues


def estimate_native_dialogue_seconds(
    texts: list[str], *, language: str, i2v_config: dict[str, Any],
) -> float:
    """Unclamped delivery time shared by planning and H3 duration resolution."""
    policy = i2v_config.get("dialogue_duration_policy") or {}
    speech = sum(_estimated_spoken_line_seconds(
        text, language=language,
        english_words_per_second=max(0.5, float(policy.get("english_words_per_second", 2.4))),
        chinese_chars_per_second=max(0.5, float(policy.get("chinese_chars_per_second", 4.0))),
        punctuation_pause_seconds=max(0.0, float(policy.get("punctuation_pause_seconds", 0.12))),
        minimum_line_seconds=max(0.25, float(policy.get("minimum_line_seconds", 0.65))),
    ) for text in texts) * max(1.0, float(policy.get("expressive_safety_factor", 1.08)))
    return (max(0.0, float(i2v_config.get("dialogue_lead_in_seconds", 0.65))) + speech
            + max(0.0, float(i2v_config.get("dialogue_line_gap_seconds", 0.25))) * max(0, len(texts) - 1)
            + max(0.0, float(i2v_config.get("dialogue_tail_silence_seconds", 0.75))))


def resolve_i2v_shot_duration(
    plan: StoryPlan,
    shot: Shot,
    *,
    config: dict[str, Any] | None = None,
) -> float:
    """Resolve one I2V duration from the localized spoken script when enabled."""
    i2v_config = config.get("i2v", {}) if isinstance(config, dict) else {}
    if not isinstance(i2v_config, dict):
        i2v_config = {}
    action_seconds = float(shot.action_duration_seconds or 0.0)
    if not math.isfinite(action_seconds) or action_seconds < 0:
        raise ValueError(f"{shot.id}: invalid action duration")
    if i2v_config.get("fixed_seconds") and i2v_config.get("seconds"):
        fixed = max(1.0, float(i2v_config["seconds"]))
        if fixed < action_seconds:
            raise ValueError(f"{shot.id}: fixed video duration is too short for the authored action")
        return fixed

    planned_duration = max(1.0, action_seconds, float(shot.duration_seconds or 0.0))
    policy = i2v_config.get("dialogue_duration_policy", {})
    if not isinstance(policy, dict) or not bool(policy.get("enabled", False)):
        return planned_duration

    lines = _localized_i2v_dialogues(plan, shot)
    if not bool(i2v_config.get("native_dialogue", False)) or not lines:
        return planned_duration

    language = str(getattr(plan, "voiceover_language", "") or "zh").strip().lower()
    required = estimate_native_dialogue_seconds(
        [text for _speaker, text, _voice in lines], language=language, i2v_config=i2v_config,
    )
    required = max(required, float(shot.action_duration_seconds or 0.0))

    minimum = max(1.0, float(policy.get("min_seconds", 4.0)))
    maximum = max(
        minimum,
        float(policy.get("max_seconds", i2v_config.get("max_duration_seconds", 15.0))),
    )
    if action_seconds > maximum:
        raise ValueError(f"{shot.id}: action exceeds video capacity; split the authored action")
    step = max(0.1, float(policy.get("round_up_seconds", 0.5)))
    rounded = math.ceil(required / step) * step
    return min(maximum, max(minimum, rounded))


def _estimated_spoken_line_seconds(
    text: str,
    *,
    language: str,
    english_words_per_second: float,
    chinese_chars_per_second: float,
    punctuation_pause_seconds: float,
    minimum_line_seconds: float,
) -> float:
    words = re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", text)
    cjk_chars = re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", text)
    if language == "en":
        spoken = len(words) / english_words_per_second
        if cjk_chars:
            spoken += len(cjk_chars) / chinese_chars_per_second
    else:
        spoken = len(cjk_chars) / chinese_chars_per_second
        if words:
            spoken += len(words) / english_words_per_second
    punctuation_count = len(re.findall(r"[,，;；:：.!?。！？…]", text))
    return max(
        minimum_line_seconds,
        spoken + punctuation_count * punctuation_pause_seconds,
    )


def _speech_weight(text: str) -> float:
    words = re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", text)
    if words:
        return float(max(1, len(words)))
    return float(max(1, len([char for char in text if not char.isspace()])))


def _localized_i2v_dialogues(
    plan: StoryPlan,
    shot: Shot,
) -> list[tuple[str, str, str]]:
    language = str(getattr(plan, "voiceover_language", "") or "zh").strip().lower()
    localized: list[tuple[str, str, str]] = []
    for line in shot.dialogues:
        text = spoken_dialogue_text(line, language)
        if not text:
            continue
        localized.append((str(line.speaker or "").strip(), text, str(line.voice or "").strip()))
    return localized


def _native_i2v_audio_prompt(
    plan: StoryPlan,
    dialogue_lines: list[tuple[str, str, str]],
    dialogue_cues: list[dict[str, Any]],
    *,
    sound_cue: dict[str, Any] | None = None,
) -> str:
    language = str(getattr(plan, "voiceover_language", "") or "zh").strip().lower()
    language_label = "English" if language == "en" else "Mandarin Chinese"
    if any(str(cue.get("language") or language) != language for cue in dialogue_cues):
        language_label = "每句台词原文指定的语言；保留外语和中英混说，不翻译或音译原文"
    sound_text = _clip_prompt_text(_render_visual_spec_text(sound_cue or {}), 160)
    if not dialogue_lines:
        return "\n".join(
            [
                "原生音频：只生成与画面同步的自然环境声和动作声，本镜无人说话。",
                f"音效：{sound_text}" if sound_text else "音效：只保留可见动作的自然现场声。",
                "不要加入旁白、画外音、额外台词、音乐、字幕、标题或屏幕文字。",
            ]
        )

    script_lines = []
    for index, (speaker, text, voice) in enumerate(dialogue_lines):
        voice_hint = f"；声线：{voice}" if voice else ""
        cue = dialogue_cues[index] if index < len(dialogue_cues) else {}
        intent = str(cue.get("intent") or "").strip()
        performance_tags = [
            str(tag).strip()
            for tag in (cue.get("performance_tags") or [])
            if str(tag).strip()
        ][:2]
        performance_hint_parts = []
        if intent:
            performance_hint_parts.append(f"戏剧意图：{intent}")
        if performance_tags:
            performance_hint_parts.append(f"本句情绪表演：{', '.join(performance_tags)}")
        performance = cue.get("performance") if isinstance(cue.get("performance"), dict) else {}
        pace = str(performance.get("pace") or "").strip()
        emphasis = [
            str(word).strip()
            for word in (performance.get("emphasis") or [])
            if str(word).strip()
        ][:2]
        pause = str(performance.get("pause") or "").strip()
        energy = str(performance.get("energy") or "").strip()
        if pace:
            performance_hint_parts.append(f"语速变化：{pace}")
        if emphasis:
            performance_hint_parts.append(f"重读：{', '.join(emphasis)}")
        if pause:
            performance_hint_parts.append(f"停顿：{pause}")
        if energy:
            performance_hint_parts.append(f"能量曲线：{energy}")
        performance_hint = (
            "；" + "；".join(performance_hint_parts)
            if performance_hint_parts
            else ""
        )
        window = ""
        if cue:
            window = (
                f"；在 {float(cue['start_seconds']):.2f}s 开始，"
                f"{float(cue['end_seconds']):.2f}s 前说完"
            )
        delivery = str(cue.get("delivery") or "dialogue").strip().lower()
        if delivery == "monologue":
            script_lines.append(
                f'- {speaker}{voice_hint}{performance_hint}{window}，'
                f'以第一人称短自白逐字说：“{text}”'
            )
        else:
            script_lines.append(
                f'- {speaker}{voice_hint}{performance_hint}{window}，逐字说：“{text}”'
            )
    has_monologue = any(
        str(cue.get("delivery") or "").strip().lower() == "monologue"
        for cue in dialogue_cues
    )
    performance_rule = (
        "dialogue 台词由画面中的说话者表演并同步口型；monologue 是对应角色的第一人称短自白，"
        "保持同一角色声线，不读角色名。"
        if has_monologue
        else "只允许脚本中列出的可见角色按顺序开口；口型、停顿、表情和对方反应必须与每句对白同步。"
    )
    return "\n".join(
        [
            f"原生音频与口型：使用 {language_label}，生成自然现场对白、动作声和环境声。",
            "对白脚本（只说引号内文字，不读角色名、声线说明或舞台指令）：",
            *script_lines,
            performance_rule,
            "表演：把每句对白当成角色正在对眼前人采取的动作，不作信息播报。情绪变化落实到语速、停顿、安全音量、面部表情、视线、手势和听者反应；本句最有压力的具体词出现时，说话者产生一次清楚但不过火的可听转折，听者随即用眼神、手部、呼吸或站位回应。语调须在同一角色基础音域内呈现清楚、自然的句内起伏，重音前后允许语速、音量与呼吸形成明显对比，但不得改变声纹、年龄感或口音。角色的性别呈现、音色纹理、基础音域和声纹必须服从固定声线，任何本句情绪提示都不得覆盖它。",
            f"音效：{sound_text}" if sound_text else "音效：加入一到两个与可见动作严格同步的清楚现场声，低于对白但必须可听见。",
            "时间窗优先：第一句前只有环境声，直接从脚本第一词开口；每句只说一次，不重启、不复述、不补词；说完闭嘴并留下反应。",
            "不要加入旁白、画外音、额外台词、音乐、字幕、标题或屏幕文字。",
        ]
    )


def append_video_negative_tail(prompt: str) -> str:
    text = str(prompt or "").strip()
    if not text:
        return VIDEO_NEGATIVE_TAIL
    if VIDEO_NEGATIVE_TAIL in text:
        return text
    return f"{text}\n\n{VIDEO_NEGATIVE_TAIL}"


def build_shot_subtitle(shot: Shot) -> str:
    narration = getattr(shot, "narration", "").strip()
    if narration:
        return _clean_subtitle_text(narration)
    if shot.description.strip():
        return _clean_subtitle_text(shot.description)
    dialogue = "；".join(
        f"{line.speaker}说，{line.text}" for line in shot.dialogues if line.text
    )
    return _clean_subtitle_text(dialogue)


def _subject_storyboard_hint(subject: Subject) -> str:
    parts = [f"- {subject.id}（{subject.name}）"]
    if subject.visual_spec:
        parts.append(f"身份锚点：{_render_storyboard_anchor_text(subject.visual_spec, _SUBJECT_ANCHOR_KEYS, 360)}")
    if subject.prompt:
        parts.append(f"限制：{_clip_prompt_text(_localized_extra_prompt(subject.prompt, 'subject'), 160)}")
    return "；".join(part for part in parts if part)


def _prop_storyboard_hint(prop: PropAsset) -> str:
    parts = [f"- {prop.id}（{prop.name}）"]
    if prop.visual_spec:
        parts.append(f"形态锚点：{_render_storyboard_anchor_text(prop.visual_spec, _PROP_ANCHOR_KEYS, 260)}")
    if prop.prompt:
        parts.append(f"限制：{_clip_prompt_text(_localized_extra_prompt(prop.prompt, 'prop'), 140)}")
    return "；".join(part for part in parts if part)


def _scene_storyboard_hint(scene: SceneAsset) -> str:
    parts = [f"{scene.name}"]
    if scene.visual_spec:
        parts.append(f"环境锚点：{_render_storyboard_anchor_text(scene.visual_spec, _SCENE_ANCHOR_KEYS, 320)}")
        fixed_prop_text = _scene_fixed_prop_anchor_text(scene)
        if fixed_prop_text:
            parts.append(f"固定装置继承：{_clip_prompt_text(fixed_prop_text, 260)}")
    if scene.prompt:
        parts.append(f"限制：{_clip_prompt_text(_localized_extra_prompt(scene.prompt, 'scene'), 140)}")
    return "；".join(part for part in parts if part)


def _storyboard_scene_summary(scene: SceneAsset) -> str:
    parts = [scene.name]
    flattened = _flatten_visual_mapping(_scene_visual_spec_for_prompt(scene.visual_spec or {}))
    for key in ("space_layout", "layout", "lighting", "palette", "materials", "atmosphere"):
        text = flattened.get(key)
        if text:
            parts.append(f"{_humanize_visual_key(key)}={_clip_image_prompt_text(text, 72)}")
    fixed_ids = _scene_fixed_prop_ids(scene)
    if fixed_ids:
        parts.append(f"固定装置按道具参考保持={fixed_ids}")
    if scene.prompt:
        parts.append(f"限制={_clip_image_prompt_text(_localized_extra_prompt(scene.prompt, 'scene'), 70)}")
    return _clip_image_prompt_text("；".join(part for part in parts if part), 210)


def _scene_fixed_prop_ids(scene: SceneAsset) -> str:
    visual_spec = scene.visual_spec or {}
    values: list[str] = []
    referenced = visual_spec.get("referenced_prop_ids")
    if isinstance(referenced, list):
        values.extend(str(item).strip() for item in referenced if str(item).strip())
    anchors = visual_spec.get("fixed_prop_identity_anchors")
    if isinstance(anchors, dict):
        values.extend(str(item).strip() for item in anchors.keys() if str(item).strip())
    return "，".join(_dedupe_preserve_order(values))


def _scene_fixed_prop_anchor_text(scene: SceneAsset) -> str:
    visual_spec = scene.visual_spec or {}
    anchors = visual_spec.get("fixed_prop_identity_anchors")
    if not isinstance(anchors, dict) or not anchors:
        return ""
    rows: list[str] = []
    for prop_id, payload in anchors.items():
        if isinstance(payload, dict):
            text = _render_visual_spec_text(payload)
        else:
            text = str(payload or "").strip()
        if text:
            rows.append(f"{prop_id}: {_clip_prompt_text(text, 240)}")
    return "；".join(rows)


def _scene_visual_spec_for_prompt(visual_spec: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in (visual_spec or {}).items()
        if key not in {"fixed_prop_identity_anchors", "referenced_prop_ids", "independent_prop_ids", "character_blocking", "reference_views", "reference_state"}
    }


def _asset_style_text(plan: StoryPlan) -> str:
    style = _plan_style_text(plan) or "统一美术风格的棚拍参考图"
    return _clip_image_prompt_text(
        style.rstrip("。；;.") + "；保持既定媒介、材质和光线。",
        260,
    )


def _storyboard_style_text(plan: StoryPlan) -> str:
    art_style = getattr(plan, "art_style", None)
    candidates = [
        str(getattr(art_style, "base_style", "") or "").strip(),
        str(getattr(art_style, "visual_description", "") or "").strip(),
    ]
    if not any(candidates):
        candidates.append(str(getattr(art_style, "prompt_prefix", "") or "").strip())
    chinese_parts = [
        _storyboard_style_only_text(text, plan)
        for text in candidates
        if text and not _is_mostly_ascii(text)
    ]
    style = _clip_image_prompt_text(
        "；".join(_dedupe_style_clauses(chinese_parts)) or _plan_style_text(plan),
        88,
    )
    return style


def _storyboard_style_only_text(value: str, plan: StoryPlan) -> str:
    """Style fields are authored by the planner; do not delete clauses by keywords."""
    return str(value or "").strip()



def _dedupe_similar_texts(values: list[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if not text:
            continue
        normalized = re.sub(r"[\s，,。；;、]+", "", text)
        duplicate = False
        for existing in result:
            existing_normalized = re.sub(r"[\s，,。；;、]+", "", existing)
            if normalized == existing_normalized:
                duplicate = True
                break
        if not duplicate:
            result.append(text)
    return result


def _dedupe_style_clauses(values: list[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        for clause in re.split(r"[；;。\n]+", str(value or "")):
            text = clause.strip(" ，,。；;\t")
            if not text:
                continue
            if text in result:
                continue
            result.append(text)
    return result


def _reference_style_text(plan: StoryPlan) -> str:
    """The authored common drawing technique, without shot atmosphere.

    No clauses are classified or deleted. Fresh registries keep medium and
    drawing technique in base_style; scenes retain visual_description too.
    """
    base = str(getattr(getattr(plan, 'art_style', None), 'base_style', '') or '').strip()
    return _clip_image_prompt_text(base or _plan_style_text(plan), 90)


def _plan_style_text(plan: StoryPlan) -> str:
    art_style = getattr(plan, "art_style", None)
    candidates = [
        str(getattr(art_style, "base_style", "") or "").strip(),
        str(getattr(art_style, "visual_description", "") or "").strip(),
        str(getattr(art_style, "prompt_prefix", "") or "").strip(),
    ]
    chinese_parts = [text for text in candidates if text and not _is_mostly_ascii(text)]
    if chinese_parts:
        style = "；".join(_dedupe_style_clauses(chinese_parts))
        return _clip_prompt_text(style, 260)
    return "统一、清晰、适合故事题材的美术风格"


def _shot_perspective_rule(plan: StoryPlan, shot: Shot) -> str:
    shot_text = str(getattr(shot, "perspective", "") or "").strip()
    if not _first_person_pov_enabled(plan, shot):
        return _clip_prompt_text(shot_text, 240) if shot_text else ""
    visual = shot.visual_directive if isinstance(shot.visual_directive, dict) else {}
    pov_subject = str(visual.get("pov_subject_id") or "").strip()
    visible_cues = str(visual.get("pov_visible_body_cues") or "").strip()
    target = str(visual.get("pov_target") or "").strip()
    details = []
    if shot_text:
        details.append(shot_text)
    if pov_subject:
        details.append(f"POV 主体={pov_subject}")
    if visible_cues:
        details.append(f"可见身体/道具线索={visible_cues}")
    if target:
        details.append(f"目光目标={target}")
    details.append(
        "硬性执行第一人称主观镜头：镜头代表主角眼睛和身体位置，优先看到对手、关键道具、自己的手/袖口/影子/持有道具/倒影；除镜子、倒影、屏幕、照片、封面或短暂反打外，不要把 POV 主角完整正脸或全身放在画面中央。"
    )
    return _clip_prompt_text("；".join(details), 460)


def _first_person_pov_enabled(plan: StoryPlan, shot: Shot) -> bool:
    visual = shot.visual_directive if isinstance(shot.visual_directive, dict) else {}
    return bool(str(visual.get("pov_subject_id") or "").strip())



def _pov_subject_id(plan: StoryPlan, shot: Shot) -> str:
    visual = shot.visual_directive if isinstance(shot.visual_directive, dict) else {}
    explicit = str(visual.get("pov_subject_id") or "").strip()
    if explicit:
        return explicit
    perspective_plan = getattr(plan, "perspective_plan", None)
    if isinstance(perspective_plan, dict):
        return str(perspective_plan.get("narrator_identity") or "").strip()
    return ""


def _localized_extra_prompt(value: str, kind: str) -> str:
    text = " ".join(str(value or "").split()).strip()
    if not text:
        return ""
    if not _is_mostly_ascii(text):
        return text
    kind = str(kind or "").strip().lower()
    if kind == "scene":
        return "不要出现主要角色、路人、人群、画外标注或水印；保留原设定的物内字样，保持干净的场景参考图。"
    if kind == "prop":
        return "保持单个道具完整清晰，保留原设定字样；不要出现手、人物、环境、画外标注、水印或多格布局。"
    if kind == "subject":
        return "保持单个主体完整清晰，保留原设定标记；不要出现额外人物、道具、画外标注、水印或多格布局。"
    return "按上述中文视觉设定执行；避免文字、水印、logo、拼贴和多格布局。"


def _render_asset_visual_spec_text(
    value: dict[str, Any],
    keys: tuple[str, ...],
    *,
    limit: int = 320,
) -> str:
    if not value:
        return ""
    flattened = _flatten_visual_mapping(value)
    labels = {
        "age_en": "统一选角年龄",
        "manifestation": "本出场形态",
        "gender": "性别呈现",
        "appearance": "外观",
        "wardrobe": "服装",
        "features": "特征",
        "body_shape": "身形",
        "face": "面部",
        "hair": "发型",
        "eyes": "眼部",
        "shape": "形状",
        "clothing_or_material": "服装/材质",
        "clothing": "服装",
        "material": "材质",
        "colors": "色彩",
        "color_palette": "色彩方案",
        "unique_marks": "标志性特征",
        "size": "尺寸/比例",
        "scale": "尺寸/比例",
    }
    ignored = {
        "type",
        "category",
        "temperament",
        "mood",
        "props",
        "layout",
        "space_layout",
        "lighting",
        "palette",
        "environment_props",
        "camera",
        "composition",
        "shot_size",
        "angle",
        "action",
        "action_moment",
        "focus",
        "reference_views",
    }
    parts: list[str] = []
    used: set[str] = set()
    for key in keys:
        text = flattened.get(key)
        if not text:
            continue
        parts.append(f"{labels.get(key, key.replace('_', ' '))}：{_clip_image_prompt_text(text, 120)}")
        used.add(key)
    for key in ("size", "scale", "color_palette"):
        text = flattened.get(key)
        if text and key not in used:
            parts.append(f"{labels.get(key, key.replace('_', ' '))}：{_clip_image_prompt_text(text, 100)}")
            used.add(key)
    if not parts:
        for key, text in flattened.items():
            if key in used or key in ignored or not text:
                continue
            parts.append(f"{labels.get(key, key.replace('_', ' '))}：{_clip_image_prompt_text(text, 100)}")
            used.add(key)
            if len(parts) >= 5:
                break
    return _clip_image_prompt_text("；".join(parts), limit)


def _render_visual_spec_text(value: dict[str, Any]) -> str:
    if not value:
        return ""
    flattened = _flatten_visual_mapping(value)
    preferred = [
        ("type", "{value}"),
        ("category", "{value}"),
        ("appearance", "{value}"),
        ("body_shape", "身形为{value}"),
        ("shape", "整体形态为{value}"),
        ("face", "面部特征为{value}"),
        ("hair", "发型为{value}"),
        ("eyes", "眼部特征为{value}"),
        ("clothing_or_material", "穿着或材质为{value}"),
        ("clothing", "穿着{value}"),
        ("material", "材质为{value}"),
        ("colors", "主色彩为{value}"),
        ("color_palette", "色彩方案为{value}"),
        ("temperament", "气质和当前表演倾向为{value}"),
        ("mood", "情绪为{value}"),
        ("unique_marks", "标志性特征包括{value}"),
        ("props", "道具/陈设包括{value}"),
        ("layout", "空间布局为{value}"),
        ("space_layout", "空间布局为{value}"),
        ("lighting", "光线为{value}"),
        ("palette", "主色调为{value}"),
        ("materials", "主要材质为{value}"),
        ("environment_props", "环境道具包括{value}"),
        ("era", "时代背景为{value}"),
        ("camera", "镜头表现为{value}"),
        ("composition", "构图为{value}"),
        ("shot_size", "景别为{value}"),
        ("angle", "机位角度为{value}"),
        ("action", "动作瞬间为{value}"),
        ("action_moment", "动作瞬间为{value}"),
        ("pov_subject_id", "第一人称视角主体为{value}"),
        ("pov_visible_body_cues", "第一人称可见身体/道具线索为{value}"),
        ("pov_target", "第一人称目光目标为{value}"),
        ("focus", "画面重点为{value}"),
        ("emotion", "情绪为{value}"),
        ("visible_subject_positions", "可见主体位置为{value}"),
        ("subject_positions", "主体位置为{value}"),
        ("visible_prop_positions", "可见道具位置为{value}"),
        ("prop_positions", "道具位置为{value}"),
    ]
    used: set[str] = set()
    sentences: list[str] = []
    for key, template in preferred:
        if key not in flattened:
            continue
        text = flattened[key]
        if text:
            sentences.append(_sentence_from_template(template, text))
            used.add(key)
    for key, text in flattened.items():
        if key in used or not text:
            continue
        label = _humanize_visual_key(key)
        sentences.append(f"{label}为{text}")
    return "。".join(sentence.strip("。；; ") for sentence in sentences if sentence.strip()) + "。"


def _render_storyboard_anchor_text(value: dict[str, Any], keys: tuple[str, ...], limit: int) -> str:
    if not value:
        return ""
    flattened = _flatten_visual_mapping(value)
    parts: list[str] = []
    used: set[str] = set()
    for key in keys:
        text = flattened.get(key)
        if not text:
            continue
        parts.append(f"{_humanize_visual_key(key)}={_clip_prompt_text(text, 80)}")
        used.add(key)
    if not parts:
        for key, text in flattened.items():
            if key in used or not text:
                continue
            parts.append(f"{_humanize_visual_key(key)}={_clip_prompt_text(text, 80)}")
            if len(parts) >= 4:
                break
    return _clip_prompt_text("；".join(parts), limit)


def _clip_prompt_text(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _clip_image_prompt_text(value: Any, limit: int) -> str:
    """Compact image instructions without sending truncated fragments."""
    text = " ".join(str(value or "").replace("…", " ").split()).strip()
    if len(text) <= limit:
        return text
    candidate = text[:limit].rstrip()
    boundaries = [candidate.rfind(mark) for mark in ("。", "；", ";", "，", ",", ":", "：")]
    boundary = max(boundaries)
    if boundary >= max(24, int(limit * 0.55)):
        return candidate[:boundary].rstrip(" ，,。；;：:")
    return candidate.rstrip(" ，,。；;：:")


def _compact_storyboard_visual_detail(value: dict[str, Any]) -> str:
    if not isinstance(value, dict):
        return ""
    preferred_keys = (
        "lighting",
        "shot_size",
        "angle",
        "focus",
        "emotion",
        "atmosphere",
    )
    details = {
        key: value.get(key)
        for key in preferred_keys
        if value.get(key) not in (None, "", [], {})
    }
    return _clip_image_prompt_text(_render_visual_spec_text(details), 150)


def _is_mostly_ascii(value: str) -> bool:
    text = str(value or "")
    if not text:
        return True
    ascii_count = sum(1 for char in text if ord(char) < 128)
    return ascii_count / max(1, len(text)) >= 0.85


def _flatten_visual_mapping(value: dict[str, Any], prefix: str = "") -> dict[str, str]:
    flattened: dict[str, str] = {}
    for key, item in value.items():
        clean_key = str(key).strip()
        if not clean_key:
            continue
        full_key = f"{prefix}_{clean_key}" if prefix else clean_key
        if isinstance(item, dict):
            nested = _flatten_visual_mapping(item, full_key)
            flattened.update(nested)
        else:
            text = _visual_value_text(item)
            if text:
                flattened[full_key] = text
    return flattened


def _visual_value_text(value: Any) -> str:
    if isinstance(value, list):
        return "、".join(str(item).strip() for item in value if str(item).strip())
    return str(value).strip()


def _sentence_from_template(template: str, value: str) -> str:
    if template == "{value}":
        return value
    return template.format(value=value)


def _humanize_visual_key(key: str) -> str:
    labels = {
        "type": "类型",
        "category": "类别",
        "name": "名称",
        "role": "作用",
        "description": "描述",
        "appearance": "外观",
        "body_shape": "身形",
        "shape": "形态",
        "face": "面部",
        "hair": "发型",
        "eyes": "眼睛",
        "clothing_or_material": "服装或材质",
        "clothing": "服装",
        "material": "材质",
        "colors": "颜色",
        "color_palette": "色彩",
        "temperament": "气质",
        "mood": "情绪",
        "unique_marks": "标志性特征",
        "props": "道具",
        "layout": "布局",
        "space_layout": "空间布局",
        "lighting": "光线",
        "palette": "主色调",
        "materials": "材质",
        "environment_props": "环境道具",
        "atmosphere": "氛围",
        "size": "尺寸",
        "scale": "比例",
        "era": "时代背景",
        "camera": "镜头",
        "composition": "构图",
        "shot_size": "景别",
        "angle": "机位角度",
        "action": "动作",
        "action_moment": "动作瞬间",
        "pov_subject_id": "第一人称视角主体",
        "pov_visible_body_cues": "第一人称身体/道具线索",
        "pov_target": "第一人称目光目标",
        "focus": "画面重点",
        "emotion": "情绪",
        "visible_subject_positions": "可见主体位置",
        "subject_positions": "主体位置",
        "visible_prop_positions": "可见道具位置",
        "prop_positions": "道具位置",
    }
    return labels.get(key, key.replace("_", " "))


def _clean_subtitle_text(text: str) -> str:
    return " ".join(text.split())


def _join_prompt_parts(parts: list[str]) -> str:
    return normalize_prompt_punctuation(
        "\n".join(str(part).strip() for part in parts if str(part).strip()))
