"""Small, read-only contracts for asset registration and shot compilation."""
from __future__ import annotations

import copy
import json
import math
from typing import Any

from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.planning.actor_positions import describe_carried_positions, ending_subject_ids
from shortdrama_pipeline.planning.llm_context import asset_compiler_brief
from shortdrama_pipeline.planning.image_prompts import image_prompt_schema
from shortdrama_pipeline.planning.request_provenance import indexed_user_requirements
from shortdrama_pipeline.planning.production_state import (
    INITIAL_STATE_INSTRUCTION, STATE_UPDATES_INSTRUCTION, ProductionBindingError,
)
from shortdrama_pipeline.planning.storyboard_composition import SHOT_SIZES
from shortdrama_pipeline.planning.planner import (
    production_asset_patch_json_schema,
    validate_cover_title_contract,
    validate_reusable_scene_graph,
    validate_subject_casting_fields,
)

PROP_APPEARANCE_PLANNING = (
    '用180字以内写同款基础设计：主色、材质、主要结构及固定标记的原文和附着部位。'
    '随剧情变化的开合、穿戴、持有、局部遮盖、松脱或附着关系只留在shot状态，'
    '即使涉及剧情线索也不固化为appearance；不删除这些剧情状态，不改已定设计。用户明确基础造型优先。'
)

SHARED_PROP_CONTENT_PLANNING = (
    'role只写用途；内容需跨镜延续时，再写共同主题及跨镜不变的关键字样、数值，合计80字以内。'
    '共同主题须说明画面实际呈现什么；必要但未定的视觉细节在这里统一。相关资产各自写清，不写“同上”。'
    '不复述要求、台词或制作过程，不额外编品牌、日期和数字，不新增事件；逐镜变化留给shot。'
)

PROP_REFERENCE_PLANNING = (
    "按appearance保留既定完整单体或组合，不增减成员、不改颜色、不自行拆选代表；六格都观察同一对象或完整组合。"
    "reference_pose默认正面朝前、顶部朝上，以自然静止的立体形态悬置展示，不画支撑物，不为落地另行平放或松卷。正前是水平观察方向，正上以重力向上为准，不把朝上的面又叫正前；不锁动作中间态。"
    "不为凑六视图额外摊平、折叠或拉伸物件；软物保留自然体积。"
    "不模拟剧情穿戴或动作；用户明确指定的姿态和组合优先。"
    "reference_views依次为正前、正后、左侧、右侧、正上、正下。六机位相对物件自身，固定同一展示姿态。"
    "每条只写观察方向及该方向可见的主要结构；前后左右平视，上下俯仰，均为完整物件，不是部位特写。"
    "只描述appearance已有结构，不猜投影轮廓、微小构造或尺寸；遮挡和内面按该姿态实际可见情况描述。"
)
ASSET_STYLE_PLANNING = (
    "art_style.base_style用简短文字写全片共用的媒介、轮廓线、明暗着色和纹理，须能直接指导白底人物与道具图；"
    "用户未指定时，不硬定明暗层数或细微笔触。不混入地点、时刻或环境光。"
    "visual_description只补全片共用色调与用光，各处光线写在对应scenes，不重复base_style；不写服饰、白底或设定板指令。"
    "白底规则由绘图模板负责；不用题材、情绪或‘细节清晰’代替画法，不混写冲突媒介。"
)
SCENE_SPACE_PLANNING = (
    "按剧本动作设计够用的空景、固定设施和出入口，不扩写完整建筑或新增事件。"
    "layout用一个观察方向定义左右，给必要设施、出入口及活动空地定位到墙面或通路端部；该基准不限制镜头机位。"
    "需要操作的设施须留可站立、可进入的工作区，写清人与设施及边界的位置关系，不用物件表面的空白代替人员空间。"
    "只补本场动作需要的静态位置，不给未使用边界追加连通性、窗墙或出口要求。用户设定与参考优先。"
    "剧情道具占位只写空地位置，不点名待放物件。"
    "只写连接何处，不展开邻区内部，不额外规定门轴、把手等微件的左右。"
    "必要通路写清在哪侧留开口或转向，不一边画封闭边界一边泛写保持连通。"
)
SCENE_REFERENCE_CAMERAS = (
    ('front', '从可达位置正向看清主要活动区域'),
    ('left', '从第一机位左前侧斜看同一主要活动区'),
    ('right', '从第一机位右前侧斜看同一主要活动区'),
    ('closer', '从附近可达位置取较近视角，看清主要活动区的设施与通路'),
)
SCENE_REFERENCE_PLANNING = (
    "reference_state只写开合连通；无陈设且无用户参考时写空置。"
    "绘图指令首次提设施时用日常名称说明用途和可见外形；登记名称有歧义时补清楚，不自造简称，后续机位可简称。"
    "按shot_uses中的动作与明确机位选能覆盖主要活动区的基准机位，另外三格以附近斜角和远近补充，保持两行两列。"
    "候选包括" + '；'.join(camera for _, camera in SCENE_REFERENCE_CAMERAS) + '，但不强制依次采用。用户明确机位优先。'
    "只有实际镜头或用户明确需要从另一面拍摄时才选反向；不能因为布局提到出入口就补一格内外反打。"
    "只在已声明空间内选位，不为凑方向跨入邻区或补造墙面；狭窄空间可用不同距离、端部或局部视角。机位左右以首格视线为准。"
    "各格用机位区域、朝向及地标的可见面/遮挡区分，不只标左右；入口附近明确门内或门外，按机位换算画面左右，不沿用首格投影。门内设施在门外取景时须在门框后。"
    "可见通路写出实际开口或转向，不只说保持连通；侧视保留对照地标，不硬凑空墙。墙面或物件位于机位背后时写不入画，不为拍全把它移到镜头前；遮挡处不补结构或文字。不改布局或动作。"
)


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def validate_json_fields(value: Any, schema: dict[str, Any], path: str = "$") -> None:
    """Check the simple object/array contracts used here, not story semantics."""
    kind = schema.get("type")
    valid = {
        "object": lambda: isinstance(value, dict),
        "array": lambda: isinstance(value, list),
        "string": lambda: isinstance(value, str),
        "boolean": lambda: isinstance(value, bool),
        "number": lambda: isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value),
        "integer": lambda: isinstance(value, int) and not isinstance(value, bool),
    }
    if kind in valid and not valid[kind]():
        raise ValueError(f"{path}: expected {kind}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path}: {value!r} is not a registered value; allowed={schema['enum']!r}")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        missing = set(schema.get("required", [])) - value.keys()
        extra = value.keys() - properties.keys() if schema.get("additionalProperties") is False else set()
        if missing or extra:
            raise ValueError(f"{path}: missing={sorted(missing)!r}, forbidden={sorted(extra)!r}")
        for key, item in value.items():
            if key in properties:
                validate_json_fields(item, properties[key], f"{path}.{key}")
    elif isinstance(value, list):
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", math.inf):
            raise ValueError(f"{path}: expected {schema.get('minItems', 0)}..{schema.get('maxItems', 'unlimited')} items, got {len(value)}")
        for index, item in enumerate(value):
            validate_json_fields(item, schema.get("items", {}), f"{path}[{index}]")
    elif isinstance(value, str):
        if not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", math.inf):
            raise ValueError(f"{path}: invalid text length {len(value)}")
    if "anyOf" in schema:
        errors = []
        for alternative in schema["anyOf"]:
            try:
                validate_json_fields(value, alternative, path)
            except ValueError as error:
                errors.append(str(error))
            else:
                break
        else:
            raise ValueError(f"{path}: no allowed schema alternative matched; " + "; ".join(errors))


def validate_json_structure(value: Any, schema: dict[str, Any]) -> None:
    """Report misplaced/missing fields together before any semantic repair calls.

    Enum/anyOf rules remain with the full validator: those can describe casting
    choices rather than a malformed JSON shape. Never move or invent content.
    """
    errors: list[str] = []

    def visit(item: Any, contract: dict[str, Any], path: str) -> None:
        if len(errors) >= 12:
            return
        shallow = {key: entry for key, entry in contract.items()
                   if key not in {'enum', 'anyOf', 'properties', 'items'}}
        properties = contract.get('properties', {})
        if 'properties' in contract:
            shallow['properties'] = {key: {} for key in properties}
        try:
            validate_json_fields(item, shallow, path)
        except ValueError as error:
            errors.append(str(error))
        if isinstance(item, dict):
            for key, child in item.items():
                if key in properties:
                    visit(child, properties[key], f'{path}.{key}')
        elif isinstance(item, list):
            for index, child in enumerate(item):
                visit(child, contract.get('items', {}), f'{path}[{index}]')

    visit(value, schema, '$')
    if errors:
        raise ValueError('JSON字段结构错误，请统一按schema修正字段层级：\n' + '\n'.join(errors))


def registry_scene_scopes(screenplay: dict[str, Any]) -> list[dict[str, Any]]:
    """Expose authored ranges; never infer a new location from shot prose."""
    ids = [shot["id"] for shot in screenplay["shots"]]
    order = {identity: index for index, identity in enumerate(ids)}
    used: set[str] = set()
    groups: list[dict[str, Any]] = []
    for group in screenplay.get("_scene_groups", []):
        members = list(group.get("shot_ids", []))
        if not members:
            continue
        if any(identity not in order or identity in used for identity in members) or len(set(members)) != len(members):
            raise ValueError("Authored scene ranges contain unknown or duplicate shot IDs")
        used.update(members)
        groups.append({key: group[key] for key in ("location", "time") if key in group}
                      | {"shot_ids": members})
    # A screenplay without authored ranges retains its original per-shot choice.
    # This fallback makes no semantic grouping or continuity assumption.
    groups.extend({"shot_ids": [identity]} for identity in ids if identity not in used)
    groups.sort(key=lambda group: order[group["shot_ids"][0]])
    return [{"scope_id": f"scope_{index:03d}", **group} for index, group in enumerate(groups, 1)]


def expand_registry_scene_bindings(data: dict[str, Any], screenplay: dict[str, Any]) -> dict[str, Any]:
    """Expand one model-selected asset per authored range to canonical shot IDs."""
    scopes = registry_scene_scopes(screenplay)
    bindings = data["scene_bindings"]
    if [row["scope_id"] for row in bindings] != [scope["scope_id"] for scope in scopes]:
        raise ValueError("registry.scene_bindings must cover each authored range once in source order")
    by_shot = {identity: binding["scene_id"] for scope, binding in zip(scopes, bindings)
               for identity in scope["shot_ids"]}
    result = copy.deepcopy(data)
    result.pop("scene_bindings")
    result["shot_scenes"] = [{"shot_id": shot["id"], "scene_id": by_shot[shot["id"]]}
                             for shot in screenplay["shots"]]
    return result


def registry_schema(request: str, screenplay: dict[str, Any]) -> dict[str, Any]:
    ids = [shot["id"] for shot in screenplay["shots"]]
    scopes = registry_scene_scopes(screenplay)
    # The base builder reuses leaf schema objects. Detach occurrences before
    # adding field-specific enums, otherwise an ID enum also restricts prose.
    schema = json.loads(compact(production_asset_patch_json_schema(request, ids, authored_boundaries=True)))
    properties = schema["properties"]
    properties.pop("shots")
    english = screenplay.get("voiceover_language") == "en"
    prop = properties["props"]["items"]
    prop["properties"]["appearance"].update({
        "minLength": 1, "maxLength": 320 if english else 180,
        "description": (
            "In up to 30 English words, describe the same prop’s color, material, structure, and permanent markings. "
            "Keep temporary states in the shot."
            if english else PROP_APPEARANCE_PLANNING
        ),
    })
    prop["properties"]["role"].update(
        maxLength=210 if english else 100,
        description=(
            "In up to 18 English words, describe its story use and any text that must stay consistent across shots."
            if english else "剧情用途；有跨镜反复展示的内容时，兼写共同主题和少量辨识特征，不复述逐镜状态。"
        ),
    )
    prop["properties"]["reference_pose"] = {
        "type": "string", "minLength": 1, "maxLength": 80,
        "description": "一句中文以正前朝前、顶部朝上的自然立体形态悬置展示，不画支撑物，不为落地另行平放或松卷；正前为水平观察方向、正上为重力向上，不锁动作中间态。同款可互换散件只展示一个代表单体。用户明确姿态或完整组合优先，不写剧情动作或机位。",
    }
    prop["properties"]["reference_views"] = {
        "type": "array", "minItems": 6, "maxItems": 6,
        "items": {"type": "string", "minLength": 1, "maxLength": 40},
        "description": (
            "六格依次为正前、正后、左侧、右侧、正上、正下。每项约12–28个中文字，"
            "按reference_pose先写从哪个端或面正对看过去，再写实际可见结构与遮挡，不是部位特写或斜视展示。"
            "俯仰是观察方向，不是物体上下部分；侧面可成薄边，被遮挡处不强求可见。"
            "点出可见面、开口或厚度，不猜未经确定的投影形状；内面按自然可见范围描述。"
            "先核对六条与同一摆放相容，只换机位，不改姿态或开合。"
        ),
    }
    prop['properties']['image_prompt'] = image_prompt_schema(
        ('' if english else '用320字以内') + '写这件道具的白底两行三列六视图绘图指令。'
        '沿用reference_pose，简述六格各自可见的主要结构，保持同款、同一状态，不加入人物或支撑物。',
        english=english)
    prop["required"] = list(prop["properties"])
    scene = properties["scenes"]["items"]
    scene["properties"].pop("stations")
    requirements = indexed_user_requirements(screenplay.get('request_contract'))
    if requirements is not None:
        scene['properties']['user_requirement_ids'] = {
            'type': 'array', 'maxItems': len(requirements),
            'items': {'type': 'string', **({'enum': list(requirements)} if requirements else {})},
            'description': '只选直接约束本空景外观、布局或字样的用户要求ID；无则[]，不把剧情事件当作空景内容。',
        }
    for field, description in {
        "description": "用一两句自然文字描述地点、主要外观和材质，不写布局、画风或绘图要求。",
        "layout": "按本场动作设计必要设施、出入口及活动空地，并定左右基准和墙面/端部位置。必要通路写实际开口或转向；未使用边界不补完整建筑要求。不展开邻区内部；剧情道具只留空位，不规定微件左右、机位或人物站位。用户设定与参考优先。",
        "atmosphere": "简述本场景的时刻、光源和明暗；不重复地点、布局或统一画风。",
    }.items():
        scene["properties"][field]["description"] = description
    scene["properties"]["reference_views"] = {
        "type": "array", "minItems": 4, "maxItems": 4,
        "items": {"type": "string", "minLength": 1, "maxLength": 48},
        "description": (
            "两行两列：按实际镜头选一个基准机位，以附近斜角和远近补三格，不强制反向；仅实际镜头或用户明确需要另一面时采用。"
            "每项不超过48字，写机位区域、朝向、可见边界与设施；明确内外及遮挡，镜后物件不入画，不为拍全另造墙面或移动设施。用户明确机位优先。"
        ),
    }
    scene['properties']['reference_state'] = {'type': 'string', 'minLength': 1, 'maxLength': 80,
        'description': '一句中文写四格共用的开合与连通状态，不新增禁项或复述陈设位置。明确陈设和用户场景参考优先；两者均未指定时写清空置无家具装饰，不自行添置。不复述时刻或光线，不模拟动作或写人物。'}
    scene['properties']['image_prompt'] = image_prompt_schema(
        ('' if english else '用400字以内') + '写本场景的两行两列空景四视图指令：简述空间、材质和光线，再按reference_views交代各格机位与陈设位置。'
        '四格只换机位，沿用reference_state，不挪动设施，不画人物和另行登记的剧情道具。'
        '各格先定主要边界，再写设施的内外与前后；门内设施在门外取景时位于门框后。已声明连通处写清通路，不泛写空地延伸。'
        '画面左右逐格换算，不用全局左右概括四格。'
        '不要重复完整layout和四格描述；看不到的文字不写入绘图内容。',
        english=english)
    scene["required"] = list(scene["properties"])
    subjects = properties['subjects']['items']
    subjects['properties']['image_prompt'] = image_prompt_schema(
        '人物对象顶层字段，与visual_spec同级。'
        + ('' if english else '用260字以内') + '写当前角色的白底参考图指令，含统一画风、外貌、年龄、服装和姿态。'
        '单人采用左侧正面面部特写（正对镜头）、右侧正面/侧面/背面全身的横向四视图；群体采用同一连续阵容图。'
        '只画当前角色，不列举或画入对照角色，不加道具、标签和水印。',
        english=english)
    subjects['required'] = list(subjects['properties'])
    intro = properties['intro']
    if english:
        intro["properties"]["narration"]["description"] = "Chinese translation of the original English narration."
        intro["properties"]["narration_en"] = {
            "type": "string", "minLength": 1,
            "description": "Original English narration for the introduction, without reading the cover title.",
        }
        intro["required"].append("narration_en")
    intro['properties']['cover_image_prompt'] = image_prompt_schema(
        ('' if english else '用300字以内') + '写本剧封面的完整指令：一个已发生的冲突瞬间、对应人物、统一画风与醒目标题。'
        '必须原样写出cover_title并注明位置，只出现一次，不遮脸或关键动作；不添加剧情外人物。'
        '仅用户明确要求时指定横竖版，否则画幅由生成配置控制。',
        english=english)
    intro['required'] = list(dict.fromkeys([*intro['required'], 'cover_image_prompt']))
    properties["subjects"]["items"]["properties"]["id"]["enum"] = [
        person["id"] for person in screenplay["characters"]]
    visual = properties["subjects"]["items"]["properties"]["visual_spec"]
    visual["properties"]["voice_gender"] = {
        "type": "string", "enum": ["male", "female", "androgynous", "unspecified", "not_applicable"],
        "description": (
            "共用声音选角。人类默认与gender相同，用户明确指定的配音设定优先；"
            "原创角色未指定时选male或female，不默认中性。非人类可有明确男声或女声，"
            "不因外貌gender=not_applicable就选中性。真实或参考身份未知时不猜，无声群体为not_applicable。"
        ),
    }
    visual["properties"]["image_description_zh"] = {
        "type": "string", "minLength": 1, "maxLength": 180,
        "description": (
            "直接用于角色参考图的一两句自然中文，统一表达已知年龄和性别、脸型、发型、体型、"
            "稳定特征及基准服装，与本次选角字段一致；原创人物补齐未定选角，真实或参考身份的未知信息不猜。"
            "不抄英文枚举或字段标签，不写画风、道具、剧情动作、地点灯光、其他角色或排版。"
            "仅在设定确有特效时描述，不复述默认的不透明、无特效。"
        ),
    }
    visual["required"] = list(visual["properties"])
    # Mirror the downstream casting contract without natural-language guesses.
    visual['anyOf'] = [
        {'properties': {'form': {'enum': ['human']},
                        'casting_origin': {'enum': ['original_fictional']},
                        'gender': {'enum': ['male', 'female', 'androgynous']}}},
        {'properties': {'form': {'enum': ['animal', 'physical_nonhuman', 'ensemble']}}},
        {'properties': {'casting_origin': {'enum': ['user_provided', 'real_person', 'reference_image']}}},
    ]
    properties["art_style"]["properties"]["base_style"]["description"] = (
        "统一媒介与画法：用简短文字说明轮廓线、明暗着色和纹理，不含地点、时刻或环境光；人物与道具的白底参考图直接使用此字段。"
    )
    properties["art_style"]["properties"]["visual_description"]["description"] = ASSET_STYLE_PLANNING
    properties["scene_bindings"] = {
        "type": "array", "minItems": len(scopes), "maxItems": len(scopes),
        "items": {"type": "object", "properties": {
            "scope_id": {"type": "string", "enum": [scope["scope_id"] for scope in scopes]},
            "scene_id": {"type": "string", "minLength": 1},
        }, "required": ["scope_id", "scene_id"], "additionalProperties": False},
    }
    schema["required"] = list(properties)
    return schema


def registry_prompt(request: str, screenplay: dict[str, Any], *, include_boards: bool = True,
                    series_context: dict[str, Any] | None = None) -> str:
    board_rules = (PROP_REFERENCE_PLANNING + '\n' + SCENE_REFERENCE_PLANNING if include_boards else
        '参考板的摆放状态和各视角稍后独立设计，本次不输出。')
    requirements = indexed_user_requirements(screenplay.get('request_contract'))
    provenance = (f'用户原有要求ID：{compact(requirements)}。scenes.user_requirement_ids只引用直接约束该空景的条目，不给新增细节冒认来源。\n'
                  if requirements is not None else '')
    if series_context:
        provenance += ('本集属于已有剧集。沿用的角色、道具和地点使用下列既有外观、年龄、声音和空间布局，不重新选角或重设计；'
                       '本集确有变化的才另行设计。登记本集ID，后续会绑定对应素材。\n'
                       + compact({"shared_assets": series_context.get("assets", []),
                                  "shared_art_style": series_context.get("art_style", {})}) + '\n')
    language = (
        "名称、用途、外貌、场景、画风、封面标题、钩子和绘图指令用自然英语。保留原名和指定字样，道具用途和外观各一句。"
        "narration_en 写原声英语，narration 写对应中文。_zh 字段按 schema。\n"
        if screenplay.get("voiceover_language") == "en"
        else "用户可见的描述用自然中文，保留原名和指定字样。\n"
    )
    return f"""{provenance}{language}按定稿剧本登记共用资产，按 schema 输出 JSON。只补人物外貌和基础音色、道具、可复用空景、统一画风、片头文案和 scene_bindings。不写逐镜站位或状态，不改剧本。
并排比较同剧易混资产，在主要取景中能分清人、地点和物件。尊重用户参考和剧情刻意的相似。
人物 ID、姓名、关系和出场形态以剧本为准，不增员。外貌和声音共用同一年龄、性别选角，服从用户设定及参考；声音性别另登记voice_gender，人类默认与gender一致。原创人类角色未定性别时选定male或female，未定年龄时选明确年龄段；未指定不等于中性。用户明确要求中性时保留，现实或参考身份的未知信息不猜。不同人物用脸部特征、发型或体型轮廓区分，服装色块辅助；同一身份的不同年龄或形态保留共同特征。wardrobe只写首次出场基准服装；visual_treatment_en简述透明度和明确效果，不凭“回忆”等标签猜特效。
visual_spec.image_description_zh只记180字以内的选角外观，不附其他角色的小传。人物的image_prompt与id、visual_spec、voice同级，不放进visual_spec；它是直接发给绘图模型的完整指令，整合当前角色外观、共享画风和参考板布局，不再由代码扩写；不重复堆规则。人物参考图用于身份绑定，不等于成片入镜；仅以声音出场也需完整选角与人物参考图，不输出空白图。剧本要操作的衣着结构写入wardrobe，未单列道具不等于省略该细节。
道具按visible_prop_names中的原名登记，同物一个ID，不因状态或持有人变化另建；不把仅对白提到的库存补入镜头。同类道具在常用出镜面上以外形、主色、材质或标记区分，写入appearance；变化状态留给shot，不改剧情。
{SHARED_PROP_CONTENT_PLANNING}
{ASSET_STYLE_PLANNING}
{SCENE_SPACE_PLANNING}
不同地点在description或layout写可入镜的空间轮廓、地标或材质。同一连续空间保持同一scene_id；independent_prop_ids列另行出图的剧情道具。
{board_rules}
scene_bindings按只读范围顺序各选一个scene_id，该场景须覆盖范围内的空间；不同范围可复用同一场景。逐shot关联由程序展开，不输出shot_scenes。intro标题20字以内，hook引出冲突，narration不念标题、不剧透；cover_support_action仅在标题确需第二个既有事实时填写。各描述简短，不互相复述。
只读场景范围：{compact(registry_scene_scopes(screenplay))}
用户要求：{request.strip()}
只读剧本：
{asset_compiler_brief(screenplay, include_binding_instructions=False)}"""


def validate_external_reference_fields(data: dict[str, Any]) -> None:
    """Reject asset IDs in file-path fields in the stage that produced them."""
    owners = [data, *(row for key in ('subjects', 'props', 'scenes', 'shots')
                      for row in data.get(key, []))]
    ids = {row['id'] for row in owners if row.get('id')}
    for owner in owners:
        for value in owner.get('reference_images', []):
            if value in ids:
                raise ValueError(f"{owner.get('id', 'plan')}.reference_images: {value!r}是资产ID，不是图片路径；"
                                 "该字段只填用户给出的图片文件路径，无则[]；资产关联使用subjects、props、scene_id。")


def normalize_shot_batch_fields(
    result: dict[str, Any], schema: dict[str, Any], *, screenplay_owns_tail: bool,
) -> dict[str, Any]:
    """Restore a field with a unique schema location within the same shot."""
    rows = result.get("shots")
    if not isinstance(rows, list):
        return result
    shot_fields = schema["properties"]["shots"]["items"]["properties"]
    frame_fields = shot_fields["opening_frame"]["properties"]
    composition_fields = frame_fields["composition"]["properties"]
    for row in rows:
        if not isinstance(row, dict):
            continue
        if screenplay_owns_tail:
            row.pop("continue_previous_clip_tail", None)
        opening = row.get("opening_frame")
        if not isinstance(opening, dict):
            continue
        if screenplay_owns_tail:
            opening.pop("continue_previous_clip_tail", None)
        levels = [(row, shot_fields), (opening, frame_fields)]
        composition = opening.get("composition")
        if isinstance(composition, dict):
            levels.append((composition, composition_fields))

        owners: dict[str, dict[str, Any] | None] = {}
        for obj, fields in levels:
            for field in fields:
                owners[field] = None if field in owners else obj
        for obj, fields in levels:
            for field in tuple(obj):
                owner = owners.get(field)
                if field not in fields and owner is not None:
                    value = obj.pop(field)
                    if owner.setdefault(field, value) != value:
                        raise ValueError(f"{row.get('id')}: {field} 的两个位置给出了不同结果，请按schema仅保留一处。")
    return result


def validate_registry(data: dict[str, Any], screenplay: dict[str, Any], schema: dict[str, Any]) -> None:
    validate_json_fields(data, schema)
    validate_external_reference_fields(data)
    data = expand_registry_scene_bindings(data, screenplay)
    asset_ids: set[str] = set()
    for field in ("subjects", "props", "scenes"):
        for item in data[field]:
            identity = item["id"]
            if not identity.strip() or identity != identity.strip() or identity in asset_ids:
                raise ValueError(f"registry.{field}: empty, untrimmed or duplicate asset ID {identity!r}")
            asset_ids.add(identity)
    people = {person["id"]: person for person in screenplay["characters"]}
    if {person["id"] for person in data["subjects"]} != set(people):
        raise ValueError("registry.subjects must register exactly the screenplay characters")
    scenes = {scene["id"]: scene for scene in data["scenes"]}
    props = {prop["id"] for prop in data["props"]}
    for shot in screenplay['shots']:
        authored_prop_bindings(shot, data)
    if not scenes:
        raise ValueError("registry.scenes must not be empty")
    for scene in scenes.values():
        if any(prop not in props for prop in scene["independent_prop_ids"]):
            raise ValueError(f"registry scene {scene['id']}: independent_prop_ids must use registered props")
    assignments = data["shot_scenes"]
    if [item["shot_id"] for item in assignments] != [shot["id"] for shot in screenplay["shots"]]:
        raise ValueError("registry.shot_scenes must cover every screenplay shot once, in source order")
    by_shot = {item["shot_id"]: item["scene_id"] for item in assignments}
    if any(scene not in scenes for scene in by_shot.values()):
        raise ValueError("registry.shot_scenes references an unregistered scene")
    # Run the existing casting, scene-reuse and cover contracts now, while
    # only this registration call needs retrying. Shot production is not yet run.
    plan_data = {key: copy.deepcopy(value) for key, value in data.items() if key != "shot_scenes"}
    for subject in plan_data["subjects"]:
        subject.update({key: people[subject["id"]][key] for key in ("name", "role")})
    plan_data.update(title=screenplay["title"], summary=screenplay["summary"], shots=[
        {"id": shot["id"], "scene_id": by_shot[shot["id"]], "subjects": shot["visible_character_ids"],
         "description": shot["action"], "props": [], "dialogues": copy.deepcopy(shot.get("dialogues", []))}
        for shot in screenplay["shots"]])
    plan = StoryPlan.from_dict(plan_data)
    plan.validate()
    validate_subject_casting_fields(plan)
    validate_reusable_scene_graph(plan)
    validate_cover_title_contract(plan)


def authored_prop_bindings(shot: dict[str, Any], registry: dict[str, Any]) -> dict[str, list[str]] | None:
    """Bind exact authored names to IDs, never infer visibility from prose."""
    if 'visible_prop_names' not in shot:
        return None  # Read old scripts without inventing a new visible scope.
    names = shot['visible_prop_names']
    opening = (shot.get('start_state') or {}).get('prop_names', [])
    if (not isinstance(names, list) or not isinstance(opening, list)
            or any(not isinstance(name, str) or not name.strip() for name in [*names, *opening])
            or len(set(names)) != len(names) or not set(opening) <= set(names)):
        raise ValueError(f"{shot['id']}: invalid authored visible prop scope")
    by_name: dict[str, list[str]] = {}
    for prop in registry['props']:
        by_name.setdefault(prop['name'], []).append(prop['id'])
    invalid = [name for name in names if len(by_name.get(name, [])) != 1]
    if invalid:
        raise ValueError(f"{shot['id']}: registry must preserve each authored prop name exactly once: {invalid!r}")
    return {'props': [by_name[name][0] for name in names],
            'opening_prop_ids': [by_name[name][0] for name in opening]}


def validate_authored_prop_scopes(batch: list[dict[str, Any]], rows: list[dict[str, Any]],
                                  registry: dict[str, Any]) -> None:
    """The wire schema bounds arrays; local validation checks full identity sets."""
    for source, row in zip(batch, rows):
        expected = authored_prop_bindings(source, registry)
        if expected is None:
            continue
        for key, actual in (('props', row.get('props')),
                            ('opening_prop_ids', (row.get('opening_frame') or {}).get('prop_ids'))):
            if (not isinstance(actual, list) or len(actual) != len(expected[key])
                    or any(not isinstance(identity, str) for identity in actual)
                    or set(actual) != set(expected[key])):
                raise ValueError(f"{source['id']}: {key} must preserve authored IDs exactly once: {expected[key]!r}")


def shot_batches(screenplay: dict[str, Any], registry: dict[str, Any], size: int) -> list[list[dict[str, Any]]]:
    scenes = {row["shot_id"]: row["scene_id"] for row in registry["shot_scenes"]}
    starts = {group["shot_ids"][0] for group in screenplay.get("_scene_groups", []) if group.get("shot_ids")}
    batches: list[list[dict[str, Any]]] = []
    for shot in screenplay["shots"]:
        if (not batches or len(batches[-1]) >= max(1, size) or shot["id"] in starts
                or scenes[batches[-1][-1]["id"]] != scenes[shot["id"]]):
            batches.append([])
        batches[-1].append(shot)
    return batches


def shot_batch_chains(
    screenplay: dict[str, Any], registry: dict[str, Any],
    batches: list[list[dict[str, Any]]],
) -> list[list[tuple[int, list[dict[str, Any]]]]]:
    """Keep stateful batches together; separate explicit scene-reset boundaries.

    These are the same boundaries used by actor-position and production-state
    hydration. Returning to a location in a new authored scene is a new chain,
    not a dependency on every earlier visit to that location.
    """
    scenes = {row['shot_id']: row['scene_id'] for row in registry['shot_scenes']}
    starts = {group['shot_ids'][0] for group in screenplay.get('_scene_groups', [])
              if group.get('shot_ids')}
    chains: list[list[tuple[int, list[dict[str, Any]]]]] = []
    previous_scene = None
    for index, batch in enumerate(batches, 1):
        scene_id = scenes[batch[0]['id']]
        if not chains or batch[0]['id'] in starts or scene_id != previous_scene:
            chains.append([])
        chains[-1].append((index, batch))
        previous_scene = scene_id
    return chains


def prefix_screenplay(screenplay: dict[str, Any], count: int) -> dict[str, Any]:
    result = {**screenplay, "shots": screenplay["shots"][:count]}
    wanted = {shot["id"] for shot in result["shots"]}
    result["_scene_groups"] = [{**group, "shot_ids": [identity for identity in group["shot_ids"] if identity in wanted]}
        for group in screenplay.get("_scene_groups", []) if wanted.intersection(group["shot_ids"])]
    return result


def carry_state(screenplay: dict[str, Any], patches: list[dict[str, Any]]) -> dict[str, Any]:
    """Fold already-validated patches, including actors temporarily off frame."""
    result: dict[str, Any] = {"scene_id": None, "positions": {}, "facts": {}}
    starts = {group["shot_ids"][0] for group in screenplay.get("_scene_groups", []) if group.get("shot_ids")}
    for patch, source in zip(patches, screenplay["shots"]):
        if patch["scene_id"] != result["scene_id"] or source["id"] in starts:
            result = {"scene_id": patch["scene_id"], "positions": {}, "facts": {}}
        for key in ("initial_positions", "moves"):
            result["positions"].update({row["subject_id"]: row["station_id"] for row in patch.get(key, [])})
        result["facts"].update(dict(patch.get("initial_state", [])))
        for identity, value in patch.get("state_updates", []):
            if value.strip():
                result["facts"][identity] = value.strip()
            else:
                result["facts"].pop(identity, None)
        result["previous_shot"] = {key: copy.deepcopy(source[key]) for key in
                                    ("id", "action", "end_state", "visible_character_ids") if key in source}
        composition = (patch.get('opening_frame') or {}).get('composition') or {}
        framing = composition.get('framing')
        if framing:
            result['previous_shot']['framing'] = framing
        if 'camera_setup' in composition:
            result['previous_shot']['camera_setup'] = copy.deepcopy(composition['camera_setup'])
        if framing and 'view_reference' not in result:
            result['view_reference'] = {'shot_id': patch['id'], 'framing': framing}
        if framing and not (patch.get('storyboard_derivation') or {}).get('source_shot_id'):
            start = source.get('start_state') or patch.get('opening_frame') or {}
            view = {'shot_id': patch['id'], 'framing': framing,
                    'start_description': start.get('description', ''),
                    'subject_ids': list(start.get('subject_ids') or []),
                    'prop_ids': list((patch.get('opening_frame') or {}).get('prop_ids') or []),
                    'opening_states': dict(patch.get('initial_state') or [])}
            views = result.get('storyboard_sources') or []
            # Retain independent bases, never a derived child's drifting view.
            # Action continuity still uses previous_shot and the current facts.
            result['storyboard_sources'] = [views[0], view] if views else [view]
    return result


def validate_storyboard_derivation_bases(
    rows: list[dict[str, Any]], carried: dict[str, Any], *, use_independent_frame: bool = False,
) -> list[str]:
    """Validate image-edit routes and optionally keep their standalone frames."""
    bases = {view['shot_id'] for view in carried.get('storyboard_sources') or []}
    independent = {row['id'] for row in rows
                   if not any((row.get('storyboard_derivation') or {}).get(field)
                              for field in ('source_shot_id', 'edit_prompt'))}
    derived: dict[str, str] = {}
    warnings = []
    for row in rows:
        identity = row['id']
        route = row.get('storyboard_derivation') or {}
        source, edit = route.get('source_shot_id', ''), route.get('edit_prompt', '')
        if not source.strip() and not edit.strip():
            bases.add(identity)
            continue
        if bool(source.strip()) != bool(edit.strip()):
            issue = f'{identity}: storyboard_derivation 的基准ID与编辑指令须同时填写或同时留空。'
        else:
            available = bases | independent if route.get('mode') == 'layout' else bases
            if source in derived:
                issue = f'{identity} 的基准 {source} 已从 {derived[source]} 派生，须直接引用独立基准。'
            elif source not in available:
                issue = f'{identity}: storyboard_derivation 基准 {source} 必须是同场的独立镜头，只有layout可选本批后镜。'
            else:
                derived[identity] = source
                continue
        if not use_independent_frame:
            raise ValueError(issue)
        # The original edit instruction was written relative to a particular
        # image. Keep the planned frame and discard the unusable edit route.
        row.pop('storyboard_derivation', None)
        warnings.append(issue)
    return warnings


def validate_shot_camera_changes(
    rows: list[dict[str, Any]], batch: list[dict[str, Any]], carried: dict[str, Any],
    *, scene_starts: set[str] | None = None,
) -> None:
    previous = carried.get('previous_shot') or {}
    scene_id = carried.get('scene_id')
    scene_starts = scene_starts or set()
    for row, shot in zip(rows, batch):
        current_scene = row.get('scene_id')
        if row['id'] in scene_starts or (scene_id and current_scene and current_scene != scene_id):
            previous = {}
        opening = row.get('opening_frame') or row['visual_directive']['opening_frame']
        composition = opening['composition']
        setup = composition.get('camera_setup')
        previous_setup = previous.get('camera_setup') or {}
        previous_framing = (previous.get('framing') or '').strip()
        if previous_framing:
            identical = composition['framing'].strip() == previous_framing
            same_take = shot.get('continues_previous_take') is True
            same_view = (setup is not None and setup['same_viewpoint_as_previous']
                         and setup['shot_size'] == previous_setup.get('shot_size'))
            if same_take and setup is not None and (
                not identical or not setup['same_viewpoint_as_previous'] or (previous_setup and not same_view)
            ):
                issue = '指定同机位续接，需沿用前镜的机位、景别和取景原文。'
            elif not same_take and (identical or same_view):
                issue = '独立切镜的取景与前镜相同。请选择明显不同的角度或景别，接住原站位和动作结果。'
            else:
                issue = ''
            if issue:
                raise ProductionBindingError(
                    f"{row['id']} {issue}", shot_id=row['id'], fields=('opening_frame.composition',),
                    context={'local_context': {
                        'shot_id': row['id'],
                        'action': shot.get('action', ''),
                        'opening_frame': copy.deepcopy(opening),
                        'previous_shot': previous,
                        'continue_same_take': same_take,
                        'required_support_subject_ids': composition.get('support_subject_ids', []),
                    }},
                )
        previous = {'framing': composition['framing'], 'camera_setup': setup}
        scene_id = current_scene


def storyboard_derivation_sources(
    screenplay: dict[str, Any], batch: list[dict[str, Any]],
    registry: dict[str, Any], carried: dict[str, Any],
) -> dict[str, list[str]]:
    """Offer prior views in the current scene scope; the LLM decides camera compatibility."""
    scenes = {row['shot_id']: row['scene_id'] for row in registry['shot_scenes']}
    starts = {group['shot_ids'][0] for group in screenplay.get('_scene_groups', [])
              if group.get('shot_ids')}
    order = {shot['id']: index for index, shot in enumerate(screenplay['shots'])}
    first = order[batch[0]['id']] if batch else 0
    available = list(dict.fromkeys(view['shot_id'] for view in carried.get('storyboard_sources') or []
                                  if view.get('shot_id') in order and order[view['shot_id']] < first))
    active = carried.get('scene_id')
    result = {}
    for shot in batch:
        scene = scenes[shot['id']]
        if scene != active or shot['id'] in starts:
            available = []
        result[shot['id']] = [identity for identity in available if scenes.get(identity) == scene]
        available = [*result[shot['id']], shot['id']]
        active = scene
    return result


def actor_position_requests(screenplay: dict[str, Any], batch: list[dict[str, Any]],
                            registry: dict[str, Any], carried: dict[str, Any]) -> dict[str, dict[str, list[str]]]:
    """Decide missing position slots from authored IDs, not position wording."""
    by_shot = {row["shot_id"]: row["scene_id"] for row in registry["shot_scenes"]}
    starts = {group["shot_ids"][0] for group in screenplay.get("_scene_groups", []) if group.get("shot_ids")}
    active = carried.get("scene_id")
    known = set(carried.get("positions", {}))
    previous_cast = ending_subject_ids(carried.get('previous_shot') or {})
    result = {}
    for shot in batch:
        if by_shot[shot["id"]] != active or shot["id"] in starts:
            known = set()
            previous_cast = set()
            active = by_shot[shot["id"]]
        visible = shot["visible_character_ids"]
        opening = shot["start_state"]["subject_ids"] if isinstance(shot.get("start_state"), dict) else visible
        result[shot["id"]] = {
            "initial_position_subject_ids": [actor for actor in opening if actor not in known or actor not in previous_cast],
            "opening_handoff_subject_ids": [actor for actor in opening if actor in known and actor in previous_cast],
            "new_later_subject_ids": [actor for actor in visible if actor not in known and actor not in opening],
        }
        known.update(visible)
        previous_cast = ending_subject_ids(shot)
    return result


def expand_actor_position_slots(screenplay: dict[str, Any], batch: list[dict[str, Any]],
                                registry: dict[str, Any], carried: dict[str, Any],
                                patches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach the fixed requested IDs to local position text without inference."""
    requests = actor_position_requests(screenplay, batch, registry, carried)
    result = copy.deepcopy(patches)
    for row in result:
        requested = requests[row["id"]]
        actors = requested["initial_position_subject_ids"]
        values = row["initial_positions"]
        if len(values) != len(actors):
            raise ValueError(f"{row['id']}: initial_positions needs {len(actors)} position texts for {actors!r}")
        seen: set[str] = set()
        for handoff in row["opening_handoffs"]:
            actor = handoff.get("subject_id") if isinstance(handoff, dict) else None
            if isinstance(actor, str) and actor in actors:
                raise ValueError(f"{row['id']}: opening_handoffs duplicates initial_positions for {actor!r}; "
                                 "newly initialized actors must only use initial_positions")
            if not isinstance(actor, str) or actor not in requested["opening_handoff_subject_ids"]:
                raise ValueError(f"{row['id']}: opening_handoffs requires an inherited opening actor; "
                                 f"allowed={requested['opening_handoff_subject_ids']!r}, got={actor!r}")
            if actor in seen:
                raise ValueError(f"{row['id']}: duplicate opening_handoffs actor {actor!r}")
            seen.add(actor)
        row["initial_positions"] = [{"subject_id": actor, "position": value} for actor, value in zip(actors, values)]
        row["initial_positions"].extend(row.pop("opening_handoffs"))
    return result


def shot_batch_schema(request: str, screenplay: dict[str, Any], batch: list[dict[str, Any]],
                      registry: dict[str, Any], carried: dict[str, Any] | None = None) -> dict[str, Any]:
    ids = [shot["id"] for shot in batch]
    english = screenplay.get("voiceover_language") == "en"
    position_limit = 230 if english else 160
    authored = all(isinstance(shot.get("start_state"), dict) and isinstance(shot.get("end_state"), dict)
                   for shot in screenplay["shots"])
    full = json.loads(compact(production_asset_patch_json_schema(request, ids, authored_boundaries=authored)))
    shots = full["properties"]["shots"]
    row = shots["items"]
    row["properties"].pop("scene_id")
    row["required"] = list(dict.fromkeys([*row["required"], "props"]))
    row['properties']['storyboard_derivation'] = {
        'type': 'object', 'properties': {
            'mode': {'type': 'string', 'enum': ['edit', 'layout']},
            'source_shot_id': {'type': 'string'},
            'edit_prompt': {'type': 'string', 'maxLength': 260},
        }, 'required': ['source_shot_id', 'edit_prompt'], 'additionalProperties': False,
        'description': 'edit沿用同机位；layout从同场主分镜派生取景，沿用未移动者的站位。无基准时ID和编辑指令留空。',
    }
    prop_ids = [prop["id"] for prop in registry["props"]]
    def bind_props(array: dict[str, Any]) -> None:
        if prop_ids:
            array["items"]["enum"] = prop_ids
        else:
            array["maxItems"] = 0
    bind_props(row["properties"]["props"])
    opening = row["properties"]["opening_frame"]["properties"]
    if not screenplay.get('_require_camera_change'):
        opening["continue_previous_clip_tail"] = {
            "type": "boolean",
            "description": "旧剧本无续接标记时，同场同机位且确能接前镜尾帧才填true。",
        }
    opening["prop_ids"]["description"] = "首帧实际可见的道具ID，有authored_props时按其绑定。"
    opening['image_prompt'] = image_prompt_schema(
        ('' if english else '目标不超过320字。') + '画单幅视频首帧，按framing写实际可见的起态及必要接触。'
        '按站位和操作面选机位，写朝向与遮挡。构图用画面左/右，肢体用人物自身左/右。'
        '继承站位写明地标，保留操作面和内外侧。字样写出原文和所属物件，用当前语种描述visual_treatment_en规定的质感。'
        '身份和空间参照附图，取走的物件原处不留副本。不画字幕或设定板。',
        limit=450, english=english)
    row['properties']['opening_frame']['required'] = list(dict.fromkeys([
        *row['properties']['opening_frame']['required'], 'image_prompt']))
    bind_props(opening["prop_ids"])
    composition = opening['composition']
    composition['properties'].pop('must_show', None)
    composition['required'] = [key for key in composition['required'] if key != 'must_show']
    if screenplay.get('_require_camera_change'):
        composition['properties']['camera_setup'] = {
            'type': 'object',
            'properties': {
                'same_viewpoint_as_previous': {
                    'type': 'boolean',
                    'description': '与同场前镜的相机位置和朝向基本相同则为true。换描述或微调取景不算新机位。本场首镜填false。',
                },
                'shot_size': {
                    'type': 'string', 'enum': list(SHOT_SIZES),
                    'description': '本镜实际景别：wide远景或全景，medium中景，close近景，detail细节特写。',
                },
            },
            'required': ['same_viewpoint_as_previous', 'shot_size'],
            'additionalProperties': False,
        }
        composition['required'].append('camera_setup')
    if english:
        composition["properties"]["focus"].update(
            maxLength=110,
            description="One static visual focus under 15 words.",
        )
        composition["properties"]["framing"].update(
            maxLength=210,
            description="In one brief sentence, place the camera near a landmark and state its direction and visible area.",
        )
    else:
        composition["properties"]["framing"]["description"] = (
            "用20–50字说明相机靠近哪个固定地标、朝哪个地标拍及可见范围；不复述人物起态或画风，不超过80字。"
        )
    bind_props(opening["composition"]["properties"]["support_prop_ids"])
    people = list(dict.fromkeys(identity for shot in batch for identity in shot["visible_character_ids"]))
    for key in ("initial_positions", "moves"):
        fields = row["properties"][key]["items"]["properties"]
        fields.pop("station_id")
        fields["position"] = {
            "type": "string", "minLength": 1, "maxLength": position_limit,
            "description": "用固定地标和人物相对关系写位置，不写机位、姿态或预设编号。",
        }
        row["properties"][key]["items"]["required"] = ["subject_id", "position"]
        if people:
            fields["subject_id"]["enum"] = people
        else:
            row["properties"][key]["maxItems"] = 0
    handoffs = copy.deepcopy(row["properties"]["initial_positions"])
    handoffs["description"] = "只写opening_handoff_subject_ids中起态明确改变者，说明前镜结尾和本镜开头的依据。其余继承原位。"
    handoffs["items"]["required"] = ["subject_id", "position", "handoff"]
    row["properties"]["opening_handoffs"] = handoffs
    row["properties"]["initial_positions"] = {
        "type": "array", "items": {"type": "string", "minLength": 1, "maxLength": position_limit},
        "description": "按initial_position_subject_ids顺序写开场的地标和相对位置。只写位置，空名单返回[]。",
    }
    row["properties"]["initial_state"]["items"]["items"]["minLength"] = 1
    row["properties"]["initial_state"]["description"] = (
        INITIAL_STATE_INSTRUCTION
    )
    row["properties"]["state_updates"]["description"] = STATE_UPDATES_INSTRUCTION
    row["required"].append("opening_handoffs")
    row["properties"]["id"]["enum"] = ids
    # Keep common fields shared; specialize only the two mutually exclusive
    # position fields per authored shot, including batches starting mid-scene.
    requests = actor_position_requests(screenplay, batch, registry, carried or {})
    derivation_sources = storyboard_derivation_sources(screenplay, batch, registry, carried or {})
    authored = {shot['id']: authored_prop_bindings(shot, registry) for shot in batch}
    opening_subjects = {shot['id']: (shot.get('start_state') or {}).get('subject_ids', [])
                        for shot in batch}
    row["anyOf"] = []
    for identity in ids:
        requested = requests[identity]
        count = len(requested["initial_position_subject_ids"])
        eligible = requested["opening_handoff_subject_ids"]
        changes: dict[str, Any] = {"maxItems": len(eligible)}
        if eligible:
            changes["items"] = {"properties": {"subject_id": {"enum": eligible}}}
        fields = {
                "id": {"enum": [identity]},
                "initial_positions": {"minItems": count, "maxItems": count},
                "opening_handoffs": changes,
                'storyboard_derivation': {'properties': {'source_shot_id': {'enum': [
                    '', *dict.fromkeys([*derivation_sources[identity], *(key for key in ids if key != identity)])
                ]}}},
        }
        if authored[identity] is not None:
            def array_scope(values: list[str]) -> dict[str, Any]:
                scope: dict[str, Any] = {'minItems': len(values), 'maxItems': len(values)}
                if values:
                    scope['items'] = {'enum': values}
                return scope
            fields['props'] = array_scope(authored[identity]['props'])
            fields['opening_frame'] = {'properties': {
                'prop_ids': array_scope(authored[identity]['opening_prop_ids'])}}
            fields['initial_state'] = {'minItems': len(authored[identity]['opening_prop_ids'])
                                      + len(opening_subjects[identity])}
        row['anyOf'].append({'properties': fields})
    return {"type": "object", "properties": {"shots": shots}, "required": ["shots"], "additionalProperties": False}


def shot_batch_prompt(screenplay: dict[str, Any], batch: list[dict[str, Any]], registry: dict[str, Any],
                      carried: dict[str, Any], *, reference_budget: int | None, video_budget: int | None) -> str:
    ids = {shot["id"] for shot in batch}
    assignments = [row for row in registry["shot_scenes"] if row["shot_id"] in ids]
    scene = next(row for row in registry["scenes"] if row["id"] == assignments[0]["scene_id"])
    starts = [group["shot_ids"][0] for group in screenplay.get("_scene_groups", [])
              if group.get("shot_ids") and group["shot_ids"][0] in ids]
    people = {identity for shot in batch for identity in shot["visible_character_ids"]}
    same_scene = (carried.get('scene_id') == scene['id']
                  and batch[0]['id'] not in starts)
    surrounding = set(carried.get('positions') or {}) - people if same_scene else set()
    prop_scopes = [authored_prop_bindings(shot, registry) for shot in batch]
    physical_prop_ids = ({prop['id'] for prop in registry['props']} if any(scope is None for scope in prop_scopes)
                         else {identity for scope in prop_scopes for identity in scope['props']})
    subject_visuals = {item['id']: item['visual_spec'] for item in registry['subjects'] if item['id'] in people}
    global_context = {
        "visual_style": registry['art_style'],
        "subjects": [{"id": person["id"], "name": person["name"], "role": person["role"],
                      "wardrobe": subject_visuals[person['id']]['wardrobe'],
                      **{key: copy.deepcopy(subject_visuals[person['id']][key])
                         for key in ('visual_treatment_en',) if subject_visuals[person['id']].get(key)},
                      **({'manifestation': person['manifestation']} if person.get('manifestation') else {})}
                     for person in screenplay["characters"] if person["id"] in people],
        "props": [{**{key: prop[key] for key in ("id", "name", "role")},
                   **({'appearance': prop['appearance']} if prop['id'] in physical_prop_ids and prop.get('appearance') else {})}
                  for prop in registry["props"]],
        "scene": {key: scene[key] for key in ("id", "name", "description", "layout", "atmosphere") if key in scene},
    }
    # Name already-established actors outside this batch's frame without
    # copying their portraits/biographies or increasing image references.
    if surrounding:
        global_context['subjects'].extend({key: person[key] for key in ('id', 'name')}
            for person in screenplay['characters'] if person['id'] in surrounding)
    local = [{key: copy.deepcopy(shot[key]) for key in
              ("id", "action", "visible_character_ids", "start_state", "end_state",
               "dialogues", "continues_previous_take") if key in shot}
             for shot in batch]
    requests = actor_position_requests(screenplay, batch, registry, carried)
    derivation_sources = storyboard_derivation_sources(screenplay, batch, registry, carried)
    for row in local:
        row.update(requests[row["id"]])
        row['derivation_source_shot_ids'] = derivation_sources[row['id']]
        bound = authored_prop_bindings(next(shot for shot in batch if shot['id'] == row['id']), registry)
        if bound is not None:
            row['authored_props'] = bound
    position_context = carried
    if not same_scene:
        # Prior story facts remain context, but a new scope cannot inherit its
        # predecessor's actor locations or request a cross-shot handoff.
        position_context = {**carried, "positions": {}}
        position_context.pop('view_reference', None)
        position_context.pop('storyboard_sources', None)
    limits = []
    if reference_budget is not None:
        limits.append(f"首帧资产参考最多{reference_budget}张，场景、每位人物、每件独立道具各一张。")
    if video_budget is not None:
        limits.append(f"视频额外参考最多{video_budget}张，整镜每人一张身份图，首帧外必要道具各一张。")
    authored = all("start_state" in shot and "end_state" in shot for shot in batch)
    boundary_rule = (
        "首帧人物和描述由程序按start_state绑定，按给定顺序填写subject_visibility。"
        if authored else "按实际首帧分清已入画和稍后入画的人物，并逐人写可见范围。"
    )
    camera_rule = "continues_previous_take为true时逐字沿用前镜framing，承接其动作结果。"
    if screenplay.get('_require_camera_change'):
        camera_rule += ("按实际取景填写opening_frame.composition.camera_setup，跨批对照carried_state.previous_shot。"
                        "独立切镜从首帧采用明显的新角度或景别，人物位置、持物和动作结果接前镜。")
    else:
        camera_rule += "旧剧本无此标记时，同机位且确能从前镜尾帧起步的填opening_frame.continue_previous_clip_tail=true。"
    english = screenplay.get("voiceover_language") == "en"
    language = (
        "取景、构图、站位、状态描述及首次与派生绘图指令用自然英语。\n"
        if english else ""
    )
    return f"""{language}按schema返回JSON。shots输出{len(batch)}个独立对象，每镜一项，ID和顺序按local_context.shots。剧情、台词和资产表只读。
首帧画动作开始前的状态。{boundary_rule}取景避开仍在场但画外的人物，遮挡限于实际被挡部位。新地点首镜交代辨识地标。用户指定机位优先，换机位保留轴线与地标站位。
{camera_rule}
按framing写opening_frame.image_prompt。沿用appearance的外形、role的画面内容及已知起态，保留可见的剧情字样，不提前画后续人物、动作和结果。
storyboard_derivation与opening_frame同级。edit沿用机位、入画人物和起态兼容的前序独立分镜。换机位、景别或入画人物可用layout，选地标与共同人物站位清楚的独立分镜，可用本批后镜。edit_prompt只用同语种写取景与状态的变化。
道具按authored_props绑定；没有绑定时按实际入画或操作填写。{' '.join(limits)}取景保留必要人物、动作和物件。
已知站位沿用。initial_positions与opening_handoffs的名单互斥。moves只写真实发生的位移和稍后入画者的落点。
{compact({'global_context': global_context, 'local_context': {'new_scene_starts': starts, 'carried_state': describe_carried_positions(registry['scenes'], position_context), 'shots': local}})}"""
