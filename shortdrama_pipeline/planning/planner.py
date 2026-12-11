from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from shortdrama_pipeline.planning.llm_context import asset_compiler_brief, DEFAULT_SPEAKING_CAST_GUIDANCE

from shortdrama_pipeline.core.models import StoryPlan, dialogue_chinese_caption


PLANNER_SYSTEM_PROMPT = """你是短剧导演、编剧和视觉策划 agent。
你必须把一个简短用户请求扩展为可执行的短剧生产计划，并且只输出合法 JSON。
JSON 必须包含 title, summary, intro, perspective_plan, narration_voice, art_style, subjects, props, scenes, shots。request、narration_arc、narration_style 和 highlights 可以省略，后端会保留原始请求并补齐派生信息。
subjects 使用紧凑角色结构；props 只写名称、剧情作用和一段完整外观描述；scenes 只写名称、完整场景描述、空间层次和氛围。多视图生成规范由后端自动补充。
只把跨分镜复用或确实需要参考图保持一致的角色/道具提升为 subjects/props；只出现一次的临时角色和普通道具写进对应 shot 的 description、visual_directive 或 image_prompt，不要提升为 asset。
每个 prop 必须是一件能放在纯色背景上独立拍摄、边界明确的单一实体。禁止把“物体缺失/空位/痕迹/状态”和另一件物品合成一个 prop，禁止“空位与收据”“手机和付款状态”“桌面上的一组证据”这类复合资产。缺失、凹槽、污渍、亮屏、已付款等属于 scene/shot 的可见状态；若收据、照片或手机需要跨镜保持一致，分别建立各自的单一道具。
台词若明确建立一个可检验条件（截止时间或必须完成的动作）及其未满足时的后果，末段2-4句必须说清条件已履行、后果由谁承担，或条件如何被重新谈定。与该条件不等价的另一项局部决定，不能代替它的结果闭环。
shots 中每个分镜都要引用已有 scene_id、subject id 和 prop id，并写清楚画面事件、旁白字幕、视觉指令、对白、视频动作提示和时长。
shots 中每个分镜还要给出 transition_to_next，让模型根据剧情节奏选择到下一镜的最终拼接转场。
每个分镜只推进一个可见动作或一个新信息点；复杂设定必须拆成连续多个简单镜头，让普通观众能跟上。
手机、屏幕、广播、扬声器、纯文字 UI 和无实体系统声音是道具或场景信息，不是角色。需要持续说话的 AI 必须具身化为固定外貌的虚拟人、全息助手或机器人；电话对白必须切到真实说话人本人。
默认优先把故事改成第一人称/第一视角/POV；只有用户明确要求第三人称、旁观视角、上帝视角或客观视角时，才把 perspective_plan.mode 设为 third_person。第一人称时，旁白和画面都必须服从同一个主观视角策略。
如果用户以任意自然语言或结构化格式提供本地参考图，请由你理解每张图的用途，并把原始路径逐字写入对应的 reference_images：全局画风写顶层 reference_images，角色写 subject.reference_images，道具写 prop.reference_images，场景写 scene.reference_images，特定镜头写 shot.reference_images。不要依赖固定句式，不要把路径写进旁白、标题或生图描述，不要凭空编造路径。
"""


COVER_TITLE_MAX_CHARS = 20
COVER_TITLE_CREATIVE_CONTRACT = (
    "标题和封面标题20 个可见字符以内，封面优先8-16字；优先关系越界、身份反差、"
    "时间压力/代价，尽量借前三镜2-8字原话。避免“要/想/准备/打算”，用已发生的强动作；"
    "长名词改成两拍口语，如面试桌/危台/争议款。藏最终证据、反击、胜负和结局，"
    "禁“真相曝光/结局反转”等空钩子。"
)
LITERAL_PREMISE_CONTRACT = (
    "用户给出的高概念或反常规则必须按字面成为真实核心并持续驱动选择；不得擅自改成伪造、"
    "骗局、梦、幻觉、误会或道具，也不能以“都是假的”撤销。用户明说“不要/不用/禁止”的"
    "机制、题材、代价和解法同样是硬约束，不得换同义包装绕回。用户明确写成已经发生、已经完成、"
    "不可逆或已经改变归属的事实，必须保持同样的完成性、可逆性和归属，不得为了增加希望、反转或"
    "和解而降级成暂时、待定、可撤销、可赎回或尚未生效；反之也不得把暂时、待定或可逆状态擅自"
    "升级成永久结果。人物可以争论事实的意义和下一步选择，但不能改写事实本身。若剧情后来让已"
    "转移的所有权再次转移回来，必须明确写成一笔新的取得行为和新的代价；例如已卖出只能重新买回，"
    "不能写成赎回、撤单或由原接收方无代价退还。结尾里的‘归我、留给我、我拿着’等所有权或占有句"
    "必须符合物件最终物理状态；物件已经卖出、交付、遗失或销毁且没有重新取得时，不能再把它说成仍"
    "归某人。若角色说的是责任、钱款、记忆或情感归属，必须把该抽象对象明确说出口，不能借物件名含混代替。"
)
CAST_VISUAL_ORCHESTRATION_CONTRACT = (
    "先把全剧固定角色放在一起做视觉编排，再逐人填写 subject：每个 physical human 的 appearance "
    "必须给出明确年龄段、体型轮廓、脸型、眉眼或鼻颌特征和发型轮廓；features 只写稳定可见的"
    "身份标记，不写动作习惯、情绪或抽象气质。同年龄段、同性别呈现或同类服装的主要人物，"
    "至少在脸型、五官比例、发型轮廓、体型轮廓、服装大色块五项中的三项形成明显对照，不能只靠"
    "胸花、胸牌、眼镜等可移除配饰区分。亲属可以保留家族相似感，但仍须至少有两项结构差异，"
    "确保单看脸部或背影都不会认错。用户提供的身份、真人和参考图优先，不得为了制造差异而改人；"
    "应调整其余原创角色与之错开。"
)
SCENE_REUSE_CONTRACT = (
    "scenes 只建立跨多个 shot 复用的物理地点母版，不是逐镜背景图：同一房间、码头、船只、街道或场地"
    "即使景别、人物站位、天气强度、局部区域和剧情状态变化，也必须继续复用同一个 scene_id。"
    "鼓架旁、登船板、岸桩、船首、船尾等同一连续场地内的局部区域写进 shot.description，不得各自升级为 scene。"
    "一般短剧使用 1-4 个 scene，复杂跨地点故事也尽量不超过 8 个；一次性地点只写在对应 shot，不生成资产。"
)
_GENERIC_COVER_TITLES = {
    "一个故事",
    "无题",
    "未命名",
    "未命名短剧",
    "短剧",
    "精彩短剧",
    "测试故事",
}


STORY_DIALOGUE_SKILL_PATH = (
    Path(__file__).resolve().parents[1]
    / "skills"
    / "shortdrama-dialogue-action-engine"
    / "SKILL.md"
)

STORY_DIALOGUE_RUNTIME_DRAFT_PATH = (
    STORY_DIALOGUE_SKILL_PATH.parent / "runtime-draft.md"
)


def story_dialogue_scale(shot_count: int) -> str:
    count = max(1, int(shot_count))
    if count <= 12:
        return "micro"
    if count <= 30:
        return "compact"
    if count <= 60:
        return "extended"
    return "serial"


_DIALOGUE_GENRE_ADAPTERS: tuple[
    tuple[str, tuple[str, ...]], ...
] = (
    (
        "horror",
        (
            "异常必须先以可听、可见或可触碰的细节出现，再逐步逼近人物；不能让角色一开口就替观众宣布鬼怪和规则答案。",
            "台词围绕眼前的自保动作展开：确认对方是否也看见、阻止某个动作、试探安全边界或隐瞒危险；恐惧用犹豫、改口和避而不答表现，不连续尖叫或解释设定。",
            "每次缓解都要暴露更具体的新威胁，结尾用门、声音、倒影、位置或人物身份的一次可验证变化完成惊吓，不用旁白总结可怕之处。",
        ),
    ),
    (
        "suspense",
        (
            "每次怀疑变化都必须由刚出现的可见或可说证据触发，不能靠人物突然猜中。",
            "证据先改变人物行动，再解释含义；关键答案留到足以迫使人物选边时揭开。",
            "隐瞒者的台词是在转移、试探或销毁筹码，不替作者故作玄虚。",
        ),
    ),
    (
        "fantasy",
        (
            "一次只让观众记住一条陌生规则，并立刻翻译成眼前可做的动作或会发生的后果。",
            "普通人先以自身生活经验不信、误解或试验，看到证据后才调整行动。",
            "人物后续说具体的人、物和代价，不把设定术语反复当作交易对象。",
        ),
    ),
    (
        "workplace",
        (
            "把权力落到谁能签、谁背责、谁控制期限或文件，不能靠泛泛的职位压迫。",
            "职业信息必须被人物当作催办、甩锅、留证或反制的武器，不写行业介绍。",
            "结尾明确眼前流程由谁完成及责任如何改变，同时保留关系或尊严上的代价。",
        ),
    ),
    (
        "family",
        (
            "家人争的是谁照顾、谁出钱、谁有资格决定或谁长期被偏爱；旧账只从眼前家务、医疗、住房、饭桌或钥匙的处置中被逼出。",
            "家人不互相朗读共同历史；用家庭称呼、谁一直在做的具体事和谁没来来暴露关系，不突然让外人或一张新文件替他们解决冲突。",
            "结尾把照顾、付款、房间、钥匙、座位或去留权重新分配，允许家人只完成眼前选择而没有彻底和解。",
        ),
    ),
    (
        "romance",
        (
            "人物先为眼前小事开口，旧账再从相邻的质问—回避—反击里被挤出；首轮不得用一句话同时交代人名、物件来历和关系旧账。",
            "冲突必须碰到信任、边界或谁有权替伴侣做决定；不用付钱、原谅或“为你好”直接买断对方选择权。软化必须由具体行动赚到并付出关系代价。",
            "结尾用是否坦白、等待、归还、付款、开门或离开等具体选择确认关系变化，不总结爱情。上一句已提出条件或去留要求时，接受者优先用行动回应，不再补“好／行／我等”式确认。",
        ),
    ),
    (
        "relationship",
        (
            "人物先为眼前小事开口，共同过去从相邻的质问—回避—反击里被挤出，不轮流自白。",
            "关系变化由履行承诺、选边、交还物件或承担后果赚到；不用一句“其实我一直”让冲突突然消失。",
            "结尾用去留、归还、付款、开门或是否坐下等具体选择确认关系变化，不总结爱情或亲情。",
        ),
    ),
    (
        "comedy",
        (
            "先建立一个清楚的场景笑点机制，随后重复、升级并变形；每轮用2-4个短促质问、否认、抢话或纠正完成攻防，不让一人先讲完整段说明再等另一人回答，也不堆互不相关的俏皮话。",
            "人物必须极其认真地争取现实目标；笑来自行动后果，不来自角色主动表演好笑。",
            "笑点落下后不要解释，结尾 payoff 必须改变当场控制权或让原策略反噬。",
        ),
    ),
)

_COMEDY_TONE_RULES = (
    "把一个已建立的物件、规则或人物执念当作场景游戏，至少经历三次“认真尝试—意外反噬—换新战术”；每轮用2-4个短促质问、否认、抢话或纠正完成，并提高现实代价或改变谁占上风，不能只换俏皮话。",
    "高潮让前文同一个物件、规则或原话被另一人物反过来使用，既完成眼前目标又改变控制权；笑点或反应落下就结束，不再解释笑点或总结主题。",
)

DIALOGUE_GENRE_FAMILIES = (
    "general",
    *tuple(family for family, _ in _DIALOGUE_GENRE_ADAPTERS),
)

DRAMATIC_ENGINE_TYPES = (
    "pressure_choice",
    "mystery_investigation",
    "power_fantasy_reversal",
    "hidden_power_reveal",
    "revenge_trap",
    "misunderstanding_farce",
    "survival_countdown",
    "relationship_tug_of_war",
    "horror_rule_survival",
    "underdog_mastery",
    "moral_dilemma",
    "tragic_downfall",
)

_DRAMATIC_ENGINE_GUIDE = """genre_family 只决定题材语境；dramatic_engine 才决定观众这次看什么爽点、冲突怎样升级和高潮怎样兑现。自主选择一个 primary，可选一个不同的 secondary；不要默认使用查证据、核对文件和主动担责：
- pressure_choice：双方围绕一个眼前选择不断加码，高潮由主角作出不可撤回选择。
- mystery_investigation：异常引出唯一问题，线索逐步推翻旧判断，答案迫使人物行动；只有“解谜”本身是主要乐趣时才选。
- power_fantasy_reversal：主角先被压制或轻视，以小反击逼对手升级，再逐层亮出已建立的能力、身份或资源，最终亲手公开翻转地位。
- hidden_power_reveal：主角主动藏住优势，对手连续误判；更大威胁迫使主角用可见行动展示真实能力，不能只掏证件宣布身份。
- revenge_trap：主角以对手正在追求的目标作诱饵，让其每次自以为得手都更深进入陷阱，高潮由前文布置反噬。
- misunderstanding_farce：同一错误判断驱动多人采取互相妨碍的认真行动，误会至少三次升级变形，真相揭开时让原策略同时反噬。
- survival_countdown：明确期限、危险和有限资源；每次脱困都消耗资源或带来更近威胁，高潮靠已建立的能力完成极限选择。
- relationship_tug_of_war：双方既想靠近又不肯先让步，用试探、拒绝、交换、撤回和边界行动争夺关系定义权。
- horror_rule_survival：规则先可验证，再出现矛盾、违规与代价；主角识别更深规则并主动利用，不能临时添加解法。
- underdog_mastery：弱者先在可演的技术动作上失败，随后调整方法、承受嘲弄并逐级证明本事，胜利来自练习与选择。
- moral_dilemma：两个选择都伤害重要价值，第三条路经过真实尝试后仍不足，高潮揭示人物最终愿意牺牲什么。
- tragic_downfall：人物用自身优点连续解决问题，但每次成功都让优点更像执念并收窄退路，结局由本人最后一次选择造成。
证据、登记、合同、签字和上级电话只能是已建立的辅助筹码，除 mystery_investigation 或明确的 workplace 流程戏外，不得成为默认高潮。任何发动机都禁止凭外部权威突然救场；主角必须亲手完成高潮动作。"""

_DIALOGUE_GENRE_STRUCTURE_GUIDE = """选定 genre_family 后，必须立刻用对应发动机设计 beat_ladder 和 shots，而不只是填写标签：
- general：围绕一个眼前目标，让每轮行动遭到具体反制并改变局面，最后由人物选择完成价值转折。
- horror：先建立普通安全秩序，再让可感异常逐步使验证和自保手段失效；每次暂时缓解都带来更近的威胁，结尾用一次可验证变化落锤。
- suspense：先提出唯一待解问题，再让证据依次推翻旧判断、改变嫌疑或行动方向；答案必须迫使人物作出有代价的选择。
- fantasy：一次建立一条陌生规则，经过误解、试验、后果和主动利用；高潮让人物付出规则早已说明的代价，不能临时增加能力。
- workplace：把冲突落到权限、期限、资源和责任；人物通过签字、留证、交付、拒绝或夺回流程控制权逐轮换手。
- family：从照顾、钱、房间、饭桌、钥匙或去留等眼前事务逼出旧账；结尾重新分配决定权或责任，不靠突然和解。
- romance：用眼前小事触碰信任、边界和替对方决定的权利；关系变化必须由坦白、等待、归还、开门或离开等行动赚到。
- relationship：围绕承诺、站队、归还或共同任务，让双方不断更换争取对方的策略；用具体履约或背弃确认关系变化。
- comedy：建立一个清楚的场景游戏，让同一规则或执念重复、升级、变形并反噬原策略；人物始终认真，笑点落下后不解释。
若 comedy_tone=true，在主类型发动机上叠加“同一机制至少升级三次并在高潮反用”，不能改成互不相关的俏皮话。"""


def dialogue_genre_adapter(
    story_shape: str,
    *,
    genre_family: str | None = None,
    comedy_tone: bool | None = None,
) -> dict[str, Any]:
    """Use the model's explicit genre; missing legacy labels remain general."""
    explicit_family = str(genre_family or "").strip().lower()
    selected_family = "general"
    selected_rules = (
        "让每句台词改变对方下一步行动；解释只能作为要价、拒绝、反证或让步的筹码。",
        "把冲突落到眼前的人、物、时间和去留，避免抽象主题词与漂亮总结。",
        "最后一段增加一次代价或反制，并清楚落地开场的眼前目标。",
    )
    for family, rules in _DIALOGUE_GENRE_ADAPTERS:
        if explicit_family == family:
            selected_family = family
            selected_rules = rules
            break
    selected_comedy_tone = (
        selected_family != "comedy"
        and comedy_tone is True
    )
    result: dict[str, Any] = {
        "family": selected_family,
        "story_shape": str(story_shape or "").strip(),
        "rules": list(selected_rules),
    }
    if selected_comedy_tone:
        result["tone"] = "comedy"
        result["tone_rules"] = list(_COMEDY_TONE_RULES)
    return result
def story_dialogue_skill_body(shot_count: int | None = None) -> str:
    value = STORY_DIALOGUE_SKILL_PATH.read_text(encoding="utf-8").strip()
    if value.startswith("---"):
        parts = value.split("---", 2)
        if len(parts) == 3:
            value = parts[2].strip()
    if shot_count is None:
        return value
    scale = story_dialogue_scale(shot_count)
    scale_path = STORY_DIALOGUE_SKILL_PATH.parent / "references" / f"{scale}.md"
    scale_text = scale_path.read_text(encoding="utf-8").strip()
    return f"{value}\n\n<scale-module name=\"{scale}\">\n{scale_text}\n</scale-module>"


def story_dialogue_prompt_body(
    request: str,
    shot_count: int,
    *,
    shot_count_min: int | None = None,
    shot_count_max: int | None = None,
) -> str:
    if shot_count_min is None or shot_count_max is None:
        parts = [story_dialogue_skill_body(shot_count)]
    else:
        lower = max(1, int(shot_count_min))
        upper = max(lower, int(shot_count_max))
        scales: list[str] = []
        for count in (lower, upper):
            scale = story_dialogue_scale(count)
            if scale not in scales:
                scales.append(scale)
        base = story_dialogue_skill_body()
        modules = []
        for scale in scales:
            scale_path = STORY_DIALOGUE_SKILL_PATH.parent / "references" / f"{scale}.md"
            modules.append(
                f'<scale-module name="{scale}">\n'
                + scale_path.read_text(encoding="utf-8").strip()
                + "\n</scale-module>"
            )
        parts = [
            base
            + "\n\n<scale-routing>先确定实际镜头数，再只采用与实际镜头数匹配的规模模块；"
            "不要把两个模块的结构要求叠加。</scale-routing>\n\n"
            + "\n\n".join(modules)
        ]
    return "\n\n".join(parts)


def story_dialogue_runtime_draft_body() -> str:
    """Return the compact production prompt, not the full authoring handbook."""
    return STORY_DIALOGUE_RUNTIME_DRAFT_PATH.read_text(encoding="utf-8").strip()


def request_has_local_reference_images(request: str) -> bool:
    """Return whether the compact draft must carry reference-image paths.

    Frontend uploads are appended with a stable marker and ``path=`` records.
    The path fallback preserves direct CLI requests.  Ordinary requests that
    merely mention a film/video reference do not need five layers of empty
    ``reference_images`` arrays in every model response.
    """
    text = str(request or "")
    if "用户本轮已确认使用以下本地参考图" in text:
        return True
    return bool(
        re.search(
            r"(?:path\s*=\s*)?(?:[A-Za-z]:[\\/]|/|\.\.?[\\/])"
            r"[^\n；;]+?\.(?:png|jpe?g|webp|bmp|gif|tiff?)\b",
            text,
            flags=re.IGNORECASE,
        )
    )



def validate_cover_title_contract(plan: StoryPlan) -> None:
    """Reject cover titles that cannot serve as concise platform artwork."""
    title = str(plan.intro.cover_title or plan.title or "").strip()
    compact = re.sub(r"\s+", "", title)
    issues: list[str] = []
    if not compact:
        issues.append("intro.cover_title is empty")
    if "\n" in title or "\r" in title:
        issues.append("intro.cover_title must be one line")
    if len(compact) > COVER_TITLE_MAX_CHARS:
        issues.append(
            f"intro.cover_title has {len(compact)} visible characters; "
            f"maximum is {COVER_TITLE_MAX_CHARS}"
        )
    if compact in _GENERIC_COVER_TITLES:
        issues.append("intro.cover_title is a generic placeholder")
    if compact.startswith(("《", "〈")) or compact.endswith(("》", "〉")):
        issues.append("intro.cover_title must not include decorative book-title brackets")
    if issues:
        raise ValueError("Cover title contract failed: " + "; ".join(issues))

def build_single_pass_planner_prompt(
    request: str,
    shot_count: int = 6,
    *,
    target_aspect_ratio: str = "16:9",
    native_dialogue: bool = False,
) -> str:
    """Build the compact contract for one complete planning request."""
    ratio = str(target_aspect_ratio or "16:9").strip() or "16:9"
    intro_beats = 2 if shot_count <= 4 else 3
    schema = {
        "title": "准确具体的短视频标题，20字以内",
        "request": "逐字保留用户原始请求",
        "summary": "按时间顺序讲清人物、目标、阻碍、选择、反转和结局",
        "subtitle_language": "zh/en",
        "voiceover_language": "与 subtitle_language 相同",
        "perspective_plan": {
            "mode": "first_person/third_person",
            "narrator_identity": "第一人称写对应角色名；第三人称写客观旁白",
        },
        "narration_voice": "根据故事类型与叙述身份决定的固定原创旁白声线，明确年龄感、性别气质、音域质感、口播节奏和情绪范围，不写 voice_id",
        "intro": {
            "cover_title": "8-16字高点击冲突标题；关系/身份、具象人或物、强动作/代价至少占两项，藏结局",
            "hook": "一个未解问题",
            "narration": "覆盖全部片头节拍与封面落版的中文口播，2-4个自然句",
            "narration_en": "对应英文",
            "beats": [{
                "id": "intro_beat_01",
                "visual": "一眼能懂的画面",
                "visual_en": "English visual",
                "action": "单一动作及结果",
                "action_en": "English action",
                "sound": "同步现场声",
                "sound_en": "English sound",
                "image_prompt": "简洁首帧构图",
                "anchor_shot_id": "shot_002",
                "duration_seconds": 3.0,
                "transition": "fadefast",
            }],
            "ending_on_cover": True,
        },
        "narration_arc": {
            "setup": "开场建立",
            "rise": "压力升级",
            "turn": "关键反转",
            "payoff": "结局回收",
            "core_goal": "唯一目标",
            "core_obstacle": "主要阻碍",
            "core_stakes": "失败代价",
            "anchor_terms": ["稳定主线词"],
        },
        "perspective_plan": {
            "mode": "first_person/third_person",
            "narration_person": "first_person/third_person",
            "narrator_identity": "唯一叙述者",
            "pronoun_policy": "稳定代词",
            "switch_policy": "never switch",
        },
        "narration_voice": "全片固定原创音色",
        "narration_style": {"base_tags": ["conversational", "expressive"], "speed": 1.12},
        "highlights": ["冲突", "反转"],
        "reference_images": [],
        "art_style": {
            "base_style": "统一画风",
            "visual_description": "简洁视觉合同",
            "i2v_description_en": "Concise English video style contract",
            "prompt_prefix": "简洁统一生图前缀",
            "negative_prompt": "通用负面词",
            "aspect_ratio": ratio,
        },
        "subjects": [{
            "id": "subject_id", "name": "名称", "role": "剧情作用",
            "visual_spec": {"form": "human/animal/physical_nonhuman/ensemble", "casting_origin": "original_fictional/user_provided/real_person/reference_image", "gender": "原创人类未指定时选 male/female，中性仅遵循明确要求；现实或参考身份未知为 unspecified，不按姓名猜测", "voice_gender": "声音选角，人类默认与gender一致，非人类也可选明确男声或女声", "age_en": "同一外貌与声音选角年龄，未知不猜", "appearance": "可见且可表演的固定外形，明确年龄段", "wardrobe": "服装与配饰；不适用则为空", "features": "稳定识别特征"},
            "voice_profile": {"voice_zh": "直接用于ElevenLabs的简短中文：录音语言、已定年龄和声音性别、具体音质与自然节奏，220字以内", "gender": "copy visual_spec.voice_gender", "age_en": "copy visual_spec.age_en", "casting_en": "same casting identity as voice_zh, for H3", "sound_en": "pitch and texture", "delivery_en": "rhythm and articulation", "range_en": "emotional range and signature delivery"},
            "reference_images": [],
        }],
        "props": [{
            "id": "prop_id", "name": "名称", "role": "一句话剧情作用、来源和用途",
            "appearance": "一段自然语言外观描述，包含形状、材质、颜色、相对尺寸和独特标记",
            "reference_images": [],
        }],
        "scenes": [{
            "id": "scene_id", "name": "名称",
            "description": "地点、时间、尺度、主要结构、材质和环境物件",
            "layout": "前景、中景、背景及固定空间关系",
            "atmosphere": "光线、色调、天气和情绪",
            "reference_images": [],
        }],
        "shots": [{
            "id": "shot_001", "act": "建立/升级/反转/结局", "scene_id": "scene_id", "title": "镜头标题",
            "description": "一个可见事件", "narration": "自然中文旁白", "narration_en": "对应英文",
            "perspective": "本镜视角", "composition": "简洁构图", "camera": "简洁运镜",
            "visual_directive": {"shot_size": "景别", "angle": "机位", "focus": "主体", "lighting": "光线", "emotion": "情绪", "action_moment": "首帧动作瞬间", "continuity_from_previous": False, "pov_subject_id": "", "pov_visible_body_cues": "", "pov_target": "", "embedded_subject_ids": []},
            "i2v_direction_en": {"event": "visible event", "composition": "positions", "camera": "camera move", "performance": "observable acting", "lighting": "lighting", "ending_state": "final state"},
            "subjects": ["subject_id"], "props": ["prop_id"], "dialogues": [],
            "image_prompt": "仅补充首帧限制", "video_prompt": "仅写可观察动作",
            "editorial_beat": {"scene_unit": "scene_01", "beat_role": "establish/attack/reaction/evidence/counter/decision/consequence/punchline", "incoming_action": "承接上一镜", "outgoing_action": "触发下一镜", "new_information": "唯一新增事实"},
            "montage_beats": [], "transition_to_next": {"type": "cut/dissolve/fadefast", "reason": "剧情原因"},
            "narration_delivery": ["conversational"], "music_cue": {"mood": "warm/tense/triumphant/reflective", "energy": "low/mid/high", "purpose": "剧情作用"},
            "sound_cue": {"ambience": "环境底噪", "effects": [], "intensity": "low/mid/high", "dialogue_priority": "speech clear"},
            "sound_cue_en": {"ambience": "ambience", "effects": [], "intensity": "low/mid/high", "dialogue_priority": "keep speech clear"},
            "duration_seconds": 6.0, "frame_type": "normal/lip_sync/action", "reference_images": [],
        }],
    }
    if native_dialogue:
        schema.pop("narration_arc", None)
        schema["request"] = ""
        schema["perspective_plan"] = {
            "mode": "first_person/third_person",
            "narrator_identity": "唯一叙述者",
        }
        schema["art_style"] = {
            "base_style": "统一画风短标签",
            "aspect_ratio": ratio,
        }
        schema["dialogue_strategy"] = {
            "mode": "dialogue_driven",
            "story_spine": "一条清楚的因果链",
            "story_engine": "confrontation/misunderstanding/suspense/relationship/transaction/growth/action/slice_of_life",
            "pressure_space": "尽量集中的连续冲突空间，以及为何必须换场",
            "core_combatant_ids": ["真正参与主要攻防的2-4个角色ID"],
            "beat_ladder": ["闯入或触发", "第一轮应对", "夺权或误认", "关键失言", "高潮回扣", "决定或后果"],
            "opening_contract": "片头如何自然进入正文",
            "escalation_ladder": ["逐步升级的行动与后果"],
            "character_verbal_engines": [{
                "subject_id": "角色ID",
                "default_tactic": "惯用的逼问、回避、交换、拆穿或决策策略",
                "pressure_shift": "压力升高后策略如何改变",
                "signature_pattern": "可辨认但不机械复读的思维或句式习惯",
            }],
            "performance_arc": {
                "spoken_hook_shot_ids": ["shot_001", "shot_002"],
                "pressure_peak_shot_ids": ["shot_010", "shot_011"],
                "climax_thread_shot_ids": ["shot_018", "shot_019"],
                "quiet_contrast_shot_ids": ["shot_012"],
            },
            "reveal_ledger": [{
                "fact": "会改变人物策略的关键事实",
                "known_by_before": ["角色ID"],
                "hidden_by": ["角色ID"],
                "audience_reveal_shot_id": "shot_001",
                "reveal_trigger": "失言、证据、逼问或行动后果",
                "forced_strategy_change": "揭晓后谁被迫怎样换策略",
            }],
            "power_curve": [{
                "shot_range": ["shot_001", "shot_002"],
                "controller_before": "此前掌握主动权的角色",
                "controller_after": "此后掌握主动权的角色",
                "leverage": "造成变化的信息、筹码、选择或误认",
                "forced_strategy_change": "对方因此改变的做法",
            }],
            "scene_dialogue_units": [{
                "shot_ids": ["shot_001", "shot_002", "shot_003"],
                "dramatic_question": "这一组对话追问的唯一问题",
                "opening_tactic": "开场施压、试探、遮掩或索取的策略",
                "exchange_ladder": ["刺激", "反作用", "升级", "新结果"],
                "power_shifts": ["哪一镜由谁凭什么取得或失去主动权"],
                "payoff_turn": "最终赚到的揭晓、决定、笑点、关系变化或后果",
            }],
        }
        schema["dialogue_strategy"] = {
            "mode": "dialogue_driven",
            "story_engine": "confrontation/misunderstanding/suspense/relationship/transaction/growth/action/slice_of_life",
            "story_contract": {
                "protagonist_want": "主角现在想完成或确认什么",
                "obstacle": "谁或什么阻止",
                "audience_question": "前三镜建立的唯一戏剧问题",
                "outcome": "结尾的外部结果与关系/情绪后果",
            },
            "selected_spoken_hook": {
                "text": "根据主冲突直接写出的唯一开场台词",
                "why_next_line_must_react": "它如何迫使下一句回应、回避或反击",
            },
            "scene_game": {
                "mode": "tactic_contest/rule_collision/knowledge_boundary/relational_bargain/command_consequence/small_need_status_shift",
                "selection_basis": "为什么这个唯一发动机直接导致结尾回收",
                "pressure_and_move": "一个已有的人/物/位置/规则/权限/称呼/未完成动作如何被双方行动并改变归属或含义",
                "escalation": ["每次新增变化"],
                "payoff": "最终落锤",
            },
            "reference_dialogue_dna": "有可靠参考才填写：冲突/幽默；节奏；角色对比；信息摩擦；禁仿表层",
            "pressure_space": "集中冲突空间；只有换场制造新阻力才换",
            "core_combatant_ids": ["真正参与主要攻防的2-4个角色ID"],
            "beat_ladder": [{
                "shot_range": ["shot_001", "shot_003"],
                "leverage": "新增筹码、误认、决定或后果",
                "dialogue_action": "本段主导的逼问、遮掩、交换、反证或决定",
                "strategy_change": "谁因此怎样改变策略",
            }],
            "character_verbal_engines": [{
                "subject_id": "角色ID",
                "agenda": "此刻想让哪个人做什么",
                "risk_and_leverage": "最怕暴露什么；当前有什么筹码",
                "first_tactic": "第一种现场策略",
                "fallback_tactic": "第一招受阻后真正不同的第二种策略",
                "listening_bias": "基于关系和旧经验，容易把对方哪类话听成什么；什么事实会纠正",
                "voice_logic": "举证方式、关系控制、专属名词/动词、隐藏方式和压力下句式变化",
                "never_says": "这个角色绝不会采用的说法或句式",
            }],
            "payoff": {
                "setup_shot_ids": ["shot_003"],
                "payoff_shot_ids": ["shot_018"],
                "verbal_motif": "会在含义或权力归属改变后再次出现的具体短语",
                "callback": "高潮回扣的具体前文筹码",
            },
        }
        schema["shots"] = [{
            "id": "shot_001", "act": "建立/升级/反转/结局", "scene_id": "scene_id", "title": "镜头标题",
            "description": "本镜唯一可见事件及其结果", "narration": "", "narration_en": "",
            "perspective": "本镜视角", "composition": "景别、站位和主体", "camera": "单一运镜",
            "subjects": ["subject_id"], "props": ["prop_id"],
            "dialogues": [{
                "speaker": "稳定角色名", "text": "自然中文台词", "text_en": "自然英文台词",
                "delivery": "dialogue/monologue", "intent": "本句目的",
                "performance_tags": ["起始情绪", "落点情绪"],
            }],
            "sound_cue_en": {"ambience": "quiet ambience", "effects": ["one visible synchronized sound"]},
            "transition_to_next": {"type": "cut/dissolve/fadefast", "reason": "剧情原因"},
            "duration_seconds": 6.0, "frame_type": "lip_sync/action", "reference_images": [],
        }]
    spoken_field_contract = (
        "正文使用现场 dialogues 推进，shot.narration 和 shot.narration_en 固定为空；"
        "每条 dialogue 只输出 speaker/text/text_en/delivery/intent/performance_tags"
        if native_dialogue
        else "narration/text 固定中文，narration_en/text_en 固定自然英文；每个 shots 数组项都必须显式包含 narration 和 narration_en"
    )
    story_skill_contract = (
        "\n编剧 Skill（不要复述，只执行）：\n<story-dialogue-skill>\n"
        + story_dialogue_prompt_body(request, shot_count)
        + "\n</story-dialogue-skill>\n"
        if native_dialogue
        else ""
    )
    return f"""用户请求：{request}

一次生成完整、可执行的 {shot_count} 镜短剧策划，画面比例固定为 {ratio}。

叙事合同：
- {COVER_TITLE_CREATIVE_CONTRACT}
- {LITERAL_PREMISE_CONTRACT}
- 只保留一条主因果链。陌生观众只听 intro 和各镜 narration/dialogues，也能按顺序复述谁遇到什么、为何行动、结果如何。
- 每镜只推进一个动作、发现、选择或后果；下一镜第一项内容必须直接承接上一镜结果。新信息要在观众需要它之前，通过有知识差的追问、争执、交易或可见后果自然说明，禁止让熟人互相朗读双方早已知道的背景。
- 台词和旁白像真人正在经历事情，不写策划摘要、新闻稿、工作汇报、孤立金句或行业黑话。角色先为当下目的说话，再让观众顺带听懂事实；信息不够时增加镜头，不把状态、数字、期限和结论压进一句。
{story_skill_contract}
- 片头写 {intro_beats} 个 beats：只预览一个反常结果和代价，不解释最终因果，不逐字重复 shot_001。cover_title 可以亮出第一幕或中前段已经发生的最强冲突、身份反差或核心前提；intro 的画面、hook、旁白和声音仍不得提前交代最终证据、反击办法、胜负、结局，或依赖到高潮才成立的秘密。每个 beat 有一个动作、一个结果和同步现场声；最后自然落到封面。intro.narration 必须用 2-4 个自然口语句覆盖全部 beats，不能只写一句标题式钩子；封面标题只用画面展示，旁白和中英字幕都不得朗读、逐字包含或另行复述 intro.cover_title。按中文约每秒 5 字、英文约每秒 2.7 词估算，使朗读结束距离片头结束约 0.2-0.6 秒，narration_en 保持同等语义和朗读时长。
- duration_seconds 按真正可朗读内容估算：中文约每秒 5 字，英文约每秒 2.7 词，另留 0.8-1.2 秒反应；禁止用空白把单动作镜头拖长。

生产合同：
- 默认第一人称；用户明确要求第三人称时才切换。intro 与正文叙述者和代词始终一致。
- {spoken_field_contract}。subtitle_language 与 voiceover_language 相同，默认 zh；intro 和非空 dialogue 保留中英两个文本字段。
- subjects/props 仅收录跨镜复用且需要身份一致的资产；scene_id、subject id、prop id 必须有效。参考图片路径逐字放进对应 reference_images。
- {CAST_VISUAL_ORCHESTRATION_CONTRACT}
- {SCENE_REUSE_CONTRACT}
- visual_spec.form=ensemble 的节点只表示无对白群像，绝不能成为 dialogue.speaker。若群体需要发言，必须另建一个明确的单人代表角色，form 使用 human、animal 或 physical_nonhuman，提供单人外貌与音色，并把台词及本镜 subjects 绑定到这个单人角色；群像只能作为静默背景。
- 每个 human 都要在 visual_spec.casting_origin 写 original_fictional/user_provided/real_person/reference_image。对策划新创作的 original_fictional 角色，将年龄段和性别呈现作为选角决定写入 visual_spec；用户提供的角色、现实人物或参考图在原始信息未说明时，视觉身份保持 unspecified，不得根据姓名、职业或刻板印象推断事实。所有有声角色，包括动物和机器人，都要为声音明确选择 masculine 或 feminine vocal presentation，在 voice_profile.casting_en 中写明并与 voice_zh 一致；优先遵循用户或故事明确指定的声音与角色身份，未指定时根据角色与故事的配音需要选定，不将声音选角当作真实身份事实。仅当用户明确要求中性或其他声音呈现时使用其要求。年龄段有依据时也写入 voice_profile.casting_en，不能凭空编造具体年龄。
- 手机、屏幕、广播、扬声器、纯文字 UI、系统提示和无实体声音只作为 prop 或场景信息，不得成为 subject 或对白 speaker。需要持续说话的 AI 必须具身化成固定外貌的虚拟人、全息助手或机器人并使用 physical_nonhuman；否则保持静默界面。
- 电话或远程通话按说话人交叉切镜：谁开口就显示谁本人所在的真实空间，并把该角色放入本镜 subjects；禁止手机本体说话、不可见远端长对白以及音色或口型转移。
- 原生对白模式不要输出 image_prompt、video_prompt、visual_directive、i2v_direction_en、editorial_beat、music_cue 或 montage_beats；后端会从 description、composition、camera、dialogues、sound_cue_en 和相邻镜头可靠生成这些生产字段，避免重复描述。
- 非原生对白模式中，description、构图和 prompt 不互相复述。image_prompt/video_prompt 只补充模型无法从结构字段获得的信息，保持简洁。
- 旁白模式默认 dialogues=[]，只有一句现场反应能提供旁白没有的新冲突时才使用，禁止用角色自白重复 narration。任何非空 dialogue 都必须包含 speaker/text/text_en/voice/voice_en/delivery/intent/performance_tags/performance；speaker 必须对应本镜已有 subject 的稳定角色名。原生对白模式的额外规则见后续模式合同。
- 输出前逐项检查 intro.narration/intro.narration_en、每镜 narration/narration_en、每条非空 dialogue 的 text/text_en，任何一对缺字段或空值都先补齐。最后一镜 transition_to_next={{}}。只输出 JSON，不输出解释或 Markdown。

JSON 结构（示例元素代表数组中每项，必须按实际数量展开）：
{json.dumps(schema, ensure_ascii=False, separators=(',', ':'))}
"""


def dialogue_first_canvas_json_schema(
    request: str,
    *,
    shot_count_min: int,
    shot_count_max: int,
) -> dict[str, Any]:
    """Strict Responses schema for the compact dialogue-first canvas draft.

    The first draft intentionally contains only story text and its minimal
    asset graph.  Constraining that already-small contract at decode time
    prevents an occasional scalar inside an object array from triggering a
    complete story resample.  Production fields remain the enrichment stage's
    responsibility.
    """

    string = {"type": "string"}
    string_array = {"type": "array", "items": {"type": "string"}}

    def obj(properties: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }

    include_reference_images = request_has_local_reference_images(request)
    reference_image_paths = {
        "type": "array", "items": {"type": "string"},
        "description": "仅填写用户提供的本地图片文件路径，原样复制；无则[]。不得填人物、道具、场景或shot的ID，资产关联使用subjects、props、scene_id等字段。",
    }
    subject_properties: dict[str, Any] = {
            "id": string,
            "name": string,
            "role": string,
            "visual_spec": obj(
                {
                    "form": {
                        "type": "string",
                        "enum": [
                            "human", "animal", "physical_nonhuman", "ensemble"
                        ],
                        "description": (
                            "ensemble is silent background only; create one human "
                            "spokesperson when any line must be spoken"
                        ),
                    },
                    "casting_origin": {
                        "type": "string",
                        "enum": [
                            "original_fictional",
                            "user_provided",
                            "real_person",
                            "reference_image",
                        ],
                    },
                    "gender": {
                        "type": "string",
                        "description": (
                            "For original_fictional human characters choose male or female, consistent with "
                            "the authored identity, unless the user explicitly requests an androgynous presentation. "
                            "An omitted gender is not a request for a neutral voice. unspecified is for genuinely unknown "
                            "user-provided/real/reference identities; not_applicable is for nonhumans."
                        ),
                        "enum": [
                            "male",
                            "female",
                            "androgynous",
                            "unspecified",
                            "not_applicable",
                        ],
                    },
                    "appearance": string,
                    "visual_treatment_en": {
                        "type": "string", "minLength": 1, "maxLength": 240,
                        "description": "One short English visual-rendering definition reused verbatim across shots. Explicitly choose opacity and any local material/edge/light effect for this character's authored form; ordinary characters remain opaque without added effects. A narrative label such as memory is not a rendering definition. Coordinate characters sharing one manifestation effect. Never alter identity, age, wardrobe or voice."
                    },
                    "age_en": {"type": "string", "description": "Single shared apparent/audible age in English. Use N years old for an exact age or N–M years old for an age range, honoring the supplied age; unknown if genuinely unspecified for a real/reference identity. Original fictional characters choose an age consistent with the story, not an unrelated voice age."},
                    "wardrobe": string,
                    "features": string,
                }
            ),
            "voice": string,
        }
    if include_reference_images:
        subject_properties["reference_images"] = reference_image_paths
    subject = obj(subject_properties)
    prop_properties: dict[str, Any] = {
            "id": string,
            "name": string,
            "role": string,
            "appearance": string,
        }
    if include_reference_images:
        prop_properties["reference_images"] = reference_image_paths
    prop = obj(prop_properties)
    scene_properties: dict[str, Any] = {
            "id": string,
            "name": string,
            "description": string,
            "layout": string,
            "atmosphere": string,
            "blocking": {
                "type": "string",
                "description": "shared initial character stations, same/opposite-side relationships and fixed landmarks; use subject IDs, not screen sides",
            },
        }
    if include_reference_images:
        scene_properties["reference_images"] = reference_image_paths
    scene = obj(scene_properties)
    shot_properties: dict[str, Any] = {
            "scene_id": string,
            "description": string,
            "world_blocking": {
                "type": "string",
                "description": "scene-relative physical stations; never screen sides",
            },
            "blocking_change": {
                "type": "string",
                "description": "visible old-to-new relocation, or empty",
            },
            "subjects": string_array,
            "props": string_array,
            "dialogues": {
                "type": "array",
                "items": obj(
                    {
                        "speaker": {
                            "type": "string",
                            "description": (
                                "id or name of one visible non-ensemble subject in this shot"
                            ),
                        },
                        "text": string,
                        "emotion": string,
                    }
                ),
            },
        }
    if include_reference_images:
        shot_properties["reference_images"] = reference_image_paths
    shot = obj(shot_properties)
    minimum = max(1, int(shot_count_min))
    maximum = max(minimum, int(shot_count_max))
    root_properties: dict[str, Any] = {
            "title": string,
            "summary": string,
            "intro": obj(
                {
                    "cover_title": string,
                    "hook": string,
                    "narration": string,
                }
            ),
            "art_style": obj(
                {
                    "base_style": {"type": "string", "description": "Shared rendering medium/style only, not genre events or participants"},
                    "visual_description": {"type": "string", "description": "Global rendering attributes only: palette, light, materials and texture. No characters, manifestations, apparitions, story objects, actions or local effects; these belong to the relevant subject or shot."},
                }
            ),
            "subjects": {"type": "array", "items": subject},
            "props": {"type": "array", "items": prop},
            "scenes": {"type": "array", "items": scene},
            "shots": {
                "type": "array",
                "items": shot,
                "minItems": minimum,
                "maxItems": maximum,
            },
        }
    if include_reference_images:
        # Preserve the long-standing field order for reference-bearing drafts
        # only; decoding semantics do not depend on JSON property order.
        root_properties["reference_images"] = reference_image_paths
    return obj(root_properties)


def production_asset_patch_json_schema(
    request: str, shot_ids: list[str], *, authored_boundaries: bool = False,
) -> dict[str, Any]:
    """Only model-authored production fields; immutable screenplay stays local."""
    if not shot_ids or len(set(shot_ids)) != len(shot_ids):
        raise ValueError("production patch requires unique screenplay shot IDs")
    schema = dialogue_first_canvas_json_schema(
        request, shot_count_min=len(shot_ids), shot_count_max=len(shot_ids),
    )
    properties = schema["properties"]
    properties["props"]["description"] = (
        "Objects inside the story world only, including physical information carriers; "
        "not subtitles, title sequences, soundtrack, editing or output settings"
    )
    intro_properties = properties["intro"]["properties"]
    for key, item in list(intro_properties.items()):
        intro_properties[key] = {**item, "minLength": 1}
    intro_properties["cover_support_action"] = {
        "type": "string", "description": "Optional secondary visible fact needed to substantiate the cover title in the same frame; omit unless necessary; no invented event",
    }
    for key in ("title", "summary"):
        properties.pop(key)
    subject = properties["subjects"]["items"]
    for key in ("name", "role"):
        subject["properties"].pop(key)
    subject["required"] = list(subject["properties"])
    scene = properties["scenes"]["items"]
    scene["properties"].pop("blocking")
    scene["properties"]["stations"] = {
        "type": "array", "minItems": 1, "items": {
            "type": "object", "properties": {
                "id": {"type": "string"},
                "description": {"type": "string", "description": "A distinct physical location anchored to fixed landmarks and neighbors, with same/opposite side and distance. A pose is not a new station: standing, sitting or turning in the same place reuses its ID; describe pose in opening_frame."},
            },
            "required": ["id", "description"], "additionalProperties": False,
        },
    }
    scene["properties"]["independent_prop_ids"] = {
        "type": "array", "items": {"type": "string"},
        "description": "IDs of independently illustrated story props whose positions should remain empty in the scene reference; not ordinary built-in set dressing",
    }
    scene["required"] = list(scene["properties"])
    shot = properties["shots"]["items"]
    for key in ("description", "subjects", "dialogues", "blocking_change"):
        shot["properties"].pop(key)
    shot["properties"] = {
        "id": {"type": "string", "enum": shot_ids}, **shot["properties"],
    }
    shot["properties"].pop("world_blocking")
    state_items = {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2}
    for key in ("initial_state", "state_updates"):
        shot["properties"][key] = {"type": "array", "items": state_items}
    for key in ("initial_positions", "moves"):
        shot["properties"][key] = {
            "description": (
                "First station for every newly participating shot subject, including absent_subject_ids: "
                "for a later entrant this is its entry/appearance station, not visibility at time zero. "
                "Inherit continuously present subjects; returning subjects may declare a new station."
                if key == "initial_positions" else
                "Final resting stations after this shot's authored actions, not intermediate route points."
            ),
            "type": "array", "items": {
                "type": "object", "properties": {
                    "subject_id": {"type": "string"},
                    "station_id": {"type": "string", "description": "Single-person spot ID; simultaneous occupants use distinct adjacent spots, including after moves and during physical contact"},
                }, "required": ["subject_id", "station_id"], "additionalProperties": False,
            },
        }
    shot["properties"]["subject_visibility"] = {
        "type": "array", "items": {
            "type": "object", "properties": {
                "subject_id": {"type": "string"},
                "visibility": {"type": "string", "description": "Visible body region, orientation and framing for this subject at the opening frame"},
            }, "required": ["subject_id", "visibility"], "additionalProperties": False,
        },
    }
    shot["properties"]["opening_frame"] = {
        "type": "object", "properties": {
            "description": {"type": "string", "description": "One static time-zero image, before the shot's main action; include current prop states and identity-specific appearance, never the later result"},
            "subject_ids": {"type": "array", "items": {"type": "string"}, "description": "Exactly the characters visible at time zero, including identifiable rear/shoulder figures"},
            "absent_subject_ids": {"type": "array", "items": {"type": "string"}, "description": "Shot participants not yet visible at time zero; only enter or appear during the video"},
            "prop_ids": {"type": "array", "items": {"type": "string"}, "description": "All registered shot props physically visible at time zero, including small plot-critical objects; exclude concealed or later-appearing objects. Their current state belongs in description."},
            "composition": {"type": "object", "properties": {
                "focus": {"type": "string", "minLength": 1, "maxLength": 40, "description": "One visual focus for this shot, not a new action or outcome"},
                "framing": {"type": "string", "minLength": 1, "maxLength": 80, "description": "首帧机位所在区域、朝向和景别，须满足规定人物与物件的可见及遮挡关系。layout的左右基准不是固定机位；不透过不透明遮挡，不挪动既定站位或提前动作，次要对象可只露必要局部。"},
                "must_show": {"type": "array", "minItems": 0, "maxItems": 3, "items": {"type": "string", "minLength": 1, "maxLength": 40}, "description": "只列start_state明示且影响剧情接续的0–3项必要证据，无则[]；不从后续动作反推准备姿态。取景偏好写framing，不另设姿态禁令或库存清单"},
                "support_subject_ids": {"type": "array", "items": {"type": "string"}, "description": "Visible opening subjects secondary to this shot's focus; keep identity, not compulsory frontal portraits"},
                "support_prop_ids": {"type": "array", "items": {"type": "string"}, "description": "Visible opening props secondary to the focus; partial views allowed, but visible state must remain correct"},
            }, "required": ["focus", "framing", "support_subject_ids", "support_prop_ids"], "additionalProperties": False},
        }, "required": ["description", "subject_ids", "absent_subject_ids", "prop_ids", "composition"], "additionalProperties": False,
    }
    shot["required"] = ["id", "subject_visibility", "opening_frame"]
    if authored_boundaries:
        # The screenplay already owns these values. Asking the compiler to
        # repeat them creates a second, conflicting source of frame membership.
        opening = shot["properties"]["opening_frame"]
        for key in ("description", "subject_ids", "absent_subject_ids"):
            opening["properties"].pop(key)
            opening["required"].remove(key)
        shot["properties"]["subject_visibility"] = {
            "type": "array", "items": {
                "type": "object", "properties": {
                    "visibility": {"type": "string", "minLength": 1},
                    "is_support": {"type": "boolean"},
                }, "required": ["visibility", "is_support"], "additionalProperties": False,
            },
            "description": "One entry per start_state.subject_ids, in exactly that fixed order: describe visible body region/orientation/framing and whether this person is supporting. Do not select or emit character IDs; later entrants have no entry.",
        }
        composition = opening["properties"]["composition"]
        composition["properties"].pop("support_subject_ids")
        composition["required"].remove("support_subject_ids")
        initial = shot['properties']['initial_positions']
        initial['description'] = (
            "Opening station for each start_state subject, plus first station for new later entrants. "
            "Reuse inherited stations unless the authored cut supports a change; only then include handoff, "
            "briefly explaining both adjacent boundaries. Paraphrases are allowed; judge support semantically. Never advance the current shot's action."
        )
        initial['items']['properties']['handoff'] = {
            'type': 'object', 'properties': {
                key: {'type': 'string', 'minLength': 1, 'maxLength': 160}
                for key in ('previous_end', 'current_start')
            }, 'required': ['previous_end', 'current_start'], 'additionalProperties': False,
            'description': 'Only when an inherited station contradicts the explicit authored opening: short semantic grounds from the previous end and current start, not mandatory quotations. Keep compatible stations; do not invent movement.',
        }
        shot['required'].append('initial_positions')
    properties["shots"]["minItems"] = len(shot_ids)
    properties["shots"]["maxItems"] = len(shot_ids)
    schema["required"] = list(properties)
    return schema


def dialogue_screenplay_json_schema(
    *,
    shot_count_min: int,
    shot_count_max: int,
) -> dict[str, Any]:
    """Strict schema for the creative pass before any production planning.

    This deliberately has no scene assets, prop assets, reference images,
    camera fields, subtitles, H3 directions, or voice-provider parameters.
    The model is being paid to write the short drama here, not to compile it.
    """

    string = {"type": "string"}
    string_array = {"type": "array", "items": string}

    def obj(properties: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }

    beat_count_min = max(1, min(4, int(shot_count_min)))
    beat_count_max = max(
        beat_count_min,
        min(6, int(shot_count_max)),
    )

    return obj({
        "title": string,
        "summary": string,
        "request_contract": {**obj({
            "adaptation_mode": {
                "type": "string",
                "enum": ["open_original", "inspired_original", "explicit_adaptation"],
                "description": "按用户意图选择：open_original 为原创，inspired_original 只借灵感或结构，explicit_adaptation 保留指定原作内容进行改编或复刻。",
            },
            "required_anchors": {
                "type": "array",
                "description": "用户明确要求、创作时必须保留的信息，未指定则为空数组；不把模型新增创意列入。",
                "items": obj({
                    "category": {
                        "type": "string",
                        "description": "要求的类型：人物、关系、时空设定、事件、核心规则或风格。",
                        "enum": [
                            "character", "relationship", "setting",
                            "event", "mechanism", "style",
                        ],
                    },
                    "value": {"type": "string", "description": "该项用户要求的具体内容，保留顺序、否定、结尾等限定。"},
                }),
            },
        }), "description": "从用户需求提取的原创或改编方式及必须保留的信息，不收录编剧自行补充的设定。"},
        "story_shape": string,
        "genre_family": {
            "type": "string",
            "enum": list(DIALOGUE_GENRE_FAMILIES),
            "description": "故事的主导题材，按主要观看体验选择一个；混合题材选主导项，无法归类时选 general。",
        },
        "comedy_tone": {"type": "boolean", "description": "故事是否有意带喜剧色彩，与主导题材独立；没有喜剧意图时为 false。"},
        "dramatic_engine": obj({
            "primary": {
                "type": "string",
                "enum": list(DRAMATIC_ENGINE_TYPES),
            },
            "secondary": {
                "type": "string",
                "enum": ["none", *DRAMATIC_ENGINE_TYPES],
            },
            "audience_promise": string,
            "protagonist_advantage": string,
            "antagonist_weapon": string,
            "escalation_ladder": {
                "type": "array",
                "minItems": 3,
                "maxItems": 6,
                "items": string,
            },
            "climax_mechanism": string,
            "forbidden_resolutions": {
                "type": "array",
                "minItems": 1,
                "maxItems": 4,
                "items": string,
            },
        }),
        "characters": {
            "type": "array",
            "items": obj({
                "id": string,
                "name": string,
                "role": string,
                "lived_context": string,
                "pressure_engine": string,
                "current_want": string,
                "leverage": string,
                "speech_logic": string,
                "never_says": string,
                "physical_habit": string,
            }),
        },
        "story_contract": obj({
            "protagonist_want": string,
            "obstacle": string,
            "decisive_fact": string,
            "choice_reason": string,
            "protagonist_choice": string,
            "protagonist_cost": string,
            "defense_break": string,
            "outcome": string,
            "setup": string,
            "payoff": string,
        }),
        "beat_ladder": {
            "type": "array",
            "minItems": beat_count_min,
            "maxItems": beat_count_max,
            "items": obj({
                "id": string,
                "shot_ids": string_array,
                "objective": string,
                "move_and_countermove": string,
                "turn": string,
            }),
        },
        "shot_count_decision": obj({
            "chosen_count": {
                "type": "integer",
                "minimum": max(1, int(shot_count_min)),
                "maximum": max(int(shot_count_min), int(shot_count_max)),
            },
            "rhythm_profile": {
                "type": "string",
                "enum": ["rapid_exchange", "standard", "reflective"],
            },
            "short_pressure_line_shot_ids": string_array,
        }),
        "shots": {
            "type": "array",
            "minItems": max(1, int(shot_count_min)),
            "maxItems": max(int(shot_count_min), int(shot_count_max)),
            "items": obj({
                "id": string,
                "action": string,
                "visible_character_ids": {**string_array, "description": "All characters visually appearing at ANY time in this shot, including silent characters and later arrivals, memories or projections; not only the opening frame."},
                "speech_mode": {
                    "type": "string",
                    "enum": [
                        "silent_action",
                        "single_move",
                        "immediate_exchange",
                    ],
                },
                "dialogues": {
                    "type": "array",
                    "items": obj({
                        "speaker": string,
                        "text": {
                            "type": "string",
                            "description": (
                                "natural spoken Chinese with at most one new fact, condition, "
                                "or decision; familiar speakers retain a purposeful response "
                                "shell, repetition, correction, or modal particle instead of "
                                "delivering a compressed conclusion"
                            ),
                        },
                    }),
                },
            }),
        },
    })


def atomic_story_core_json_schema(*, narrative: bool = False) -> dict[str, Any]:
    """Continuous story for scene-first; retain the older atomic-mode contract."""

    full = dialogue_screenplay_json_schema(shot_count_min=1, shot_count_max=1)
    if narrative:
        properties = full["properties"]
        request_contract = properties["request_contract"]
        request_contract["properties"]["continuous_take_quotes"] = {
            "type": "array", "items": {"type": "string"},
            "description": "只摘录用户明确允许或指定同机位分段的原话。只指定固定机位或一镜到底时填空数组。",
        }
        request_contract["properties"]["ending_beat"] = {
            "type": "string",
            "description": "从用户原话逐字摘录指定的最后剧情事件，或完整故事明确给出的最后一拍。只给开局、灵感或开放结局时填空字符串。",
        }
        request_contract["required"].extend(("continuous_take_quotes", "ending_beat"))
        return {
            "type": "object",
            "properties": {
                "title": properties["title"],
                "story": {"type": "string", "description": "A short, complete causal narrative, not an outline or screenplay."},
                "output_language": {"type": "string", "enum": ["zh", "en"],
                    "description": "成片的主要对白及旁白语言。直接采用用户指定的对白或配音语言；未指定使用本次默认语言。"},
                "target_duration_seconds": {"type": "number", "minimum": 0,
                    "description": "用户要求的整片目标秒数，未指定填 0；约数只作目标，不是精确边界；不填故事内时间，也不自行估算片长。"},
                **{name: properties[name] for name in (
                    "request_contract", "genre_family", "comedy_tone",
                )},
            },
            "required": ["title", "story", "output_language", "target_duration_seconds",
                         "request_contract", "genre_family", "comedy_tone"],
            "additionalProperties": False,
        }
    names = (
        "title",
        "summary",
        "request_contract",
        "genre_family",
        "comedy_tone",
        "story_contract",
    )
    properties = full["properties"]
    # Causality lives here; the next stage owns character analysis.
    contract = properties["story_contract"]
    contract_names = tuple(key for key in contract["properties"] if key != "defense_break")
    properties["story_contract"] = {
        **contract,
        "properties": {key: contract["properties"][key] for key in contract_names},
        "required": list(contract_names),
    }
    return {
        "type": "object",
        "properties": {name: properties[name] for name in names},
        "required": list(names),
        "additionalProperties": False,
    }


def atomic_story_characters_json_schema() -> dict[str, Any]:
    """Characters are authored only after the global conflict is fixed."""

    full = dialogue_screenplay_json_schema(shot_count_min=1, shot_count_max=1)
    characters = full["properties"]["characters"]
    item = characters["items"]
    names = tuple(key for key in item["properties"] if key not in {"leverage", "never_says"})
    return {
        "type": "object",
        "properties": {"characters": {
            **characters,
            "items": {**item,
                      "properties": {key: item["properties"][key] for key in names},
                      "required": list(names)},
        }},
        "required": ["characters"],
        "additionalProperties": False,
    }


def atomic_story_beats_json_schema(
    *,
    shot_count_min: int,
    shot_count_max: int,
) -> dict[str, Any]:
    """Story rhythm and shot allocation, before any shot body is written."""

    full = dialogue_screenplay_json_schema(
        shot_count_min=shot_count_min,
        shot_count_max=shot_count_max,
    )
    names = ("beat_ladder", "shot_count_decision")
    properties = full["properties"]
    return {
        "type": "object",
        "properties": {name: properties[name] for name in names},
        "required": list(names),
        "additionalProperties": False,
    }


def atomic_beat_shots_json_schema(
    *,
    shot_count_min: int,
    shot_count_max: int,
    expected_count: int,
) -> dict[str, Any]:
    """A tiny local schema for the shots assigned to one locked beat."""

    full = dialogue_screenplay_json_schema(
        shot_count_min=shot_count_min,
        shot_count_max=shot_count_max,
    )
    shots = dict(full["properties"]["shots"])
    shots["minItems"] = expected_count
    shots["maxItems"] = expected_count
    return {
        "type": "object",
        "properties": {"shots": shots},
        "required": ["shots"],
        "additionalProperties": False,
    }


def build_atomic_story_core_prompt(
    request: str,
    *,
    verbatim_user_request: str = "",
    narrative: bool = False,
    default_language: str = "zh",
) -> str:
    """Author the causal spine without a second layer of story analysis."""

    verbatim = str(verbatim_user_request or "").strip()
    brief = request.strip()
    ending_boundary = "用户指定收尾事件或结局时，就在此收束，不为交代后续而追加任务、转场或尾声。"
    source = f"<resolved_creative_brief>\n{brief}\n</resolved_creative_brief>"
    if verbatim and verbatim != brief:
        source = f"<verbatim_user_request>\n{verbatim}\n</verbatim_user_request>\n" + source
    if narrative:
        language_name = "English" if default_language == "en" else "简体中文"
        return f"""根据用户需求写一个简短完整故事，按 schema 输出 JSON。
先定成片主语言：用户指定了对白或配音语言，output_language 就填该语言（普通话填 zh，英语填 en）；未指定才用{language_name}。
片名和故事也按这项语言写；用户对片名或故事文字另有要求时照办。已指定的原话保留。
用一至两段简短文字讲清主线：开局处境、人物的行动与回应，以及结尾已经发生的变化。变化可以是行动结果、新认知、关系或决定，不强加争吵、反转、牺牲或和解。连续剧先讲清本集实际推进，再留下由此产生的后续悬念，不只提出下一集要解决的问题。发展来自人物诉求与实际处境，选择和态度改变有具体触发，不用反复解释或琐碎操作撑篇幅。这里只写故事，不预写台词、人物小传或分镜。
保留用户明确指定的人物原名、关系、事件、风格和结局；用户原话优先。{ending_boundary}未指定的风格、动机或结局可在 story 中创作。整理稿仅用于消解前文指代。涉及真人不虚构严重不当行为。
ending_beat 只摘录用户指定的收尾原话，story 写到这一步收住；没有指定收尾则留空。
continuous_take_quotes 只摘录用户明确允许或指定同机位分段的原话。要求固定机位、一镜到底或场景延续时留空。
{DEFAULT_SPEAKING_CAST_GUIDANCE}
故事只写在 story，不另写重复摘要。

{source}""".strip()
    return f"""根据需求构思一条清楚、完整的短剧主线，按 schema 输出 JSON，不写台词、分镜或生产信息。
讲清人物在意什么、要做什么、如何行动、得到什么回应、怎样选择，以及由此带来的变化。发展来自人物的诉求与实际处境，不用连续查证、解释或琐碎操作撑满故事。行动有因果，选择符合人物和生活常理，不靠新增设定收场。题材服从用户，不强加争吵、反转、牺牲或和解；态度改变须有具体触发，不为填字段制造支线。
用户原话优先；保留明确的人物、关系、事件、风格和结局。{ending_boundary}涉及真人不虚构严重不当行为。
{DEFAULT_SPEAKING_CAST_GUIDANCE}
summary 只介绍开局，story_contract 各字段各写自己的事实，不重复概括。没有实际代价或铺垫回收时相应字段留空，不用电报句省略必要因果。

{source}""".strip()


def build_atomic_story_characters_prompt(
    story_core: dict[str, Any],
) -> str:
    """Create only the people required to enact the locked conflict."""

    contract = story_core.get("story_contract") or {}
    anchors = (story_core.get("request_contract") or {}).get("required_anchors") or []
    # Project source fields, never summarize them with another model or truncate
    # explicit identity/relationship requirements to fit a character budget.
    context = {
        "character_constraints": anchors,
        "opening": story_core.get("summary", ""),
        "goal": contract.get("protagonist_want", ""),
        "obstacle": contract.get("obstacle", ""),
        "turning_situation": contract.get("decisive_fact", ""),
        "ending_boundary": contract.get("outcome", ""),
        "genre_family": story_core.get("genre_family", "general"),
        "comedy_tone": story_core.get("comedy_tone", False),
    }
    return f"""根据只读故事核心补充人物，只输出 characters JSON。不改故事事实和结局，不写场景、shot 或台词。新增的是让同一处境下不同人物反应不同的信息，不是改写已有剧情。

- {DEFAULT_SPEAKING_CAST_GUIDANCE}
- id/name 标明单一人物，不把一群人当一个说话角色。role 只写身份、关系及必要的权限或能力，不重复诉求；只保留主线需要的人物。
- lived_context：主要人物各补一条输入中没有的具体生活经历、日常做事方式或相处背景，点明它怎样影响待人或接话；不能全空，也不能用今天的任务充数。配角无必要可为空。原创人物可补充不改变主线的小事实；有明确来源或用户既定背景的人物不虚构经历，以已有行为提供新观察。不强制旧账、创伤或秘密。
- current_want 只对齐开场的一项诉求，可以承接已知目标，不预写后半段变化。pressure_engine 则补充个人为什么在意、怕被怎样对待或有哪些顾虑，不再复述任务或物品优缺点，不预设必须误解或反击。
- speech_logic 用一两句写称呼、接话方式和必要的表达边界，要呼应此人的经历与关系；换个人名字仍完全通用的说明就重写该条。不列口语流程或禁用语清单，不强制短句，不靠固定口头禅区分人物。允许情绪、语气词、犹豫和长短句。
- physical_habit 只写确有必要的一个表演习惯，否则为空。除 speech_logic 可两句外，各字段用一句，同一事实只写一处；小传解释人物怎样回应，不要求把每条习惯和顾虑写进对白或发展成新争端。交付前自检主要人物的 lived_context、pressure_engine、speech_logic 是否增加了原输入没有的人物依据，不以复述剧情代替补充，不为小传新设支线或预告成长结局。

<character_context>
{json.dumps(context, ensure_ascii=False, separators=(',', ':'))}
</character_context>""".strip()


def build_atomic_story_beats_prompt(
    story_core: dict[str, Any],
    characters: list[dict[str, Any]],
    *,
    shot_count: int,
    automatic_shot_count: bool,
    shot_count_min: int,
    shot_count_max: int,
) -> str:
    """Allocate the story's rhythm without writing any shot body."""

    count_contract = (
        f"在 {shot_count_min}-{shot_count_max} 个 shot 内按讲清因果所需决定总数，不把上限当目标。"
        if automatic_shot_count
        else f"总数严格为 {shot_count} 个 shot。"
    )
    core_context = {
        key: story_core.get(key)
        for key in ("summary", "genre_family", "comedy_tone", "request_contract")
        if story_core.get(key) not in (None, "")
    }
    core_context["destination"] = {
        key: (story_core.get("story_contract") or {}).get(key)
        for key in ("protagonist_want", "decisive_fact", "protagonist_choice", "protagonist_cost", "outcome")
        if (story_core.get("story_contract") or {}).get(key)
    }
    conflict_cast = [
        {key: character.get(key) for key in
         ("id", "name", "role", "lived_context", "current_want", "leverage")
         if character.get(key) not in (None, "")}
        for character in characters
    ]
    return f"""规划连续 beat，并分配 shot id。一个 beat 是一次有结果的交锋，不是固定数量的镜头。不要写台词，只输出 beat_ladder 和 shot_count_decision JSON。

{count_contract}
- 每个 beat 的 objective 只写双方当下各要对方做什么；move_and_countermove 只写本场出招与回应；turn 只写本场结束后新成立的后果。三个字段各用一两句，不重述人物小传、整条事件链或上一场已经完成的事。
- 一次决定、拒绝、承诺或承认，只安排在一个 beat 完成。后续必须呈现它的执行或后果，不能再问一次、再确认一次。需要酝酿时放在同一交锋内；只有出现足以改变选择的新情况，才再次讨论。
- 起草完按 turn 通读：若相邻两场只是把同一关系或选择换词表述，就合并；不同动作动词不等于不同情节。destination 是全剧落点，不能让每个 beat 都提前完成结局。
- 按交锋实际需要分配镜数，不按每场三镜凑齐。固定 shot 数时，可用动作、停顿和无台词反应展示后果，不得靠重复问答填满；自动镜数时直接减少多余镜头。
- 只用锁定的事实与人物，不增加新证据制造升级。专业事实只保留触发人物选择所需的内容，过程不能取代冲突。
- 把理解选择必需的人物关系、特殊规则或关键变故安排在首次影响选择的交锋里，让人物以质疑、求证或争执说出来；不能只靠道具小字、画外摘要补齐前提。普通动作仍可只用画面表达。
- beat_ladder.shot_ids 从 shot_001 起连续覆盖全部 shot，不能重复或遗漏。
- chosen_count 等于分配的 shot 总数；rhythm_profile 按实际节奏选择；short_pressure_line_shot_ids 此时留空，后续由真实台词计算。
- 不得改变锁定故事合同或人物。
- required_anchors 明确要求发生的事件，必须安排到具体 beat 中实际发生；不能只写在 summary，或以“准备回答、决定行动”代替用户要求的回答、行动与结果。最后一个 beat 必须完成应有的收束，而非停在正要开始。

<locked_story_core>
{json.dumps(core_context, ensure_ascii=False, separators=(',', ':'))}
</locked_story_core>
<locked_characters>
{json.dumps(conflict_cast, ensure_ascii=False, separators=(',', ':'))}
</locked_characters>""".strip()


def build_atomic_beat_shots_prompt(
    story_core: dict[str, Any],
    characters: list[dict[str, Any]],
    beat_ladder: list[dict[str, Any]],
    beat: dict[str, Any],
    *,
    spoken_unit_budget: int,
) -> str:
    """Write only one beat's preallocated shots."""

    expected_ids = [str(value) for value in beat.get("shot_ids", [])]
    # Each local writer needs the causal destination and immutable source
    # facts, not the full collection of global planning analyses.
    global_context = {
        "summary": story_core.get("summary"),
        "required_anchors": (story_core.get("request_contract") or {}).get("required_anchors", []),
        "story_contract": {
            key: (story_core.get("story_contract") or {}).get(key)
            for key in ("protagonist_want", "obstacle", "decisive_fact", "protagonist_choice", "outcome")
            if (story_core.get("story_contract") or {}).get(key)
        },
    }
    local_characters = [
        {key: character.get(key) for key in
         ("id", "name", "role", "lived_context", "current_want", "speech_logic", "never_says")
         if character.get(key) not in (None, "")}
        for character in characters
    ]
    beat_index = next((index for index, value in enumerate(beat_ladder)
                       if value.get("id") == beat.get("id")), -1)
    boundaries = {
        label: {key: beat_ladder[index].get(key) for key in ("objective", "turn")}
        for label, index in (("previous", beat_index - 1), ("next", beat_index + 1))
        if beat_index >= 0 and 0 <= index < len(beat_ladder)
    }
    return f"""先安排 current_beat 的行动和表演，在角色需要开口时写对白，再分配到指定的 {len(expected_ids)} 个 shot。只输出包含 shots 的 JSON；不得改变 shot id、全局事实或人物。

- 必须且只输出这些 id：{json.dumps(expected_ids, ensure_ascii=False)}。
- 先代入人物把这一场从头演到尾：每人此刻要对方做什么，对方刚说的话具体刺中了什么，接下来会怎么接。再按说话与表演节奏分镜，不能先给每个 shot 发一个知识点再让人物念出来。action 写可见表演，不写机位或抽象评价。
- 转折发生在整场交锋中，不要求每个 shot 都换姿态、抢道具或新增事实。允许同一动作延续、听完才回答、没说完被打断，以及不说话的反应；不得为填满镜数把同一次请求和拒绝换词重演。
- 这场必须兑现 current_beat.turn；用人物决定与后果推进，不用反复阅读、解释或免责说明填镜数。
- 全局合同明确要求本场发生的回应或行动必须真正演出，不能只写同意回答、准备行动。若这是最后一个 beat，应落实仍属于本场的结局，不把必要回答留到片外。
- 一个 shot 是一次不超过15秒的 H3 单镜头连续拍摄，只让一个角色说话；换人回答另起 shot，同一个角色可以连续说多句完整原话。听者可同框闭嘴反应，同场站位和道具状态延续，禁止段内切镜和正反打。允许平滑运镜和无对白表演；按容量增加片段，不压短台词。
- 台词先保证观众知道眼下争什么、为什么非要对方答应、拒绝会怎样。必要背景在首次影响选择时自然交代；不要求每句贡献新信息，允许人物围绕一件事说完整。
- 如果人物的选择依赖一种特殊规则、人物关系或刚发生的变故，用当下的质疑或回应交代必要前提；不要把前提全塞进 action 的道具文字，却让对白直接跳到选择。已经交代清楚的前提不再复述。
- 每次被拒绝后，要么换具体条件或筹码，要么实际行动或承受后果；不能连续几镜只求解释机会，对方也不能反复说查清楚再说。伏笔回收可以重复原话，但必须改变其含义或造成新的选择。
- 按人物 speech_logic 写有来有回的生活口语，允许语气词、改口、绕话与具体的请求。不要复述策划字段，不要双方都像项目汇报，也不要每句都压成结论。
- 普通回答、商量和熟人争执不能压成电报句。{_spoken_length_contract(spoken_unit_budget)}
- speaker 使用 character.id；visible_character_ids 登记整段镜头任意时刻出现的所有角色，包括无台词者、稍后入场者和回忆/投影人物，并包含说话人；不是首帧人物列表。
- current_beat 要接住前一 beat 的后果，并把局面交给后一 beat；相邻 beat 摘要只用于边界承接，不得越界代写。
- read_only_boundaries.previous.turn 已经成立，不能重新演一遍来确认；next.turn 尚未发生，不能提前兑现。已有决定在当前场景里用执行或后果承接。

<locked_story_core>
{json.dumps(global_context, ensure_ascii=False, separators=(',', ':'))}
</locked_story_core>
<locked_characters>
{json.dumps(local_characters, ensure_ascii=False, separators=(',', ':'))}
</locked_characters>
<read_only_boundaries>
{json.dumps(boundaries, ensure_ascii=False, separators=(',', ':'))}
</read_only_boundaries>
<current_beat>
{json.dumps(beat, ensure_ascii=False, separators=(',', ':'))}
</current_beat>""".strip()


def _spoken_length_contract(spoken_unit_budget: int) -> str:
    """Keep every planner path on the same natural spoken-length policy."""
    if spoken_unit_budget <= 0:
        return "每镜台词必须能在可用时长内自然说完。"
    hard_ceiling = spoken_unit_hard_ceiling(spoken_unit_budget)
    short_max = min(12, spoken_unit_budget)
    ordinary_low = min(12, spoken_unit_budget)
    return (
        f"每镜约 {spoken_unit_budget} 个汉字是自然朗读目标，不是截断线；"
        f"只有保全一个完整口语动作确有必要时才可到 {hard_ceiling} 字，绝不超过 {hard_ceiling} 字。"
        f"只有抢话、危险制止、紧急命令、即时否认和真正的短反应适合 2-{short_max} 字；"
        f"普通回答、追问、商量和熟人争执优先使用 {ordinary_low}-{spoken_unit_budget} 字、长短不齐的完整口语回合；"
        f"求人、解释条件或情绪转折可以超过目标，但仍须在 {hard_ceiling} 字内。"
        "每次开口必须完成此刻的言语动作，允许接话、改口、轻微重复和有作用的语气词；"
        "不得为了缩短而删掉主语、对象、动作、条件、承接词或体现关系远近的口语外壳。"
    )


def spoken_unit_hard_ceiling(spoken_unit_budget: int) -> int:
    """Match the production validator's safe 1.25x spoken-unit tolerance."""

    budget = max(0, int(spoken_unit_budget))
    return max(budget, (budget * 5 + 3) // 4)


def build_dialogue_screenplay_prompt(
    request: str,
    shot_count: int,
    *,
    automatic_shot_count: bool,
    shot_count_min: int,
    shot_count_max: int,
    spoken_unit_budget: int,
) -> str:
    """Build the compact structural pass before dialogue realization.

    This call locks story facts, speakers, actions, and line count.  A focused
    second call may improve wording and performance direction, while the later
    production compiler only adds the asset graph.
    """

    count_contract = (
        f"不要追随配置里的默认 {shot_count} 镜目标。先完成因果主线和对白攻防，再在 "
        f"{shot_count_min}-{shot_count_max} 个 shot 内由必要的动作、接话、反制、转折和听者反应决定镜数。"
        "一镜删掉后若局面、人物策略和首次观看的理解都不变，就删掉或合并；"
        "若一个关键因果必须靠省略主语、对象或反应才能塞下，就先增加必要镜头。"
        "超出容量时先删支线和术语，再增镜；不把上限当目标。"
        if automatic_shot_count
        else f"严格写 {shot_count} 个 shot。"
    )
    line_budget = _spoken_length_contract(spoken_unit_budget)

    return f"""你是短剧结构编剧。只完成故事骨架、人物冲突、动作节拍和对白意图；后续已有独立对白终稿调用负责生活口语、人物措辞和表演语气。不要处理参考图、镜头参数、H3、字幕、音色、片头或封面。只输出合法 JSON。

{DEFAULT_SPEAKING_CAST_GUIDANCE}

先把用户明确指定、不可被自由创作替换的内容写入 request_contract。adaptation_mode 只取 open_original、inspired_original 或 explicit_adaptation；required_anchors 只收用户明确指定的 character、relationship、setting、event、mechanism、style，不得把模型配置、shot 数、字幕、音频、片头、文件或其他生产要求列入。用户开放式要求“随便写一个故事”时输出空数组；不得把你自己创作的设定反写成用户约束。

先理解完整请求，再自主选择唯一 genre_family：general、horror、suspense、fantasy、workplace、family、romance、relationship、comedy。不要按单个关键词机械判断：以主要冲突怎样推进和怎样收束为准；异常逼近并迫使人物自保选 horror，证据追查选 suspense，陌生规则选 fantasy，权限责任选 workplace，亲属照顾与决定权选 family，伴侣信任边界选 romance，友情/搭档承诺站队选 relationship，笑点机制反噬选 comedy，均不主导才选 general。恐怖故事即使含追查或超自然元素，只要主要体验是威胁逐步逼近就选 horror。若其他主类型同时明确以笑点机制推进，comedy_tone=true，否则为 false；纯喜剧的 genre_family 直接选 comedy。story_shape 再用一句具体中文说明本故事实际采用的推进形状。

{_DIALOGUE_GENRE_STRUCTURE_GUIDE}

{_DRAMATIC_ENGINE_GUIDE}

创作顺序：先选择 dramatic_engine 并确定观众承诺、对手手里的“刀”、主角优势、升级阶梯和高潮兑现；再用一句话在内部确定“谁要对方现在做什么、为何不能答应、不解决会失去什么”；随后写紧凑人物小传和 4-6 段 beat_ladder；最后按不可合并的行动、反制、转折和听者反应决定 shots。beat_ladder 必须逐段落实 escalation_ladder，不能只在 dramatic_engine 里填写漂亮说明。下一段必须由上一段的行动后果触发换策略，不空降证据、人物或解法。

人物与故事：
- 用户明确的人物关系、物件身份、地点、事件、顺序和完成状态不可改写；反转只能改变其意义或责任。
- 用户要求“某人的故事”、点名某人作为主角或要求保留某个既有角色时，该人物必须以原名进入 characters，亲自参与核心行动，并出现在承载主因果链的 shots 中；不得只在 summary、request_contract、文件、新闻、屏幕或他人口中提到名字，却另造虚构角色替代其主角位置。用户点名的机构名称也必须原样保留，不能悄悄泛化为“某公司”。只有用户明确要求匿名、化名、影射或完全原创时才允许替换。
- 人物字段各写一句且只服务今天的选择。lived_context 留两条具体生活事实；pressure_engine 合并写清人物相信自己是谁、压力击中什么软肋、会怎样误听并换防御策略，不列心理学名词；speech_logic 写专属词汇、句式和反击方式；leverage 必须真能拒绝、拿走、曝光、拖延或要价。人物不得朗读小传。
- story_contract 是因果底线：主角亲自推动结局并付出具体代价；defense_break 写既有防御被哪个已建立的人、物或旧话击穿；setup 在前半段出现，payoff 由人物主动使用并改变控制权。结尾确认眼前事件，不总结主题。
- 每个 beat 至少有一次改变选择的可见出招或反制。shot.action 写从刺激开始、到镜末状态改变的一段可演动作，不写机位、抽象情绪或新支线。
- 巧合最多负责相遇或引爆，不能同时提供证据和解法。
- 人群可以作为静默背景；人群中若有人发言，必须在 characters 中提前建立一名有固定 id、姓名或明确身份的单人代表，并让 dialogue.speaker 指向该代表。禁止用“顾客们、村民、同事们、围观者”等群体 character 直接承担台词。

台词与节奏：
- 每条 dialogue 先确定一个言语动作；text 只写清楚、可说出口的工作台词，不在本调用追求金句或逐字润色。后续终稿会锁定 speaker、事实和行数后统一完善人话、人物口吻与表演语气。
- text 是可供终稿改写的完整工作台词：内部确认它接住的上一句具体词或上一镜动作，并且最多新增一个事实、条件或决定，但不要把这些分析另设字段输出。说清对象、动作与条件即可；已经说清的事实或请求不换词复述，被拒后改用条件、筹码或行动，而不是把同一句压得更短。
- 输出前在内部为每个 shot 建立三项“对白节拍账本”：本镜首次增加的信息、说话人采用的策略、本镜结束时改变的局面。不要输出账本；但若两镜的三项实质相同，必须合并其中一镜，或把后镜改成 silent_action。不得用不同措辞重复同一指控、辩解、请求或结论。
- 同一个问题只能完整问一次，同一个辩解也只能完整说一次。再次交锋必须带来已经由故事事件支持的新证据、新条件、新代价、站队变化或当场决定；只提高语气、换近义词、再次点名人物，均不算升级。必要的回扣只能把旧话当作武器改变当前选择，不能再次向观众解释旧信息。
- 只听 speaker 和 text，观众应逐步听懂主要关系、眼前争夺、关键变化和结果；不要一次讲完背景。完成态只由最有资格的人确认一次。
- 每句只做一个主要关系动作并逼出下一步；私人旧账说出口必须立刻改变谁能要求谁。人物可以回避、打断或误读，但不能各说各的、互念已知背景或轮流解释内心。
- 反常身份或规则必须分别经历“不信/误解 -> 试探 -> 证据或后果 -> 改变行动”，并把反应计入必要镜数；前三镜只建立主要关系、眼前阻力和最多一条陌生机制。
- 每个 shot 是不超过15秒的 H3 单镜头连续拍摄，最多一个说话人；换人回答另起 shot，不以镜数压短原话。允许同一人连续说多句、无对白表演和多人同框的静默反应；保持同场人物位置和动作结果，不重演已完成动作。允许有依据的平滑运镜，禁止内部切镜和正反打。
- short_pressure_line_shot_ids 只标写真正需要抢话、拒答、追问或紧急命令的镜头，可以为空；不得为了制造节奏配额故意把完整人话切短。
- {line_budget}
- 允许沉默，重要打击后优先用动作反应；表演语气由下一阶段结合人物压力机制统一生成。

beat_ladder.shot_ids 连续覆盖全部 shots 且不重复；chosen_count 等于 shots 数量；shot_count_decision 不输出决策解释；shot.id 从 shot_001 连续递增；speaker 使用 characters.id；visible_character_ids 登记整段镜头任意时刻出现的所有角色，包括无台词者、稍后入场者和回忆/投影人物，并包含说话人，不是首帧人物列表。dialogues 只输出 speaker 和 text。不输出解释、候选或生产字段。

<user_request>
{request.strip()}
</user_request>
""".strip()


def build_canvas_compiler_prompt(
    request: str,
    screenplay: dict[str, Any],
    *,
    reference_image_budget: int | None = None,
    video_reference_image_budget: int | None = None,
) -> str:
    """Compile an immutable screenplay into the existing production graph."""
    from shortdrama_pipeline.planning.production_state import INITIAL_STATE_INSTRUCTION, STATE_UPDATES_INSTRUCTION

    brief = asset_compiler_brief(screenplay)
    authored_boundaries = bool(screenplay.get("shots")) and all(
        isinstance(shot.get("start_state"), dict) and isinstance(shot.get("end_state"), dict)
        for shot in screenplay["shots"])
    boundary_rule = (
        "start_state/end_state 已锁定，opening_frame.description、subject_ids、absent_subject_ids 由程序回填，不输出这些字段。"
        "subject_visibility按start_state.subject_ids固定顺序逐人填{visibility:可见范围,is_support:是否陪衬}，不填ID、不复述穿戴，无人则[]。"
        "initial_positions覆盖首帧人物与新入场者；连续人物保持原位，仅原位与明示开场冲突时修正，并加"
        "handoff:{previous_end:前镜结尾依据,current_start:本镜开头依据}，按语义判断并简述，可转述。"
        if authored_boundaries else
        "旧剧本没有完整起止状态，按原动作推导 opening_frame.description；"
        "subject_ids 仅列此刻可见者，absent_subject_ids 列本镜稍后入画或显现者；两者不重叠、合起来覆盖整镜人物。"
        "subject_visibility 只描述 subject_ids 的可见部位、朝向和景别，不复述穿戴，无人则 []。"
    )
    budget_rule = (
        f"每张首帧最多{reference_image_budget}张资产参考，场景、每位入画人物、每件独立可见道具各占一张。"
        + ("首帧人物由剧本锁定，不在本阶段删人；用取景排除非关键陪衬道具，保留原动作及必需物件。"
         if authored_boundaries else
         "保留说话人和动作参与者及必需物件，用取景将无关陪衬置于画外；画外不等于消失，状态仍继承。")
        + "不以删身份、改动作或站位凑数。"
        if reference_image_budget is not None else ""
    )

    video_budget_rule = (
        f"视频额外参考最多{video_reference_image_budget}张：整镜每人一张身份图，首帧外必要道具各一张；不能靠删必要引用或提前画出结果凑数。"
        if video_reference_image_budget is not None else ""
    )
    support_rule = (
        "人物主次只填is_support，support_subject_ids由程序绑定、不输出；道具陪衬填support_prop_ids，只能来自opening_frame.prop_ids。"
        if authored_boundaries else
        "陪衬填support列表，只列首帧可见ID，不含稍后入画者。"
    )

    return f"""根据定稿剧本补齐生产资产、空间布局和首帧状态，按 schema 只返回生产资产和必要补丁。故事、台词、动作和 shot 顺序由程序保留，不改写；制作要求不变成剧情道具，不输出分析或 H3 指令。

人物与素材
人物外貌及 voice 写基础音色，服从既定身份、年龄、性别及参考图；主要人物能明确区分，亲属也不复制。visual_spec.age_en 同时约束外貌和声音，不统一年轻化或老化，voice 不随剧情重定义。用户年龄优先；原创缺省年龄可选定，现实或参考身份未知时填 unknown。各形态分别登记，identity_id 仅关联身份；visual_treatment_en 只写明确的透明度、质感和局部效果，不凭“回忆”等标签猜特效。
道具按剧情实体登记，不复制来解空间冲突。同一物只有一套外观；wardrobe 只写人物首次出现时的基准服装，后续穿脱、持有和开合写逐镜状态，不混入人物参考图。场景是无演员的可复用空景；independent_prop_ids 列另有参考图、空景中须留空的剧情道具，普通陈设不列入。art_style 简述共同媒介、色彩、材质和光线，各字段不重复。
intro 的标题20字以内，hook 引出冲突，旁白不念标题、不剧透；仅需第二个可见事实支持标题时填 cover_support_action。

布局与首帧
同场共用scene_id，先安排落点再选机位；换机位不换位。station_id按固定地标定义单人位，不用临时活动命名，姿势不另建位；多人分用邻位。首帧描述、构图与承接后的站位须一致。initial_positions登记首帧或入场落点，登记不表示已经入画；moves只记本镜原动作的终点，每人最多一项，仅实际入画者。
首帧是第0秒，服从原开场，默认承接前镜；不提前后续动作、人物或道具，保留通道。{boundary_rule}
shots.props 只列本镜实际入画或操作的道具，不抄全场库存；opening_frame.prop_ids 是其中首帧可见者，名单变化列全。{budget_rule}{video_budget_rule}
composition 补充取景和剧情必需证据，不重复人物与物件状态，不新增普通姿势或精确距离限制；说话人嘴部可见，其他人按原构图取景，不凑全员正脸。载体内影像靠取景辨认，不放大原型。{support_rule}描述和状态使用人名与自然语言，不把内部编号当成画面文字。

状态补丁
shots按原id回填。“新场起点”即使复用场景，也给全scene_id、props、整镜人物initial_positions及必要初态；后续省略scene_id或props即承接上镜。
{INITIAL_STATE_INSTRUCTION}{STATE_UPDATES_INSTRUCTION}

用户需求（区分故事事实与制作要求，后者不得实体化为剧情资产）：
{request.strip()}

定稿剧本：
{brief}
""".strip()


def _strip_raw_json_control_chars(value: Any) -> Any:
    """Remove raw C0 controls accepted by ``json.loads(strict=False)``.

    Model gateways occasionally return an otherwise valid structured object
    with one literal newline, tab, or other C0 byte inside a JSON string.  Such
    a byte is a transport/escaping defect, not a reason to resample the story.
    Keep this repair deliberately narrow: structure and all downstream plan
    validation remain unchanged.
    """
    if isinstance(value, str):
        return re.sub(r"[\x00-\x1f]+", " ", value)
    if isinstance(value, list):
        return [_strip_raw_json_control_chars(item) for item in value]
    if isinstance(value, dict):
        cleaned: dict[Any, Any] = {}
        for key, item in value.items():
            clean_key = _strip_raw_json_control_chars(key)
            if clean_key in cleaned and clean_key != key:
                raise ValueError("JSON control-character repair created a duplicate key")
            cleaned[clean_key] = _strip_raw_json_control_chars(item)
        return cleaned
    return value


def _loads_json_with_local_control_char_repair(text: str) -> Any:
    """Parse strict JSON, repairing only literal controls inside strings."""
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        if "Invalid control character" not in str(error):
            raise
        return _strip_raw_json_control_chars(json.loads(text, strict=False))


def parse_canvas_draft_json(raw_text: str, *, dialogue_driven: bool = False) -> StoryPlan:
    """Parse the lightweight canvas contract without final-production validation."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    elif not text.startswith("{"):
        text = _extract_json_object(text)
    plan = StoryPlan.from_dict(_loads_json_with_local_control_char_repair(text))
    if dialogue_driven:
        # These fields are deterministic and therefore deliberately absent
        # from the compact model contract.  Hydrating them locally saves the
        # model from spelling out the same empty/default values for every
        # shot without changing any authored story, dialogue, asset binding,
        # duration, or reference image.
        plan.subtitle_language = "zh"
        plan.voiceover_language = "zh"
        for shot in plan.shots:
            shot.narration = ""
            shot.narration_en = ""
            shot.frame_type = (
                "lip_sync"
                if any(str(line.text or "").strip() for line in shot.dialogues)
                else "nonverbal_insert"
            )
        plan.dialogue_strategy["mode"] = "dialogue_driven"
        plan.dialogue_strategy["scale_module"] = story_dialogue_scale(len(plan.shots))
    plan.validate()
    return plan


def story_plan_json_schema_hint(target_aspect_ratio: str = "16:9") -> dict[str, Any]:
    target_aspect_ratio = str(target_aspect_ratio or "16:9").strip() or "16:9"
    return {
        "title": "短视频标题：20字以内，准确、具体并点明故事冲突",
        "request": "用户原始请求",
        "summary": "故事梗概",
        "subtitle_language": "zh/en，表示双语字幕的主语言，默认 zh",
        "voiceover_language": "必须与 subtitle_language 一致；TTS 只按这个语言朗读一次",
            "intro": {
                "cover_title": "8-16字高点击冲突标题：关系/身份、具象人或物、强动作/代价至少占两项，藏最终反击和结局",
                "hook": "开场钩子，一句话说明最吸引人的冲突或反转，不剧透完整结局",
                "narration": "最终开场片段朗读的旁白；直接进入危机或反常结果，不复述标题",
                "narration_en": "intro.narration 的自然英文翻译；如果 voiceover_language=en，会用于 TTS 和字幕",
                "flashback_shot_ids": ["shot_003", "shot_008", "shot_015"],
                "ending_on_cover": True,
            },
        "narration_arc": {
            "setup": "前 1-2 镜旁白要交代谁、日常/眼前任务、关键物/规则、失败后果",
            "rise": "中前段旁白要让压力逐步变大，并说明每次选择的后果",
            "turn": "中后段旁白要接住误判或证据，形成反转",
            "payoff": "结尾旁白要回收前文伏笔，交代主线代价的结果，完成情绪回收，并留下一个短钩子",
            "core_goal": "主角从头到尾最想完成的一件事",
            "core_obstacle": "一直挡住主角的主要阻碍",
            "core_stakes": "失败会造成的具体后果",
            "antagonist_stakes": "阻碍者压制主角的具体利益原因：名额、奖励、职位、证据、脸面或资源会被主角影响",
            "anchor_terms": ["主角简称", "核心目标", "关键物", "反派/阻碍", "主线代价"],
            "continuity_rule": "每个分镜旁白都要复用 anchor_terms，并接住上一镜结果再推进下一步",
            "setup_ladder": ["主角是谁", "平时处境", "关键物/规则的普通解释", "重要关系", "眼前危机", "失败后果"],
            "plain_terms": {"专有名词": "用普通话解释它是什么、有什么用、为什么重要"},
            "relationship_beats": {"重要关系": "一个具体旧恩、亏欠、承诺、旧物或共同经历，说明为什么主角在乎"},
            "rule_reveal_plan": ["用动作、物件反应或现场结果显现规则/奖励/惩罚，不用纯讲解"],
            "dramatic_question": "观众从开头一直想追下去的问题，例如主角会不会守住关键目标、骗局什么时候露馅、被误解的人能否翻身",
            "mini_turns": ["每 3-5 镜一次的小起伏：期待 -> 误判/选择 -> 反证/代价 -> 新问题"],
            "emotion_ladder": ["侥幸", "犹豫", "慌张", "清醒", "反击", "回收"],
            "sensory_motifs": ["反复出现的触感、声音、颜色、物件动作或短句，用来让旁白更有现场感"],
            "cliffhanger_rule": "每镜结尾尽量留下一个具体问题、危险、误会或下一步动作，不要把这一镜讲成封闭总结",
        },
        "perspective_plan": {
            "mode": "third_person/first_person",
            "narration_person": "third_person/first_person",
            "pov_subject_hint": "如果是第一人称，写主角或叙述者是谁；否则为空",
            "narrator_identity": "全片唯一叙述者身份",
            "pronoun_policy": "正文允许和禁用的代词；引号内对白除外",
            "switch_policy": "默认禁止切换叙述人称",
            "visual_rules": [
                "第一人称时镜头代表主角视线，常看到自己的手、袖口、影子、持有道具和对方反应",
                "只有镜子、倒影、屏幕、照片、封面或短暂反打允许看到主角正脸/全身",
            ],
            "continuity_rules": [
                "保持同一个我、同一套手部/服装/道具线索和同一组主线称呼",
                "相邻镜头的目光方向、手上道具和空间位置要能连续起来",
            ],
            "allowed_exceptions": ["封面海报", "镜中倒影", "短暂反打"],
        },
        "narration_voice": "整支视频唯一旁白音色；第一人称默认写 POV 主角本人的年龄感、性别/气质、情绪张力和口播节奏，不写 voice_id",
        "narration_style": {
            "voice_profile": "mandarin_shortdrama_male",
            "base_tags": ["conversational storyteller", "dynamic pacing"],
            "speed": 1.12,
            "stability": 0.35,
            "style": 0.75,
            "note": "全片统一音色，按剧情做现代评书式轻重缓急；不要输出 voice_id",
        },
        "highlights": ["亮点1", "亮点2"],
        "reference_images": ["用户提供的全局画风参考图原始路径；没有则空数组"],
        "art_style": {
            "base_style": "基础画风",
            "visual_description": "只描述画面媒介、材质、色彩和光线，不包含表演、语速或情绪强度",
            "i2v_description_en": "One or two natural English sentences defining only visual style, materials, color, lighting, and continuity; no acting direction",
            "prompt_prefix": "追加到所有图片 prompt 前面的统一风格词",
            "negative_prompt": "负面词",
            "aspect_ratio": target_aspect_ratio,
        },
        "subjects": [
            {
                "id": "subject_id",
                "name": "主体名称",
                "role": "一句话写清剧情身份、关系和功能",
                "visual_spec": {
                    "gender": "原创人类未指定时选male/female；用户要求中性时保留，现实或参考身份未知不猜",
                    "voice_gender": "声音选角，人类默认与gender一致，非人类也可选男声或女声",
                    "age_en": "同一外貌与声音选角年龄，未知不猜",
                    "appearance": "年龄、性别、身高、体型、肤色、脸型、瞳色、发型和发色",
                    "wardrobe": "服装、鞋帽和配饰",
                    "features": "少量稳定身份标记和必要的视觉气质",
                },
                "voice_profile": {
                    "voice_zh": "直接用于ElevenLabs的简短中文，包含录音语言、已定年龄和声音性别、具体音质与自然节奏，220字以内",
                    "gender": "copy visual_spec.voice_gender",
                    "age_en": "copy visual_spec.age_en",
                    "casting_en": "Original fictional casting archetype, not a real person imitation",
                    "sound_en": "Stable pitch range and distinctive vocal texture",
                    "delivery_en": "Characteristic baseline rhythm and articulation without forcing every line to stay calm, even or restrained",
                    "range_en": "Broad contrasting emotional range and one repeatable vocal signature",
                },
                "reference_images": ["用户明确提供给该主体的本地图片原始路径；没有则空数组"],
            }
        ],
        "props": [
            {
                "id": "prop_id",
                "name": "道具名称",
                "role": "一句自然语言写清道具的剧情作用、来源和用途，不写镜头词",
                "appearance": "一段自然语言写清稳定外形、材质、颜色、相对尺寸和标志、文字、划痕、发光纹路等独特标记",
                "reference_images": ["用户明确提供给该道具的本地图片原始路径；没有则空数组"],
            }
        ],
        "scenes": [
            {
                "id": "scene_id",
                "name": "场景名称",
                "description": "一段自然语言写清地点、时间、空间尺度、主要结构、材质和环境物件",
                "layout": "前景、中景、背景及入口、出口、中心轴等固定空间关系",
                "atmosphere": "光线来源、色调、天气和情绪氛围",
                "reference_images": ["用户明确提供给该场景的本地图片原始路径；没有则空数组"],
            }
        ],
        "shots": [
            {
                "id": "shot_001",
                "act": "第1幕：起点",
                "scene_id": "scene_id",
                "title": "分镜标题",
                "description": "这一镜发生的事件，服务画面规划，不写成口播稿",
                "narration": "这一镜最终朗读并显示的旁白字幕；讲清楚优先，不设固定字数；开头介绍镜可以多讲一点；优先保留用户输入里的 Narration/旁白/解说词",
                "narration_en": "shot.narration 的自然英文翻译；如果 voiceover_language=en，会用于 TTS 和字幕",
                "perspective": "这一镜视角；第一人称模式写 POV 主体、可见手/袖口/道具/倒影和看向目标；普通模式写第三人称电影镜头",
                "composition": "一句话构图设计",
                "camera": "一句话运镜调度",
                "visual_directive": {
                    "shot_size": "远景/全景/中景/近景/特写",
                    "angle": "平视/俯拍/仰拍/主观视角",
                    "focus": "画面重点",
                    "lighting": "这一镜的光线",
                    "emotion": "这一镜的情绪",
                    "action_moment": "首图截取的动作瞬间",
                    "continuity_from_previous": "布尔值；仅当本镜必须直接继承上一镜的精确动作、构图或物体状态时为 true；仅同场景必须为 false",
                    "pov_subject_id": "第一人称时填写叙述者/主角 subject_id；普通模式可为空",
                    "pov_visible_body_cues": "第一人称时画面可见的手、袖口、影子、持有道具或倒影线索",
                    "pov_target": "第一人称时主角正在看向的人、物或危险",
                    "embedded_subject_ids": ["只出现在屏幕/照片/投影/镜面/反射内部的 subject_id；没有则为空数组"],
                },
                "i2v_direction_en": {
                    "event": "Natural English description of the visible event",
                    "composition": "Natural English description of subject positions and environment",
                    "camera": "Natural English camera movement with speed and amplitude when relevant",
                    "performance": "Observable expressions, gestures, reactions, and object interaction concurrent with dialogue",
                    "lighting": "Natural English lighting description",
                    "ending_state": "The final visible state after the last spoken line",
                },
                "subjects": ["subject_id"],
                "props": ["prop_id"],
                "dialogues": [
                    {
                        "speaker": "稳定角色名",
                        "text": "自然中文短台词",
                        "text_en": "语义对应的自然英文短台词",
                        "voice": "全片稳定的角色声线描述，不要 voice_id，不写当前句情绪",
                        "voice_en": "Natural English description of the same stable age, timbre, and vocal character; do not describe this line's temporary emotion",
                        "delivery": "dialogue/monologue",
                        "intent": "这一句要从对方手中争取什么或改变什么",
                        "performance_tags": ["起始状态", "落点状态"],
                        "performance": {
                            "emotion_start": "开口时可听见的状态",
                            "emotion_turn": "句中因哪个意思发生转折",
                            "emotion_end": "句尾落到的状态",
                            "pace": "哪里快、哪里慢，避免全句匀速",
                            "emphasis": ["需要重读的词"],
                            "pause": "在哪个词前后短暂停顿，以及停顿作用",
                            "energy": "brief natural-language delivery intensity; may remain steady",
                            "pitch": "Audible pitch movement across the line; do not keep it flat",
                            "volume": "Audible volume contour tied to exact words",
                            "breath": "Breath behavior tied to the thought turn"
                        }
                    }
                ],
                "image_prompt": "额外首图限制，只补充这一帧可见内容；不要复述 description/composition/camera/visual_directive；一次性角色、道具、环境细节可写在这里；可为空字符串",
                "video_prompt": "后续视频动作、镜头变化、表演提示词；只写物理可观察动作，不写内心活动、字幕、BGM",
                "editorial_beat": {
                    "scene_unit": "连续戏剧场的稳定 ID；同一场内通常连续 3-6 镜",
                    "beat_role": "establish/attack/reaction/evidence/counter/decision/consequence/punchline",
                    "visual_change": "相对上一镜明确改变的景别、视点、主体或证据焦点",
                    "incoming_action": "上一镜哪个动作、台词或结果直接触发本镜",
                    "outgoing_action": "本镜末尾推动下一镜的动作、问题或决定",
                    "power_before": "本镜开始时谁掌握主动权以及凭什么",
                    "power_after": "本镜结束时主动权如何变化；无变化则应合并",
                    "new_information": "本镜唯一新增的信息或反应确认的事实",
                },
                "montage_beats": [
                    {
                        "id": "beat_01",
                        "description": "旁白这一小段对应的唯一可见瞬间",
                        "subjects": ["这一帧实际可见的 subject_id；没有则为空数组"],
                        "props": ["这一帧实际可见且需保持外观的 prop_id；没有则为空数组"],
                        "composition": "相对前一个 beat 明确变化的景别、视点或证据焦点",
                        "emphasis": "本 beat 对齐的旁白短语或语义落点",
                        "image_prompt": "仅补充这一关键帧独有的可见限制",
                        "duration_weight": 1.0,
                        "motion_style": "zoom_in_center/zoom_out_center/pan_left_to_right/pan_right_to_left",
                        "transition": "cut/dissolve/flash",
                    }
                ],
                "transition_to_next": {
                        "type": "fade/dissolve/fadefast/fadeslow/fadeblack/fadewhite/hblur/wipeleft/wiperight/wipeup/wipedown/wipetl/wipetr/wipebl/wipebr/slideleft/slideright/slideup/slidedown/smoothleft/smoothright/smoothup/smoothdown/coverleft/coverright/coverup/coverdown/revealleft/revealright/revealup/revealdown/circleopen/circleclose/radial/rectcrop/zoomin；最后一镜用空对象",
                    "reason": "为什么这个转场适合从当前镜头切到下一镜",
                },
                "narration_delivery": ["urgent", "dramatic"],
                "music_cue": {
                    "mood": "warm/curious/light/tense/suspense/triumphant/sad/reflective",
                    "energy": "low/mid/high",
                    "purpose": "配乐变化服务的剧情节点",
                },
                "sound_cue": {
                    "ambience": "与场景一致的低强度持续环境底噪",
                    "effects": ["与可见动作同步的具体物理声音，最多三个"],
                    "intensity": "low/mid/high",
                    "dialogue_priority": "对白在混音中保持清楚靠前",
                },
                "sound_cue_en": {
                    "ambience": "Concise English description of continuous scene ambience",
                    "effects": ["Up to three concrete physical sounds synchronized with visible actions, in English"],
                    "intensity": "low/mid/high",
                    "dialogue_priority": "English mixing direction that keeps dialogue clear",
                },
                "duration_seconds": 4.0,
                "frame_type": "normal/lip_sync/action",
                "reference_images": ["用户明确要求该镜头参考的本地图片原始路径；没有则空数组"],
            }
        ],
    }


def parse_plan_json(raw_text: str, *, dialogue_driven: bool = False) -> StoryPlan:
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    elif not text.startswith("{"):
        text = _extract_json_object(text)
    data = _loads_json_with_local_control_char_repair(text)
    plan = StoryPlan.from_dict(data)
    if dialogue_driven:
        plan.dialogue_strategy.setdefault("mode", "dialogue_driven")
    plan.validate()
    validate_generated_plan_fields(
        plan,
        require_bilingual_narration=not dialogue_driven,
        require_detailed_performance=not dialogue_driven,
    )
    return plan


def validate_generated_plan_fields(
    plan: StoryPlan,
    *,
    require_bilingual_narration: bool = True,
    require_detailed_performance: bool = True,
) -> None:
    missing: list[str] = []
    validate_subject_casting_fields(plan)
    if str(getattr(plan, "subtitle_language", "") or "").strip() not in {"zh", "en"}:
        missing.append("subtitle_language")
    if str(getattr(plan, "voiceover_language", "") or "").strip() not in {"zh", "en"}:
        missing.append("voiceover_language")
    if (
        str(getattr(plan, "subtitle_language", "") or "").strip()
        != str(getattr(plan, "voiceover_language", "") or "").strip()
    ):
        missing.append("voiceover_language must match subtitle_language")
    perspective = plan.perspective_plan if isinstance(plan.perspective_plan, dict) else {}
    if not str(perspective.get("mode") or "").strip():
        missing.append("perspective_plan.mode")
    if require_bilingual_narration and not str(plan.intro.narration_en or "").strip():
        missing.append("intro.narration_en")
    dialogue_strategy = plan.dialogue_strategy if isinstance(plan.dialogue_strategy, dict) else {}
    dialogue_driven = str(dialogue_strategy.get("mode") or "").strip() == "dialogue_driven"
    for shot in plan.shots:
        shot_id = shot.id or "shot"
        if require_bilingual_narration and not dialogue_driven and not str(shot.narration_en or "").strip():
            missing.append(f"{shot_id}.narration_en")
        if dialogue_driven and (
            str(shot.narration or "").strip() or str(shot.narration_en or "").strip()
        ):
            missing.append(
                f"{shot_id}.narration/narration_en must be empty in dialogue_driven mode"
            )
        if not str(shot.perspective or "").strip():
            missing.append(f"{shot_id}.perspective")
        for index, dialogue in enumerate(shot.dialogues, start=1):
            if not str(dialogue.text or "").strip():
                continue
            if not str(dialogue.speaker or "").strip():
                missing.append(f"{shot_id}.dialogues[{index}].speaker")
            if not has_cjk_text(dialogue_chinese_caption(dialogue)):
                missing.append(f"{shot_id}.dialogues[{index}].text_zh Chinese subtitle translation")
            if not str(dialogue.text_en or "").strip():
                missing.append(f"{shot_id}.dialogues[{index}].text_en")
            elif not has_latin_text(dialogue.text_en):
                missing.append(f"{shot_id}.dialogues[{index}].text_en must be English")
            if not dialogue_driven:
                continue
            prefix = f"{shot_id}.dialogues[{index}]"
            if not str(dialogue.intent or "").strip():
                missing.append(f"{prefix}.intent")
            if not dialogue.performance_tags or len(dialogue.performance_tags) < 2:
                missing.append(f"{prefix}.performance_tags (start and end)")
            if not require_detailed_performance:
                continue
            performance = (
                dialogue.performance if isinstance(dialogue.performance, dict) else {}
            )
            required_performance_fields = (
                "emotion_start",
                "emotion_turn",
                "emotion_end",
                "pace",
                "energy",
            )
            for field in required_performance_fields:
                value = performance.get(field)
                if field == "energy":
                    if not str(value or "").strip():
                        missing.append(f"{prefix}.performance.energy")
                elif not str(value or "").strip() or not has_latin_text(value):
                    missing.append(f"{prefix}.performance.{field} (English)")
    if missing:
        preview = ", ".join(missing[:12])
        suffix = "" if len(missing) <= 12 else f", ... +{len(missing) - 12}"
        raise ValueError(f"planner output omitted required generated fields: {preview}{suffix}")


def validate_reusable_scene_graph(plan: StoryPlan) -> None:
    """Reject a shot-per-scene asset graph before requesting any images."""

    shot_count = len(plan.shots)
    if shot_count < 10 or not plan.scenes:
        return

    scene_ids = {str(scene.id or "").strip() for scene in plan.scenes}
    scene_ids.discard("")
    usage: dict[str, int] = {scene_id: 0 for scene_id in scene_ids}
    shot_id_by_scene: dict[str, set[str]] = {}
    for shot in plan.shots:
        scene_id = str(shot.scene_id or "").strip()
        if scene_id not in usage:
            continue
        usage[scene_id] += 1
        shot_id_by_scene.setdefault(scene_id, set()).add(str(shot.id or "").strip())

    used = {scene_id: count for scene_id, count in usage.items() if count > 0}
    if len(used) < 10:
        return
    one_shot_count = sum(1 for count in used.values() if count == 1)
    shot_named_count = sum(
        1
        for scene_id, shot_ids in shot_id_by_scene.items()
        if len(shot_ids) == 1 and scene_id in shot_ids
    )
    minimum_pathological_count = max(10, math.ceil(shot_count * 0.65))
    shot_per_scene = (
        len(used) >= minimum_pathological_count
        and one_shot_count / len(used) >= 0.75
    )
    mirrored_shot_ids = shot_named_count >= minimum_pathological_count
    if not (shot_per_scene or mirrored_shot_ids):
        return
    raise ValueError(
        "Scene reuse contract failed: production compiler created "
        f"{len(used)} used scene assets for {shot_count} shots; "
        f"{one_shot_count} are used once and {shot_named_count} mirror a shot id. "
        "Consolidate continuous physical locations into reusable scene masters; "
        "keep shot-local zones, framing, blocking, weather progression and state "
        "changes in the shot rather than creating one scene asset per shot."
    )


def validate_subject_casting_fields(plan: StoryPlan) -> None:
    """Validate explicit casting fields; the model owns prose consistency."""
    failures: list[str] = []
    valid_origins = {"originalfictional", "userprovided", "realperson", "referenceimage"}
    specified_genders = {
        "male", "female", "androgynous", "man", "woman", "masculine", "feminine",
        "男", "男性", "女", "女性", "中性",
    }
    for subject in plan.subjects:
        visual = subject.visual_spec if isinstance(subject.visual_spec, dict) else {}
        form = re.sub(r"[\s_-]+", "", str(visual.get("form") or "human")).casefold()
        if form not in {"human", "person", "人物", "人类"}:
            continue
        origin = re.sub(r"[\s_-]+", "", str(visual.get("casting_origin") or "")).casefold()
        gender = re.sub(r"[\s_-]+", "", str(visual.get("gender") or "")).casefold()
        prefix = f"subject {subject.id or subject.name or '<unknown>'}"
        if origin not in valid_origins:
            failures.append(f"{prefix}.visual_spec.casting_origin")
        elif origin == "originalfictional" and gender not in specified_genders:
            failures.append(f"{prefix}.visual_spec.gender must be explicit for original_fictional")
    if failures:
        raise ValueError("planner output has ambiguous character casting: " + ", ".join(failures))



def has_cjk_text(value: Any) -> bool:
    return bool(re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", str(value or "")))


def has_latin_text(value: Any) -> bool:
    return bool(re.search(r"[A-Za-z]", str(value or "")))


def parse_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if "\n" in text:
            text = text.split("\n", 1)[1].strip()
        if text.startswith("json"):
            text = text[4:].strip()
    elif not text.startswith("{"):
        text = _extract_json_object(text)
    data = _loads_json_with_local_control_char_repair(text)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


def _extract_json_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        raise json.JSONDecodeError("no JSON object found", text, 0)
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    raise json.JSONDecodeError("unterminated JSON object", text, start)
