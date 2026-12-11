"""Dialogue direction, candidate selection, and review orchestration."""
from __future__ import annotations

import json
import re

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shortdrama_pipeline.core.io_utils import ensure_dir, write_json
from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.planning.context import recalculate_planned_shot_durations
from shortdrama_pipeline.planning.planner import parse_json_object, story_dialogue_scale
from typing import Any
from .planning_support import (
    DEFAULT_DIALOGUE_TABLE_READ_SKILL_PATH,
    _apply_exact_spoken_naturalness_repair,
    _canvas_draft_request_fingerprint,
    _cover_title_report_still_grounded,
    _dialogue_post_review_allows_final_line_repair,
    _dialogue_repair_issue_codes,
    _dialogue_repair_issue_scopes,
    _dialogue_repair_target_shot_ids,
    _dialogue_review_allows_local_repair,
    _dialogue_review_requires_post_repair_review,
    _merge_dialogue_quality_errors,
    _prompt_skill_body,
    _targeted_dialogue_repair_rules,
)
from .transport import _extract_text


class DialogueDirectionMixin:

    def _direct_dialogue_story(
        self,
        plan: StoryPlan,
        request: str,
        options: dict[str, Any],
    ) -> None:
        """Polish one existing table read with a compact screenwriting skill.

        The planner's dialogue is the draft. The polisher returns only changed
        lines, so unchanged material is neither regenerated nor billed again.
        Structural and speaker invariants remain deterministic code checks.
        """
        if not bool(options.get("dialogue_director_enabled", True)):
            return
        if len(plan.shots) < 3 or not any(shot.dialogues for shot in plan.shots):
            return

        configured_skill_path = options.get("dialogue_skill_path") or self.config.get(
            "dialogue_skill_path"
        )
        skill_path = Path(
            str(configured_skill_path or DEFAULT_DIALOGUE_TABLE_READ_SKILL_PATH)
        ).expanduser()
        skill_text = (
            _prompt_skill_body(skill_path)
            if configured_skill_path
            else _prompt_skill_body(skill_path)
        )
        source_shots = [
            {
                "shot_id": shot.id,
                "scene_id": shot.scene_id,
                "event": shot.description,
                "dialogues": [
                    {
                        "speaker": line.speaker,
                        "text": line.text,
                        "intent": line.intent,
                        "performance_tags": list(line.performance_tags),
                    }
                    for line in shot.dialogues
                ],
            }
            for shot in plan.shots
        ]
        source_strategy = plan.dialogue_strategy if isinstance(plan.dialogue_strategy, dict) else {}
        compact_strategy = {
            key: source_strategy[key]
            for key in (
                "story_engine",
                "story_contract",
                "scene_game",
                "character_verbal_engines",
                "payoff",
            )
            if key in source_strategy
        }
        director_input = {
            "user_request": request,
            "title": plan.title,
            "summary": plan.summary,
            "characters": [
                {"id": subject.id, "name": subject.name, "role": subject.role}
                for subject in plan.subjects
            ],
            "dialogue_strategy": compact_strategy,
            "shots": source_shots,
        }
        review_feedback = str(options.get("_dialogue_repair_feedback") or "").strip()
        allow_event_rewrite = bool(
            options.get("_dialogue_allow_event_rewrite", False)
        )
        repair_issue_codes = _dialogue_repair_issue_codes(review_feedback)
        repair_issue_scopes = _dialogue_repair_issue_scopes(review_feedback)
        raw_repair_target_shot_ids = _dialogue_repair_target_shot_ids(review_feedback)
        repair_target_shot_ids = list(raw_repair_target_shot_ids)
        global_surface_repair_codes = {
            "awkward_spoken_line",
            "written_dialogue",
            "unestablished_jargon",
            "repetitive_address_or_term",
        }
        global_surface_repair = bool(
            raw_repair_target_shot_ids
            and repair_issue_codes
            and set(repair_issue_codes) <= global_surface_repair_codes
        )
        if raw_repair_target_shot_ids:
            shot_position = {shot.id: index for index, shot in enumerate(plan.shots)}
            expanded_positions: set[int] = set()
            # A motivation bridge can span setup/reveal/payoff, so reviewers
            # often cite several distant shots. One neighbor on either side is
            # enough to preserve question/answer continuity without inviting a
            # near-global rewrite. Other localized defects keep the established
            # two-shot listening window.
            repair_radius = (
                0
                if len(raw_repair_target_shot_ids) >= 6
                else 1
                if set(repair_issue_codes) == {"motivation_gap"}
                or len(raw_repair_target_shot_ids) >= 4
                else 2
            )
            for shot_id in raw_repair_target_shot_ids:
                position = shot_position.get(shot_id)
                if position is None:
                    continue
                expanded_positions.update(
                    range(
                        max(0, position - repair_radius),
                        min(len(plan.shots), position + repair_radius + 1),
                    )
                )
            repair_target_shot_ids = [
                plan.shots[position].id for position in sorted(expanded_positions)
            ]
        if global_surface_repair:
            # A warning is evidence that the merged local chunks need one
            # continuous table-read polish.  Restricting the writer to only
            # the first cited occurrence made it remove one repeated address
            # while preserving the same defect elsewhere, forcing serial
            # critic/repair loops.  All spoken shots are editable here, but
            # structure, speakers, facts, actions and line counts remain
            # locked and unchanged lines must still be omitted.
            repair_target_shot_ids = [
                shot.id for shot in plan.shots if shot.dialogues
            ]
        if repair_target_shot_ids:
            # A scoped repair needs the complete spoken chain, not the full
            # production plan. Sending events, intents, performance tags,
            # summary and strategy for all twenty shots added roughly two
            # thousand input tokens and tempted the polisher to rewrite the
            # critic's issue as polished synopsis prose. Keep all dialogue for
            # listening context and add visible events only around the target.
            # The spoken chain remains global, while visible events are needed
            # only in the small repair window. Include the already-authorized
            # neighboring events as well as raw critic targets so the director
            # can verbalize an existing silent action (for example turning the
            # key in the intervening insert) without inventing a new event.
            target_id_set = set(repair_target_shot_ids)
            director_input = {
                "characters": [
                    {"name": subject.name, "role": subject.role}
                    for subject in plan.subjects
                ],
                "dialogue_context": [
                    {
                        "shot_id": shot.id,
                        "lines": [
                            {"speaker": line.speaker, "text": line.text}
                            for line in shot.dialogues
                        ],
                    }
                    for shot in plan.shots
                ],
                "target_events": [
                    {"shot_id": shot.id, "event": shot.description}
                    for shot in plan.shots
                    if shot.id in target_id_set
                ],
            }
        repair_scope_contract = (
            "\n本轮是定点修复，不是重新润色全片。rewrites 只能包含这些 shot_id："
            + "、".join(repair_target_shot_ids)
            + "。至少改动其中一镜，并直接消除 review-feedback 指出的那一个局部问题；"
            "不得顺手修改开场、角色口吻或其他好台词。audit.resolved_issue_codes "
            "必须逐字包含这些 code："
            + "、".join(repair_issue_codes)
            + "；resolution_evidence 也必须为每个 code 单列实际改法和镜号，不能合并或漏项。"
            if repair_target_shot_ids
            else ""
        )
        if (
            repair_target_shot_ids
            and set(repair_issue_codes) == {"motivation_gap"}
            and raw_repair_target_shot_ids
        ):
            repair_scope_contract += (
                "\n这是动机桥修复：rewrites 必须包含 reviewer 点名且有台词的最早铺垫镜，"
                "以及至少一个后段点名且有台词的揭晓/翻脸镜。前者说清人物自己的既有利益、承诺"
                "边界或暂时忍耐理由，后者说清哪次当场逼问、越界或条件变化迫使现在开口；"
                "只补“某人让我等到某时”仍算失败。"
            )
        feedback_contract = (
            "\n独立盲听审稿指出以下问题。只处理证据能定位的台词；如果反馈属于故事结构且在不改变"
            "镜头/事件的约束下无法修复，则不要假装修好：\n<review-feedback>\n"
            + review_feedback
            + "\n</review-feedback>\n"
            + repair_scope_contract
            if review_feedback
            else ""
        )
        if repair_target_shot_ids and allow_event_rewrite:
            output_contract = (
                '{"rewrites":[{"shot_id":"shot_020","line_index":0,'
                '"speaker":"原说话人","text":"修复后的中文",'
                '"event":"同镜现有人物与道具完成的可见结果"}],'
                '"audit":{"resolved_issue_codes":["审稿code"],'
                '"resolution_evidence":[{"code":"审稿code","shot_ids":["shot_020"],'
                '"how":"具体改动"}]}}'
            )
        elif repair_target_shot_ids:
            output_contract = (
                '{"rewrites":[{"shot_id":"shot_001","line_index":0,'
                '"speaker":"原说话人","text":"修复后的中文"}],'
                '"audit":{"resolved_issue_codes":["审稿code"],'
                '"resolution_evidence":[{"code":"审稿code","shot_ids":["shot_001"],'
                '"how":"删掉或改掉了什么语义缺陷"}]}}'
            )
        else:
            output_contract = (
                '{"rewrites":[{"shot_id":"shot_001","line_index":0,'
                '"speaker":"原说话人","text":"精修后的中文"}],'
                '"audit":{"story_recap":"一句话因果",'
                '"spoken_hook_shot_ids":["shot_001"],"pressure_shifts":['
                '{"from_shot":"shot_003","to_shot":"shot_004","change":"具体变化"}],'
                '"payoff":{"setup_shot_ids":["shot_006"],'
                '"payoff_shot_ids":["shot_018"],"description":"具体回扣"}}}'
            )
        prompt = f"""你是短剧台词精修师。下面的 Skill 是本轮唯一编剧方法，按它检查现有草稿：

<skill>
{skill_text}
</skill>

输入：
{json.dumps(director_input, ensure_ascii=False, separators=(',', ':'))}
{feedback_contract}

把全部台词按播放顺序当作一次不能暂停、不能回看的桌读。先修“听不懂”，再修平淡和角色雷同；不要把书面上能够回看推理误当成听觉上已经清楚。
只精修确实有问题的台词，好台词不要换同义词；但关系、证据作用或决定原因缺失时，不得只修一个词：应连改相邻的提问、回答和反应，直到普通观众不看画面也能立即跟上。不得生成多版台词、候选改法或质量分。检查当前规模模块是否落实：开场能否迫使下一句立刻反应，
相邻回合是否形成行动、反制与换招，重复出现的短语、误认、命令或动作是否改变对象、筹码、公开程度、
权力、风险或含义，遮住姓名能否从策略/词汇/节奏认人，以及具体短语是否在含义或权力改变后完成回收。
还要检查下一句是否接住对方实际说出的内容，并体现该角色 pressure_engine 中由关系、证据和软肋形成的理解偏向；允许只咬住最刺痛的半句，
但随机听错、凭空降智或跳过上一句去回答大纲必须修复。不要逐镜输出 heard_as 分析。
按播放顺序分别停在前 3 镜、前四分之一和前一半，只用已经听到的台词检查当前争夺、最新线索含义和
下一问题；不能用后文替前文补课。开场锚定核心人物后，任意连续 4 镜超过 2 个需记忆的额外专名、编号、规则或证据种类时，
优先删并同类项或改成角色会说的大白话；新术语须在本镜或下一镜通过追问、反击或后果说明作用。
除主角外，每个反复开口的人最迟在第二次开口前，必须由自然称呼、质问或反击让听众知道他和主角是什么关系；角色列表里的 role 不能算台词已经说清。
每个新证据出现后的紧邻回合，都要让角色用普通话说清它改变了谁的判断或选择。若真相依赖数字、金额或时间比较，必须有一句直接说出“谁先做了什么，因此哪句话是假的”；不能要求观众心算，也不能把解释拖到五六镜以后。
复杂调查优先围绕一个核心证据和一个辅助证据反复攻防；若用户明确要求更多材料，把它们压成同一条口语因果链。不得让专业人物连续播报资料，专业事实之后先给受影响者的短反应或决定。
遮住姓名后若一句能原样换给另一角色，优先用该角色会抓的具体名词、动词或句子形状修正；有具体对象时，
不要用“事情、关系、处理、选择、情况、问题、体面”等抽象词代替，除非人物正在故意模糊责任。回答若躲开危险部分，
下一回合应追咬这个未答之处。只改能明确定位的问题，不为了做出差异而批量换同义词；但“全片能推理出来、当下却听不懂”属于必须修复的连续性问题，不得因为单句语法正确而跳过。
若上一句已经完整说出指控、选择或条件，答句只需最短承认、否认或决定，并至多新增一个后果；不得把精修后的答句扩成
包含多项背景、证据和结论的全案摘要。宁可保留自然短答，也不要为了“更完整”重复上一句已经提供的信息。
不得改变人物、关系、事件顺序、shot、画面动作、资产、每镜台词数量或说话人。不要返回英文翻译、intent、
performance_tags、reason 或声音参数；这些字段由后续细粒度生产策划补齐，避免重复生成。
改完后必须从第一句重新连读：同场前文已经公开的信息不能在后文被当成“说漏嘴”；删掉某条证据时，依赖它的后续推论也必须同步修正。不得凭空给人物增加知识、权限、工具或位置，尤其不能让普通乘客停车、客人调监控或无权限员工控制系统。每条命令都要由既有身份能执行的人接住，并明确作用到哪个目标。

输出合法 JSON：
{output_contract}

rewrites 只列改动行；line_index 从 0 开始。若某句无需改，绝不能输出它。只输出 JSON。"""
        prompt += (
            "\n审计保持紧凑：pressure_shifts 最多3项；change 各不超过35个汉字。"
            "修复字词歧义时，改后不得原样保留造成"
            "歧义的连续字串，应换用另一种自然口语结构。"
        )
        # Runtime calls use the compact table-read contract above as the
        # single source of method. The former prompt repeated the same rules
        # several times and made a five-line repair cost almost as much as a
        # complete story draft.
        prompt = f"""你是短剧台词精修师。只精修确实有问题的台词，不重写好台词。

<skill>
{skill_text}
</skill>

<input>
{json.dumps(director_input, ensure_ascii=False, separators=(',', ':'))}
</input>
{feedback_contract}

把台词按顺序当作不能暂停的连续桌读：先保证听懂，再检查每句是否形成行动、反制与换招；关系、证据作用或决定原因缺失时，可连改 reviewer 点名镜头及其相邻问答。角色差异来自 agenda、pressure_engine、专属名词/动词与句式，不靠口头禅。禁止改变人物、说话人、事件、shot 数、台词数量或画面动作；不要返回英文、表演参数、评分或分析。

review-feedback 中的每个 issue code 都是必须消除的语义缺陷，不是改写建议。若为 new_climax_evidence，
必须删掉末段首次出现的定罪事实、证词或规则，把该句改成对前文行为的反应、选择或原句回扣；不能仅换一种
说法继续让证人首次指认。若为 listener_load，必须删除或合并概念，不能把同样数量的新名词挪到相邻句。
若为 unsupported_climax_inference，必须让决定依赖此前已经说过或现场所有人已经观察到的行为，不能用角色
直接宣布结论。若为 written_dialogue，必须拆掉完整论证、工整对仗和抽象口号，改成这个人物当场会脱口
而出的具体短句、追问、否认或命令；不要用无意义语气词伪装口语。audit 要逐项列出已解决的原始 code
和对应镜号。若为 therapy_circle，只保留代价最大的一次直接坦白，把其他人的自我解释改成指责、回避、
条件、请求或具体生活细节，同时保持原有关系变化；不得声称解决却保留原缺陷。
若为 unsupported_global_reversal，不得拿一两个局部例子证明整套方案正确；若事件不允许补出逐项核验，
就把结尾决定缩小为“只保留已核实改动、其余恢复”。若为 listener_load 或 listener_load_overflow，优先
整项删除第三个同类例子，把它改成前一例造成的行动/责任后果；不能只把三项材料各缩短一点。
若为 unsupported_knowledge_reveal，所谓失言必须是该角色按身份不该知道且此前未在他面前公开的信息；
否则取消“你怎么知道”的推断。若为 unsupported_authority，命令交给已建立职责和权限的人，不能凭空让
普通乘客停车、客人调监控或无权限员工控制系统。若为 climax_action_gap，必须用紧邻台词明确谁能执行、
执行什么、作用到哪个目标，以及这一步如何直接造成高潮结果。若为 forced_callback，不套用含糊旧句，
直接说清当前条件、决定或动作。
若为 premature_core_reveal，把早期完整供认收窄成最小承认、反咬或半个破绽，并让 reviewer 同时点名的
后段既有回合承担决定性答案；不能新增证据、事件或说话人。若为 repetitive_tactic_loop，至少把其中一轮
改成既有条件、筹码、公开范围、站队或决定的变化，不能只换更凶的近义句。若为 motivation_gap，只能用
相邻台词已有的关系、风险和现场事件补出现在才行动的原因，不能发明新背景或用“为了你好”空泛补洞。
若为 uniform_dialogue_rhythm，只在点名回合中把本来就应抢话、截断、命令或拒答的句子压成自然短句，
并保留相邻因果桥；不能把完整句机械切半，不能新增 shot，也不能把所有句子统一改短。
若为 deadline_mechanism_gap，不能再把签字/申请直接说成钱已到账或手续已完成；只能用既有人物、机构、
资产和动作明确“已审批待签、现场权限、垫付/担保”之类真实即时通道，或把本镜结果收窄到今天确实能
发生的动作。不得发明新人物、新资产或一句“马上就行”蒙混过关。
若为 unresolved_immediate_goal，利用前文已经建立的人物、物件、证据和动作，说清本集究竟找回/保住了
什么、困住了谁、完成了哪项选择或付出了什么代价；不能新增定罪证据，也不能继续用“等人来查”代替结果。
若为 generic_payoff_line，只改成对前文已经真实说过的具体称呼、物件、限定词、命令或羞辱的反用，
并让这句落到主角已经发生的个人代价、站队或控制权变化；不得新增事实，也不得写成可搬到别的故事的主题金句。
若为 awkward_spoken_line，只替换 reviewer 点名的错词、生造搭配、残句或未建立缩写；保留原说话人、事实、情绪、句子功能和相邻回扣，用母语者当场会说的最短自然表达，不得借机润色其他台词。
若为 request_fidelity_dialogue_anchor，用户要求的事实已经存在于 target_events；只需让原有说话人在指定镜头
用现场会说的口语明确点出缺失的因果、责任或机制。不得新增证据、人物、事件或旁白，不得把整段剧情压成
一句摘要；优先让质问者先逼问，再由掌握证据的人只回答这一处缺口。

输出合法 JSON：
{output_contract}
rewrites 只列真正改动行，line_index 从 0 开始。只输出 JSON。"""
        if repair_target_shot_ids:
            # Critic-scoped repair already has exact issue codes and shot ids.
            # Loading the full 15k-character authoring handbook plus every
            # possible failure recipe made a two-line wording patch consume
            # 5k-6k input tokens.  Keep the complete spoken chain for blind
            # continuity, but route only the rules relevant to this review.
            event_repair_contract = (
                "- 本轮只为解决 unresolved_immediate_goal，允许在点名镜头的 rewrite "
                "中提供 event；event 必须把原定目标从将来承诺改成当场已经完成的可见结果。"
                "只能使用该镜已有角色、地点、道具、证据和权限，不得新增人物、资产、线索或"
                "改变其他镜头。至少一条 event 必须与输入 target_events 不同；台词须如实确认"
                "这个已发生结果。"
                if allow_event_rewrite
                else "- 不得改变画面事件，只能改台词。"
            )
            prompt = f"""你是短剧台词定点修复师。只修审稿点名的局部缺陷，不做全片润色。

<input>
{json.dumps(director_input, ensure_ascii=False, separators=(',', ':'))}
</input>
{feedback_contract}

修复规则：
{_targeted_dialogue_repair_rules(repair_issue_codes)}
{event_repair_contract}
- 审稿点名的句子是缺陷证据，不保证穷举。若本轮只有口语自然度类 code，须把整段 dialogue_context
  连续盲听一遍，顺手修掉其他同类的生造搭配、报告腔、未建立术语和无功能重复称呼；保留自然台词不动。
- 全文按播放顺序盲听；改写后先接住上一句，再让下一句仍能自然回应。
- rewrites 只列真正改动行，line_index 从 0 开始；audit 必须逐项证明原始 issue code 已解决。

输出合法 JSON：
{output_contract}
只输出 JSON。"""
        director_options = dict(options)
        director_options["shot_count"] = 1
        director_options["base_shot_count"] = 1
        director_options["max_tokens"] = (
            max(800, min(2400, 650 + len(repair_target_shot_ids) * 300))
            if repair_target_shot_ids
            else min(
                3600,
                int(
                    options.get("dialogue_director_max_tokens")
                    or self.config.get("dialogue_director_max_tokens")
                    or max(1600, min(3600, 900 + len(plan.shots) * 120))
                ),
            )
        )
        director_options["max_tokens_cap"] = director_options["max_tokens"]
        director_options["reasoning_effort"] = str(
            options.get("dialogue_director_reasoning_effort")
            or self.config.get("dialogue_director_reasoning_effort")
            or "low"
        )
        director_model = str(
            options.get("dialogue_director_model")
            or self.config.get("dialogue_director_model")
            or ""
        ).strip()
        if director_model:
            director_options["_model_override"] = director_model
        messages = [
            {
                "role": "system",
                "content": (
                    "你是短剧台词精修师。保留好台词，只返回确有必要的局部改动和短审计。"
                    "不得改变故事结构、镜头或说话人，只输出合法 JSON。"
                ),
            },
            {"role": "user", "content": prompt},
        ]
        last_error: Exception | None = None
        planner_formats = self._planner_formats()
        # A valid story draft must never be discarded because the optional
        # table-read pass emitted malformed JSON. Retry only this compact pass;
        # if both formatting attempts fail, preserve the draft and let the
        # independent dialogue-only reviewer decide whether repair is needed.
        director_formats = [*planner_formats, planner_formats[-1]]
        for request_format in director_formats:
            self._raise_if_cancelled(options)
            try:
                data = self.client.post_json(
                    self.endpoint,
                    self._planner_payload(messages, director_options, request_format),
                )
                self._record_api_usage(data, "planner_dialogue_polish", director_options)
                result = parse_json_object(_extract_text(data).strip())
                rewrites = result.get("rewrites")
                audit = result.get("audit") if isinstance(result.get("audit"), dict) else {}
                if not isinstance(rewrites, list) or (not repair_target_shot_ids and not audit):
                    raise ValueError("dialogue polisher must return rewrites and the requested audit")
                if repair_target_shot_ids:
                    allowed_shot_ids = set(repair_target_shot_ids)
                    rewrites = [
                        item
                        for item in rewrites
                        if isinstance(item, dict)
                        and str(item.get("shot_id") or "").strip() in allowed_shot_ids
                    ]
                    if not rewrites:
                        raise ValueError(
                            "targeted dialogue repair omitted every critic shot: "
                            + ", ".join(repair_target_shot_ids)
                        )
                    if set(repair_issue_codes) == {"motivation_gap"}:
                        source_by_id = {shot.id: shot for shot in plan.shots}
                        spoken_motivation_targets = [
                            shot_id
                            for shot_id in raw_repair_target_shot_ids
                            if source_by_id.get(shot_id)
                            and source_by_id[shot_id].dialogues
                        ]
                        required_setup_id = (
                            spoken_motivation_targets[0]
                            if spoken_motivation_targets else ""
                        )
                        rewritten_ids = {
                            str(item.get("shot_id") or "").strip()
                            for item in rewrites
                            if isinstance(item, dict)
                        }
                        if required_setup_id and required_setup_id not in rewritten_ids:
                            raise ValueError(
                                "motivation repair omitted the earliest spoken setup: "
                                + required_setup_id
                            )
                        later_targets = set(spoken_motivation_targets[1:])
                        if later_targets and not (rewritten_ids & later_targets):
                            raise ValueError(
                                "motivation repair omitted the later disclosure turn: "
                                + ", ".join(spoken_motivation_targets[1:])
                            )
                    resolved_codes = {
                        str(value).strip()
                        for value in audit.get("resolved_issue_codes", [])
                        if str(value).strip()
                    } if isinstance(audit.get("resolved_issue_codes"), list) else set()
                    resolution_evidence = (
                        audit.get("resolution_evidence")
                        if isinstance(audit.get("resolution_evidence"), list)
                        else []
                    )
                    evidenced_codes = {
                        str(item.get("code") or "").strip()
                        for item in resolution_evidence
                        if isinstance(item, dict)
                        and str(item.get("how") or "").strip()
                        and isinstance(item.get("shot_ids"), list)
                        and any(
                            str(shot_id).strip() in allowed_shot_ids
                            for shot_id in item.get("shot_ids", [])
                        )
                    }
                    required_codes = set(repair_issue_codes)
                    if required_codes and not (
                        required_codes <= resolved_codes
                        and required_codes <= evidenced_codes
                    ):
                        missing_codes = sorted(
                            required_codes - (resolved_codes & evidenced_codes)
                        )
                        raise ValueError(
                            "targeted dialogue repair did not account for critic issues: "
                            + ", ".join(missing_codes)
                        )
                    # A repair is not evidence merely because the model echoes
                    # the original line and writes a persuasive audit around
                    # it. Preflight every targeted rewrite before mutating the
                    # plan, discard exact no-ops, and require each claimed
                    # issue code to cite at least one shot whose spoken text
                    # actually changes. This keeps retries transactional: a
                    # failed audit cannot leave half-applied dialogue behind.
                    repair_shot_map = {shot.id: shot for shot in plan.shots}
                    changed_rewrites: list[dict[str, Any]] = []
                    changed_shot_ids: set[str] = set()
                    changed_event_shot_ids: set[str] = set()
                    for item in rewrites:
                        shot_id = str(item.get("shot_id") or "").strip()
                        try:
                            line_index = int(item.get("line_index"))
                        except (TypeError, ValueError):
                            raise ValueError(
                                f"invalid dialogue line index for {shot_id}"
                            ) from None
                        shot = repair_shot_map.get(shot_id)
                        if (
                            shot is None
                            or line_index < 0
                            or line_index >= len(shot.dialogues)
                        ):
                            raise ValueError(
                                f"unknown dialogue rewrite target: {(shot_id, line_index)}"
                            )
                        proposed_text = str(item.get("text") or "").strip()
                        if not proposed_text:
                            raise ValueError(
                                "dialogue polisher returned empty text for "
                                f"{(shot_id, line_index)}"
                            )
                        text_changed = proposed_text != str(
                            shot.dialogues[line_index].text or ""
                        ).strip()
                        proposed_event = str(item.get("event") or "").strip()
                        event_changed = bool(
                            allow_event_rewrite
                            and proposed_event
                            and proposed_event != str(shot.description or "").strip()
                        )
                        if not text_changed and not event_changed:
                            continue
                        changed_rewrites.append(item)
                        changed_shot_ids.add(shot_id)
                        if event_changed:
                            changed_event_shot_ids.add(shot_id)
                    if not changed_rewrites:
                        raise ValueError(
                            "targeted dialogue repair returned only unchanged lines"
                        )
                    individually_scoped_codes = {
                        "awkward_spoken_line",
                        "written_dialogue",
                        "unestablished_jargon",
                        "repetitive_address_or_term",
                    }
                    omitted_issue_scopes = [
                        (code, sorted(shot_ids))
                        for code, shot_ids in repair_issue_scopes
                        if code in individually_scoped_codes
                        and not (shot_ids & changed_shot_ids)
                    ]
                    if omitted_issue_scopes:
                        raise ValueError(
                            "targeted dialogue repair omitted critic issue scopes: "
                            + "; ".join(
                                f"{code}={','.join(shot_ids)}"
                                for code, shot_ids in omitted_issue_scopes
                            )
                        )
                    if allow_event_rewrite and not changed_event_shot_ids:
                        raise ValueError(
                            "localized outcome repair did not change a target event"
                        )
                    evidenced_changed_codes = {
                        str(item.get("code") or "").strip()
                        for item in resolution_evidence
                        if isinstance(item, dict)
                        and str(item.get("how") or "").strip()
                        and isinstance(item.get("shot_ids"), list)
                        and any(
                            str(shot_id).strip() in changed_shot_ids
                            for shot_id in item.get("shot_ids", [])
                        )
                    }
                    if required_codes - evidenced_changed_codes:
                        raise ValueError(
                            "targeted dialogue repair claimed issues without a real "
                            "line change: "
                            + ", ".join(
                                sorted(required_codes - evidenced_changed_codes)
                            )
                        )
                    rewrites = changed_rewrites
                shot_map = {shot.id: shot for shot in plan.shots}
                applied: list[dict[str, Any]] = []
                seen_targets: set[tuple[str, int]] = set()
                event_updates: dict[str, str] = {}
                for item in rewrites:
                    if not isinstance(item, dict):
                        raise ValueError("dialogue polisher returned an invalid rewrite")
                    shot_id = str(item.get("shot_id") or "").strip()
                    try:
                        line_index = int(item.get("line_index"))
                    except (TypeError, ValueError):
                        raise ValueError(f"invalid dialogue line index for {shot_id}") from None
                    target = (shot_id, line_index)
                    if target in seen_targets:
                        raise ValueError(f"duplicate dialogue rewrite target: {target}")
                    seen_targets.add(target)
                    shot = shot_map.get(shot_id)
                    if shot is None or line_index < 0 or line_index >= len(shot.dialogues):
                        raise ValueError(f"unknown dialogue rewrite target: {target}")
                    current = shot.dialogues[line_index]
                    speaker = str(item.get("speaker") or "").strip()
                    if speaker != current.speaker:
                        raise ValueError(
                            f"dialogue polisher changed speaker for {shot_id}[{line_index}]: "
                            f"expected={current.speaker!r}, actual={speaker!r}"
                        )
                    text = str(item.get("text") or "").strip()
                    if not text:
                        raise ValueError(f"dialogue polisher returned empty text for {target}")
                    current.text = text
                    text_en = str(item.get("text_en") or "").strip()
                    if text_en:
                        current.text_en = text_en
                    intent = str(item.get("intent") or "").strip()
                    if intent:
                        current.intent = intent
                    tags = item.get("performance_tags")
                    if isinstance(tags, list):
                        clean_tags = [str(tag).strip() for tag in tags if str(tag).strip()]
                        if clean_tags:
                            current.performance_tags = clean_tags
                    event = str(item.get("event") or "").strip()
                    if event:
                        if not allow_event_rewrite:
                            raise ValueError(
                                f"dialogue-only repair changed event for {shot_id}"
                            )
                        prior_event = event_updates.get(shot_id)
                        if prior_event and prior_event != event:
                            raise ValueError(
                                f"conflicting event rewrites for {shot_id}"
                            )
                        event_updates[shot_id] = event
                    applied.append(dict(item))
                for shot_id, event in event_updates.items():
                    shot_map[shot_id].description = event

                if not repair_target_shot_ids:
                    story_recap = str(audit.get("story_recap") or "").strip()
                    hook_ids = audit.get("spoken_hook_shot_ids")
                    shifts = audit.get("pressure_shifts")
                    payoff = audit.get("payoff")
                    if not story_recap or not isinstance(hook_ids, list) or not hook_ids:
                        raise ValueError("dialogue polisher returned an incomplete story audit")
                    if not isinstance(shifts, list) or not shifts:
                        raise ValueError("dialogue polisher omitted pressure shifts")
                    if not isinstance(payoff, dict) or not payoff.get("payoff_shot_ids"):
                        raise ValueError("dialogue polisher omitted payoff evidence")
                    plan.dialogue_strategy["polish_audit"] = audit
                plan.dialogue_strategy["scale_module"] = story_dialogue_scale(len(plan.shots))
                plan.dialogue_strategy["director_version"] = "dialogue_action_engine_v11"

                report = {
                    "director_version": "dialogue_action_engine_v11",
                    "scale_module": story_dialogue_scale(len(plan.shots)),
                    "skill_path": str(skill_path),
                    "source_line_count": sum(len(shot.dialogues) for shot in plan.shots),
                    "rewrite_count": len(applied),
                    "rewrites": applied,
                    "audit": audit,
                }
                run_dir_value = options.get("_run_dir")
                if run_dir_value:
                    attempt_name = str(options.get("_dialogue_polish_attempt") or "")
                    report_name = {
                        "review_repair": "dialogue_director_review_repair.json",
                        "post_review_repair": "dialogue_director_post_review_repair.json",
                        "coverage_repair": "dialogue_director_coverage_repair.json",
                        "outcome_event_repair": (
                            "dialogue_director_outcome_event_repair.json"
                        ),
                    }.get(attempt_name, "dialogue_director.json")
                    report_path = Path(str(run_dir_value)).resolve() / "reports" / report_name
                    ensure_dir(report_path.parent)
                    write_json(report_path, report)
                return
            except Exception as error:
                if getattr(error, "_shortdrama_control", False):
                    raise
                last_error = error
                print(
                    f"[planner] dialogue skill polish failed for format={request_format}: {error}",
                    flush=True,
                )
        format_error_markers = (
            "Expecting '",
            "Expecting value",
            "Unterminated string",
            "Extra data",
            "No JSON object",
            "Invalid control character",
        )
        polish_format_error = isinstance(last_error, json.JSONDecodeError) or any(
            marker in str(last_error or "") for marker in format_error_markers
        )
        if not repair_target_shot_ids and polish_format_error:
            print(
                "[planner] dialogue polish unavailable after local retries; "
                f"preserving valid canvas draft: {last_error}",
                flush=True,
            )
            return
        raise ValueError(f"Dialogue skill polish failed: {last_error}")

    def _judge_dialogue_candidates(
        self,
        candidates: list[dict[str, Any]],
        options: dict[str, Any],
    ) -> dict[str, Any]:
        """Blind-rank complete table reads and return evidence for the winner."""
        blind_candidates = [
            {
                "candidate_id": str(candidate.get("candidate_id") or "").strip(),
                "shots": [
                    {
                        "shot_id": str(shot.get("shot_id") or "").strip(),
                        "dialogues": [
                            {
                                "speaker": str(line.get("speaker") or "").strip(),
                                "text": str(line.get("text") or "").strip(),
                            }
                            for line in shot.get("dialogues", []) if isinstance(line, dict)
                        ],
                    }
                    for shot in candidate.get("shots", []) if isinstance(shot, dict)
                ],
            }
            for candidate in candidates
        ]
        prompt = f"""你是独立短剧桌读评委。你看不到用户要求、标题、简介、画面、动作和编剧的自评，只能匿名比较
A、B、C 三套完整台词。不得混搭或重写候选；选择一套第一次盲听最清楚、最想继续听、人物最鲜明且
高潮最有回扣的完整稿。

候选：
{json.dumps(blind_candidates, ensure_ascii=False, separators=(',', ':'))}

硬标准：
- 前两镜必须用行动、尖锐问题、反常信息或迫近后果开场，不能主动一次性交代身份、关系、问题和目标。
- 每 2-4 个回合必须发生回答/回避/抓词反击/误认/加码/失言/决定；至少三次有人因新筹码改变策略。
- 功能性说明句必须少于全部台词的 15%，开场两镜和高潮回收镜不得出现可直接贴进摘要或报告的说明句。
- 最强句必须依赖本故事前文的具体词、证据、承诺、误认或羞辱；换进另一部同类型故事仍成立的通用
  道歉、表白、威胁或结论不能算金句。
- 角色必须有不同的说话武器和长短节奏；清楚但礼貌完整地轮流说明，不算好看。

输出合法 JSON：
{{"selected_id":"A","ranking":[{{"candidate_id":"A","score":0,"opening":0,"causal_clarity":0,
"exchange_pressure":0,"character_voice":0,"story_specificity":0,"climax_payoff":0,"reason":""}}],
"selection_reason":"","dialogue_strategy":{{"reveal_ledger":[{{"fact":"","known_by_before":[],
"hidden_by":[],"audience_reveal_shot_id":"shot_001","reveal_trigger":"",
"forced_strategy_change":""}}],"power_curve":[{{"shot_range":["shot_001","shot_002"],
"controller_before":"","controller_after":"","leverage":"","forced_strategy_change":""}}],
"performance_arc":{{"spoken_hook_shot_ids":[],"pressure_peak_shot_ids":[],"climax_thread_shot_ids":[],
"quiet_contrast_shot_ids":[]}},"scene_dialogue_units":[]}},
"shot_notes":[{{"shot_id":"shot_001","audience_takeaway":"本镜造成的唯一变化",
"split_reason":"为什么此处值得切镜"}}]}}
只输出 JSON，不输出 Markdown。"""
        judge_options = dict(options)
        judge_options["shot_count"] = 1
        judge_options["base_shot_count"] = 1
        judge_options["max_tokens"] = int(
            options.get("dialogue_tournament_judge_max_tokens")
            or self.config.get("dialogue_tournament_judge_max_tokens")
            or 6000
        )
        judge_options["max_tokens_cap"] = judge_options["max_tokens"]
        judge_options["temperature"] = float(
            options.get("dialogue_tournament_judge_temperature", 0.0)
        )
        judge_options["reasoning_effort"] = str(
            options.get("dialogue_tournament_judge_reasoning_effort")
            or self.config.get("dialogue_tournament_judge_reasoning_effort")
            or "high"
        )
        judge_model = str(
            options.get("dialogue_tournament_judge_model")
            or self.config.get("dialogue_tournament_judge_model")
            or self.model
        ).strip()
        model_attempts = [judge_model]
        if judge_model != self.model:
            model_attempts.append(self.model)
        last_error: Exception | None = None
        messages = [
            {
                "role": "system",
                "content": (
                    "你是独立短剧桌读评委，只能按匿名纯台词证据选出一个完整候选。"
                    "不得照顾编剧，不得混搭候选，只输出合法 JSON。"
                ),
            },
            {"role": "user", "content": prompt},
        ]
        for model_name in model_attempts:
            judge_options["_model_override"] = model_name
            for request_format in self._planner_formats():
                self._raise_if_cancelled(options)
                try:
                    data = self.client.post_json(
                        self.endpoint,
                        self._planner_payload(messages, judge_options, request_format),
                    )
                    self._record_api_usage(data, "planner_dialogue_tournament_judge", options)
                    report = parse_json_object(_extract_text(data).strip())
                    selected_id = str(report.get("selected_id") or "").strip()
                    ranking = report.get("ranking")
                    if selected_id not in {"A", "B", "C"}:
                        raise ValueError(f"judge selected invalid candidate {selected_id!r}")
                    if not isinstance(ranking, list) or len(ranking) != 3:
                        raise ValueError("judge must rank all three candidates")
                    report["judge_model"] = model_name
                    return report
                except Exception as error:
                    if getattr(error, "_shortdrama_control", False):
                        raise
                    last_error = error
                    print(
                        f"[planner] dialogue tournament judge failed for "
                        f"model={model_name}, format={request_format}: {error}",
                        flush=True,
                    )
        raise ValueError(f"dialogue tournament judge failed: {last_error}")

    def _validate_native_dialogue_reviews(
        self,
        plan: StoryPlan,
        request: str,
        options: dict[str, Any],
        *,
        include_fidelity: bool = True,
        include_title: bool = True,
        precomputed_title_report: dict[str, Any] | None = None,
        coverage_already_validated: bool = False,
    ) -> dict[str, Any] | None:
        """Run independent fidelity and dialogue reviews concurrently.

        A dialogue-only repair cannot change speakers, relationships, events,
        or shot structure, so a completed fidelity result remains valid after
        that local repair.
        """
        try:
            if not coverage_already_validated:
                self._validate_native_dialogue_coverage(plan, options)
        except ValueError as coverage_error:
            # In dialogue-first mode the screenplay is the sole authored
            # source. Never shorten one line after compilation: feed the
            # failure back to the screenplay writer so the complete table read
            # is rewritten coherently, or fail closed after its one allowance.
            if bool(options.get("_immutable_dialogue_screenplay")):
                raise
            # Over-budget lines are local defects. Rewriting the complete plan
            # used to spend another 1-3 minutes and could damage already-good
            # story beats. Let the existing dialogue director repair only the
            # named shots, then rerun the exact same deterministic gate.
            coverage_text = str(coverage_error)
            repairable = bool(
                "Native-dialogue I2V requires" in coverage_text
                and re.search(
                    r"shot_\d+\.dialogues has \d+ (?:Chinese characters|English words)",
                    coverage_text,
                )
            )
            if not repairable:
                raise
            repair_options = dict(options)
            repair_options["_dialogue_repair_feedback"] = coverage_text
            repair_options["_dialogue_polish_attempt"] = "coverage_repair"
            self._direct_dialogue_story(plan, request, repair_options)
            recalculate_planned_shot_durations(plan, options)
            plan.validate()
            self._validate_native_dialogue_coverage(plan, options)
        if str(options.get("dialogue_story_review_mode")
               or self.config.get("dialogue_story_review_mode") or "atomic").lower() == "acceptance":
            if include_fidelity:
                self._validate_request_fidelity(plan, request, options)
            self._validate_dialogue_story_quality(plan, request, options)
            if include_title and not _cover_title_report_still_grounded(plan, precomputed_title_report):
                return self._polish_cover_title(plan, options)
            return precomputed_title_report
        fidelity_error: Exception | None = None
        dialogue_error: Exception | None = None
        naturalness_error: Exception | None = None
        title_report: dict[str, Any] | None = precomputed_title_report
        if include_fidelity:
            with ThreadPoolExecutor(
                max_workers=4 if include_title else 3,
                thread_name_prefix="planner-review",
            ) as executor:
                fidelity_future = executor.submit(
                    self._validate_request_fidelity,
                    plan,
                    request,
                    options,
                )
                dialogue_future = executor.submit(
                    self._validate_dialogue_story_quality,
                    plan,
                    request,
                    options,
                )
                naturalness_future = executor.submit(
                    self._validate_dialogue_spoken_naturalness,
                    plan,
                    options,
                )
                title_future = (
                    executor.submit(self._polish_cover_title, plan, options)
                    if include_title
                    else None
                )
                try:
                    fidelity_future.result()
                except Exception as error:
                    fidelity_error = error
                try:
                    dialogue_future.result()
                except Exception as error:
                    dialogue_error = error
                try:
                    naturalness_future.result()
                except Exception as error:
                    naturalness_error = error
                if title_future is not None:
                    title_report = title_future.result()
        else:
            # Canvas drafting already passed fidelity inside the only loop
            # allowed to resample a complete JSON document. The blind table
            # read therefore runs once here and can only produce line patches.
            with ThreadPoolExecutor(
                max_workers=3 if include_title else 2,
                thread_name_prefix="planner-review",
            ) as executor:
                dialogue_future = executor.submit(
                    self._validate_dialogue_story_quality,
                    plan,
                    request,
                    options,
                )
                naturalness_future = executor.submit(
                    self._validate_dialogue_spoken_naturalness,
                    plan,
                    options,
                )
                title_future = (
                    executor.submit(self._polish_cover_title, plan, options)
                    if include_title
                    else None
                )
                try:
                    dialogue_future.result()
                except Exception as error:
                    dialogue_error = error
                try:
                    naturalness_future.result()
                except Exception as error:
                    naturalness_error = error
                if title_future is not None:
                    title_report = title_future.result()

        # Preserve the previous fail order: request fidelity was checked first.
        if fidelity_error is not None:
            raise fidelity_error
        dialogue_error = _merge_dialogue_quality_errors(
            dialogue_error,
            naturalness_error,
        )
        if dialogue_error is None:
            if include_title and not _cover_title_report_still_grounded(
                plan, title_report
            ):
                title_report = self._polish_cover_title(plan, options)
            return title_report

        # Dialogue-first means exactly that: the complete table read is written
        # before any production planning and remains indivisible afterwards.
        # A failed blind listen must return to the screenplay writer as one
        # whole-draft rewrite. Deterministic substitutions and critic-scoped
        # line patches made prior runs locally cleaner while degrading the
        # surrounding exchange, and made the accepted script differ from the
        # draft that had actually been reviewed.
        if bool(options.get("_immutable_dialogue_screenplay")) and not (
            isinstance(dialogue_error, ValueError)
            and _dialogue_review_allows_local_repair(
                dialogue_error,
                shot_count=len(plan.shots),
            )
        ):
            raise dialogue_error

        def refresh_title_if_dialogue_repair_invalidated_evidence() -> None:
            nonlocal title_report
            if not include_title:
                return
            if _cover_title_report_still_grounded(plan, title_report):
                return
            print(
                "[planner] dialogue repair changed cover-title evidence; "
                "refreshing title once",
                flush=True,
            )
            title_report = self._polish_cover_title(plan, options)

        if _apply_exact_spoken_naturalness_repair(
            plan,
            dialogue_error,
            options,
        ):
            recalculate_planned_shot_durations(plan, options)
            plan.validate()
            self._validate_native_dialogue_coverage(plan, options)
            exact_review_options = dict(options)
            exact_review_options["_dialogue_post_repair_feedback"] = str(
                dialogue_error
            )
            if options.get("_run_dir"):
                exact_review_options["_dialogue_story_review_report_path"] = str(
                    Path(str(options["_run_dir"]))
                    / "reports"
                    / "dialogue_story_review_after_exact_repair.json"
                )
            try:
                self._validate_dialogue_story_quality(
                    plan,
                    request,
                    exact_review_options,
                )
            except ValueError as exact_post_error:
                if not _dialogue_review_allows_local_repair(
                    exact_post_error,
                    shot_count=len(plan.shots),
                ):
                    raise
                dialogue_error = exact_post_error
            else:
                refresh_title_if_dialogue_repair_invalidated_evidence()
                return title_report

        current_dialogue_error: Exception = dialogue_error
        require_post_repair_review = _dialogue_review_requires_post_repair_review(
            current_dialogue_error,
            shot_count=len(plan.shots),
        )
        local_repair_attempts = max(
            1,
            int(options.get("dialogue_local_repair_attempts") or 1),
        )
        for local_attempt in range(1, local_repair_attempts + 1):
            if not isinstance(current_dialogue_error, ValueError):
                raise current_dialogue_error
            if not _dialogue_review_allows_local_repair(
                current_dialogue_error,
                shot_count=len(plan.shots),
            ):
                raise current_dialogue_error
            repair_options = dict(options)
            repair_options["_dialogue_repair_feedback"] = str(current_dialogue_error)
            repair_options["_dialogue_polish_attempt"] = "review_repair"
            repair_options["_dialogue_local_repair_index"] = local_attempt
            self._direct_dialogue_story(plan, request, repair_options)
            recalculate_planned_shot_durations(plan, options)
            plan.validate()
            self._validate_native_dialogue_coverage(plan, options)
            if options.get("_run_dir"):
                repair_snapshot_path = (
                    Path(str(options["_run_dir"]))
                    / "reports"
                    / f"planner_canvas_draft_repair_{local_attempt:02d}.json"
                )
                write_json(
                    repair_snapshot_path,
                    {
                        "request_fingerprint": _canvas_draft_request_fingerprint(
                            request,
                            options,
                        ),
                        "repair_attempt": local_attempt,
                        "resampled": False,
                        "plan": plan.to_dict(),
                    },
                )
            # The blind review already supplied exact evidence and the local
            # director is structurally unable to change speakers, events or
            # shot count. A second stochastic review used to discover a new
            # preference on each pass and eventually resample the whole story.
            # Keep the production budget fixed: one review, one scoped repair,
            # then deterministic coverage/schema checks above. Broad repairs
            # and repairs prompted by a structural score below four are the
            # exception: they changed enough of the table read that the old
            # evidence is no longer proof, so run one fresh blind audit.
            if local_attempt >= local_repair_attempts:
                if require_post_repair_review:
                    post_review_options = dict(options)
                    post_review_options["_dialogue_story_review_usage_stage"] = (
                        "planner_dialogue_story_review_post_repair"
                    )
                    post_review_options["_dialogue_post_repair_feedback"] = str(
                        current_dialogue_error
                    )
                    if options.get("_run_dir"):
                        post_review_options["_dialogue_story_review_report_path"] = str(
                            Path(str(options["_run_dir"]))
                            / "reports"
                            / "dialogue_story_review_post_repair.json"
                        )
                    try:
                        self._validate_dialogue_story_quality(
                            plan,
                            request,
                            post_review_options,
                        )
                    except ValueError as post_error:
                        # A broad repair deserves the delta audit above. If it
                        # confirms the story spine and finds only one or two
                        # exact wording defects, repair those lines instead of
                        # throwing away a sound complete plan. This is bounded
                        # to one final patch and cannot change shots/speakers.
                        if not _dialogue_post_review_allows_final_line_repair(
                            post_error
                        ):
                            raise
                        final_repair_options = dict(options)
                        final_repair_options["_dialogue_repair_feedback"] = str(
                            post_error
                        )
                        final_repair_options["_dialogue_polish_attempt"] = (
                            "post_review_repair"
                        )
                        final_repair_options["_dialogue_local_repair_index"] = 2
                        self._direct_dialogue_story(
                            plan,
                            request,
                            final_repair_options,
                        )
                        recalculate_planned_shot_durations(plan, options)
                        plan.validate()
                        self._validate_native_dialogue_coverage(plan, options)
                        final_issue_codes = set(
                            _dialogue_repair_issue_codes(str(post_error))
                        )
                        verified_simple_wording_codes = {
                            "awkward_spoken_line",
                            "written_dialogue",
                            "written_lines",
                            "wording",
                            "theme_statement_dialogue",
                            "forced_callback",
                            "repetitive_callback",
                            "unclear_reference",
                        }
                        if final_issue_codes & {
                            "deadline_mechanism_gap",
                            "unresolved_immediate_goal",
                            "information_bundle",
                            "compressed_evidence_dump",
                            "evidence_bundle",
                            "exposition_bundle",
                            "exposition_dump",
                            "overloaded_line",
                            "listener_load",
                            "listener_load_overflow",
                            "listener_load_violations",
                        } or bool(final_issue_codes - verified_simple_wording_codes):
                            final_review_options = dict(options)
                            final_review_options[
                                "_dialogue_story_review_usage_stage"
                            ] = "planner_dialogue_story_review_final_verification"
                            final_review_options[
                                "_dialogue_post_repair_feedback"
                            ] = str(post_error)
                            if options.get("_run_dir"):
                                final_review_options[
                                    "_dialogue_story_review_report_path"
                                ] = str(
                                    Path(str(options["_run_dir"]))
                                    / "reports"
                                    / "dialogue_story_review_final_verification.json"
                                )
                            self._validate_dialogue_story_quality(
                                plan,
                                request,
                                final_review_options,
                            )
                refresh_title_if_dialogue_repair_invalidated_evidence()
                return title_report
            try:
                self._validate_dialogue_story_quality(plan, request, options)
                refresh_title_if_dialogue_repair_invalidated_evidence()
                return title_report
            except ValueError as error:
                current_dialogue_error = error
        raise current_dialogue_error
