"""Bounded, panel-first inspection of a scene reference board."""
from __future__ import annotations

import json
from typing import Any

from .asset_policy import SCENE_VIEW_PANELS, SCENE_SPACE_CONTINUITY


def panel_review_required(metadata: dict[str, Any]) -> bool:
    contract = metadata.get('asset_generation_contract') or {}
    return (metadata.get('reference_layout') == 'scene_four_view_board'
            and not metadata.get('user_instruction')
            and contract.get('kind') == 'scene' and bool((contract.get('constraints') or {}).get('layout')))


def scene_judge_prompt(metadata: dict[str, Any], references: list[dict[str, Any]], threshold: float) -> str:
    contract = metadata['asset_generation_contract']
    constraints = dict(contract['constraints'])
    views = contract.get('reference_views')
    requested_views = None
    if isinstance(views, list) and len(views) == 4 and all(isinstance(view, str) and view for view in views):
        # Keep each original camera paired with its grid address. A long
        # layout paragraph hid reverse-view requirements during inspection.
        requested_views = dict(zip(tuple(SCENE_VIEW_PANELS)[:4], views))
        constraints['layout'] = '两行两列，同一时刻与光线。' + SCENE_SPACE_CONTINUITY
    brief = {key: value for key, value in constraints.items() if key != 'text'}
    if metadata.get('name'):
        brief['name'] = metadata['name']
    if constraints.get('text'):
        brief['drawing_preferences'] = {'text': constraints['text']}
    if requested_views:
        brief['requested_views'] = requested_views
    if contract.get('scene_uses'):
        brief['scene_uses'] = contract['scene_uses']
    if contract.get('excluded_story_props'):
        brief['另行登记的剧情道具'] = contract['excluded_story_props']
    refs = [{key: record.get(key) for key in ('id', 'kind', 'name', 'role') if record.get(key)}
            for record in references]
    origin = ('用户明确要求：' + json.dumps(contract['user_requirements'], ensure_ascii=False, separators=(',', ':'))
              + '。其余是策划设计草案。先核对地点、必要设施和scene_uses中的动作条件；'
              '四格空间一致且原动作可拍时，未经用户指定的墙向、门位与草案不同只记warnings，不强制改图。'
              '通过后以这套实际空间作为后续分镜基准。\n'
              if 'user_requirements' in contract else '')
    return f'''检查空景四视图能否用于连续分镜，返回JSON。
{origin}生产设定：{json.dumps(brief, ensure_ascii=False, separators=(',', ':'))}
外部参考：{json.dumps(refs, ensure_ascii=False, separators=(',', ':'))}。只按声明用途核对空间与设施。

先观察四格的朝向及连接，再定修改范围，不照抄要求、不漏格。
scene_views按top_left、top_right、bottom_left、bottom_right记录四格：observation写机位、连接及设施所在墙面，90字内。
matches_requested_view如实记录是否符合指定机位。consistent_with_other_views只比较四格之间的主要空间关系，不与文字草案混判；正确基准格不因别格错误连坐。
另填blocking_issue，区分参考可用性与理想机位：局部机位重复、斜角或距离偏差只记warnings，不因matches_requested_view=false自动阻断。关键活动区域或内外连接缺失、四格几乎相同而无法辨认空间、实质空间矛盾才blocking_issue=true。用户明确指定的机位不适用此容差。
左右以首格视线为准，但不默认首格结构正确。先满足用户要求、声明的空间参考及原动作条件，再从互相一致格中选保留格数最多的一组作基准；只修冲突少数格，不因格次序重画可用组。只查明确机位、主要设施及连通。反向先认地标再换算左右与先后；相似但未区分的构件不当成同一实体，不能仅据此判镜像。多种布局均与已知信息相容时记warnings，不补造隐藏结构。
透视、遮挡、近似装饰不是位移；未入镜不等于缺失。本应可见处清楚缺失、主设施移位、连接错误或剧情开关状态相反才判false并定位；非因果的门轴、角度与装饰差异记warnings。
scene_uses只用于检查活动区域、设施与通路能否支持原动作，不把人物、手持物或动作画入空景。缺格、出现人物或独立剧情道具、图内空间矛盾或无法完成原动作必须失败。图像损坏、画外界面/水印也必须失败。
标记内容及绑定对象须正确；普通标牌只换位置且仍指向同一对象，无用户明确方位要求时只记warnings，不算主要空间矛盾。局部小字不改变地点身份时只提示；用户直接要求交付的字样仍须准确。
独立剧情道具按登记清单核对，普通陈设不因可移动就算剧情道具。未列出的背景设施不单独判失败，也不扩为验收目标；不堵通道，不改变指定设施或动作条件。用户禁项仍须遵守。
drawing_preferences仅是模板偏好；不挡主体的标签、分隔线和浅投影只提示，无关装饰不列入修改。
格高、留白、近似角度或光照细节差异只记warnings；略宽取景露出设施边缘不等于移位。critical/hard_fail须有清楚的跨墙、跨门或其它实质矛盾证据，不与warnings混写或重复扣分。
这是中间空间参考，不直接进入成片；画风差异只记warnings，不扣空间一致性分或设critical。最终分镜另行严格验画风。不增加尺寸、设施或朝向。

rubric逐项评分：image_integrity/15、type_layout/15、prompt_fidelity/25、reference_consistency/30、view_framing/15。
rubric各项含score、max_score、critical、reason（24字内）；总score=总分/100。上述允许的设计差异不扣prompt_fidelity或空间一致性分，不能只换成低分继续阻断。
只有score>={threshold:.2f}、无critical或hard_fail，且四格均无blocking_issue，status才能为pass。主要空间关系矛盾不得以机位容差放行。
asset_repair_scope：local覆盖全部blocking_issue格且保留至少一格可用；否则all_views重画整板，合格none。
asset_view_corrections含panel与change，合计180字，只修blocking_issue格，不追修warnings。依可用格位写清画面左右及相邻、连接关系，反向先换算左右。整板同一修改用all_views，合格填空数组。
repair_instruction用120字内中文；整板重绘须独立可执行，不复述设定或增添限制。

返回字段：scene_views数组（每格含panel、observation、matches_requested_view、consistent_with_other_views、blocking_issue，后三项为布尔值）、rubric、score、status、issues、warnings、hard_fail、reason、asset_repair_scope、asset_view_corrections、repair_instruction。'''


def scene_view_blocks(view: dict[str, Any]) -> bool:
    """Typed QA severity, with conservative handling of older saved reviews."""
    if 'blocking_issue' in view and type(view['blocking_issue']) is not bool:
        raise ValueError('Scene blocking_issue must be an explicit boolean')
    if view.get('consistent_with_other_views') is not True:
        return True
    if 'blocking_issue' in view:
        return view['blocking_issue']
    return view.get('matches_requested_view') is not True


def parse_scene_views(value: Any) -> list[dict[str, Any]]:
    panels = set(SCENE_VIEW_PANELS) - {'all_views'}
    if not isinstance(value, list) or len(value) != len(panels):
        raise ValueError('Scene QA must observe all four panels before its verdict')
    seen = set()
    for row in value:
        if not isinstance(row, dict) or row.get('panel') not in panels or row['panel'] in seen:
            raise ValueError('Scene QA panels must be valid and unique')
        observation = row.get('observation')
        if not isinstance(observation, str) or not 0 < len(observation.strip()) <= 100:
            raise ValueError('Scene panel observation must contain 1–100 characters')
        if any(type(row.get(key)) is not bool for key in ('matches_requested_view', 'consistent_with_other_views')):
            raise ValueError('Scene panel checks must be explicit booleans')
        scene_view_blocks(row)
        if row.get('consistent_with_other_views') is False and row.get('blocking_issue') is False:
            raise ValueError('A scene spatial contradiction cannot be marked non-blocking')
        seen.add(row['panel'])
    return value


def validate_scene_repair_scope(views: list[dict[str, Any]], scope: str, corrections: list[dict[str, Any]]) -> None:
    """A local repair cannot freeze a panel the same verdict rejected."""
    failed = {row['panel'] for row in views if scene_view_blocks(row)}
    targets = {row['panel'] for row in corrections}
    if scope == 'local' and ('all_views' in targets or len(targets) >= len(views)):
        raise ValueError('Local scene repair must preserve at least one accepted panel; otherwise use all_views')
    if 'all_views' not in targets and not failed.issubset(targets):
        raise ValueError('Scene repair corrections must cover every panel marked false by this verdict')
    if scope == 'local' and not targets.issubset(failed):
        raise ValueError('Local scene corrections cannot include accepted panels')
