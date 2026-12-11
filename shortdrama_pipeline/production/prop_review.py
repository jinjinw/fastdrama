"""Inspect the same six authored views used to draw a prop reference board."""
from __future__ import annotations

import json
from typing import Any

from .asset_policy import PROP_PROJECTION_RULE, PROP_TEXT_REVIEW_RULE, PROP_VIEW_PANELS


PANELS = tuple(panel for panel in PROP_VIEW_PANELS if panel != 'all_views')


def prop_panel_review_required(metadata: dict[str, Any]) -> bool:
    contract = metadata.get('asset_generation_contract') or {}
    views = contract.get('reference_views')
    return (metadata.get('reference_layout') == 'prop_six_view_board'
            and not metadata.get('user_instruction') and contract.get('kind') == 'prop'
            and isinstance(views, list) and len(views) == len(PANELS)
            and all(isinstance(view, str) and view.strip() for view in views))


def prop_judge_prompt(metadata: dict[str, Any], references: list[dict[str, Any]], threshold: float) -> str:
    contract = metadata['asset_generation_contract']
    constraints = contract.get('constraints') or {}
    brief = {'name': metadata.get('name'), 'appearance': contract.get('appearance'),
             'requested_views': dict(zip(PANELS, ('正前', '正后', '左侧', '右侧', '正上', '正下'))),
             # This is an identity/usefulness contract, not the renderer's
             # automatically authored pose, inventory height or occlusion
             # predictions. Those remain intact in the drawing request.
             'constraints': {key: value for key, value in constraints.items()
                             if key not in {'presentation', 'layout', 'identity', 'text', 'background'}}}
    return f'''检查道具两行三列六视图能否供后续绘图与视频辨认，不做三维重建，返回JSON。
原要求：{json.dumps(brief, ensure_ascii=False, separators=(',', ':'))}
参考图用途：{json.dumps(references, ensure_ascii=False, separators=(',', ':'))}。只评待检图；画风参考不定义结构，失败底图不定义目标。

先逐格观察，再逐项对照原要求。prop_views为六项数组，每项格式：{{"panel":"top_left","observation":"实际方向、结构和状态","blocking_issue":false}}。
panel按top_left、top_middle、top_right、bottom_left、bottom_middle、bottom_right填齐。observation用60字内记录实际方向、结构、状态及标记，不照抄要求。
blocking_issue只表示影响后续辨认或制作的实质错误，不等于存在瑕疵；遮挡部分不猜测。
首轮同时查六格的角度与状态，不漏格。
{PROP_PROJECTION_RULE}
{PROP_TEXT_REVIEW_RULE}
这是中间参考素材，不直接进入成片；画风差异只记warnings，不扣外观一致性分或设critical。最终分镜另行严格验画风。reference_consistency只核对物件身份和指定参考。
损坏、缺格、明显裁切、换物、主要结构或关键状态相反、用户禁项均须hard_fail，定位具体格位和实质损害；轻微斜角与无关细节只记warnings，不放issues或critical，不重复扣分。
不挡主体的视图标签、分隔线和浅投影只提示。展示姿态、装载高度、遮挡多少或临时开合偏差不等于剧情状态错误；只按appearance核对固定结构和字样，不从用途或展示细节追加要求。用户明确禁项须满足。

rubric五项各含score、max_score、critical、reason（24字内）：image_integrity/15、type_layout/15、prompt_fidelity/25、reference_consistency/30、view_framing/15。
总score=总分/100。只有score>={threshold:.2f}、无critical或hard_fail且各格blocking_issue均为false，status才能pass。
required参考ID须准确核对，其他参考只按声明用途。
asset_repair_scope：局部错误用local，主体或所有格均需修改用all_views，合格none。
asset_view_corrections每项含panel和change，只覆盖全部blocking_issue格，change合计180字内；全局修改用all_views，不与单格混用。不得锁定未检查的格。
repair_instruction用中文一两句、120字内点明修改，不复述或新增要求。合格时corrections与repair_instruction为空。
返回prop_views、rubric、score、status、issues、warnings、hard_fail、reference_consistency、reason、asset_repair_scope、asset_view_corrections、repair_instruction。'''


def parse_prop_views(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) != len(PANELS):
        raise ValueError('Prop QA must observe all six authored panels before its verdict')
    seen: set[str] = set()
    for row in value:
        if not isinstance(row, dict) or row.get('panel') not in PANELS or row['panel'] in seen:
            raise ValueError('Prop QA panels must be valid and unique')
        observation = row.get('observation')
        if not isinstance(observation, str) or not 0 < len(observation.strip()) <= 100:
            raise ValueError('Prop panel observation must contain 1–100 characters')
        if type(row.get('blocking_issue')) is not bool:
            raise ValueError('Prop panel impact must be an explicit boolean')
        seen.add(row['panel'])
    return value


def validate_prop_repair_scope(views: list[dict[str, Any]], scope: str, corrections: list[dict[str, Any]]) -> None:
    failed = {row['panel'] for row in views if row['blocking_issue']}
    targets = {row['panel'] for row in corrections}
    if scope == 'local' and ('all_views' in targets or len(targets) >= len(PANELS)):
        raise ValueError('Local prop repair must preserve an accepted panel; otherwise use all_views')
    if 'all_views' not in targets and not failed.issubset(targets):
        raise ValueError('Prop corrections must cover every panel with a blocking issue')
    if scope == 'local' and not targets.issubset(failed):
        raise ValueError('Local prop corrections cannot include panels without a blocking issue')
