"""Small reference-board contracts, separate from the shared asset inventory."""
from __future__ import annotations

import copy
from typing import Any

from .production_compiler import PROP_REFERENCE_PLANNING, SCENE_REFERENCE_PLANNING, compact

BOARD_FIELDS = {'props': ('reference_pose', 'reference_views', 'image_prompt'),
                'scenes': ('reference_state', 'reference_views', 'image_prompt')}


def inventory_schema(full_schema: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(full_schema)
    for kind, fields in BOARD_FIELDS.items():
        leaf = result['properties'][kind]['items']
        for field in fields:
            leaf['properties'].pop(field)
        leaf['required'] = [field for field in leaf['required'] if field not in fields]
    return result


def reference_board_schema(full_schema: dict[str, Any], kind: str) -> dict[str, Any]:
    leaf = full_schema['properties'][kind]['items']['properties']
    return {'type': 'object', 'properties': {field: copy.deepcopy(leaf[field]) for field in BOARD_FIELDS[kind]},
            'required': list(BOARD_FIELDS[kind]), 'additionalProperties': False}


def compile_reference_board(kind: str, value: dict[str, Any]) -> dict[str, Any]:
    """Keep the validated author's concrete camera descriptions unchanged."""
    return copy.deepcopy(value)


def scene_shot_uses(screenplay: dict[str, Any], assignments: list[dict[str, str]]) -> dict[str, list[dict[str, Any]]]:
    """Project each scene's physical uses by registered IDs, without dialogue or inference."""
    by_shot = {row['shot_id']: row['scene_id'] for row in assignments}
    result: dict[str, list[dict[str, Any]]] = {}
    for shot in screenplay['shots']:
        use = {key: copy.deepcopy(shot[key]) for key in ('id', 'action', 'camera') if key in shot}
        result.setdefault(by_shot[shot['id']], []).append(use)
    return result


def reference_board_prompt(kind: str, asset: dict[str, Any], style: dict[str, Any], request: str,
                           *, shot_uses: list[dict[str, Any]] | None = None, english: bool = False) -> str:
    if kind == 'props':
        if not isinstance(asset.get('appearance'), str) or not asset['appearance'].strip():
            raise ValueError('Prop reference-board planning requires the registered appearance')
        brief = {key: asset[key] for key in ('id', 'name', 'appearance') if key in asset}
        instruction = ('只为这一件已登记道具设计参考板，不改名称、外观或剧情。'
                       '参考板用于后续绘图识别，不是机械制图。\n' + PROP_REFERENCE_PLANNING)
    else:
        brief = {key: asset[key] for key in ('id', 'name', 'description', 'layout', 'atmosphere') if key in asset}
        brief['shot_uses'] = copy.deepcopy(shot_uses or [])
        instruction = ('只为这一处已登记空场景补展示状态和四个机位，空间布局与设施只读。\n'
                       + SCENE_REFERENCE_PLANNING
                       + '按shot_uses把实际行走和操作所需空间画清，机位应能看见相关空地与操作面；不把动作、人物或剧情道具画进空景。')
    language = ('image_prompt 用简短英语，目标400字符以内（含空格）；每个机位只写实际可见的关键结构。' if english else '')
    return instruction + '\n同时写出可直接发给绘图模型的完整image_prompt，内容按本次展示状态和机位；简短、自然、不重复堆规则。' + language + '只输出schema要求的字段，不改资产或画风。\n' + compact({
        'global': {'user_request': request.strip(), 'visual_style': style}, 'local': brief})
