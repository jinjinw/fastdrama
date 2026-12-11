"""Image acceptance criteria authored by an LLM from downstream story use.

Python checks the protocol, never a predefined list of visual requirements.
Criteria are authored without seeing a candidate and remain fixed for repairs.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

from shortdrama_pipeline.core.io_utils import read_json, write_json
from shortdrama_pipeline.core.usage import api_usage_from_response
from shortdrama_pipeline.core.workflow_errors import ImageReviewUnavailableError, ImageReviewInconclusiveError


PROTOCOL = 'llm_image_review_v2'
PLAN_INSTRUCTION = '''你为当前图片制定精准、精简、必要的验收清单，不看候选图。只列用户明确要求，以及当前故事用途必需、能从本图和所附参考判断的条件。
合并重复项，每项一句自然中文写最低可用条件；impact简述具体用途，不重复讲剧情。准确指明动作涉及的人物、物件和部位，不把局部动作泛化为另一种行为，不推断额外关系或意图。
制作草案不是用户命令。按整体用途确定最低可用条件，不索要隐藏或微小结构的逐项证明，用户明确要求除外。局部差异不影响身份、剧情或用法则不阻断，也不加加工精度要求。剧情图文只查可辨含义，确有需要才查小字。
画风优先服从用户明确要求。用户未限定媒介时，对照所附素材检查画风统一性，不把策划修饰词另立成必须转绘的禁令，也不因缺少可见笔触或更细腻的材质单独阻断。
只列给定展示范围内的必要条件，不要求证明画外细节。事实互斥才报input_conflict，多种可用设计不是冲突。
只返回JSON：{"status":"ready|input_conflict","purpose":"本图的简短用途","reason":"冲突说明或空串","checks":[{"id":"自定唯一编号","criterion":"应满足的简短可见标准","impact":"为何影响短剧或后续制作","reference_ids":[]}]}。
reference_ids只能引用给定参考编号；没有必要参考可为空。检查项由你决定，不要求固定数量。'''

REVIEW_INSTRUCTION = '''以用户明确要求和原镜头用途为准，按给定LLM清单逐项观察，不增补检查项或打分门槛。清单不能派生新剧情目标或把取景草案升级为硬要求。参考图按声明用途使用，最后一张是候选图。
保留每项观测；条目超出原用途、或与staging_allowances允许的遮挡及起态安排矛盾时，说明原因并仅记warning，不能为迁就清单改剧情或起态。未看清被允许遮挡的部分不等于已确认缺失。staging_allowances只解释可见性和自然呈现，不能覆盖screenplay_transition已明确锁定的身份、数量、持有人、容器、功能区域或已完成转移；看到相反状态仍须blocking，不能以动作尚可完成为由放宽。
按声明范围记录可见证据，不猜测隐藏内容。整体关系已支持用途时，局部不可辨或自然遮挡只记证据局限，不索要微小结构证明。用户要求该处清楚可辨、或整体也不能支持关键用途，才视为关键缺证。明确画外的不判缺失；应见主体缺失仍须检查。视角不同不等于身份错误，剧情图文只核对可辨含义。
画风优先服从用户明确要求。用户未限定媒介时，对照所附素材检查画风统一性，不把策划修饰词另立成必须转绘的禁令，也不因缺少可见笔触或更细腻的材质单独阻断。
blocking须指出具体身份、剧情用途、用户要求或关键画风受到什么影响。应见内容确实错误或缺失才fail并给repair；证据不足且无法可靠指定修改用unverified；事实互斥用input_conflict。
只返回JSON：{"decision":"accept|repair|unverified|input_conflict","reason":"简短结论","checks":[{"id":"清单编号","result":"pass|fail|uncertain","severity":"none|warning|blocking","observed":"可见证据","impact":"实际影响","correction":"必要时的简短修改"}],"repair":null}。
checks恰好覆盖原清单。repair仅在repair/input_conflict时填写：{"mode":"local|reframe|input_conflict","reuse_candidate":true,"target_ids":[],"reference_ids":[],"requirement_ids":[],"region":"修改区域","change":"一两句自然措辞","keep":"应保留内容"}。
局部修改选local，调整机位或前后层次选reframe；两者默认基于当前候选编辑，保留已正确内容。原取景遮挡关键空间、且previous_edit的局部调整仍无效时，应选reframe并设reuse_candidate=false，从原始资产重构能看清关系的机位；底图其余部分正确不代表原机位可用。不能仅因修改范围大就丢底图。previous_edit仅说明上次修改，不是新增要求；失败时换具体改法，不机械重复。target_ids标明修改对象，reference_ids另选编辑必需的附图，两者只用references中的完整id（如prop:prop_001），无对应项可为空；不附会恢复错误状态的设定板。requirement_ids仅引用阻断项编号。accept不得含blocking；repair须有可见的fail与blocking；关键缺证用unverified，不触发绘图重试。'''


SUBJECT_REFERENCE_UTILITY = (
    '只检查角色参考，不要求出现另行制作的场景或道具，也不要求预演后续动作。'
    '角色参考用于建立和复用身份。没有用户指定或既定身份参考时，首次原创设计的局部细节允许等效，'
    '不把设计描述逐项当硬标准；差异须实际影响选角、角色区分或剧情才阻断。'
    'downstream_uses的visually_present与speaks分别表示出镜与说话；仅提供画外声音身份的图，'
    '仍须人物清楚、选角相符，但不要求非剧情外观细节精确复刻。'
)
PROP_REFERENCE_UTILITY = (
    'appearance是道具的完整设计，reference_pose/reference_views才限定本图可见部分；只检查当前可见的身份与关键外观。'
    'downstream_uses不改变本图展示状态。已声明遮挡、须后续打开或翻转才显露的表面留给对应分镜检查，不在本图索要证明，用户明确要求现在展示除外。'
    '不要求出现另行制作的人物或场景，也不预演后续动作。'
    '道具参考板各格是互补证据。清晰视图已足以确定身份与关键外观时，'
    '另一个视图的边缘、厚度或投影近似记warning，不单独阻断；静态展示不必证明后续运动能力。'
    'reference_board_scope是建议的外观取样，不是逐方向验收配额。除非用户明确指定，'
    '视角重复或方向不齐只有使后续镜头必需的外观无法确定时才阻断，并指出具体缺失及用途；泛称多机位复现不足以阻断。'
    '判断整张参考能否指导后续绘图，不按实物加工精度验收。主体缺失、身份错误、数量或关键标记错误仍须阻断。'
)
STORYBOARD_ACTION_START = (
    '首帧只须支持shot_use的后续动作；screenplay_transition中动作进行或end_state才形成的结果不必提前出现。'
    '区分客观剧情事实与姿态、视线、主观评价等表演安排，不把后者自动当作第0秒硬要求。'
    '按subject_forms声明的出场性质判断空间与接触条件；非实体呈现不默认受实体人物的落地或遮雨条件约束，除非用户要求或剧情因果确实依赖。声明的身份及视觉形态仍须可辨。'
    '仅与策划start_state的姿态或视线不同不足以阻断，须说明具体剧情后果；未违反用户要求且能自然接续的表演安排只记warning，不反复改图。'
    '可调整的是表演安排，不包括明显画错的角色或物件结构；不能指望后续视频自动修复这些错误。'
    'spatial_layout.opening_positions给出场地站位，opening_frame_image_prompt给出本镜的画面方位。'
    '分别核对画面左右、地标站位和明确指定的身体左右。同侧机位下，人物互换了明确指定的画面站位属于需修正的连续性错误，即使仍在同一区域。'
    '换到另一侧机位时按地标核对合理投影。方位含糊时不推断人物自身左右。'
    'surrounding_subjects是同场未列入首帧人物的最近状态，不要求补画画外人；仅当其占位清楚入画且剧情未离场时，核对是否被画空。自然遮挡或未入画不判缺失。'
    '预备动作不能瞬移、改动固定空间，或撤销已完成的关键事件。用户明确规定的开场条件仍须保持。'
    'frame_scope限定入画资产，framing_proposal仅是取景建议。后续才出现且首帧无需入画的资产不判缺失；对白已交代且当前动作不需要的细节不重复举证。'
    '参考板各面互补，只按可见部分认身份，允许侧背面；support_prop_ids为陪衬，允许局部可见，不强行转向镜头。'
)
SCENE_REFERENCE_UTILITY = (
    '只检查空场景的空间、固定设施和画风，不要求另行制作的人物、剧情道具入画。'
    'downstream_uses仅帮助判断必要通路和可用空间，不要求预演人物动作。'
    'scene_layout_authority说明布局依据；机位和非用户指定的墙向是草案，各视图应表达同一可用空间。'
    '参考板是空间取样，不是后续镜头清单。已显示的地标与通路能支持动作时，不因缺少某个观察方向或反向机位而阻断；未预演的具体视线留给对应分镜检查。'
    '可见固定结构确实阻断必要通路或视线、以及违背用户明确要求时，仍须阻断；不能把尚未展示某机位等同于空间不连通。'
)
COVER_STORY_USE = (
    '封面按观众能否认出人物、关键物件并读懂标题与冲突来选择必要检查，不照搬构图草案。'
    '只核对实际出现的剧情物件是否沿用登记外观，不因此要求所有备选物件入画。'
    '自然遮挡、持法和朝向变化若不改变身份或冲突含义，不作阻断；'
    '模型建议的配色、防剧透取景和手部展示不是用户要求。用户明确要求仍须保留。'
)


def _plan_instruction(kind: str, *, english: bool = False) -> str:
    policy = {'subject': SUBJECT_REFERENCE_UTILITY, 'prop': PROP_REFERENCE_UTILITY, 'storyboard': STORYBOARD_ACTION_START,
              'scene': SCENE_REFERENCE_UTILITY, 'cover': COVER_STORY_USE}.get(kind)
    language = '\n自然语言字段用英语，保留原名和指定字样。' if english else ''
    return PLAN_INSTRUCTION + ('\n' + policy if policy else '') + language


def _review_instruction(kind: str, *, english: bool = False) -> str:
    policy = {'subject': SUBJECT_REFERENCE_UTILITY, 'prop': PROP_REFERENCE_UTILITY, 'storyboard': STORYBOARD_ACTION_START,
              'scene': SCENE_REFERENCE_UTILITY, 'cover': COVER_STORY_USE}.get(kind)
    language = '\n结论、观测和修改用英语，保留原名和指定字样。' if english else '\n结论、观测和修改用中文。'
    return REVIEW_INSTRUCTION + ('\n' + policy if policy else '') + language


def story_review_context(plan: Any) -> dict[str, Any]:
    """Small shared story context, not the screenplay or conversation history."""
    request = str(getattr(plan, 'original_request', '') or plan.request)
    result: dict[str, Any] = {'title': str(plan.title), 'summary': str(plan.summary)}
    if getattr(plan, 'voiceover_language', '') == 'en':
        result['language'] = 'en'
    contract = (getattr(plan, 'dialogue_strategy', None) or {}).get('request_contract')
    if len(request) > 2000 and isinstance(contract, dict) and contract:
        result['user_requirements'] = copy.deepcopy(contract)
    else:
        # A legacy request without a compact authored contract must not lose
        # its final requirements through silent character truncation.
        result['request'] = request
    return result


def is_llm_review(value: Any) -> bool:
    # Keep archived v1 verdicts readable; only v2 plans are authored or cached.
    return isinstance(value, dict) and value.get('protocol') in {'llm_image_review_v1', PROTOCOL}


def review_plan_input_conflict(plan: dict[str, Any]) -> dict[str, Any]:
    """Use the same local-repair protocol before and after drawing a candidate."""
    return {'protocol': PROTOCOL, 'status': 'fail', 'decision': 'input_conflict',
            'review_plan': plan, 'issues': ['llm_review_input_conflict'],
            'hard_fail': [plan['reason']], 'reason': plan['reason'],
            'repair_plan': {'mode': 'input_conflict', 'target_ids': [],
                'requirement_ids': [row['id'] for row in plan['checks']], 'region': '',
                'change': plan['reason'], 'keep': ''}}


def _unavailable_review(error: ImageReviewUnavailableError, plan: dict[str, Any] | None = None) -> dict[str, Any]:
    details = copy.deepcopy(error.recovery_details)
    status = details.get('http_status')
    reason = '图片质量质检未完成' + (f'（接口返回 HTTP {status}）' if status is not None else '')
    return {'protocol': PROTOCOL, 'status': 'unverified', 'decision': 'unverified',
            'issues': ['llm_review_no_verdict'], 'reason': reason, 'review_plan': plan,
            'review_error': details, 'format_rechecks': copy.deepcopy(getattr(error, 'format_rechecks', []))}


def review_service_failure_can_continue(report: Any, config: dict[str, Any]) -> bool:
    """An optional quality service error is not a visual rejection or a QA pass."""
    if (config.get('evaluation') or {}).get('semantic_fail_on_error', False):
        return False
    if not is_llm_review(report) or report.get('status') != 'unverified' or report.get('decision') != 'unverified':
        return False
    details = report.get('review_error') or {}
    return (details.get('reason') in {'review_service_http_error', 'review_did_not_return_valid_json'}
            and not any(row.get('severity') == 'blocking' or row.get('result') == 'fail'
                        for row in report.get('checks') or []))


def accept_unreviewed_image(evaluation: dict[str, Any], *, config: dict[str, Any], locally_usable: bool) -> bool:
    """Release readable bytes with an explicit warning, without changing the verdict."""
    report = evaluation if is_llm_review(evaluation) else evaluation.get('semantic')
    if not locally_usable or evaluation.get('status') != 'unverified':
        return False
    if review_service_failure_can_continue(report, config):
        acceptance = 'review_unavailable_warning'
        warning = str(report['reason']) + '；保留原始错误，带警告继续，未标记为质检通过。'
    elif review_inconclusive_can_continue(report, config):
        acceptance = 'quality_warning'
        warning = str(report['reason']) + '；部分检查项未核实，保留原始判断并带质量警告继续，未标记为质检通过。'
    else:
        return False
    for record in (evaluation, report):
        record['acceptance'] = acceptance
        warnings = record.setdefault('warnings', [])
        if warning not in warnings:
            warnings.append(warning)
    return True


def review_inconclusive_can_continue(report: Any, config: dict[str, Any]) -> bool:
    """An evidenced uncertainty is not a confirmed image defect or a pass."""
    policy = config.get('evaluation') or {}
    if policy.get('fail_on_exhausted_retries', False) or policy.get('semantic_fail_on_error', False):
        return False
    if (not is_llm_review(report) or report.get('status') != 'unverified'
            or report.get('decision') != 'unverified' or report.get('review_error')
            or (report.get('repair_plan') or {}).get('mode') == 'input_conflict'):
        return False
    checks = report.get('checks')
    return (isinstance(checks, list) and bool(checks)
            and all(isinstance(row, dict) and row.get('result') in {'pass', 'uncertain'} for row in checks)
            and any(row.get('result') == 'uncertain' for row in checks))


def raise_review_unavailable(evaluation: dict[str, Any] | None, *, kind: str, identity: str,
                             image_attempts: int) -> None:
    """Preserve service/protocol failure instead of calling the image bad."""
    if not isinstance(evaluation, dict):
        return
    report = evaluation if is_llm_review(evaluation) else evaluation.get('semantic')
    if not is_llm_review(report) or report.get('status') != 'unverified':
        return
    if report.get('decision') == 'unverified' and not report.get('review_error'):
        raise ImageReviewInconclusiveError(
            str(report.get('reason') or '关键检查项缺少可核实证据'),
            checks=[row for row in report.get('checks') or [] if row.get('result') == 'uncertain'],
            diagnostic_path=str(report.get('review_report_path') or ''))
    details = report.get('review_error') or {}
    error = ImageReviewUnavailableError(details.get('stage') or f'judge:{kind}',
        details.get('reason') or 'review_no_verdict',
        diagnostic_path=details.get('diagnostic_path') or '',
        http_status=details.get('http_status'), provider_error=details.get('provider_error') or '')
    error.recovery_details.update(kind=kind, id=identity, image_attempts=image_attempts,
                                 review_attempts=len(report.get('format_rechecks') or []))
    raise error


def _references(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from .harness import _reference_id
    return [{**{key: row[key] for key in ('kind', 'name', 'required', 'role', 'reference_role',
                                     'reference_type', 'constraint_scope', 'description')
                if key in row}, 'id': _reference_id(row)} for row in records]


def review_context(kind: str, prompt: str, metadata: dict[str, Any],
                   references: list[dict[str, Any]]) -> dict[str, Any]:
    asset = copy.deepcopy(metadata.get('asset_generation_contract') or {})
    frame = copy.deepcopy(metadata.get('generation_contract') or {})
    story = metadata.get('_image_review_context') or asset.pop('story_context', {})
    constraints = asset.pop('constraints', {})
    asset = {key: asset[key] for key in ('identity', 'appearance', 'reference_state', 'reference_pose', 'user_requirements',
             'visual_style', 'downstream_uses', 'reference_views') if key in asset}
    asset.update({key: constraints[key] for key in ('description', 'space', 'fixed_fixtures', 'presentation', 'scope')
                  if key in constraints})
    preferences = {'requested_presentation': metadata.get('reference_layout')} if metadata.get('reference_layout') else {}
    if kind == 'scene':
        # Proposed wall directions and camera views are not user requirements.
        # Keep them visible as proposals, so the LLM can extract the functional
        # connections needed by the story without promoting a draft to a rule.
        proposal = {key: asset.pop(key) for key in ('space', 'reference_views') if key in asset}
        if proposal:
            preferences['scene_design_proposal'] = proposal
    elif kind == 'prop':
        # The author chooses a useful display pose and camera views. These
        # are not story facts or user instructions; the judge must decide
        # whether a difference actually compromises identification or use.
        proposal = {key: asset.pop(key) for key in ('reference_pose', 'reference_views', 'presentation')
                    if key in asset}
        if proposal:
            preferences['reference_board_design_proposal'] = proposal
    opening = frame.get('opening_frame') or {}
    frame = {key: frame[key] for key in ('action_context', 'spatial_layout', 'subject_visibility_contracts', 'visual_style',
             'cover_title', 'cover_artwork', 'supporting_fact') if key in frame}
    if kind == 'storyboard' and 'subject_visibility_contracts' in frame:
        preferences['framing_visibility_proposal'] = frame.pop('subject_visibility_contracts')
    if kind == 'cover':
        proposal = {key: value for key, value in {
            'artwork': frame.pop('cover_artwork', None),
            'authored_brief': metadata.get('cover_image_prompt'),
            'presentation': metadata.get('cover_presentation_preferences'),
        }.items() if value}
        if proposal:
            preferences['cover_art_direction_proposal'] = proposal
    directive = metadata.get('visual_directive') or {}
    boundaries = directive.get('performance_states') if isinstance(directive, dict) else None
    authored = {}
    if kind == 'storyboard' and isinstance(boundaries, dict):
        for name in ('start_state', 'end_state'):
            state = boundaries.get(name)
            if isinstance(state, dict) and isinstance(state.get('description'), str) and state['description'].strip():
                authored[name] = state['description']
        if len(authored) == 2:
            # These descriptions mix causal state with staging choices. Do
            # not label every suggested frame-zero pose an immutable boundary.
            frame['screenplay_transition'] = authored
    if opening:
        frame['opening_frame'] = {key: opening[key] for key in ('description', 'subject_ids', 'prop_ids',
            'subject_states', 'prop_states', 'scene_state', 'subject_forms', 'offscreen_subject_ids', 'absent_subject_ids') if key in opening}
        if kind == 'storyboard':
            if opening.get('image_prompt'):
                frame['opening_frame_image_prompt'] = opening['image_prompt']
            # The compiler's proposed performance is not a second screenplay.
            # Keep identity/presence, object state and the actual story action
            # authoritative. Let the model select which pose/contact details
            # are needed for that action instead of hardening every hand pose.
            staging = {key: frame['opening_frame'].pop(key)
                       for key in ('description', 'subject_states')
                       if key in frame['opening_frame']}
            if staging:
                preferences['actor_staging_proposal'] = staging
            if len(authored) == 2 and frame['opening_frame'].get('prop_states'):
                preferences['prop_state_proposal'] = frame['opening_frame'].pop('prop_states')
        preferences = {**preferences, 'camera_draft': opening.get('composition') or {}}
    layout = frame.get('spatial_layout') or {}
    if layout.get('scene_layout'):
        preferences['scene_layout_proposal'] = layout.pop('scene_layout')
    if kind == 'storyboard' and layout:
        # Resolve the authored IDs once so the judge sees actual locations,
        # not an abstract station table that can be satisfied on either side.
        # This projects facts; it neither guesses geography nor fixes poses.
        labels = layout.pop('station_descriptions', {})
        for key in ('opening_positions', 'ending_positions'):
            if key in layout:
                layout[key] = {sid: labels.get(station, station)
                               for sid, station in layout[key].items()}
        for move in layout.get('moves') or []:
            for key in ('from', 'to'):
                if key in move:
                    move[key] = labels.get(move[key], move[key])
    result = {
        'story': story,
        'image': {'kind': kind, 'id': metadata.get('id') or metadata.get('shot_id'),
                  'name': metadata.get('name') or metadata.get('shot_title'),
                  'asset_facts': asset, 'shot_facts': frame},
        'production_draft_not_user_requirements': preferences,
        'references': _references(references),
    }
    if kind in {'subject', 'prop', 'scene'}:
        # The criteria author and the reviewer need the same visible scope.
        # Camera proposals are not exact layout constraints, but dropping them
        # makes a deliberately offscreen fixture look like missing evidence.
        proposal_key = {'scene': 'scene_design_proposal',
                        'prop': 'reference_board_design_proposal'}.get(kind)
        board = preferences.get(proposal_key, {}) if proposal_key else asset
        board_scope = {key: copy.deepcopy(board[key])
                       for key in ('reference_views', 'reference_pose') if board.get(key)}
        if board_scope:
            result['reference_board_scope'] = board_scope
    if kind == 'scene' or opening:
        from .asset_policy import SCENE_LAYOUT_AUTHORITY
        result['scene_layout_authority'] = SCENE_LAYOUT_AUTHORITY
    if metadata.get('_image_review_local'):
        result['story_facts_for_this_image'] = metadata['_image_review_local']
    if metadata.get('view'):
        result['image']['requested_view'] = metadata['view']
    if metadata.get('user_instruction'):
        result['user_edit'] = metadata['user_instruction']
    if metadata.get('cover_title'):
        result['cover_title'] = metadata['cover_title']
    if metadata.get('cover_image_prompt') and kind != 'cover':
        result['cover_brief'] = metadata['cover_image_prompt']
    if metadata.get('cover_presentation_preferences') and kind != 'cover':
        result['cover_presentation_preferences'] = metadata['cover_presentation_preferences']
    if not asset and not frame:
        result['drawing_brief'] = prompt
    return result


def cover_review_metadata(metadata: dict[str, Any], *, title: str, action: str = '',
                          supporting_fact: str = '', emphasis: str = '', lines: list[str] | None = None
                          ) -> dict[str, Any]:
    return {**metadata, 'kind': 'cover', 'cover_title': title,
            'cover_image_prompt': metadata.get('authored_image_prompt') or action,
            'cover_presentation_preferences': {'emphasis': emphasis, 'lines': lines or []},
            'generation_contract': {**(metadata.get('generation_contract') or {}),
                'cover_title': title, 'cover_artwork': action, 'supporting_fact': supporting_fact}}


def _settings(config: dict[str, Any]) -> dict[str, Any]:
    from shortdrama_pipeline.core.retry_policy import retry_limit
    evaluation = config.get('evaluation') or {}
    key_name = evaluation.get('semantic_api_key_env') or evaluation.get('api_key_env') or 'SHORTDRAMA_PROVIDER_API_KEY'
    model = evaluation.get('semantic_model') or evaluation.get('model') or (config.get('image') or {}).get('model')
    return {'api_key': os.environ.get(key_name, ''), 'endpoint': evaluation.get('semantic_endpoint') or '',
            'model': model, 'timeout': min(900, max(10, int(evaluation.get('semantic_timeout_seconds') or 180))),
            'tokens': min(4000, max(512, int(evaluation.get('semantic_max_tokens') or 2400))),
            'retries': retry_limit(evaluation.get('semantic_max_retries')),
            'json_mode': bool(evaluation.get('semantic_response_format_json', True)),
            'temperature': float(evaluation.get('semantic_temperature', 0)),
            'reasoning_effort': evaluation.get('semantic_reasoning_effort')}


def _request(instruction: str, content: Any, *, config: dict[str, Any], stage: str,
             metadata: dict[str, Any], parse: Callable[[dict[str, Any]], dict[str, Any]],
             diagnostic_path: Path | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from .harness import _extract_response_text, _parse_json_object, _post_semantic_judge_json, _semantic_model_supports_temperature
    settings = _settings(config)
    usage, rejected = [], []
    if not settings['api_key'] or not settings['endpoint'] or not settings['model']:
        raise ImageReviewUnavailableError(stage, 'missing_review_service_configuration')
    # Responses-compatible gateways may validate JSON mode against input
    # messages only, excluding the separately transported system instructions.
    json_request = '请按约定返回JSON。'
    content = (json_request + '\n' + content if isinstance(content, str)
               else [{'type': 'text', 'text': json_request}, *content])
    messages = [{'role': 'system', 'content': instruction}, {'role': 'user', 'content': content}]
    payload = {'model': settings['model'], 'messages': messages, 'max_tokens': settings['tokens']}
    if settings['json_mode']:
        payload['response_format'] = {'type': 'json_object'}
    if settings['reasoning_effort']:
        payload['reasoning_effort'] = settings['reasoning_effort']
    if _semantic_model_supports_temperature(str(settings['model'])):
        payload['temperature'] = settings['temperature']
    # One budget for transport and JSON correction, not two nested retry loops.
    from shortdrama_pipeline.core.retry_policy import attempt_limit
    attempts = attempt_limit(settings['retries'] + 1)
    last_http_status = None
    last_provider_error = ''
    for attempt in range(attempts):
        data, error, status = _post_semantic_judge_json(
            payload, endpoint=settings['endpoint'], api_key=settings['api_key'],
            timeout_seconds=settings['timeout'], max_retries=0)
        if data is not None:
            last_http_status, last_provider_error = None, ''
            call = api_usage_from_response(data, stage=stage, provider='llm_image_review',
                                           model=settings['model'], metadata=metadata)
            if isinstance(call, dict):
                usage.append(call)
            text = ''
            try:
                text = _extract_response_text(data)
                result = parse(_parse_json_object(text))
                if rejected:
                    result['format_rechecks'] = rejected
                return result, usage
            except (ValueError, TypeError, KeyError) as failure:
                error = failure
                rejected.append({'attempt': attempt + 1, 'validation_error': str(failure)[:300],
                                 'response_text': text[:12000]})
        else:
            last_http_status = status
            last_provider_error = str(error).replace(settings['api_key'], '[REDACTED]')[:6000]
            rejected.append({'attempt': attempt + 1, 'http_status': status,
                             'error_type': type(error).__name__, 'error_message': last_provider_error})
            if not settings['retries'] or (status is not None and status not in {408, 429, 500, 502, 503, 504, 507}):
                break
            if attempt + 1 < attempts:
                # A transport failure says nothing about the model's JSON.
                # Reuse the same request and the same remaining attempt budget.
                time.sleep(min(2 ** attempt, 8))
            continue
        if attempt + 1 < attempts:
            payload = {**payload, 'messages': [*messages, {'role': 'user', 'content':
                '上一份回复格式无效：' + str(error)[:240] + '。只修复JSON格式和编号，不新增要求或修改检查清单。'}]}
    if diagnostic_path:
        write_json(diagnostic_path, {'protocol': PROTOCOL, 'stage': stage, 'rejected': rejected})
    failure = ImageReviewUnavailableError(stage,
        'review_service_http_error' if last_http_status is not None else 'review_did_not_return_valid_json',
        diagnostic_path=str(diagnostic_path or ''), http_status=last_http_status,
        provider_error=last_provider_error)
    failure.usage_calls = usage
    failure.format_rechecks = rejected
    raise failure


def parse_plan(value: Any, reference_ids: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get('status') not in {'ready', 'input_conflict'}:
        raise ValueError('Review plan needs a typed status')
    if not isinstance(value.get('purpose'), str) or not value['purpose'].strip():
        raise ValueError('Review plan needs its downstream purpose')
    checks = value.get('checks')
    if not isinstance(checks, list) or (value['status'] == 'ready' and not checks):
        raise ValueError('Ready review plan needs LLM-authored checks')
    seen = set()
    for row in checks:
        if not isinstance(row, dict) or any(not isinstance(row.get(key), str) or not row[key].strip()
                                          for key in ('id', 'criterion', 'impact')):
            raise ValueError('Each check needs a unique ID, concise visible criterion and downstream impact')
        if set(row) - {'id', 'criterion', 'impact', 'reference_ids'}:
            raise ValueError('Use only id, criterion, impact and reference_ids per check; put the requirement in criterion')
        if row['id'] in seen:
            raise ValueError('Duplicate check ID')
        seen.add(row['id'])
        ids = row.get('reference_ids', [])
        if not isinstance(ids, list) or any(not isinstance(item, str) or item not in reference_ids for item in ids):
            raise ValueError('Check references must come from the supplied images')
    if value['status'] == 'input_conflict' and not str(value.get('reason') or '').strip():
        raise ValueError('Input conflict needs an explanation')
    return copy.deepcopy(value)


def prepare_image_review(*, prompt: str, kind: str, metadata: dict[str, Any], config: dict[str, Any],
                         references: list[dict[str, Any]], run_dir: Path | None = None
                         ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    from .harness import semantic_evaluation_enabled, _reference_id
    if not semantic_evaluation_enabled(config):
        return None, []
    context = review_context(kind, prompt, metadata, references)
    instruction = _plan_instruction(kind, english=(context.get('story') or {}).get('language') == 'en')
    settings = _settings(config)
    digest = hashlib.sha256(json.dumps({'protocol': PROTOCOL,
        'author_instruction_sha256': hashlib.sha256(instruction.encode()).hexdigest(), 'context': context,
        'model': settings['model'], 'endpoint': settings['endpoint']}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    path = (run_dir / 'reports/image_review_plans' / f'{digest}.json') if run_dir else None
    ids = {_reference_id(row) for row in references}
    embedded = metadata.get('_llm_review_plan')
    if isinstance(embedded, dict) and embedded.get('protocol') == PROTOCOL and embedded.get('context_digest') == digest:
        if review_service_failure_can_continue(embedded, config):
            return copy.deepcopy(embedded), []
        return {**parse_plan(embedded, ids), 'context_digest': digest, 'protocol': PROTOCOL}, []
    if path and path.is_file():
        saved = read_json(path)
        if saved.get('protocol') == PROTOCOL and saved.get('context_digest') == digest:
            plan = parse_plan(saved['plan'], ids)
            return {**plan, 'context_digest': digest, 'protocol': PROTOCOL}, []
    try:
        plan, usage = _request(instruction, json.dumps(context, ensure_ascii=False, separators=(',', ':')),
            config=config, stage=f'judge_plan:{kind}', metadata=metadata,
            parse=lambda data: parse_plan(data, ids), diagnostic_path=path)
    except ImageReviewUnavailableError as error:
        report = {**_unavailable_review(error), 'context_digest': digest}
        if not review_service_failure_can_continue(report, config):
            raise
        # This is an operation-local error record, never a cached acceptance plan.
        return report, getattr(error, 'usage_calls', [])
    if path:
        write_json(path, {'protocol': PROTOCOL, 'context_digest': digest, 'context': context,
                          'authored_without_candidate': True, 'plan': plan})
    return {**plan, 'context_digest': digest, 'protocol': PROTOCOL}, usage


def parse_review(value: Any, plan: dict[str, Any], reference_ids: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get('decision') not in {'accept', 'repair', 'unverified', 'input_conflict'}:
        raise ValueError('Review needs a typed decision')
    rows = value.get('checks')
    expected = {row['id'] for row in plan['checks']}
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError('Review needs one observation per authored check')
    ids = [row.get('id') for row in rows]
    if any(not isinstance(item, str) for item in ids) or len(ids) != len(set(ids)) or set(ids) != expected:
        actual = {item for item in ids if isinstance(item, str)}
        raise ValueError('Review must cover exactly the frozen LLM checklist: '
                         f'unknown={sorted(actual - expected)}, missing={sorted(expected - actual)}')
    for row in rows:
        if row.get('result') not in {'pass', 'fail', 'uncertain'} or row.get('severity') not in {'none', 'warning', 'blocking'}:
            raise ValueError('Each observation needs typed result and severity')
        if not isinstance(row.get('observed'), str) or not row['observed'].strip():
            raise ValueError('Each observation needs visible evidence or an explicit evidence gap')
        if row['severity'] == 'blocking':
            if row['result'] == 'pass' or not str(row.get('impact') or '').strip():
                raise ValueError('A blocking item needs a failure or evidence gap and downstream impact')
            if row['result'] == 'uncertain' and value['decision'] != 'unverified':
                raise ValueError('A blocking evidence gap requires an unverified decision, not a redraw')
    blocking = {row['id'] for row in rows if row['severity'] == 'blocking'}
    if value['decision'] == 'accept' and blocking:
        raise ValueError('Accepted review cannot also declare blocking failures')
    repair = value.get('repair')
    if value['decision'] in {'repair', 'input_conflict'}:
        if value['decision'] == 'repair' and not blocking:
            raise ValueError('Redrawing requires an observed blocking failure')
        if not isinstance(repair, dict) or repair.get('mode') not in {'local', 'reframe', 'input_conflict'}:
            raise ValueError('Rejected review needs an actionable repair or input-conflict report')
        if 'reuse_candidate' in repair:
            if not isinstance(repair['reuse_candidate'], bool):
                raise ValueError('Repair reuse_candidate must be a boolean')
            if repair['reuse_candidate'] is False and repair['mode'] != 'reframe':
                raise ValueError('Discarding a candidate requires an explicit whole-frame reframe')
        if (value['decision'] == 'input_conflict') != (repair['mode'] == 'input_conflict'):
            raise ValueError('Input-conflict decision and routing must agree')
        if any(not isinstance(repair.get(key), str) for key in ('region', 'change', 'keep')) or not repair['change'].strip():
            raise ValueError('Repair needs a natural-language change and preservation instruction')
        targets, requirements = repair.get('target_ids'), repair.get('requirement_ids')
        if not isinstance(targets, list) or any(not isinstance(item, str) or item not in reference_ids for item in targets):
            raise ValueError('Repair target_ids must use exact supplied reference IDs: '
                             + json.dumps(sorted(reference_ids), ensure_ascii=False))
        if 'reference_ids' in repair:
            evidence = repair['reference_ids']
            if (not isinstance(evidence, list) or any(
                    not isinstance(item, str) or item not in reference_ids for item in evidence)
                    or len(evidence) != len(set(evidence))):
                raise ValueError('Repair evidence must be unique supplied reference IDs')
        allowed = expected if value['decision'] == 'input_conflict' else blocking
        if not isinstance(requirements, list) or not requirements or any(item not in allowed for item in requirements):
            raise ValueError('Repair must cite its authored failing check IDs')
    elif repair is not None:
        raise ValueError('Accepted or unverified review must not request image changes')
    return copy.deepcopy(value)


def evaluate_llm_image_review(path: Path, *, prompt: str, kind: str, metadata: dict[str, Any],
                              config: dict[str, Any], reference_images: list[Path] | None = None,
                              reference_manifest: list[dict[str, Any]] | None = None
                              ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    from .harness import semantic_evaluation_enabled, _semantic_reference_records, _reference_id, _image_data_url
    if not semantic_evaluation_enabled(config):
        return None, []
    records = _semantic_reference_records(reference_images or [], reference_manifest or [], metadata=metadata, kind=kind)
    usage: list[dict[str, Any]] = []
    plan = metadata.get('_llm_review_plan')
    try:
        plan, calls = prepare_image_review(prompt=prompt, kind=kind, metadata=metadata, config=config, references=records,
            run_dir=Path(metadata['_run_dir']) if metadata.get('_run_dir') else None)
        usage.extend(calls)
        if review_service_failure_can_continue(plan, config):
            result = copy.deepcopy(plan)
            result['review_report_path'] = str(path.with_suffix('.review.json'))
            write_json(path.with_suffix('.review.json'), result)
            return result, usage
        if plan['status'] == 'input_conflict':
            return review_plan_input_conflict(plan), usage
        ids = {_reference_id(row) for row in records}
        context = review_context(kind, prompt, metadata, records)
        story = context.get('story') or {}
        scope = {
            'user_requirements': story.get('request') or story.get('user_requirements') or '',
            'explicit_image_requirements': context['image']['asset_facts'].get('user_requirements') or [],
        }
        if context.get('user_edit'):
            scope['user_edit'] = context['user_edit']
        if context.get('scene_layout_authority'):
            scope['scene_layout_authority'] = context['scene_layout_authority']
        if context.get('reference_board_scope'):
            scope['reference_board_scope'] = copy.deepcopy(context['reference_board_scope'])
        if kind == 'storyboard':
            shot_facts = context['image']['shot_facts']
            for key in ('spatial_layout', 'screenplay_transition', 'opening_frame_image_prompt'):
                if shot_facts.get(key):
                    scope[key] = copy.deepcopy(shot_facts[key])
            # The judge needs the original action to distinguish a consequential
            # omission from an incidental difference in the proposed framing.
            # Do not promote that proposed framing into a user requirement.
            scope['shot_use'] = context.get('story_facts_for_this_image') or {
                'story_action': shot_facts.get('action_context') or ''}
            opening = shot_facts.get('opening_frame') or {}
            proposals = context.get('production_draft_not_user_requirements') or {}
            allowances = {key: copy.deepcopy(proposals[key]) for key in
                          ('actor_staging_proposal', 'prop_state_proposal') if proposals.get(key)}
            if allowances:
                scope['staging_allowances'] = allowances
            frame_scope = {key: copy.deepcopy(opening[key]) for key in (
                'subject_ids', 'prop_ids', 'offscreen_subject_ids', 'absent_subject_ids', 'subject_forms')
                if key in opening}
            if frame_scope:
                composition = ((context.get('production_draft_not_user_requirements') or {})
                               .get('camera_draft') or {})
                framing = composition.get('framing')
                if framing:
                    frame_scope['framing_proposal'] = framing
                if composition.get('support_prop_ids'):
                    frame_scope['support_prop_ids'] = copy.deepcopy(composition['support_prop_ids'])
                scope['frame_scope'] = frame_scope
        else:
            visibility = context['image']['shot_facts'].get('subject_visibility_contracts')
            if visibility:
                scope['subject_visibility_contracts'] = visibility
        review_input = {'review_plan': {'purpose': plan['purpose'], 'checks': plan['checks']},
                        'review_scope': scope, 'references': _references(records)}
        if metadata.get('_previous_image_repair'):
            review_input['previous_edit'] = metadata['_previous_image_repair']
        content: list[dict[str, Any]] = [{'type': 'text', 'text': json.dumps(
            review_input, ensure_ascii=False, separators=(',', ':'))}]
        evaluation = config.get('evaluation') or {}
        for row in records:
            reference = Path(str(row['path']))
            if not reference.is_file():
                raise ImageReviewUnavailableError('judge', 'declared_reference_image_missing')
            content.extend([{'type': 'text', 'text': _reference_id(row)},
                {'type': 'image_url', 'image_url': {'url': _image_data_url(reference, evaluation)}}])
        content.extend([{'type': 'text', 'text': '候选图'},
            {'type': 'image_url', 'image_url': {'url': _image_data_url(path, evaluation)}}])
        report, calls = _request(_review_instruction(kind, english=story.get('language') == 'en'),
                                 content, config=config, stage=f'judge:{kind}', metadata=metadata,
                                 parse=lambda value: parse_review(value, plan, ids),
                                 diagnostic_path=path.with_suffix('.review-error.json'))
        usage.extend(calls)
    except ImageReviewUnavailableError as error:
        usage.extend(getattr(error, 'usage_calls', []))
        result = _unavailable_review(error, plan)
        result['review_report_path'] = str(path.with_suffix('.review.json'))
        write_json(path.with_suffix('.review.json'), result)
        return result, usage
    findings = [{'requirement_id': row['id'], 'severity': 'critical' if row['severity'] == 'blocking' else 'warning',
                 'result': row['result'],
                 'observed': row['observed'], 'reason': row.get('impact') or '',
                 'correction': row.get('correction') or ((report.get('repair') or {}).get('change', '')
                                                       if row['severity'] == 'blocking' else '')}
                for row in report['checks'] if row['severity'] != 'none']
    report_path = path.with_suffix('.review.json')
    result = {**report, 'protocol': PROTOCOL, 'review_error': None, 'status': 'pass' if report['decision'] == 'accept' else
            'unverified' if report['decision'] == 'unverified' else 'fail',
            'review_plan': plan, 'findings': findings,
            'issues': [('llm_unverified:' if row['result'] == 'uncertain' else 'llm_check:') + row['id']
                       for row in report['checks'] if row['severity'] == 'blocking'],
            'warnings': [row.get('impact') or row['observed'] for row in report['checks'] if row['severity'] == 'warning'],
            'repair_plan': report.get('repair'), 'repair_instruction': (report.get('repair') or {}).get('change', ''),
            'review_report_path': str(report_path)}
    if metadata.get('_previous_image_repair'):
        result['previous_edit'] = copy.deepcopy(metadata['_previous_image_repair'])
    if scope.get('frame_scope'):
        result['frame_scope'] = copy.deepcopy(scope['frame_scope'])
    if scope.get('reference_board_scope'):
        result['reference_board_scope'] = copy.deepcopy(scope['reference_board_scope'])
    write_json(report_path, result)
    return result, usage
