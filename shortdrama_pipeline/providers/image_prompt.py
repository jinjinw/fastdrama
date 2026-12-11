"""Keep image-model prose model-authored for CLI and browser production alike."""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from .base import AssetResult, ImageProvider
from shortdrama_pipeline.core.retry_policy import attempt_limit
from shortdrama_pipeline.planning.image_prompts import checked_image_prompt, image_prompt_schema
from shortdrama_pipeline.planning.production_compiler import validate_json_fields


IMAGE_REFERENCE_ROLE_LABELS = {
    'edit_base': '待修改图', 'subject': '人物', 'prop': '道具', 'scene': '场景',
    'storyboard': '分镜图', 'style': '画风', 'style_only': '画风',
    'style_and_layout': '画风与排版', 'scene_layout': '空间结构', 'reference': '参考',
    'world_layout_only': '仅相对站位，不沿用姿态、机位或物件状态',
}
ENGLISH_REFERENCE_ROLE_LABELS = {
    'edit_base': 'edit target', 'subject': 'character', 'prop': 'prop', 'scene': 'scene',
    'storyboard': 'storyboard', 'style': 'style', 'style_only': 'style',
    'style_and_layout': 'style and layout', 'scene_layout': 'scene layout',
    'world_layout_only': 'relative positions only, not poses, camera, or prop state',
}


def storyboard_derivation_input(
    paths: list[Path], metadata: dict[str, Any],
) -> tuple[list[Path], dict[str, Any], str | None]:
    """Use a validated ready-only source; repairs edit their own candidate instead."""
    rows = [*(metadata.get('_image_reference_manifest') or []),
            *(metadata.get('reference_records') or [])]
    bases = [row for row in rows if isinstance(row, dict)
             and row.get('reference_role') == 'storyboard_edit_base' and row.get('path')]
    if not bases:
        return paths, metadata, None
    from shortdrama_pipeline.production.media_utils import PROJECT_ROOT

    def absolute(value: Any) -> Path:
        path = Path(str(value))
        return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()

    base_paths = {absolute(row['path']) for row in bases}
    blocked = any(metadata.get(key) for key in (
        '_image_retry_evaluation', '_image_retry_candidate', 'user_instruction',
        'local_edit_base_path', 'panel_repair', 'scene_single_view_repair',
        'scene_view_reconstruction', 'asset_board_redraw',
    ))
    if metadata.get('kind') == 'storyboard' and not blocked:
        for row in bases:
            base = absolute(row['path'])
            route = row.get('storyboard_derivation') or {}
            if (isinstance(route, dict) and route.get('source_shot_id')
                    and isinstance(route.get('edit_prompt'), str)
                    and 0 < len(route['edit_prompt'].strip()) <= 260
                    and base in {absolute(path) for path in paths} and base.is_file()):
                metadata = {**metadata, 'local_edit_base_path': str(base),
                            'storyboard_derivation': {'source_shot_id': route['source_shot_id'], 'applied': True}}
                if route.get('mode') == 'layout':
                    metadata['storyboard_derivation']['mode'] = 'layout'
                return paths, metadata, route['edit_prompt'].strip()
    # Do not carry the original camera into a reframe, or spend a reference
    # slot on it when the ordinary retry needs to attach its failed candidate.
    explicit = metadata.get('local_edit_base_path') if metadata.get('user_instruction') else None
    keep = absolute(explicit) if explicit else None
    layout_references = {absolute(row['path']) for row in bases if row.get('spatial_anchor')}
    paths = [path for path in paths
             if absolute(path) not in base_paths or absolute(path) == keep or absolute(path) in layout_references]
    if metadata.get('local_edit_base_path') and absolute(metadata['local_edit_base_path']) in base_paths and not keep:
        metadata = dict(metadata)
        metadata.pop('local_edit_base_path', None)
    return paths, metadata, None


def resolve_authored_image_request(
    request: dict[str, Any], prompt: str, references: list[Path],
    manifest: list[dict[str, Any]], metadata: dict[str, Any],
) -> tuple[str, list[Path], list[dict[str, Any]], dict[str, Any]]:
    """Archive the same request on success and provider failure, in both entrypoints."""
    metadata = dict(metadata)
    metadata.pop('_image_retry_evaluation', None)
    metadata.pop('_image_retry_candidate', None)
    metadata.pop('_image_prior_corrections', None)
    prompt = str(request.get('authored_image_prompt') or prompt)
    if 'authored_reference_images' in request:
        references = [Path(path) for path in request['authored_reference_images']]
        manifest = request['authored_reference_manifest']
        metadata['_image_reference_manifest'] = manifest
    if request.get('authored_edit_base_path'):
        metadata['local_edit_base_path'] = request['authored_edit_base_path']
    for key in ('image_prompt_source', 'image_prompt_authoring_seconds', 'image_prompt_authoring_stages',
                'storyboard_derivation'):
        if key in request:
            metadata[key] = request[key]
    return prompt, references, manifest, metadata


def reference_table(paths: list[Path], metadata: dict[str, Any], *, english: bool = False) -> list[dict[str, Any]]:
    """Resolve actual transmitted order by path, never by an LLM's numbers."""
    rows = [*(metadata.get('_image_reference_manifest') or []),
            *(metadata.get('reference_records') or [])]
    from shortdrama_pipeline.production.media_utils import PROJECT_ROOT
    def absolute(value: Any) -> Path:
        path = Path(str(value))
        return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()
    by_path = {absolute(row['path']): row for row in rows if isinstance(row, dict) and row.get('path')}
    edit = metadata.get('local_edit_base_path')
    edit_name = 'Image to edit' if english else '待修改图'
    result = []
    for number, path in enumerate(paths, 1):
        row = by_path.get(absolute(path), {})
        target = bool(edit and absolute(path) == absolute(edit)) or row.get('kind') == 'edit_base'
        result.append({'number': number,
            'id': row.get('id', ''), 'name': edit_name if target else row.get('name') or row.get('id') or path.stem,
            'role': 'edit_base' if target else (
                'world_layout_only' if row.get('spatial_anchor') is True
                else row.get('reference_role') or row.get('kind') or 'reference')})
    return result


def authoring_requirements(
    contract: dict[str, Any], authored: str | None, *, reframe: bool = False,
    preserve_framing: bool = False,
) -> dict[str, Any]:
    """One local drawing brief, not the judge's duplicated acceptance contract."""
    if authored and not reframe:
        result = {'image_prompt': authored}
        forms = (contract.get('opening_frame') or {}).get('subject_forms')
        if forms:
            result['subject_forms'] = copy.deepcopy(forms)
        return result
    result = {key: copy.deepcopy(contract[key]) for key in (
        'constraints', 'reference_layout', 'reference_pose', 'reference_views', 'scene_context',
    ) if contract.get(key)}
    opening = contract.get('opening_frame') or {}
    if opening:
        result['opening_frame'] = {key: copy.deepcopy(opening[key]) for key in (
            'description', 'composition', 'prop_states', 'subject_states', 'scene_state', 'subject_forms',
            'absent_subject_ids', 'offscreen_subject_ids',
        ) if opening.get(key)}
        for key in ('subject_ids', 'prop_ids'):
            if key in opening:
                result['opening_frame'][key] = copy.deepcopy(opening[key])
        if reframe and not preserve_framing:
            # The old camera/composition can be the reason a position edit
            # failed. Preserve authored world facts, not that derived choice.
            composition = result['opening_frame'].get('composition') or {}
            composition.pop('framing', None)
        layout = contract.get('spatial_layout') or {}
        result['spatial_layout'] = {key: copy.deepcopy(layout[key]) for key in (
            'scene_layout', 'opening_positions', 'station_descriptions', 'moves',
        ) if layout.get(key)}
        if reframe:
            anchors = contract.get('identity_anchors') or {}
            result['visible_subjects'] = {
                identity: {key: anchors['subject:' + identity][key] for key in ('name', 'anchors')
                           if anchors['subject:' + identity].get(key)}
                for identity in opening.get('subject_ids') or [] if 'subject:' + identity in anchors}
            result['visible_props'] = {
                identity: {'name': anchors['prop:' + identity].get('name') or identity,
                           **({'anchors': anchors['prop:' + identity]['anchors']}
                              if anchors['prop:' + identity].get('anchors') else {})}
                for identity in opening.get('prop_ids') or [] if 'prop:' + identity in anchors}
    return result


def authoring_corrections(review: dict[str, Any]) -> dict[str, Any]:
    """Carry actionable failures once; omit scores, passing checks and warnings."""
    critical = [row for row in review.get('findings') or []
                if isinstance(row, dict) and row.get('severity') == 'critical']
    result: dict[str, Any] = {}
    corrections = []

    def add_correction(row: dict[str, Any]) -> None:
        item = {key: row[key] for key in ('requirement_id', 'correction', 'observed', 'reason')
                if row.get(key)}
        if item and item not in corrections:
            corrections.append(copy.deepcopy(item))

    if critical:
        for row in critical:
            add_correction(row)
    # These independent checks are merged after the base judge. Compacting
    # only its findings silently discarded failures already seen by the other
    # judges, so the single edit could never address the full verdict.
    spatial = review.get('spatial_assessment') or {}
    if spatial.get('status') == 'fail':
        for row in spatial.get('violations') or []:
            if isinstance(row, dict):
                add_correction(row)
    if not review.get('pairwise_boolean_contradiction_ignored'):
        for row in review.get('pairwise_reference_checks') or []:
            if isinstance(row, dict) and row.get('status') == 'fail' and row.get('id'):
                add_correction({'requirement_id': 'reference.' + row['id'],
                                'correction': row.get('repair_instruction'), 'observed': row.get('reason')})
    if corrections:
        result['corrections'] = corrections
    if review.get('asset_view_corrections'):
        result['asset_view_corrections'] = copy.deepcopy(review['asset_view_corrections'])
        if review.get('asset_repair_scope'):
            result['asset_repair_scope'] = review['asset_repair_scope']
    from shortdrama_pipeline.production.image_review import is_llm_review
    if is_llm_review(review) and review.get('repair_plan'):
        # The LLM's consolidated change/keep/region must not disappear merely
        # because it also supplied individual observations.
        result['repair_plan'] = copy.deepcopy(review['repair_plan'])
    if not result:
        for key in ('repair_plan', 'repair_instruction'):
            if review.get(key):
                result[key] = copy.deepcopy(review[key])
    if not result:
        result = {key: copy.deepcopy(review[key]) for key in ('issues', 'reason') if review.get(key)}
    return result


def image_edit_corrections(evaluation: dict[str, Any]) -> dict[str, str]:
    """Remember performed edit targets, never whole QA reports or warnings."""
    semantic = evaluation.get('semantic') or evaluation
    compact = authoring_corrections(semantic)
    result = {row['requirement_id']: row['correction']
            for row in compact.get('corrections') or []
            if isinstance(row.get('requirement_id'), str)
            and isinstance(row.get('correction'), str) and row['correction'].strip()}
    for row in compact.get('asset_view_corrections') or []:
        panel, change = row.get('panel'), row.get('change') or row.get('correction')
        if isinstance(panel, str) and isinstance(change, str) and change.strip():
            result['panel.' + panel] = change
    return result


def minimal_edit_references(paths: list[Path], metadata: dict[str, Any]) -> list[Path]:
    """Automatic edits start with their candidate, not an optional style board.

    Explicit user edits retain authored numbering. Required/user references,
    identity evidence, layout examples and real style repairs remain intact.
    """
    base = metadata.get('local_edit_base_path')
    if not base or metadata.get('user_instruction'):
        return list(paths)
    from shortdrama_pipeline.production.media_utils import PROJECT_ROOT

    def absolute(value: Any) -> Path:
        path = Path(str(value))
        return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()

    target = absolute(base)
    review = metadata.get('_image_retry_evaluation') or {}
    semantic = review.get('semantic') or review
    style_repair = bool(metadata.get('asset_style_edit')
        or ((semantic.get('rubric') or {}).get('style_quality') or {}).get('critical') is True
        or 'image.style' in image_edit_corrections(review))
    rows = [*(metadata.get('_image_reference_manifest') or []),
            *(metadata.get('reference_records') or [])]
    from shortdrama_pipeline.production.image_review import is_llm_review
    from shortdrama_pipeline.production.harness import _reference_id
    cited = set()
    if is_llm_review(semantic):
        repair = semantic.get('repair_plan') or {}
        cited.update(repair.get('target_ids') or [])
        checks = set(repair.get('requirement_ids') or [])
        for row in (semantic.get('review_plan') or {}).get('checks') or []:
            if row['id'] in checks:
                cited.update(row.get('reference_ids') or [])
    unused_style = {absolute(row['path']) for row in rows if isinstance(row, dict) and row.get('path')
                    and row.get('id') == 'accepted_project_drawing_style'
                    and row.get('reference_role') == 'style_only' and not row.get('required')
                    and _reference_id(row) not in cited}
    kept = [path for path in paths if absolute(path) == target or style_repair or absolute(path) not in unused_style]
    return sorted(kept, key=lambda path: absolute(path) != target)


class PromptAuthoredImageProvider(ImageProvider):
    """Use existing planning output; author only edits and legacy/UI requests.

    This adapter never evaluates image quality or adds image retries. A failed
    authoring call is surfaced to the normal operation instead of silently
    falling back to the old Python-expanded drawing prompt.
    """
    def __init__(self, provider: ImageProvider, planner: Any, config: dict[str, Any]):
        self.provider, self.planner, self.config = provider, planner, dict(config)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.provider, name)

    def generate(self, prompt: str, output_path: Path, *, aspect_ratio: str,
                 negative_prompt: str = '', reference_images: list[Path] | None = None,
                 metadata: dict[str, Any] | None = None) -> AssetResult:
        meta = dict(metadata or {})
        paths = list(reference_images or [])
        paths, meta, derivation_prompt = storyboard_derivation_input(paths, meta)
        from shortdrama_pipeline.production.image_contract import reconstruct_storyboard_frame
        reconstruct = reconstruct_storyboard_frame(meta, meta.get('_image_retry_evaluation') or {})
        # A whole-board correction is an edit too. The former renderer could
        # remove the candidate and then ask the model to edit an absent image.
        # Keep the immutable candidate whenever the operation has room for it.
        candidate = meta.get('_image_retry_candidate') or meta.get('rejected_board_path')
        if reconstruct:
            # A rejected projection is evidence for QA, not the base for a
            # structural reframe. Do not reinsert it after retry selection.
            rejected = candidate or meta.get('local_edit_base_path')
            if rejected:
                from shortdrama_pipeline.production.media_utils import PROJECT_ROOT
                rejected = Path(rejected)
                rejected = (rejected if rejected.is_absolute() else PROJECT_ROOT / rejected).resolve()
                paths = [path for path in paths if path.resolve() != rejected]
            meta.pop('local_edit_base_path', None)
            meta.pop('edit_reference_image_paths', None)
        if (meta.get('_image_retry_evaluation') and candidate
                and not reconstruct
                and not meta.get('panel_repair') and not meta.get('scene_single_view_repair')):
            from shortdrama_pipeline.production.media_utils import PROJECT_ROOT
            base = Path(candidate)
            base = (base if base.is_absolute() else PROJECT_ROOT / base).resolve()
            if not base.is_file():
                raise ValueError('Image edit candidate is missing; do not silently replace editing with generation')
            if base.is_file():
                meta['local_edit_base_path'] = str(base)
                paths = minimal_edit_references(paths, meta)
                if base not in {path.resolve() for path in paths}:
                    if len(paths) >= int(getattr(self.provider, 'max_reference_images', 8)):
                        raise ValueError('Image edit cannot include its candidate without dropping a required reference')
                    paths.append(base)
        paths = minimal_edit_references(paths, meta)
        if len(paths) > int(getattr(self.provider, 'max_reference_images', 8)):
            raise ValueError('Image prompt reference table exceeds the actual provider image capacity')
        if any(not path.is_file() for path in paths):
            raise ValueError('Image prompt reference table contains a missing image')
        self.validate_edit_reference(paths, meta)
        english = (meta.get('_image_review_context') or {}).get('language') == 'en'
        table = reference_table(paths, meta, english=english)
        contract = meta.get('asset_generation_contract') or meta.get('generation_contract') or {}
        opening = contract.get('opening_frame') or {}
        authored = (meta.get('authored_image_prompt') or contract.get('image_prompt')
                    or opening.get('image_prompt'))
        review = meta.get('_image_retry_evaluation')
        edit = bool(review or meta.get('user_instruction') or meta.get('cover_text_qa_retry')
                    or meta.get('local_edit_base_path') or meta.get('panel_repair')
                    or meta.get('asset_board_redraw') or meta.get('scene_single_view_repair')
                    or meta.get('scene_view_reconstruction'))
        stats: list[dict[str, Any]] = []
        started = time.monotonic()
        if derivation_prompt:
            # The existing shot compiler wrote both the complete fallback and
            # the short edit. Do not add another LLM call or concatenate them.
            final = checked_image_prompt(derivation_prompt, limit=260)
            source = 'planning_derivation'
        elif authored and not edit:
            final = checked_image_prompt(authored)
            source = 'planning'
        else:
            if not callable(getattr(self.planner, '_request_production_stage', None)):
                raise ValueError('Image prompt authoring requires the configured language-model planner')
            # Keep original requirements and observations local to this image.
            # Do not send the screenplay, conversation history or other assets.
            semantic_review = (review.get('semantic') or review) if review else {}
            from shortdrama_pipeline.production.image_review import is_llm_review
            reframe = bool((contract.get('opening_frame') or is_llm_review(semantic_review))
                           and (semantic_review.get('repair_plan') or {}).get('mode') == 'reframe')
            local = {'kind': meta.get('kind'), 'name': meta.get('name') or meta.get('id'),
                     'requirements': authoring_requirements(contract, authored, reframe=reframe,
                         preserve_framing=bool(meta.get('user_instruction'))), 'references': table}
            if review and not meta.get('user_instruction') and contract.get('reference_state'):
                local['requirements']['reference_state'] = contract['reference_state']
            # Cover and introduction prompts live on metadata, unlike asset
            # and storyboard prompts. Preserve their exact title and artwork
            # brief for edits too; identity anchors alone are not the brief.
            if authored and not reframe and not local['requirements'].get('image_prompt'):
                local['requirements']['image_prompt'] = authored
            if review:
                local['review'] = authoring_corrections(semantic_review)
                current_keys = set(image_edit_corrections(review))
                prior = meta.get('_image_prior_corrections') or {}
                repeated = {key: value for key, value in prior.items() if key in current_keys}
                if repeated:
                    # These were requested in an earlier edit but failed the
                    # current review. They are not successful changes to keep.
                    local['unsuccessful_prior_corrections'] = repeated
                previous = {key: value for key, value in prior.items()
                            if key not in current_keys
                            and not (key.startswith('panel.') and 'panel.all_views' in current_keys)
                            and not (key == 'panel.all_views' and any(k.startswith('panel.') for k in current_keys))}
                if previous:
                    local['prior_edit_constraints'] = previous
                # A prior drawing brief may itself have omitted the failed
                # starting state. Supply only the cited authoritative fields,
                # rather than asking the editor to preserve that omission or
                # resending the entire production plan.
                from shortdrama_pipeline.production.image_contract import storyboard_requirements
                facts = storyboard_requirements(meta)
                states = {row['requirement_id']: facts[row['requirement_id']]
                          for row in semantic_review.get('findings') or []
                          if isinstance(row, dict) and row.get('severity') == 'critical'
                          and str(row.get('requirement_id', '')).startswith('opening.')
                          and row.get('requirement_id') in facts}
                if states and not reframe:
                    local['required_start_state'] = states
            if meta.get('user_instruction'):
                local['user_instruction'] = meta['user_instruction']
            if not authored and not contract:
                local['requested_image'] = prompt
            elif not authored and not (contract.get('opening_frame') or contract.get('constraints')):
                local['legacy_drawing_brief'] = prompt
            if meta.get('scene_single_view_repair'):
                local['output_layout'] = 'single_continuous_scene'
                local['requirements'] = {'constraints': {
                    key: copy.deepcopy(value) for key, value in (contract.get('constraints') or {}).items()
                    if key in {'description', 'presentation', 'space', 'scope', 'text'}}}
                if contract.get('reference_state'):
                    local['requirements']['reference_state'] = contract['reference_state']
            elif meta.get('scene_view_reconstruction'):
                local['output_layout'] = 'complete_two_by_two_scene_board_fill_blank_panels'
            elif meta.get('asset_board_redraw'):
                local['output_layout'] = meta.get('reference_layout')
            elif (meta.get('panel_repair') or {}).get('source_grid'):
                repair = meta['panel_repair']
                local['output_layout'] = {'rows': repair['rows'], 'columns': repair['columns'],
                                          'content': 'complete_reference_board'}
            if negative_prompt:
                local['exclusions'] = negative_prompt
            language = '英语' if english else '中文'
            instruction = f'用自然{language}给绘图模型下指令，只输出schema字段。'
            if meta.get('scene_single_view_repair'):
                instruction += '本次不是修改四格：只用已验收视角作空间和画法参考，新画指定机位的一张连续空景，不画网格或其它机位；镜后主入口明确写不入画。'
                local['target_view'] = contract.get('reference_views', [])[meta['panel_repair']['indexes'][0]]
            elif meta.get('scene_view_reconstruction'):
                instruction += '本次补齐参考板留白格，保留已完成格，输出完整四格。按指定机位补画，不重排。'
            elif edit and meta.get('local_edit_base_path'):
                instruction += '先点明编辑哪张待修改图，不把附图当底图。只修本次问题，具体说对象怎样改变并清除原错误；保留项不得锁住待修改内容，不照抄评语。'
                if reframe and contract.get('opening_frame'):
                    instruction += '输出同一场景的新机位首帧，允许改变取景和遮挡，不要求保留旧整幅构图；人物身份、物件状态及固定设施位置不变。'
                else:
                    instruction += '输出完整画面或原行列参考板，不交局部特写。'
            elif edit:
                instruction += '本次没有待修改底图，只有外观或画风参考。独立描述要重新生成的整张图，不写修改原图、沿用原格位或保留未上传画面。'
                if reframe:
                    instruction += '重新设计能清楚表达修改关系的机位与投影，不沿用失败取景；固定设施位置不变，可露侧背面。原本画外的主体和内部物品不因此入画，说明必要遮挡。'
            else:
                instruction += '本次生成新图，直接交代要画的内容，不改故事事实。'
            targeted_edit = bool(edit and meta.get('local_edit_base_path')
                and not meta.get('scene_single_view_repair') and not meta.get('scene_view_reconstruction'))
            instruction += (
                '不抄字段、评语或检查清单，不重贴设定，不加新限制。'
                '参考编号按真实表，不虚构图片；只画可见内容，隐藏文字不补画，保留项须兼容原要求。'
            )
            if (meta.get('panel_repair') or {}).get('source_grid'):
                instruction += '只修改指定格，但输出原行列的完整参考板，不返回单格或裁切局部。'
            if review and not meta.get('user_instruction') and contract.get('reference_state'):
                instruction += '改绘时用最短词组保留reference_state，不仅说其余不变。'
            if contract.get('opening_frame'):
                if not targeted_edit:
                    instruction += '写明一幅连续视频首帧，不分格、不照搬参考板。'
                instruction += (
                    '位置、关键穿戴和持物状态及必要字样用短词组写明，不能只说依参考；其余固定外貌不复述。'
                    '当前状态与用法优先于参考图展示状态，写清必要的改变，不照搬参考姿态。'
                    '按第0秒取景显露字样，不为后续读取提前展示；需看清时调整机位，不改变既定起态。'
                    '同一物件只画一份，指令交代穿戴或持有后原处不留副本。'
                    '转移或翻面须清除原错误位置的内容，并调整必要连接和遮挡；不改物件结构或猜未附人物身份。')
                if review and not reframe and not meta.get('user_instruction'):
                    instruction += '画面方位以原首帧指令为准，保留站对的人物位置，持物手按人物自身左右说明。'
            if targeted_edit:
                instruction += (
                    '只写本次失败项或用户明确要改的内容，不把warnings当成额外修改任务。'
                    '通常一两句、40–120字，多处修改尽量不超过260字。没有具体保留事实时说其余正确内容和画风不变即可。未改外貌不复述；纠正身份或外观时保留必要的区别特征，写清哪个位置改成什么样，不只替换名字。不重述全套布局。')
                if not reframe:
                    instruction += '用一句交代原取景及未改的人物、背景保留，不省成只保画风。'
                if reframe:
                    instruction += ('先定位要移的人或物，再说落点；跨到物件另一侧须写朝向及谁遮挡谁，可露背面，不保原正面姿态。'
                                    '固定设施不动，旧前后景不锁；换机位要说从固定地标哪侧看，不用略调角度替代，不重述全室。')
                    instruction += '入画名单不变，画外地标只供定位，不补画为新道具或人物。'
                if meta.get('asset_board_redraw'):
                    instruction += '整板修改须交代原行列和各格完整对象；每格观察同一对象或完整组合，不把组合成员拆成不同格。'
            else:
                instruction += '尽量在280字以内说清，复杂多视图可到450字，不凑字数。'
            if local.get('prior_edit_constraints'):
                instruction += ('prior_edit_constraints是此前实际修改的目标，不代表已验收。'
                                '与本次修改无冲突的关键信息用一句具体保留项交代，涉及文字保留原文，不仅说其余不变；本次失败项仍须修正。')
            if local.get('unsuccessful_prior_corrections'):
                instruction += ('unsuccessful_prior_corrections是试过但未解决问题的改法，不是保留项。'
                                '结合当前观察换成具体可见的修法；必要时重新选机位，明确关键对象的遮挡或承托关系，不重复同一句抽象要求。')
            schema = {'type': 'object', 'properties': {'image_prompt': image_prompt_schema(
                '修改时只写必要的修改动作及保留项；整板重画时须独立完整。',
                limit=320 if targeted_edit else 500, english=english)},
                'required': ['image_prompt'], 'additionalProperties': False}
            fingerprint = hashlib.sha256(str(output_path).encode()).hexdigest()[:10]
            options = {**self.config, 'canvas_compiler_attempts': attempt_limit(self.config.get('canvas_compiler_attempts')),
                       '_model_override': self.config.get('canvas_compiler_model'),
                       'reasoning_effort': self.config.get('canvas_compiler_reasoning_effort', 'low'),
                       'verbosity': 'low', 'max_tokens_cap': 1500}
            if callable(meta.get('_cancel_check')):
                options['_cancel_check'] = meta['_cancel_check']
            if meta.get('_run_dir'):
                options['_run_dir'] = meta['_run_dir']
            value = self.planner._request_production_stage(
                stage=('image_edit_' if edit else 'image_prompt_') + fingerprint,
                prompt=instruction + '\n' + json.dumps({
                    'global': {'aspect_ratio': aspect_ratio, 'style': contract.get('visual_style', '')},
                    'local': local}, ensure_ascii=False, separators=(',', ':')),
                schema=schema, options=options, max_tokens=1500,
                validate=lambda value: (validate_json_fields(value, schema) or value), stats=stats)
            final, source = checked_image_prompt(value['image_prompt']), 'edit_llm' if edit else 'request_llm'
        # This table is transport metadata, not another generated drawing brief.
        if table and english:
            final += '\nReference images: ' + '; '.join(
                f"{row['number']}={row['name']} ({ENGLISH_REFERENCE_ROLE_LABELS.get(row['role'], 'reference')})"
                for row in table)
        elif table:
            final += '\n附图：' + '；'.join(
                f"{row['number']}={row['name']}（{IMAGE_REFERENCE_ROLE_LABELS.get(row['role'], '参考')}）" for row in table)
        meta.update({'image_prompt_authored': True, 'image_prompt_source': source,
                     'image_prompt_authoring_seconds': round(time.monotonic() - started, 4),
                     'image_prompt_authoring_stages': stats})
        meta.pop('_image_retry_evaluation', None)
        meta.pop('_image_retry_candidate', None)
        meta.pop('_image_prior_corrections', None)
        meta.pop('_cancel_check', None)
        request = {key: meta[key] for key in ('image_prompt_source',
            'image_prompt_authoring_seconds', 'image_prompt_authoring_stages')}
        if isinstance(meta.get('storyboard_derivation'), dict):
            request['storyboard_derivation'] = copy.deepcopy(meta['storyboard_derivation'])
        request['authored_image_prompt'] = final
        request['authored_reference_images'] = [str(path) for path in paths]
        originals = [*(meta.get('_image_reference_manifest') or []), *(meta.get('reference_records') or [])]
        def same_path(row: dict[str, Any], path: Path) -> bool:
            from shortdrama_pipeline.production.media_utils import PROJECT_ROOT
            value = Path(str(row.get('path') or ''))
            return (value if value.is_absolute() else PROJECT_ROOT / value).resolve() == path.resolve()
        request['authored_reference_manifest'] = [
            next((copy.deepcopy(row) for row in originals if isinstance(row, dict) and row.get('path')
                  and same_path(row, path)),
                 {'path': str(path), 'kind': 'edit_base' if row['role'] == 'edit_base' else row['role'],
                  'id': row['id'] or 'edit_source', 'name': row['name'], 'required': False})
            for path, row in zip(paths, table)]
        if meta.get('local_edit_base_path'):
            request['authored_edit_base_path'] = meta['local_edit_base_path']
        try:
            result = self.provider.generate(final, output_path, aspect_ratio=aspect_ratio,
                negative_prompt='', reference_images=paths, metadata=meta)
        except Exception as error:
            # Preserve the provider exception and its retry/control semantics.
            # A rejected request still needs the actual LLM-authored prompt,
            # not the old caller-side draft, in the failed-attempt archive.
            error._shortdrama_authored_image_request = copy.deepcopy(request)
            raise
        result.metadata.update(request)
        return result
