"""Image failure classification, retry budgets, and local repair prompts."""
from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any
from shortdrama_pipeline.core.prompt_text import normalize_prompt_punctuation
from shortdrama_pipeline.production.asset_policy import (
    accepted_style_reference, prop_view_repair_text, WHITE_REFERENCE_BACKGROUND,
)
from shortdrama_pipeline.production.harness import (
    _compact_repair_text,
    image_repair_instruction,
    image_retry_limit,
    storyboard_repair_plan,
)
from .references import _dedupe_string_list
from .image_contract import (
    render_repair_requirements, render_repair_observations, repair_reference_name,
    repair_image_reference_ids, reconstruct_storyboard_frame,
)


def image_review_retry_metadata(metadata: dict[str, Any], previous: dict[str, Any] | None) -> dict[str, Any]:
    """Explain the last attempted edit without changing the frozen review scope."""
    result = dict(metadata)
    result.pop('_previous_image_repair', None)
    repair = ((previous or {}).get('semantic') or {}).get('repair_plan') or {}
    if isinstance(repair, dict) and repair:
        result['_previous_image_repair'] = {
            key: copy.deepcopy(repair[key]) for key in
            ('mode', 'change', 'requirement_ids', 'reference_ids') if key in repair}
    return result


def _is_non_retryable_image_provider_error(error: Exception) -> bool:
    text = str(error).lower()
    return any(
        marker in text
        for marker in (
            "api_key",
            "api key",
            "is required",
            "unauthorized",
            "forbidden",
            "invalid api key",
        )
    )


def _is_illicit_image_safety_rejection(error: Exception) -> bool:
    text = str(error).lower()
    return "safety" in text and "illicit" in text


def _is_image_safety_rejection(error: Exception) -> bool:
    text = str(error).lower()
    return any(
        marker in text
        for marker in (
            "rejected by the safety system",
            "safety_violations",
            "safety violation",
            "content policy",
            "content_policy_violation",
        )
    )


def _is_i2v_input_image_safety_rejection(error: Exception) -> bool:
    text = str(error).lower()
    return any(
        marker in text
        for marker in (
            "input image violates",
            "input image violated",
            "could not generate videos because the input image",
            "vertex ai's usage guidelines",
        )
    )


def _safety_safe_image_retry_prompt(
    metadata: dict[str, Any],
    *,
    category: str = "",
    original_prompt: str = "",
) -> str:
    item_id = str(metadata.get("shot_id") or metadata.get("id") or "").strip()
    title = str(metadata.get("shot_title") or metadata.get("name") or "当前情节").strip()
    kind = str(metadata.get("kind") or metadata.get("asset_kind") or "").strip().lower()
    if category != "illicit" and kind in {"subject", "reference_view", "subject_view"}:
        # Keep identity anchors when a provider rejects a character board.  A
        # generic fallback can otherwise become an unrelated but locally valid
        # scene and poison every downstream shot that binds this subject.
        identity_lines: list[str] = []
        for raw_line in str(original_prompt or "").splitlines():
            line = raw_line.strip()
            if line.startswith(("全图美术媒介硬约束：", "描述：", "Art style:", "Description:")):
                identity_lines.append(line)
        identity_block = identity_lines[:3]
        if not identity_block:
            name = str(metadata.get("name") or metadata.get("id") or "当前角色").strip()
            identity_block = [f"角色标签：{name}（只作内部身份区分，不要在图中显示文字）。"]
        return "\n".join(
            [
                "安全替代表达的主体参考图生成任务：",
                *[f"- 必须保留的角色身份与美术锚点：{line}" for line in identity_block],
                "- 生成单幅非照片式编辑插画，严格保持上述年龄段、性别呈现、脸型、发型、体型、服装结构、配色、独特标记和项目美术媒介。",
                "- 如果原任务涉及真实人物或公众人物，不复刻其精确面部、生物特征或可用于身份冒充的肖像；使用概括化面容、侧后方视角、远景或剪影表达其公开角色。",
                "- 只画该角色一人：中性站姿、完整全身、干净浅色背景；不增加环境、群像、道具或第二个人物。",
                "- 人物必须是成年人，画面安全、非血腥、非色情、非仇恨、非违法操作，不展示姓名、队徽、商标、签名、可读文字或媒体水印。",
            ]
        )
    return "\n".join(
        [
            "安全改写后的分镜首帧生成任务：",
            f"- 分镜ID：{item_id}",
            f"- 情节标题：{title}",
            "- 生成一张单幅 4:3 电影感叙事画面，延续所附参考图的角色身份、场景、道具外观和统一画风。",
            "- 仅表现该情节发生前或完成后的结果、人物反应与环境氛围；不要表现实施过程。",
            "- 将人物明确呈现为合法、获授权的日常工作或求助场景，避免任何犯罪暗示。",
            "- 不展示可执行的方法、步骤、技巧、工具使用细节、侵入行为或规避安全措施。",
            "- 敏感工具保持关闭、收纳或不在使用状态；画面重点放在人物表情、关系和剧情结果。",
            "- 不要字幕、UI、水印、可读文字、多格漫画、设定表或拼贴图。",
            "- 如果涉及真实人物或公众人物，改用非照片式编辑插画、概括化面容、侧后方远景或剪影，不复刻精确身份肖像。",
        ]
    )


def _repair_prompt_for_next_attempt(
    prompt: str,
    evaluation: dict[str, Any],
    *,
    metadata: dict[str, Any],
    event_stage: str,
) -> str:
    if str(metadata.get("kind") or event_stage).strip().lower().startswith(("storyboard", "shot")):
        return _storyboard_repair_prompt(prompt, evaluation, metadata=metadata)
    return _asset_repair_prompt(prompt, evaluation, metadata=metadata, event_stage=event_stage)


def _image_retry_limit_for_stage(config: dict[str, Any], event_stage: str) -> int:
    from shortdrama_pipeline.core.retry_policy import retry_limit
    evaluation = config.get("evaluation") if isinstance(config.get("evaluation"), dict) else {}
    image_cfg = config.get("image") if isinstance(config.get("image"), dict) else {}
    stage = str(event_stage or "").strip().lower()
    candidates: list[Any] = []
    if stage:
        candidates.extend(
            [
                evaluation.get(f"{stage}_image_retry_attempts"),
                evaluation.get(f"{stage}_retry_attempts"),
                image_cfg.get(f"{stage}_quality_retry_attempts"),
            ]
        )
    for value in candidates:
        if value is None:
            continue
        try:
            return retry_limit(value)
        except (TypeError, ValueError):
            continue
    return image_retry_limit(config)


def _image_fail_on_exhausted_retries(config: dict[str, Any]) -> bool:
    evaluation = config.get("evaluation") if isinstance(config.get("evaluation"), dict) else {}
    return bool(evaluation.get("fail_on_exhausted_retries", False))


def _storyboard_repair_prompt(prompt: str, evaluation: dict[str, Any], *, metadata: dict[str, Any]) -> str:
    """Replace the current repair note; never repeat the full cast or anchors."""
    from .image_review import is_llm_review
    if is_llm_review(evaluation.get('semantic')):
        return prompt + '\n本次修改：' + image_repair_instruction(evaluation)
    # These are renderer-owned section labels, not story keyword heuristics.
    # This also makes the function safe if a caller passes a previous retry.
    markers = ("\n重试修正：", "\n多主体身份重试约束：", "\n本轮修正：")
    ends = [prompt.find(marker) for marker in markers if marker in prompt]
    base = prompt[:min(ends)].strip() if ends else prompt.strip()
    contract = metadata.get("generation_contract") if isinstance(metadata.get("generation_contract"), dict) else {}
    required_ids = set(contract.get("required_reference_ids") or [])
    plan = storyboard_repair_plan(evaluation)
    if plan and required_ids and set(plan["target_ids"]).issubset(required_ids):
        if plan["mode"] == "input_conflict":
            raise ValueError("storyboard input conflict; no redraw can resolve contradictory requirements: " + plan["change"])
        label = "局部修正" if plan["mode"] == "local" else "整帧修正"
        if contract.get("opening_frame"):
            return (base + "\n本轮修正：" + label + "：" + "、".join(plan["target_ids"])
                    + "。只恢复上述原首帧要求，不把修复建议新增为姿势、距离或手数限制。")
        detail = "；".join(part for part in ["、".join(plan["target_ids"]), plan["region"], plan["change"],
                                         "保留：" + plan["keep"] if plan["keep"] else ""] if part)
        return base + "\n本轮修正：" + label + "：" + detail + "。其余正确画面保持不变，不提前执行后续动作。"
    failed_ids = [ref for ref in _failed_reference_ids_for_repair(evaluation) if ref in required_ids]
    if contract.get("opening_frame"):
        return (base + "\n本轮修正：核对失败参考：" + "、".join(failed_ids)
                + "。只恢复原首帧要求，不增加新的握法、手数、指尖角度或站位要求。")
    repair = str(image_repair_instruction(evaluation)).strip()
    for prefix in ("Quality repair instruction:", "质量重试指令："):
        if repair.startswith(prefix):
            repair = repair.split(prefix, 1)[1].strip()
            break
    semantic = evaluation.get("semantic") or {}
    repair = _complete_prompt_sentence(repair, 180 if semantic.get("repair_instructions") else 140)
    if not repair:
        repair = "按原首帧目标修复本次失败项。"
    scope = "核对失败参考：" + "、".join(failed_ids) + "。" if failed_ids else ""
    return (base + "\n本轮修正：" + scope + repair
            + " 只改上述错误，保留其余正确内容及首帧时序，不另编剧情。")


def _storyboard_retry_inputs(
    prompt: str, evaluation: dict[str, Any], references: list[Path], *,
    candidate_path: str | Path | None, run_dir: Path | None, config: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> tuple[str, list[Path]]:
    """Reuse the current candidate unless the review explicitly rejects it.

    A reframe may still edit the current image. Only an explicit decision not
    to reuse it reconstructs from original references and authored world facts.
    Without an exact image-ID map, do not make a selective local edit.
    """
    refs = list(references)
    plan = storyboard_repair_plan(evaluation)
    if not plan or plan["mode"] not in {"local", "reframe"} or not candidate_path:
        return prompt, refs
    if reconstruct_storyboard_frame(metadata or {}, evaluation):
        # The LLM authors a complete replacement from the same opening facts
        # and original references. The rejected image remains in the archive,
        # but cannot lock the next candidate into the same wrong projection.
        return prompt, refs
    if metadata is not None:
        contract = metadata.get("generation_contract") or {}
        allowed = set(contract.get("required_reference_ids") or [])
        if not allowed or not set(plan["target_ids"]).issubset(allowed):
            return prompt, refs
    reference_ids = (metadata or {}).get('reference_ids') or []
    mapped = (len(reference_ids) == len(references)
              and len(set(reference_ids)) == len(reference_ids)
              and set(plan['target_ids']).issubset(reference_ids))
    if not mapped:
        # Unknown image-to-ID bindings cannot safely support a selective edit.
        return prompt, refs
    image = config.get("image") or {}
    try:
        cap = int(image.get("max_reference_images") or 0)
    except (TypeError, ValueError):
        return prompt, refs
    candidate = Path(candidate_path)
    if not candidate.is_absolute():
        paths = [Path.cwd() / candidate]
        if run_dir is not None:
            paths += [Path(run_dir) / candidate, Path(run_dir).parent.parent / candidate]
        candidate = next((path for path in paths if path.is_file()), candidate)
    if not candidate.is_file() or candidate in refs:
        return prompt, refs
    if mapped:
        explicit_user_edit = bool((metadata or {}).get('user_instruction'))
        # Automatic repairs use the candidate as the first image. Add only the
        # identities/layout needed by the cited correction, never the whole
        # first-generation reference set. Explicit user-provided bindings keep
        # their existing order so their image numbers are not reinterpreted.
        edit_reference_ids = (list(reference_ids) if explicit_user_edit else
                              repair_image_reference_ids(evaluation, metadata or {}))
        if not set(edit_reference_ids).issubset(reference_ids):
            return prompt, list(references)
        evidence = [references[reference_ids.index(ref_id)] for ref_id in edit_reference_ids]
        refs = [*evidence, candidate] if explicit_user_edit else [candidate, *evidence]
        if cap <= 0 or len(refs) > cap:
            return prompt, list(references)
        from .image_review import is_llm_review
        if is_llm_review(evaluation.get('semantic')):
            # The prompt author receives the typed review and actual numbered
            # images through image_edit_metadata. Do not invoke legacy prose
            # renderers or reinterpret model-authored check IDs as fixed facts.
            return plan['change'], refs
        offset = 0 if explicit_user_edit else 1
        edit_metadata = {**(metadata or {}), 'reference_ids': edit_reference_ids,
                         'edit_reference_offset': offset}
        bindings = '，'.join(f'第{index}张是{repair_reference_name(rid, edit_metadata, with_image=False)}'
                            for index, rid in enumerate(edit_reference_ids, 1 + offset))
        opening = ((metadata or {}).get("generation_contract") or {}).get("opening_frame")
        change = (render_repair_requirements(evaluation, edit_metadata, for_edit=True)
                  if opening else plan['change'])
        # Duplicate removal needs the observed copies' locations. A simple
        # destination/state correction needs only its requested result.
        layout_correction = any(
            isinstance(row, dict) and row.get('requirement_id') == 'image.layout'
            and row.get('severity') == 'critical' and isinstance(row.get('correction'), str)
            and 0 < len(row['correction'].strip()) <= 120
            for row in (evaluation.get('semantic') or {}).get('findings') or [])
        observations = (render_repair_observations(evaluation, edit_metadata, duplicates_only=True)
                        if 'image.layout' in (plan.get('requirement_ids') or []) and not layout_correction else '')
        target = ('请修改最后一张图（待修改图），画幅不变。' if explicit_user_edit else
                  '请修改这张图，画幅不变。' if not evidence else
                  '请修改第一张图（待修改图），画幅不变。')
        instructions = [
            target,
            '参考图：' + bindings + '，只核对身份外观，当前状态按本次修改，不复制设定板。' if bindings else '',
            '当前图的问题是：' + observations + '。' if observations else '',
            change,
            '保留：' + plan['keep'] if not opening and plan['keep'] else '',
            '只改上述部分，未要求改变的身份、年龄、服装、位置和物件状态保持不变。',
        ]
        return '\n'.join(line for line in instructions if line), refs
    return prompt, list(references)


def _asset_repair_prompt(
    prompt: str,
    evaluation: dict[str, Any],
    *,
    metadata: dict[str, Any],
    event_stage: str,
) -> str:
    from .image_review import is_llm_review
    if is_llm_review(evaluation.get('semantic')):
        return prompt + '\n本次修改：' + image_repair_instruction(evaluation)
    # Only used if the candidate cannot accompany the edit. Keep the complete
    # immutable request here; the normal edit path sends a short correction.
    base = prompt.split("\n本轮修改：", 1)[0].strip()
    return base + "\n本轮修改：" + _asset_repair_change(evaluation)


def _asset_repair_change(evaluation: dict[str, Any]) -> str:
    repair = str(image_repair_instruction(evaluation)).strip()
    for prefix in ("Quality repair instruction:", "质量重试指令："):
        if repair.startswith(prefix):
            repair = repair.split(prefix, 1)[1].strip()
            break
    return _complete_prompt_sentence(repair, 180) or "按原要求修复本次未通过检查的部分。"


def _asset_retry_inputs(
    prompt: str, evaluation: dict[str, Any], references: list[Path], *,
    candidate_path: str | Path | None, run_dir: Path | None, config: dict[str, Any],
    metadata: dict[str, Any],
) -> tuple[str, list[Path]]:
    """Edit the saved candidate with a delta, not a second full-generation brief.

    External references retain their original order. If the candidate cannot
    be supplied safely, use the complete original request as a redraw instead
    of dropping constraints or silently truncating the reference list.
    """
    refs = list(references)
    contract = metadata.get("asset_generation_contract") or {}
    constraints = contract.get("constraints") or {}
    if (not candidate_path or not evaluation.get("semantic") or not constraints
            or not isinstance(constraints, dict)):
        return prompt, refs
    candidate = Path(candidate_path)
    if not candidate.is_absolute():
        from .media_utils import PROJECT_ROOT
        candidate = PROJECT_ROOT / candidate
    try:
        cap = int((config.get("image") or {}).get("max_reference_images", 5))
    except (TypeError, ValueError):
        return prompt, refs
    if not candidate.is_file() or candidate in refs or len(refs) + 1 > cap:
        return prompt, refs
    target = ("请修改最后一张图，画幅不变；前面的图片只作原定的外观或画风参考。"
              if refs else "请修改这张图，画幅不变。")
    # The candidate already contains its grid, views and display pose. Repeating
    # that drawing brief buries the actual correction. QA still checks the full,
    # immutable generation contract, including any constraints not repeated here.
    prop_board = metadata.get("reference_layout") == "prop_six_view_board"
    explicit_edit = bool(metadata.get("user_instruction"))
    rubric = (evaluation.get('semantic') or {}).get('rubric') or {}
    geometry_failed = any((rubric.get(key) or {}).get('critical') is True
                          for key in ('type_layout', 'view_framing'))
    pose = (str(contract.get("reference_pose") or "").strip()
            if prop_board and not explicit_edit and geometry_failed else "")
    subject_layout = (str(constraints.get('layout') or '').strip()
                      if contract.get('kind') == 'subject' and not explicit_edit else '')
    whole_board = bool(prop_board and (evaluation.get("semantic") or {}).get("asset_repair_scope") == "all_views")
    layout = str(metadata.get('reference_layout') or '')
    panel_changes = (prop_view_repair_text((evaluation.get('semantic') or {}).get('asset_view_corrections'),
                                          reference_layout=layout)
                     if layout in {'prop_six_view_board', 'scene_four_view_board'} and not explicit_edit else '')
    restyle = ((evaluation.get('semantic') or {}).get('rubric') or {}).get('style_quality') or {}
    target_style = (str(contract.get('visual_style') or '').strip()
                    if restyle.get('critical') is True and not explicit_edit else '')
    edit_prompt = normalize_prompt_punctuation("\n".join(line for line in [
        target,
        '按目标画法重新描绘整张图：' + target_style if target_style else '',
        panel_changes or _asset_repair_change(evaluation),
        '保留原有视图：' + subject_layout if subject_layout else '',
        '物件方向与状态：' + pose if pose else '',
        str(constraints.get('text') or '') if not explicit_edit else '',
        ('保留主体设计与未涉及的正确内容；原有渲染和纹理换成目标画法。' if target_style else
         "六格按上述要求统一调整，其余符合要求的内容保持不变。" if whole_board and not panel_changes else
         "只改上述问题，保留标记所在的物理表面，其余正确内容保持不变。" if prop_board and not explicit_edit else
         "只改上述问题，其余正确内容保持不变，不新增内容。"),
    ] if line))
    return edit_prompt, [*refs, candidate]


def _asset_retry_request(
    prompt: str, evaluation: dict[str, Any], references: list[Path], *,
    candidate_path: str | Path | None, run_dir: Path | None, config: dict[str, Any],
    metadata: dict[str, Any], reference_manifest: list[dict[str, Any]] | None = None,
) -> tuple[str, list[Path], dict[str, Any], list[dict[str, Any]]]:
    """Shared frontend/CLI retry policy, including optional existing style data."""
    from .image_review import is_llm_review
    if is_llm_review(evaluation.get('semantic')):
        if (evaluation['semantic'].get('repair_plan') or {}).get('mode') == 'reframe':
            return prompt, list(references), dict(metadata), list(reference_manifest or [])
        request, refs = _asset_retry_inputs(prompt, evaluation, references,
            candidate_path=candidate_path, run_dir=run_dir, config=config, metadata=metadata)
        return request, refs, dict(metadata), list(reference_manifest or [])
    restyle = _asset_style_edit_request(evaluation, references, candidate_path=candidate_path,
        run_dir=run_dir, config=config, metadata=metadata, reference_manifest=reference_manifest)
    if restyle is not None:
        return restyle
    from .panel_repair import prepare_panel_repair
    local = prepare_panel_repair(evaluation, references, candidate_path=candidate_path, run_dir=run_dir,
        config=config, metadata=metadata, reference_manifest=list(reference_manifest or []))
    if local is not None:
        return local
    rebuild = _asset_board_redraw_request(prompt, evaluation, references,
        candidate_path=candidate_path, metadata=metadata, reference_manifest=reference_manifest,
        config=config, run_dir=run_dir)
    if rebuild is not None:
        return rebuild
    request, refs = _asset_retry_inputs(prompt, evaluation, references,
        candidate_path=candidate_path, run_dir=run_dir, config=config, metadata=metadata)
    result_meta, manifest = dict(metadata), list(reference_manifest or [])
    rubric = (evaluation.get('semantic') or {}).get('rubric') or {}
    style_failed = (rubric.get('style_quality') or {}).get('critical') is True
    layout_failed = (rubric.get('type_layout') or {}).get('critical') is True
    try:
        capacity = int((config.get('image') or {}).get('max_reference_images', 5))
    except (TypeError, ValueError):
        capacity = 0
    if (metadata.get('kind') in {'subject', 'prop', 'scene'} and (style_failed or layout_failed)
            and not metadata.get('user_instruction') and not references and not refs and capacity >= 1):
        contract = metadata.get('asset_generation_contract') or {}
        style = str(contract.get('drawing_style') or contract.get('visual_style') or '')
        example = accepted_style_reference(run_dir, style, reference_layout=str(metadata.get('reference_layout') or ''))
        if example and (style_failed or example['layout_example']):
            refs = [Path(example['path'])]
            manifest.append(example)
            result_meta.update({'style_reference_only': True, 'style_reference_image_paths': [example['path']],
                                'reference_layout_example': example['layout_example']})
    return request, refs, result_meta, manifest


def _asset_board_redraw_request(
    prompt: str, evaluation: dict[str, Any], references: list[Path], *,
    candidate_path: str | Path | None, metadata: dict[str, Any],
    reference_manifest: list[dict[str, Any]] | None, config: dict[str, Any] | None = None,
    run_dir: Path | None = None,
) -> tuple[str, list[Path], dict[str, Any], list[dict[str, Any]]] | None:
    """Rebuild rejected geometry without making that geometry an edit anchor.

    This replaces the sole retry; it does not add a request. Local edits and
    structurally accepted style edits are handled before this branch. Original
    identity/style references retain their wire order and the immutable brief.
    """
    semantic = evaluation.get('semantic') or {}
    changes = semantic.get('asset_view_corrections')
    layout = metadata.get('reference_layout')
    expected_panels = ({'top_left', 'top_right', 'bottom_left', 'bottom_right'}
                       if layout == 'scene_four_view_board' else
                       {'top_left', 'top_middle', 'top_right', 'bottom_left', 'bottom_middle', 'bottom_right'})
    targets = {row.get('panel') for row in changes if isinstance(row, dict)} if isinstance(changes, list) else set()
    if (metadata.get('user_instruction') or metadata.get('kind') not in {'prop', 'scene'}
            or layout not in {'prop_six_view_board', 'scene_four_view_board'}
            or semantic.get('asset_repair_scope') != 'all_views'
            or targets not in ({'all_views'}, expected_panels)
            or not (metadata.get('asset_generation_contract') or {}).get('constraints')
            or not candidate_path):
        return None
    from .media_utils import PROJECT_ROOT
    candidate = Path(candidate_path)
    candidate = (candidate if candidate.is_absolute() else PROJECT_ROOT / candidate).resolve()
    original_references = [(path if path.is_absolute() else PROJECT_ROOT / path).resolve()
                           for path in references]
    if not candidate.is_file() or candidate in original_references:
        return None
    change = prop_view_repair_text(changes, reference_layout=metadata['reference_layout'])
    if not change:
        return None
    # Whole-board instructions are authored to stand alone; panel corrections
    # may refer to accepted cells in the old grid, which is no longer supplied.
    if str(semantic.get('repair_instruction') or '').strip():
        change = _asset_repair_change(evaluation)
    # This is our renderer-owned delimiter, not a story-keyword classifier.
    original = prompt.split('\n本轮修改：', 1)[0].strip()
    request = normalize_prompt_punctuation(original + '\n本轮要点：' + change)
    result_meta = dict(metadata)
    for key in ('local_edit_base_path', 'edit_reference_image_paths', 'asset_style_edit', 'panel_repair'):
        result_meta.pop(key, None)
    result_meta.update({'asset_board_redraw': True, 'rejected_board_path': str(candidate)})
    refs, manifest = list(references), list(reference_manifest or [])
    try:
        capacity = int(((config or {}).get('image') or {}).get('max_reference_images', 5))
    except (TypeError, ValueError):
        capacity = 0
    # User-supplied identity references retain precedence; only automatic
    # style-only inputs may be supplemented by a same-attempt spatial anchor.
    if metadata.get('kind') == 'scene' and len(refs) < capacity and (
            not refs or metadata.get('style_reference_only')):
        from .panel_repair import scene_space_reference
        anchor = scene_space_reference(evaluation, metadata, candidate, run_dir,
            approved_style_reference=bool(refs and metadata.get('project_style_reference')
                                          and metadata.get('style_reference_only')))
        if anchor is not None:
            refs.append(Path(anchor['path']))
            manifest.append(anchor)
            result_meta.update({'scene_anchor_reference': True, 'style_reference_only': False,
                                'scene_anchor_source_panel': anchor['source_panel']})
    return request, refs, result_meta, manifest


def _asset_style_edit_request(
    evaluation: dict[str, Any], references: list[Path], *, candidate_path: str | Path | None,
    run_dir: Path | None, config: dict[str, Any], metadata: dict[str, Any],
    reference_manifest: list[dict[str, Any]] | None,
) -> tuple[str, list[Path], dict[str, Any], list[dict[str, Any]]] | None:
    """Restyle a structurally accepted board in the sole existing retry.

    QA must explicitly accept its layout and identify style as the only
    critical rubric. Missing review fields do not grant this preservation.
    Original user references are never reclassified or overridden. A passed
    character board may supply drawing style, but the edit base must come first:
    putting the exemplar first can make its object replace the target.
    """
    rubric = (evaluation.get('semantic') or {}).get('rubric') or {}
    if (metadata.get('kind') not in {'subject', 'prop', 'scene'} or metadata.get('user_instruction')
            or (rubric.get('style_quality') or {}).get('critical') is not True
            or (rubric.get('type_layout') or {}).get('critical') is not False
            or any(row.get('critical') is True for key, row in rubric.items() if key != 'style_quality')
            or not candidate_path or (references and not metadata.get('style_reference_only'))):
        return None
    from .media_utils import PROJECT_ROOT
    candidate = Path(candidate_path)
    candidate = (candidate if candidate.is_absolute() else PROJECT_ROOT / candidate).resolve()
    try:
        capacity = int((config.get('image') or {}).get('max_reference_images', 5))
    except (TypeError, ValueError):
        return None
    if not candidate.is_file() or len(references) + 1 > capacity or candidate in [path.resolve() for path in references]:
        return None
    refs, manifest = list(references), list(reference_manifest or [])
    style = str((metadata.get('asset_generation_contract') or {}).get('visual_style') or '')
    if not style:
        return None
    name = str(metadata.get('name') or '').strip()
    subject = f'（{name}）' if name else ''
    layout = str(metadata.get('reference_layout') or '')
    example = None
    if not refs and metadata.get('kind') == 'prop' and layout == 'prop_six_view_board' and capacity >= 2:
        # The shared character artwork establishes this production's medium.
        # Another product board can reinforce the target's existing render
        # rather than demonstrate the intended drawing style.
        contract = metadata.get('asset_generation_contract') or {}
        proposed = accepted_style_reference(run_dir, str(contract.get('drawing_style') or style))
        if (proposed and proposed.get('reference_role') == 'style_only'
                and Path(proposed['path']).resolve() != candidate):
            example = {**proposed, 'layout_example': False, 'reference_role': 'style_only',
                       'name': '已合格角色图的画法，不是本次绘制对象'}
    project_guide = bool(refs and metadata.get('project_style_reference'))
    target = (f'请按目标画法重新描绘第{len(refs) + 1}张图{subject}；前面的图只参考画法，不复制其中内容。'
              if refs else f'请按目标画法重新描绘这张图{subject}。')
    if project_guide:
        target = f'请按后面参考图的画法重新绘制第1张图{subject}；后面的图只参考画法，不复制其中内容。'
    if example:
        target = f'请把第1张图按第2张图的画法重新绘制{subject}；只画第1张的对象，不复制第2张的内容。'
    corrections = (prop_view_repair_text((evaluation.get('semantic') or {}).get('asset_view_corrections'),
                    reference_layout=layout)
                   if layout in {'prop_six_view_board', 'scene_four_view_board'} else '')
    change = corrections or _asset_repair_change(evaluation)
    constraints = (metadata.get('asset_generation_contract') or {}).get('constraints') or {}
    background = str(constraints.get('background') or '')
    if not background and layout in {'prop_six_view_board', 'character_turnaround_board', 'ensemble_reference_board'}:
        # Saved contracts predate the separate background constraint. These
        # declared layouts already require white sheets; scenes do not.
        background = WHITE_REFERENCE_BACKGROUND
    request = normalize_prompt_punctuation('\n'.join([
        target, change, '目标画法：' + style,
        '主体设计、配色、格位和机位不变，不增删对象，画幅不变；重画线条、明暗和纹理，不只调色或叠加滤镜。',
        background,
        str(constraints.get('text') or
            '保留原有文字，不新增文字或标记。'),
    ]))
    result_meta = {**metadata, 'local_edit_base_path': str(candidate), 'asset_style_edit': True,
                   'style_reference_image_paths': [str(path) for path in refs] + ([example['path']] if example else []),
                   'style_reference_only': bool(refs or example), 'reference_layout_example': False}
    base_record = {'kind': 'edit_base', 'id': 'style_edit_candidate', 'path': str(candidate),
                   'required': False, 'role': '待修改底图；仅保留设计和视图，不参考其错误画法'}
    if example:
        return request, [candidate, Path(example['path'])], result_meta, [base_record, example]
    if project_guide:
        return request, [candidate, *refs], result_meta, [base_record, *manifest]
    return request, [*refs, candidate], result_meta, [*manifest, base_record]


def image_edit_metadata(
    metadata: dict[str, Any], references: list[Path], candidate_path: str | Path | None,
) -> dict[str, Any]:
    """Mark the actual transmitted edit base despite relative/absolute paths."""
    result = dict(metadata)
    # Metadata may come from a saved edit. A fresh reframe must not name an
    # old candidate that is absent from this request's actual image list.
    result.pop("local_edit_base_path", None)
    result.pop("edit_reference_image_paths", None)
    if candidate_path:
        from .media_utils import PROJECT_ROOT

        def resolved(path: str | Path) -> Path:
            value = Path(path)
            return (value if value.is_absolute() else PROJECT_ROOT / value).resolve()

        candidate = resolved(candidate_path)
        if candidate in {resolved(path) for path in references}:
            result["local_edit_base_path"] = str(candidate)
            result["edit_reference_image_paths"] = [str(path) for path in references]
    return result


def _complete_prompt_sentence(value: str, limit: int) -> str:
    text = " ".join(str(value or "").replace("…", " ").split()).strip()
    if len(text) <= limit:
        return text
    return _compact_repair_text(text, limit=limit)


def _failed_reference_ids_for_repair(evaluation: dict[str, Any]) -> list[str]:
    semantic = evaluation.get("semantic") if isinstance(evaluation.get("semantic"), dict) else {}
    ids: list[str] = []
    reference = semantic.get("reference_consistency") if isinstance(semantic.get("reference_consistency"), dict) else {}
    for key in ("missing_or_wrong_ids", "swapped_or_confused_ids"):
        raw = reference.get(key)
        if isinstance(raw, list):
            ids.extend(str(item).strip() for item in raw if str(item).strip())
    checks = semantic.get("pairwise_reference_checks")
    if isinstance(checks, list):
        for check in checks:
            if isinstance(check, dict) and str(check.get("status") or "") == "fail":
                ref_id = str(check.get("id") or "").strip()
                if ref_id:
                    ids.append(ref_id)
    for issue in evaluation.get("issues") if isinstance(evaluation.get("issues"), list) else []:
        ids.extend(_reference_ids_from_text(str(issue)))
    return _dedupe_string_list([item for item in ids if item])


def _reference_ids_from_text(text: str) -> list[str]:
    return re.findall(r"\b(?:subject|prop|scene):[A-Za-z0-9_]+(?:[.-][A-Za-z0-9_]+)*", text)


def _extract_reference_binding(prompt: str) -> str:
    text = str(prompt or "")
    starts = [text.find(marker) for marker in ("参考图绑定：", "Reference_Image_Binding:")]
    starts = [index for index in starts if index >= 0]
    if not starts:
        return ""
    start = min(starts)
    return text[start:].strip()


def _clip_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


def _evaluation_reason_summary(evaluation: dict[str, Any] | None, *, limit: int = 420) -> str:
    if not isinstance(evaluation, dict):
        return ""
    semantic = evaluation.get("semantic") if isinstance(evaluation.get("semantic"), dict) else {}
    parts: list[str] = []
    repair = storyboard_repair_plan(evaluation)
    if semantic.get("status") == "fail" and repair and repair.get("requirement_ids"):
        parts.append(image_repair_instruction(evaluation))
    if semantic.get("score") is not None:
        try:
            parts.append(f"score {float(semantic.get('score')):.2f}")
        except (TypeError, ValueError):
            pass
    reason = str(semantic.get("reason") or "").strip()
    if reason:
        parts.append(reason)
    issues = evaluation.get("issues") if isinstance(evaluation.get("issues"), list) else []
    warnings = evaluation.get("warnings") if isinstance(evaluation.get("warnings"), list) else []
    parts.extend(str(item) for item in issues[:4] if item)
    parts.extend(str(item) for item in warnings[:3] if item)
    return _clip_text("; ".join(parts), limit)
