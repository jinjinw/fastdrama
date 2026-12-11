from __future__ import annotations

from typing import Any
from pathlib import Path
import json

from shortdrama_pipeline.core.models import StoryPlan


PROMOTION_MIN_REFERENCE_COUNT = 2
WHITE_REFERENCE_BACKGROUND = '保持纯白底；画风的色调、光照和纹理只用于主体。'

# Shared by generation and QA; a grid must mean the same thing to both.
PROP_PROJECTION_RULE = (
    "各格画完整投影，俯仰不是部位特写。未要求同尺度时可分格缩放，不用跨格像素大小判比例。"
    "正常遮挡和薄边不等于裁切；同一姿态的各向轮廓可不同，孔洞和内面按实际可见部分画。"
    "这是外观识别参考，不是三维建模或工程图。不反推未指定的装配、尺寸及遮挡关系；俯仰投影有多种物理解释时只记warnings。原文明确结构的直接可见矛盾仍须失败；标记按下列可辨性规则评估。"
    "六格及主要观察方向须齐全；辅助格角度近似或重复，但全板仍能辨认外观结构时只记warnings；缺主要方向而无法辨认结构仍须失败。"
    "格高不等、留白差异、轻微斜角及不影响身份或主要结构的小构造投影差异只记warnings；"
    "不凭小构造朝向单独认定整格缺失，不按工程精度验收默认排版。"
)
PROP_DRAWING_PROJECTION_RULE = '机位以物件自身为准，正对指定方向；各格呈现完整投影，俯仰不是部位特写。'
PROP_VIEW_PANELS = {
    'top_left': '上排左格（正前）', 'top_middle': '上排中格（正后）',
    'top_right': '上排右格（左侧）', 'bottom_left': '下排左格（右侧）',
    'bottom_middle': '下排中格（正上）', 'bottom_right': '下排右格（正下）',
    'all_views': '六格',
}
SCENE_VIEW_PANELS = {
    'top_left': '上排左格', 'top_right': '上排右格',
    'bottom_left': '下排左格', 'bottom_right': '下排右格',
    'all_views': '四格',
}
PROP_GRID_LAYOUT = "白底六视图，画布均分两行三列等大格，细浅灰线分隔；每格内完整呈现物体，四周留白。"
PROP_SIX_VIEW_LAYOUT = (
    PROP_GRID_LAYOUT + "上排从左到右为正前、正后、左侧；下排为右侧、正上、正下。"
    "接近正交投影，同物同形。" + PROP_DRAWING_PROJECTION_RULE
)
PROP_TEXT_RULE = (
    "物内字样和标记按描述保留，必要文字清楚完整；不加画外说明、视图标签、水印或界面。"
)
PROP_TEXT_REVIEW_RULE = (
    "明确指定内容的字样和身份标记须完整、位置正确，至少在能看清该表面的视图中准确呈现，不要求每格可读。"
    "窄斜面或明显透视缩短处遗漏小标记只记warnings，不补到侧壁或隐藏面；可见字样改义、标记移到另一物理表面或新增副本仍须失败。"
    "未给具体内容、仅用于背景质感的小字或装饰线，缺少、模糊或排版差异只记warnings。"
    "若缺失会改变物件身份、剧情证据或明确用户交付要求，仍须失败；用户明确禁项及逐格交付要求优先。"
)
SCENE_FOUR_VIEW_LAYOUT = (
    "四视图排成两行两列：上排基准视角、附近左前斜角；下排附近右前斜角、较近视角。明确机位要求优先。"
    "围绕同一主要活动区，空间、时刻与光线不变。"
)
SCENE_SPACE_CONTINUITY = (
    '先定首格空间，其余只换机位；陈设原位，允许遮挡，不要求每格拍全，不挪动、旋转或镜像物件。'
)
SCENE_LAYOUT_AUTHORITY = (
    '用户明确空间要求及剧情必要连接不变。验收后的场景图确定设施与布局；'
    '文字布局是设计草案，非用户指定的墙向、门位以该图为准，不为对齐草案挪动设施。'
    '人物与道具仍保持相对地标的原站位，后续动作须可达。'
)
SCENE_EMPTY_SCOPE = "空场景，不画人物或独立剧情道具；保持必要设施及主要通行、活动区域。"
SCENE_TEXT_RULE = (
    "指定的文字和标记留在原位置，背面或遮挡视角不复制补字；"
    "其它标牌留白，不加画外说明、视图标签、水印或界面。"
)


def accepted_style_reference(run_dir: Path | None, style: str, *, reference_layout: str = '') -> dict[str, Any] | None:
    """Best existing accepted drawing, preferring the same board type."""
    if run_dir is None or not style:
        return None
    from .media_utils import PROJECT_ROOT
    attempts = (run_dir / 'image_attempts').resolve()
    choices = []
    paths = list((attempts / 'subject').glob('*/attempt_*.json'))
    if reference_layout == 'prop_six_view_board':
        paths.extend((attempts / 'prop').glob('*/attempt_*.json'))
    for record_path in sorted(paths):
        try:
            record = json.loads(record_path.read_text())
            meta, evaluation = record.get('metadata') or {}, record.get('evaluation') or {}
            contract = meta.get('asset_generation_contract') or {}
            layout = meta.get('reference_layout')
            same_layout = reference_layout == 'prop_six_view_board' and layout == reference_layout
            if (evaluation.get('status') != 'pass' or meta.get('user_instruction')
                    or (contract.get('drawing_style') or contract.get('visual_style')) != style
                    or layout not in {'character_turnaround_board', reference_layout}):
                continue
            semantic = evaluation.get('semantic') or {}
            grade = (semantic.get('rubric') or {}).get('style_quality') or {}
            if semantic.get('status') != 'pass' or grade.get('critical') or not grade.get('max_score'):
                continue
            layout_grade = (semantic.get('rubric') or {}).get('type_layout') or {}
            if same_layout and (layout_grade.get('critical') or not layout_grade.get('max_score')
                    or float(layout_grade.get('score') or 0) / float(layout_grade['max_score']) < .8):
                continue
            image = Path(record.get('image_path') or '')
            image = (image if image.is_absolute() else PROJECT_ROOT / image).resolve()
            if not image.is_relative_to(attempts) or not image.is_file():
                continue
            choices.append((same_layout, float(grade.get('score') or 0) / float(grade['max_score']),
                float(semantic.get('score') or 0), str(image)))
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    if not choices:
        return None
    same_layout, _, _, path = max(choices)
    return {'kind': 'style', 'id': 'accepted_project_drawing_style',
            'name': '画法与视图排布示例' if same_layout else '画法示例',
            'path': path, 'required': False, 'layout_example': same_layout,
            'reference_role': 'style_and_layout' if same_layout else 'style_only'}


def prop_view_repair_text(targets: Any, *, reference_layout: str = 'prop_six_view_board') -> str:
    """Render typed panel addresses, never infer locations from QA prose."""
    if targets is None:
        return ''  # Saved reviews predate panel-addressed corrections.
    panels = SCENE_VIEW_PANELS if reference_layout == 'scene_four_view_board' else PROP_VIEW_PANELS
    if not isinstance(targets, list) or len(targets) > len(panels) - 1:
        raise ValueError('asset_view_corrections must be a list within the board panel count')
    seen = set()
    lines = []
    for target in targets:
        if not isinstance(target, dict) or set(target) != {'panel', 'change'}:
            raise ValueError('Each asset view correction needs exactly panel and change')
        panel, change = target['panel'], target['change']
        if not isinstance(panel, str) or panel not in panels or panel in seen:
            raise ValueError('Asset view correction panel must be valid and unique')
        if not isinstance(change, str) or not 0 < len(change.strip()) <= 120:
            raise ValueError('Asset view correction change must contain 1–120 characters')
        seen.add(panel)
        lines.append(panels[panel] + '：' + change.strip())
    if 'all_views' in seen and len(seen) != 1:
        raise ValueError('all_views cannot overlap individual panel corrections')
    if sum(len(target['change'].strip()) for target in targets) > 180:
        raise ValueError('Asset view corrections must total at most 180 characters')
    return '\n'.join(lines)


def initial_asset_reference_inputs(
    references: list[Path], metadata: dict[str, Any], manifest: list[dict[str, Any]], *,
    run_dir: Path | None, config: dict[str, Any],
) -> tuple[list[Path], dict[str, Any], list[dict[str, Any]]]:
    """Use accepted project artwork for asset drawing style, without waiting here.

    User references take precedence. The caller controls readiness; this helper
    adds no model call and never imports another production's artwork or an
    unaccepted candidate.
    """
    layouts = {'prop': 'prop_six_view_board', 'scene': 'scene_four_view_board'}
    if (references or metadata.get('user_instruction')
            or layouts.get(metadata.get('kind')) != metadata.get('reference_layout')
            or metadata.get('kind') not in layouts):
        return references, metadata, manifest
    try:
        capacity = int((config.get('image') or {}).get('max_reference_images', 5))
    except (TypeError, ValueError):
        return references, metadata, manifest
    if capacity < 1:
        return references, metadata, manifest
    contract = metadata.get('asset_generation_contract') or {}
    style = str(contract.get('drawing_style') or contract.get('visual_style') or '')
    # Character artwork establishes the medium without suggesting another
    # asset's shape, room layout or reference-board arrangement.
    example = accepted_style_reference(run_dir, style)
    if not example:
        return references, metadata, manifest
    return [Path(example['path'])], {
        **metadata, 'style_reference_only': True, 'style_reference_image_paths': [example['path']],
        'reference_layout_example': False, 'project_style_reference': True,
    }, [*manifest, {**example, 'name': '本项目画法示例，不复制其中人物或构图'}]


def prop_reference_layout(prop: Any) -> str:
    """Show each planned view's visible content without repeating the design."""
    views = (getattr(prop, 'visual_spec', None) or {}).get('reference_views')
    if views is None:
        return PROP_SIX_VIEW_LAYOUT
    if (not isinstance(views, list) or len(views) != 6
            or any(not isinstance(view, str) or not view.strip() for view in views)):
        raise ValueError('prop.reference_views must contain six nonempty view descriptions')
    labels = ('正前', '正后', '左侧', '右侧', '正上', '正下')
    panels = [f'{label}：{view.strip().rstrip("。；;.")}' for label, view in zip(labels, views)]
    return (PROP_GRID_LAYOUT + '接近正交投影，同物同形。' + PROP_DRAWING_PROJECTION_RULE + '\n'
            + '上排从左到右：' + '；'.join(panels[:3]) + '。\n'
            + '下排从左到右：' + '；'.join(panels[3:]) + '。')


def scene_reference_layout(scene: Any) -> str:
    """Use authored reference cameras or nearby defaults, not a compulsory reverse."""
    views = (getattr(scene, 'visual_spec', None) or {}).get('reference_views')
    if not views:
        return SCENE_FOUR_VIEW_LAYOUT + SCENE_SPACE_CONTINUITY
    if (not isinstance(views, list) or len(views) != 4
            or any(not isinstance(view, str) or not view.strip() for view in views)):
        raise ValueError('scene.reference_views must contain four nonempty camera directions')
    text = [view.strip().rstrip('。；;.') for view in views]
    return ('四视图排成两行两列，保持同一时刻与光线。' + SCENE_SPACE_CONTINUITY + '\n'
            + '\n'.join(label + '：' + view + '。' for label, view in zip(
                ('上排左格', '上排右格', '下排左格', '下排右格'), text)))


def scene_reference_metadata() -> dict[str, Any]:
    """Board slots are fixed; the authored contract owns their camera meanings."""
    return {'reference_layout': 'scene_four_view_board',
            'included_views': ['top_left', 'top_right', 'bottom_left', 'bottom_right']}


def subject_visual_form(subject: Any) -> str:
    """Return the visual reference contract for a planned subject."""
    visual_spec = getattr(subject, "visual_spec", {})
    visual_spec = visual_spec if isinstance(visual_spec, dict) else {}
    explicit = str(
        visual_spec.get("form")
        or visual_spec.get("visual_form")
        or visual_spec.get("entity_form")
        or ""
    ).strip().casefold().replace("-", "_").replace(" ", "_")
    if explicit in {"ensemble", "group", "crowd", "群体", "群像"}:
        return "ensemble"
    if explicit in {
        "interface",
        "interface_presence",
        "digital_interface",
        "disembodied_voice",
        "nonphysical",
        "nonphysical_presence",
        "界面",
        "无实体",
        "画外音",
    }:
        return "nonphysical_presence"
    if explicit:
        return "physical_character"

    return "physical_character"


def subject_supports_turnaround_views(subject: Any) -> bool:
    """Return whether side/back references describe one stable physical body."""
    return subject_visual_form(subject) == "physical_character"


def subject_is_ensemble(subject: Any) -> bool:
    """Return whether one subject asset represents multiple interchangeable people."""
    return subject_visual_form(subject) == "ensemble"


def subject_reference_metadata(subject: Any) -> dict[str, Any]:
    """Describe the single reference board expected for a planned subject."""
    visual_form = subject_visual_form(subject)
    if visual_form == "ensemble":
        return {
            "subject_form": visual_form,
            "reference_layout": "ensemble_reference_board",
            "included_views": ["group_front_lineup"],
            "primary_view": "ensemble_board",
        }
    if visual_form == "nonphysical_presence":
        return {
            "subject_form": visual_form,
            "reference_layout": "character_turnaround_board",
            "included_views": ["face_closeup", "front", "left", "back"],
            "primary_view": "turnaround_board",
        }
    return {
        "subject_form": visual_form,
        "reference_layout": "character_turnaround_board",
        "included_views": ["face_closeup", "front", "left", "back"],
        "primary_view": "turnaround_board",
    }


def dialogue_subject_coverage_issues(plan: StoryPlan) -> list[dict[str, str]]:
    """Find dialogue speakers that cannot own one stable visual/voice identity."""
    lookup: dict[str, Any] = {}
    for subject in plan.subjects:
        for value in (subject.id, subject.name):
            key = _subject_lookup_key(value)
            if key:
                lookup[key] = subject

    issues: list[dict[str, str]] = []
    for shot in plan.shots:
        for line in shot.dialogues:
            speaker = str(getattr(line, "speaker", "") or "").strip()
            if not speaker:
                continue
            subject = lookup.get(_subject_lookup_key(speaker))
            if subject is None:
                issues.append(
                    {
                        "code": "unbound_dialogue_speaker",
                        "shot_id": str(shot.id),
                        "speaker": speaker,
                        "detail": "speaker has no planned subject identity asset",
                    }
                )
                continue
            if subject_is_ensemble(subject):
                issues.append(
                    {
                        "code": "ambiguous_ensemble_speaker",
                        "shot_id": str(shot.id),
                        "speaker": speaker,
                        "subject_id": str(subject.id),
                        "detail": "a group asset cannot own one visible mouth and one stable voice",
                    }
                )
            if not isinstance(getattr(subject, "voice_profile", None), dict) or not subject.voice_profile:
                issues.append(
                    {
                        "code": "missing_subject_voice_profile",
                        "shot_id": str(shot.id),
                        "speaker": speaker,
                        "subject_id": str(subject.id),
                        "detail": "speaking subject has no stable voice bible",
                    }
                )
    return issues


def speaking_subject_ids(plan: StoryPlan) -> set[str]:
    """Return plan subject IDs that own at least one scripted dialogue line."""
    lookup: dict[str, str] = {}
    for subject in plan.subjects:
        for value in (subject.id, subject.name):
            key = _subject_lookup_key(value)
            if key:
                lookup[key] = subject.id

    result: set[str] = set()
    for shot in plan.shots:
        for line in shot.dialogues:
            subject_id = lookup.get(_subject_lookup_key(line.speaker))
            if subject_id:
                result.add(subject_id)
    return result


def asset_reference_counts(plan: StoryPlan) -> dict[str, dict[str, int]]:
    subjects = {subject.id: 0 for subject in plan.subjects}
    props = {prop.id: 0 for prop in plan.props}
    scenes = {scene.id: 0 for scene in plan.scenes}

    for shot in plan.shots:
        if shot.scene_id in scenes:
            scenes[shot.scene_id] += 1
        for subject_id in set(shot.subjects):
            if subject_id in subjects:
                subjects[subject_id] += 1
        for prop_id in set(shot.props):
            if prop_id in props:
                props[prop_id] += 1

    return {"subjects": subjects, "props": props, "scenes": scenes}


def promoted_asset_ids(plan: StoryPlan, *, min_reference_count: int = PROMOTION_MIN_REFERENCE_COUNT) -> dict[str, set[str]]:
    """Return every planned asset ID that must have a saved reference image.

    Reference counts still describe how often an asset is reused, but they no
    longer decide whether the asset exists in the production workspace. Keeping
    one-off entities as text-only context made the canvas and asset library look
    incomplete and weakened downstream visual grounding.
    """
    counts = asset_reference_counts(plan)
    return {kind: set(values) for kind, values in counts.items()}


def should_promote_asset(
    plan: StoryPlan,
    kind: str,
    item_id: str,
    *,
    min_reference_count: int = PROMOTION_MIN_REFERENCE_COUNT,
) -> bool:
    bucket = _kind_bucket(kind)
    return str(item_id) in promoted_asset_ids(
        plan, min_reference_count=min_reference_count
    ).get(bucket, set())


def asset_policy_payload(plan: StoryPlan, *, min_reference_count: int = PROMOTION_MIN_REFERENCE_COUNT) -> dict[str, Any]:
    counts = asset_reference_counts(plan)
    promoted = promoted_asset_ids(plan, min_reference_count=min_reference_count)
    return {
        "schema_version": 1,
        "promotion_rule": "all planned subjects, props, and scenes require saved reference assets",
        "min_reference_count": min_reference_count,
        "counts": counts,
        "speaking_subject_ids": sorted(speaking_subject_ids(plan)),
        "promoted": {kind: sorted(values) for kind, values in promoted.items()},
        "inline": {
            kind: sorted(item_id for item_id in counts[kind] if item_id not in promoted[kind])
            for kind in counts
        },
    }


def asset_record_policy(
    plan: StoryPlan,
    kind: str,
    item_id: str,
    *,
    min_reference_count: int = PROMOTION_MIN_REFERENCE_COUNT,
) -> dict[str, Any]:
    bucket = _kind_bucket(kind)
    counts = asset_reference_counts(plan).get(bucket, {})
    count = int(counts.get(str(item_id), 0))
    speaking_subject = bucket == "subjects" and str(item_id) in speaking_subject_ids(plan)
    required = str(item_id) in counts
    return {
        "reference_count": count,
        "speaking_subject": speaking_subject,
        "asset_required": required,
        "asset_policy": (
            "speaking_subject_identity_asset"
            if speaking_subject
            else "reused_reference_asset"
            if count >= min_reference_count
            else "planned_reference_asset"
            if required
            else "unknown_asset"
        ),
    }


def _kind_bucket(kind: str) -> str:
    normalized = str(kind or "").strip().lower()
    aliases = {
        "subject": "subjects",
        "subjects": "subjects",
        "prop": "props",
        "props": "props",
        "scene": "scenes",
        "scenes": "scenes",
    }
    return aliases.get(normalized, normalized)


def _subject_lookup_key(value: Any) -> str:
    return " ".join(str(value or "").strip().split()).casefold()
