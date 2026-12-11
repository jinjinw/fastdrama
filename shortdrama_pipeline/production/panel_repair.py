"""Repair addressed reference-board views without redrawing accepted panels."""
from __future__ import annotations

from pathlib import Path
from tempfile import mkdtemp
from typing import Any

from PIL import Image, ImageOps

from .asset_policy import PROP_VIEW_PANELS, SCENE_VIEW_PANELS, prop_view_repair_text

PANELS = tuple(panel for panel in PROP_VIEW_PANELS if panel != 'all_views')


def _bounds(size: tuple[int, int], index: int, columns: int, rows: int) -> tuple[int, int, int, int]:
    column, row = index % columns, index // columns
    width, height = size
    return (round(column * width / columns), round(row * height / rows),
            round((column + 1) * width / columns), round((row + 1) * height / rows))


def _fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    canvas = Image.new('RGB', size, 'white')
    image = ImageOps.contain(image.convert('RGB'), size, Image.Resampling.LANCZOS)
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def scene_space_reference(
    evaluation: dict[str, Any], metadata: dict[str, Any], candidate: Path,
    run_dir: Path | None, *, approved_style_reference: bool = False,
) -> dict[str, Any] | None:
    """Crop only a view whose space was approved, not the rejected whole grid.

    Its camera need not match the requested slot: this is a spatial reference,
    not an accepted output panel or a promise to preserve that camera.
    """
    semantic = evaluation.get('semantic') or {}
    if (metadata.get('reference_layout') != 'scene_four_view_board'
            or (((semantic.get('rubric') or {}).get('style_quality') or {}).get('critical') is not False
                and not approved_style_reference)):
        return None
    panels = tuple(panel for panel in SCENE_VIEW_PANELS if panel != 'all_views')
    from .scene_review import scene_view_blocks
    targets = {row.get('panel') for row in semantic.get('asset_view_corrections') or []
               if isinstance(row, dict)}
    usable = [row for row in semantic.get('scene_views') or [] if isinstance(row, dict)
              and row.get('panel') in panels and not scene_view_blocks(row)
              # Older reviews did not separate fixed-space consistency from
              # a blocking error shared by every view. A targeted old panel
              # is not positive evidence for an "approved" spatial anchor.
              and ('blocking_issue' in row or (row['panel'] not in targets and 'all_views' not in targets))]
    if not usable:
        return None
    chosen = max(usable, key=lambda row: (row.get('matches_requested_view') is True,
                                         row['panel'] == panels[0]))
    folder = (run_dir or candidate.parent) / 'artifacts' / 'image_repairs'
    folder.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix='space-anchor-', dir=folder))
    target = folder / 'scene_space.png'
    with Image.open(candidate) as image:
        image.crop(_bounds(image.size, panels.index(chosen['panel']), 2, 2)).save(target)
    return {'kind': 'scene_layout', 'id': 'inspected_scene_space',
            'name': '本轮已核对的空间关系', 'path': str(target), 'required': False,
            'role': '只参考建筑与陈设关系；不参考其画法，不复制机位、文字或排版',
            'source_path': str(candidate), 'source_panel': chosen['panel']}


def prepare_panel_repair(
    evaluation: dict[str, Any], references: list[Path], *, candidate_path: str | Path | None,
    run_dir: Path | None, config: dict[str, Any], metadata: dict[str, Any],
    reference_manifest: list[dict[str, Any]],
) -> tuple[str, list[Path], dict[str, Any], list[dict[str, Any]]] | None:
    semantic = evaluation.get('semantic') or {}
    rubric = semantic.get('rubric') or {}
    contract = metadata.get('asset_generation_contract') or {}
    views = contract.get('reference_views')
    targets = semantic.get('asset_view_corrections')
    reference_layout = metadata.get('reference_layout')
    if reference_layout not in {'prop_six_view_board', 'scene_four_view_board'}:
        return None
    is_scene = reference_layout == 'scene_four_view_board'
    panels = tuple(panel for panel in SCENE_VIEW_PANELS if panel != 'all_views') if is_scene else PANELS
    board_columns, board_rows = (2, 2) if is_scene else (3, 2)
    if (metadata.get('user_instruction')
            or semantic.get('asset_repair_scope') not in {'local', 'all_views'}
            or (rubric.get('style_quality') or {}).get('critical') is True
            or not isinstance(views, list) or len(views) != len(panels)
            or not all(isinstance(view, str) and view for view in views)
            or not targets or not candidate_path):
        return None
    prop_view_repair_text(targets, reference_layout=reference_layout)  # Typed addresses, never QA prose classification.
    # Explicit panel addresses, not a coarse multi-view scope label, define
    # what the provider may change. A global style/pose correction still uses
    # all_views or every panel and never freezes an unreviewed global change.
    if any(row['panel'] == 'all_views' for row in targets) or len(targets) >= len(panels):
        return None
    indexes = [panels.index(row['panel']) for row in targets]
    context_indexes = [index for index in range(len(panels)) if index not in indexes]
    if is_scene:
        from .scene_review import scene_view_blocks
        observed = {row.get('panel'): row for row in semantic.get('scene_views') or [] if isinstance(row, dict)}
        if not all(not scene_view_blocks(observed.get(panels[index], {}))
                   for index in context_indexes):
            return None  # Do not preserve a panel the inspector did not accept.
    # A failed per-view check does not mean every pixel in that view is wrong.
    # Local corrections must retain the candidate as edit context. Blanking a
    # whole view to fix one feature needlessly discards its correct geometry.
    reconstruct_scene_views = is_scene and semantic.get('asset_repair_scope') == 'all_views' and all(
        observed.get(panels[index], {}).get('matches_requested_view') is False
        or observed.get(panels[index], {}).get('consistent_with_other_views') is False
        for index in indexes)
    single_scene_view = reconstruct_scene_views and len(indexes) == 1
    try:
        capacity = int((config.get('image') or {}).get('max_reference_images', 5))
    except (ValueError, TypeError):
        return None
    if len(references) + 1 > capacity:
        return None  # Never discard an original reference to fit the repair.
    from .media_utils import PROJECT_ROOT
    candidate = Path(candidate_path)
    candidate = candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
    if not candidate.is_file():
        return None
    folder = (run_dir or candidate.parent) / 'artifacts' / 'image_repairs'
    folder.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix='panels-', dir=folder))
    with Image.open(candidate) as source:
        base = source.copy()
        base.save(folder / 'base.png')
    # Keep the complete source grid as edit context. Packing its failed views
    # into a different grid changed their aspect ratios and introduced padding
    # twice (before editing and on composition). It also hid spatial anchors.
    edit_path = folder / 'base.png'
    if reconstruct_scene_views:
        # Only accepted views establish the space. Do not send rejected
        # camera geometry back as an image-edit preservation target.
        canvas = base.copy()
        for index in indexes:
            canvas.paste('white', _bounds(canvas.size, index, board_columns, board_rows))
        edit_path = folder / 'edit_canvas.png'
        canvas.save(edit_path)
    target = '最后一张图' if references else '这张图'
    layout = '两行两列场景图' if is_scene else '两行三列道具图'
    requested = prop_view_repair_text(targets, reference_layout=reference_layout)
    labels = SCENE_VIEW_PANELS if is_scene else PROP_VIEW_PANELS
    requested += '\n原定视图：' + '；'.join(
        labels[panels[index]] + '为' + views[index].strip().rstrip('。；;.') for index in indexes)
    constraints = contract.get('constraints') or {}
    lines = [
        f'请修改{target}的{layout}，保持画幅和格子排列不变。',
        '前面的图片仅作原定的外观或画风参考。' if references else '',
        '展示状态：' + str(contract.get('reference_state') or '') if is_scene else
            '物件自身方向与状态：' + str(contract.get('reference_pose') or ''),
        ('以' + labels[panels[context_indexes[0]]] + '的建筑与陈设位置为依据，按目标机位重画出错格内的连接与位置。')
            if is_scene else '',
        requested,
        ('各格沿用同一空间，不镜像建筑或互换固定设施。' if is_scene else
         '保留原物件设计、标记所在的物理表面、完整轮廓和白底。'),
        str(constraints.get('text') or ''),
        '只改指定格子，其余格子及未提到的正确内容保持不变。',
    ]
    if single_scene_view:
        lines = [
            '根据参考图，画同一空间的一个新视角。只输出单张连续场景，不画四格。',
            ('最后一张参考图' if references else '参考图') + '中已完成的三格确定建筑、陈设与画风，留白部分不用复制。',
            '机位：' + views[indexes[0]].strip().rstrip('。；;.'),
            '展示状态：' + str(contract.get('reference_state') or ''),
            '只画本机位可见内容；被门框或墙面挡住的陈设可以不出现，不挪动它来凑齐画面。',
            str(constraints.get('scope') or ''),
            str(constraints.get('text') or ''),
        ]
    elif reconstruct_scene_views:
        # One request still fills every failed slot. Unlike a single-view
        # recreation, the result must retain the complete two-by-two grid.
        # Authored cameras, not an inspector's guessed world geometry, define
        # the new views; QA later inspects the recomposed original contract.
        lines = [
            '参照' + ('最后一张图' if references else '这张图') + '已完成的格子，补齐留白视角，输出完整两行两列场景图。',
            '已完成格确定同一建筑、陈设与画风，不新增设施，不复制留白。',
            *[labels[panels[index]] + '：' + views[index].strip().rstrip('。；;.') for index in indexes],
            '展示状态：' + str(contract.get('reference_state') or ''),
            '陈设留在原位，按机位与遮挡绘制；合格格子及画幅不变。',
            str(constraints.get('text') or ''),
        ]
    prompt = '\n'.join(line for line in lines if line)
    repair = {'folder': str(folder), 'indexes': indexes,
              'columns': 1 if single_scene_view else board_columns, 'rows': 1 if single_scene_view else board_rows,
              'board_columns': board_columns, 'board_rows': board_rows, 'source_grid': not single_scene_view}
    result_metadata = {**metadata, 'panel_repair': repair,
                       'edit_reference_image_paths': [str(path) for path in [*references, edit_path]]}
    if single_scene_view:
        result_metadata['scene_single_view_repair'] = True
    else:
        result_metadata['local_edit_base_path'] = str(edit_path)
        if reconstruct_scene_views:
            result_metadata['scene_view_reconstruction'] = True
    context_record = {'kind': 'edit_base', 'id': 'source_board', 'path': str(edit_path), 'required': False}
    if single_scene_view:
        # This is accepted spatial context for a new camera, not an image
        # whose framing should be preserved by an edit instruction.
        context_record.update(kind='scene_context', reference_role='scene_layout',
            name='同一场景的已验收视图，仅供空间和画法参考，不复用机位')
    manifest = [*reference_manifest, context_record]
    return prompt, [*references, edit_path], result_metadata, manifest


def complete_panel_repair(output_path: Path, metadata: dict[str, Any]) -> None:
    repair = metadata.get('panel_repair')
    if not isinstance(repair, dict) or repair.get('composed'):
        return
    folder = Path(repair['folder'])
    with Image.open(output_path) as result:
        result = result.copy()
        result.save(folder / 'provider_output.png')
    if repair.get('source_grid'):
        # This request returns a complete edited board, not independent image
        # patches. Its objects and gutters need not align with equal fractions
        # of either image. Mixing those fractions with the old board can cut
        # through objects and create seams even when the provider output is
        # intact. Deliver it unchanged; full-board QA checks every view again.
        repair.update(composed=True, composition_mode='provider_full_board')
        return
    with Image.open(folder / 'base.png') as source:
        board = source.copy()
    for slot, index in enumerate(repair['indexes']):
        source_index = index if repair.get('source_grid') else slot
        fragment = result.crop(_bounds(result.size, source_index, repair['columns'], repair['rows']))
        bounds = _bounds(board.size, index, repair.get('board_columns', 3), repair.get('board_rows', 2))
        # Keep existing grid boundaries as well as all unaddressed pixels.
        inner = (bounds[0] + 2, bounds[1] + 2, bounds[2] - 2, bounds[3] - 2)
        size = (inner[2] - inner[0], inner[3] - inner[1])
        patch = (fragment.resize(size, Image.Resampling.LANCZOS) if repair.get('source_grid') else
                 _fit(fragment, size))
        board.paste(patch.convert(board.mode), inner[:2])
    board.save(output_path)
    repair['composed'] = True
