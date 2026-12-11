from __future__ import annotations

from pathlib import Path
from typing import Any
from shortdrama_pipeline.planning.reference_budget import storyboard_reference_limit

DEFAULT_MAX_REFERENCE_IMAGES = 8


def _storyboard_layout_setup(item: Any) -> tuple[str, str, dict[str, str]]:
    visual = getattr(item, 'visual_directive', None) or {}
    opening = visual.get('opening_frame') or {}
    spatial = visual.get('spatial_state') or {}
    visible = set(opening.get('subject_ids') or [])
    positions = {sid: station for sid, station in (spatial.get('opening_positions') or {}).items() if sid in visible}
    return item.scene_id, str(spatial.get('scene_layout') or ''), positions


def _storyboard_layout_state_compatible(source: Any, target: Any) -> bool:
    """Do not import another frame's prop, wardrobe or representation state.

    This is a conservative check of authored fields, not a prose classifier.
    Unequal descriptions are not assumed equivalent. Declining an optional
    layout image never removes canonical assets or explicit continuity.
    """
    source_opening = (getattr(source, 'visual_directive', None) or {}).get('opening_frame') or {}
    target_opening = (getattr(target, 'visual_directive', None) or {}).get('opening_frame') or {}
    # Older plans lack a separate visible-prop list; retain their registered
    # props only when both openings actually supply the same state.
    source_props = set(source_opening.get('prop_ids', getattr(source, 'props', ())) or ())
    target_props = set(target_opening.get('prop_ids', getattr(target, 'props', ())) or ())
    if not source_props <= target_props:
        return False
    source_states = source_opening.get('prop_states') or {}
    target_states = target_opening.get('prop_states') or {}
    if any(prop_id not in source_states or prop_id not in target_states
           or source_states[prop_id] != target_states[prop_id] for prop_id in source_props):
        return False
    source_forms = source_opening.get('subject_forms') or {}
    target_forms = target_opening.get('subject_forms') or {}
    source_subject_states = source_opening.get('subject_states') or {}
    target_subject_states = target_opening.get('subject_states') or {}
    return all(source_forms.get(sid) == target_forms.get(sid)
               and source_subject_states.get(sid) == target_subject_states.get(sid)
               for sid in source_opening.get('subject_ids') or ())


def storyboard_layout_peer_indices(plan: Any, shot: Any, index: int) -> list[int]:
    """Candidates for a ready-only fallback, not future task dependencies."""
    if _is_authored_layout_base(plan, shot, index):
        return []
    scene, layout, positions = _storyboard_layout_setup(shot)
    if len(positions) < 2:
        return []
    peers = []
    for other_index, other in enumerate(plan.shots, 1):
        if other_index == index:
            continue
        other_scene, other_layout, other_positions = _storyboard_layout_setup(other)
        if (other_scene == scene and other_layout == layout and len(other_positions) >= 2
                and other_positions.keys() <= positions.keys()
                and all(positions[sid] == station for sid, station in other_positions.items())
                and _storyboard_layout_state_compatible(other, shot)):
            peers.append((len(other_positions), other_index))
    return [other_index for _, other_index in sorted(peers, key=lambda value: (-value[0], value[1]))]


def storyboard_layout_reference_capacity(config: dict[str, Any]) -> int:
    selector = config.get('reference_selector') or {}
    return min(int(selector.get('max_required_images') or selector.get('max_images') or 8),
               storyboard_reference_limit(config))


def storyboard_derivation_source_index(plan: Any, shot: Any, index: int) -> int | None:
    """Resolve an LLM-selected storyboard source without classifying camera prose.

    A layout source carries fixed geography across deliberately different
    framing or opening states. An ordinary edit still requires matching inputs.
    """
    visual = getattr(shot, 'visual_directive', None) or {}
    route = visual.get('storyboard_derivation') or {}
    if not isinstance(route, dict):
        return None
    source_id, edit = route.get('source_shot_id'), route.get('edit_prompt')
    if not isinstance(source_id, str) or not isinstance(edit, str) or not 0 < len(edit.strip()) <= 260:
        return None
    layout_only = route.get('mode') == 'layout'
    candidates = plan.shots if layout_only else plan.shots[:max(0, index - 1)]
    source_index = next((number for number, item in enumerate(candidates, 1)
                         if item.id == source_id and number != index), None)
    if source_index is None:
        return None
    source = plan.shots[source_index - 1]
    start, end = sorted((source_index, index))
    if any(item.scene_id != shot.scene_id for item in plan.shots[start - 1:end]):
        return None
    if layout_only:
        source_visual = source.visual_directive or {}
        source_route = source_visual.get('storyboard_derivation') or {}
        if (source_route.get('source_shot_id') or storyboard_requires_previous_reference(
                plan, source, source_index, config={'reference_selector': {'include_previous_storyboard': True}})):
            return None
        _, source_layout, source_positions = _storyboard_layout_setup(source)
        _, target_layout, target_positions = _storyboard_layout_setup(shot)
        if (source_layout and source_layout == target_layout
                and any(target_positions.get(sid) == station for sid, station in source_positions.items())):
            return source_index
        return None
    if _storyboard_layout_setup(source) != _storyboard_layout_setup(shot):
        return None
    source_opening = (getattr(source, 'visual_directive', None) or {}).get('opening_frame') or {}
    opening = visual.get('opening_frame') or {}
    if any(not isinstance(item.get('subject_ids'), list) or not isinstance(item.get('prop_ids'), list)
           for item in (source_opening, opening)):
        return None
    if (set(source_opening['subject_ids']) != set(opening['subject_ids'])
            or set(source_opening['prop_ids']) != set(opening['prop_ids'])):
        return None
    for key in ('subject_forms', 'prop_states', 'scene_state'):
        if source_opening.get(key) != opening.get(key):
            return None
    return source_index


def _is_authored_layout_base(plan: Any, shot: Any, index: int) -> bool:
    """An independent master cannot acquire a heuristic edge to its child."""
    for child_index, child in enumerate(plan.shots, 1):
        route = ((child.visual_directive or {}).get('storyboard_derivation') or {})
        if (isinstance(route, dict) and route.get('mode') == 'layout'
                and route.get('source_shot_id') == shot.id
                and storyboard_derivation_source_index(plan, child, child_index) == index):
            return True
    return False


def storyboard_can_add_layout_reference(plan: Any, shot: Any, config: dict[str, Any]) -> bool:
    from shortdrama_pipeline.planning.prompts import storyboard_required_reference_ids
    return len(storyboard_required_reference_ids(plan, shot)) < storyboard_layout_reference_capacity(config)


def storyboard_layout_anchor_index(plan: Any, shot: Any, index: int) -> int | None:
    """Reuse the first master for the same cast and authored world stations.

    A reference cast must be a subset of the current cast, with compatible
    opening prop states and subject forms. Authored moves and poses remain
    local. A new pose can reuse its master, but a relocation must
    not inherit an old occupied layout. Its first frame establishes a new
    master; later frames at those stations can share it without layout drift.
    """
    if _is_authored_layout_base(plan, shot, index):
        return None
    scene, layout, positions = _storyboard_layout_setup(shot)
    if len(positions) < 2:
        return None
    seen: set[tuple[Any, ...]] = set()
    candidates: list[tuple[int, int]] = []
    for i, previous in enumerate(plan.shots[:index-1], 1):
        prior_scene, prior_layout, prior_positions = _storyboard_layout_setup(previous)
        if not _storyboard_layout_state_compatible(previous, shot):
            continue
        key = (prior_scene, prior_layout, tuple(sorted(prior_positions.items())))
        if key in seen:
            continue
        seen.add(key)
        if prior_scene != scene or prior_layout != layout or len(prior_positions) < 2 or not prior_positions.keys() <= positions.keys():
            continue
        if any(positions[sid] != station for sid, station in prior_positions.items()):
            continue
        candidates.append((len(prior_positions), i))
    return max(candidates)[1] if candidates else None


def storyboard_requires_previous_reference(
    plan: Any,
    shot: Any,
    index: int,
    *,
    config: dict[str, Any] | None = None,
) -> bool:
    """Return whether a shot explicitly requests the previous storyboard.

    A shared scene/cast master is a separate fan-out dependency, not a chain
    through every preceding shot. The immediately previous frame is reserved
    for explicitly requested exact action/composition continuity.
    """

    cfg = _selector_config(config)
    if not (
        index > 1
        and bool(cfg.get("enabled", True))
        and bool(cfg.get("include_previous_storyboard", False))
    ):
        return False
    shots = getattr(plan, "shots", ())
    if index - 2 >= len(shots) or shots[index - 2] is shot:
        return False
    directive = getattr(shot, "visual_directive", None)
    if not isinstance(directive, dict):
        return False
    return any(
        _explicit_bool(directive.get(key))
        for key in (
            "continuity_from_previous",
            "depends_on_previous_storyboard",
            "continuous_action",
        )
    )


def select_storyboard_references(
    records: list[dict[str, Any]],
    *,
    config: dict[str, Any] | None = None,
    shot_id: str = "",
    previous_storyboard_path: Path | None = None,
    allow_previous_storyboard: bool = False,
) -> list[dict[str, Any]]:
    """Select and annotate references for one storyboard frame.

    The plan names semantic IDs. This selector turns the available ID-bound
    assets into the smaller, ordered set actually sent to the image model.
    """

    cfg = _selector_config(config)
    if not bool(cfg.get("enabled", True)):
        return [_annotate_reference(dict(record)) for record in _dedupe_records(records)]

    candidates = _dedupe_records(records, config=config)
    if (
        allow_previous_storyboard
        and bool(cfg.get("include_previous_storyboard", False))
        and previous_storyboard_path
        and previous_storyboard_path.exists()
        and _is_usable_reference_image(previous_storyboard_path, config)
    ):
        candidates.append(
            {
                "kind": "continuity",
                "id": f"previous_for_{shot_id or 'shot'}",
                "name": "previous storyboard frame",
                "role": "recent visual continuity only; do not override scene/subject/prop IDs",
                "path": str(previous_storyboard_path.resolve()),
            }
        )

    max_images = _bounded_int(cfg.get("max_images"), default=DEFAULT_MAX_REFERENCE_IMAGES, minimum=1, maximum=16)
    priority = _priority_order(cfg)
    selected: list[dict[str, Any]] = []
    selected_keys: set[tuple[str, str, str]] = set()
    selected_entities: set[tuple[str, str]] = set()
    one_view_per_entity = bool(cfg.get("one_view_per_entity", True))

    # Reserve required inputs across ALL kinds before filling optional slots.
    # Per-kind sorting alone lets optional scene/subject views displace a
    # required prop appearing later in the kind priority list.
    required = [record for record in candidates if bool(record.get("required"))]
    required_keys = {
        (str(record.get("kind") or ""), str(record.get("id") or ""),
         "" if one_view_per_entity else str(record.get("path") or ""))
        for record in required
    }
    required_limit = _bounded_int(cfg.get("max_required_images"), default=max_images, minimum=1, maximum=16)
    max_images = max(max_images, min(len(required_keys), required_limit))
    max_images = min(max_images, storyboard_reference_limit(config))
    if len(required_keys) > max_images:
        raise ValueError(
            f"{shot_id}: {len(required_keys)} required storyboard references exceed "
            f"reference_selector.max_images={max_images}; cannot silently drop required assets"
        )
    for record in required:
        _append_if_room(selected, selected_keys, record, max_images,
                        selected_entities=selected_entities,
                        one_view_per_entity=one_view_per_entity)

    for kind in priority:
        for record in _records_for_kind(candidates, kind, config=cfg):
            _append_if_room(
                selected,
                selected_keys,
                record,
                max_images,
                selected_entities=selected_entities,
                one_view_per_entity=one_view_per_entity,
            )
            if len(selected) >= max_images:
                break
        if len(selected) >= max_images:
            break

    if len(selected) < max_images:
        for record in candidates:
            _append_if_room(
                selected,
                selected_keys,
                record,
                max_images,
                selected_entities=selected_entities,
                one_view_per_entity=one_view_per_entity,
            )
            if len(selected) >= max_images:
                break

    return [_annotate_reference(dict(record)) for record in selected]


def _selector_config(config: dict[str, Any] | None) -> dict[str, Any]:
    raw = (config or {}).get("reference_selector")
    return raw if isinstance(raw, dict) else {}


def _explicit_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == 1
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return False


def _priority_order(config: dict[str, Any]) -> list[str]:
    raw = config.get("priority")
    if isinstance(raw, list):
        values = [str(item).strip() for item in raw if str(item).strip()]
    else:
        values = []
    base = values or ["shot_reference", "scene", "subject", "prop", "style", "continuity"]
    if "shot_reference" not in base:
        base.insert(0, "shot_reference")
    for kind in ("scene", "subject", "prop", "style", "continuity"):
        if kind not in base:
            base.append(kind)
    return base


def _records_for_kind(
    records: list[dict[str, Any]],
    kind: str,
    *,
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    filtered = [record for record in records if str(record.get("kind") or "") == kind]
    preferred_subject_view = str((config or {}).get("subject_identity_view") or "").strip().lower()
    return sorted(
        filtered,
        key=lambda record: (
            0 if bool(record.get("required")) else 1,
            0
            if kind == "subject"
            and preferred_subject_view
            and str(record.get("view") or "").strip().lower() == preferred_subject_view
            else 1,
            -_int_value(record.get("view_relevance")),
            _view_order(record.get("view")),
        ),
    )


def _append_if_room(
    selected: list[dict[str, Any]],
    selected_keys: set[tuple[str, str, str]],
    record: dict[str, Any],
    max_images: int,
    *,
    selected_entities: set[tuple[str, str]],
    one_view_per_entity: bool,
) -> None:
    if len(selected) >= max_images:
        return
    key = _record_key(record)
    if key in selected_keys:
        return
    entity_key = _entity_key(record)
    if one_view_per_entity and entity_key in selected_entities:
        return
    selected.append(record)
    selected_keys.add(key)
    if one_view_per_entity and entity_key[0] in {"subject", "prop"}:
        selected_entities.add(entity_key)


def _dedupe_records(records: list[dict[str, Any]], *, config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for record in records:
        if not isinstance(record, dict):
            continue
        path = Path(str(record.get("path") or ""))
        if not _is_usable_reference_image(path, config):
            if record.get("required"):
                raise ValueError(f"Required reference image is missing or unusable: {record.get('kind')}:{record.get('id')}")
            continue
        key = _record_key(record)
        if key in seen:
            continue
        seen.add(key)
        item = dict(record)
        item["path"] = str(path.resolve())
        result.append(item)
    return result


def _is_usable_reference_image(path: Path, config: dict[str, Any] | None = None) -> bool:
    if not path.exists() or not path.is_file():
        return False
    min_bytes = _reference_min_bytes(config)
    try:
        if path.stat().st_size < min_bytes:
            return False
        head = path.read_bytes()[:64].lstrip()
    except OSError:
        return False
    if head.startswith((b"{", b"[")):
        return False
    suffix = path.suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
        return False
    try:
        from PIL import Image

        with Image.open(path) as image:
            image.verify()
        return True
    except ImportError:
        return head.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"RIFF"))
    except Exception:
        return False


def _reference_min_bytes(config: dict[str, Any] | None) -> int:
    evaluation = (config or {}).get("evaluation") if isinstance((config or {}).get("evaluation"), dict) else {}
    selector = _selector_config(config)
    for value in (selector.get("min_bytes"), evaluation.get("image_min_bytes")):
        if value is None:
            continue
        try:
            return max(128, int(value))
        except (TypeError, ValueError):
            continue
    return 1024


def _record_key(record: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(record.get("kind") or ""),
        str(record.get("id") or ""),
        str(record.get("path") or ""),
    )


def _entity_key(record: dict[str, Any]) -> tuple[str, str]:
    return (str(record.get("kind") or ""), str(record.get("id") or ""))


def _annotate_reference(record: dict[str, Any]) -> dict[str, Any]:
    record.setdefault("usage", _reference_usage(record))
    return record


def _reference_usage(record: dict[str, Any]) -> str:
    kind = str(record.get("kind") or "").strip()
    reference_id = str(record.get("id") or "").strip()
    view = str(record.get("view") or "").strip()
    if view == "turnaround_board":
        view_text = " multi-view identity board"
    elif view == "six_view_board":
        view_text = " six-view object board"
    elif view == "four_view_board":
        view_text = " four-view spatial board"
    else:
        view_text = f" {view} view" if view else ""
    if kind == "scene":
        return f"controls location, spatial layout, materials, lighting, and atmosphere for scene:{reference_id}"
    if kind == "subject":
        return f"controls{view_text} character identity, silhouette, face/body features, clothing/materials, colors, and unique marks for subject:{reference_id}"
    if kind == "prop":
        return f"controls{view_text} object shape, material, color, size, and unique marks for prop:{reference_id}"
    if kind == "shot_reference":
        return f"controls the requested composition and visible content for shot:{reference_id}"
    if kind == "style":
        return "controls global rendering style, palette, linework, and texture only; do not copy identities"
    if kind == "continuity":
        return "controls recent framing/style continuity only; do not override explicit scene, subject, or prop references"
    return "auxiliary visual reference"


def _bounded_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(parsed, maximum))


def _int_value(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _view_order(value: Any) -> int:
    view = str(value or "").strip().lower()
    order = {
        "turnaround_board": 0,
        "six_view_board": 0,
        "four_view_board": 0,
        "front": 1,
        "primary": 2,
        "sheet": 2,
        "side": 3,
        "back": 4,
    }
    return order.get(view, 9)
