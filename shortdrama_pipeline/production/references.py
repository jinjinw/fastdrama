"""Select storyboard and video references and bind visible speaker identities."""
from __future__ import annotations

from pathlib import Path
import os
import tempfile
from typing import Any
from PIL import Image, ImageOps
from shortdrama_pipeline.production.asset_policy import (
    should_promote_asset,
    subject_reference_metadata,
    subject_supports_turnaround_views,
)
from shortdrama_pipeline.core.external_references import reference_paths as external_reference_paths
from shortdrama_pipeline.core.io_utils import ensure_dir
from shortdrama_pipeline.core.models import Shot, StoryPlan
from shortdrama_pipeline.planning.prompts import (
    build_storyboard_generation_contract,
    storyboard_context_reference_ids,
    storyboard_required_reference_ids,
    storyboard_visible_subject_ids,
    video_reference_subject_ids,
)
from .media_utils import _safe_filename
from .voice_profiles import _canonical_character_voice_profile
from .reference_selector import (
    storyboard_layout_anchor_index, storyboard_layout_peer_indices,
    storyboard_layout_reference_capacity, storyboard_derivation_source_index,
)
from .image_reuse import storyboard_image_reusable
from shortdrama_pipeline.planning.reference_budget import (
    storyboard_reference_limit, video_entering_prop_ids, validate_video_reference_budget,
)


def _previous_storyboard_path(
    plan: StoryPlan,
    shot: Shot,
    index: int,
    storyboard_dir: Path,
    image_ext: str,
) -> Path | None:
    if index <= 1:
        return None
    previous = plan.shots[index - 2] if index - 2 < len(plan.shots) else None
    if previous is None or previous.id == shot.id:
        return None
    return storyboard_dir / f"{index - 1:03d}_{_safe_filename(previous.id)}{image_ext}"


def _layout_anchor_fields(shot: Shot) -> dict[str, Any]:
    visual = shot.visual_directive or {}
    visible = set((visual.get('opening_frame') or {}).get('subject_ids') or [])
    spatial = visual.get('spatial_state') or {}
    return {
        'spatial_anchor': True,
        'anchor_positions': {sid: station for sid, station in
                             spatial.get('opening_positions', {}).items() if sid in visible},
        'anchor_stations': spatial.get('station_descriptions', {}),
    }


def with_storyboard_layout_anchor(
    records: list[dict[str, Any]], *, plan: StoryPlan, shot: Shot, index: int,
    run_dir: Path, image_ext: str, config: dict[str, Any],
) -> list[dict[str, Any]]:
    preferred_index = storyboard_layout_anchor_index(plan, shot, index)
    capacity = storyboard_layout_reference_capacity(config)
    required = {(r.get("kind"), r.get("id")) for r in records if r.get("required")}
    if len(required) >= capacity:
        return records  # Never displace a canonical required identity or prop.
    source_index = storyboard_derivation_source_index(plan, shot, index)
    if source_index is not None:
        source = plan.shots[source_index - 1]
        path = run_dir / 'storyboard' / f'{source_index:03d}_{_safe_filename(source.id)}{image_ext}'
        # Scheduling waits for this authored base task, not for every earlier
        # shot. A warning-selected or stale result is still not an edit base.
        if storyboard_image_reusable(path, run_dir=run_dir, shot_id=source.id,
                                     evaluation_enabled=True,
                                     spatial_required=bool((source.visual_directive or {}).get('spatial_state'))):
            route = shot.visual_directive['storyboard_derivation']
            layout = route.get('mode') == 'layout'
            return [*records, {
                'kind': 'continuity', 'id': f'derivation_{source.id}',
                'name': '已验收的同场主分镜' if layout else '已验收的同机位分镜',
                'path': str(path.resolve()),
                'role': ('沿用固定地标、未移动者的实际站位；取景、入画人物和物件起态按本镜。'
                         if layout else '取景和固定空间基准；表情、姿态按本镜编辑指令。'),
                'reference_role': 'storyboard_edit_base', 'required': True,
                'storyboard_derivation': dict(route),
                **(_layout_anchor_fields(source) if layout else {}),
            }]
    evaluation = config.get("evaluation") or {}
    indices = ([preferred_index] if preferred_index is not None else [])
    indices.extend(peer for peer in storyboard_layout_peer_indices(plan, shot, index) if peer not in indices)
    selected = None
    for anchor_index in indices:
        anchor = plan.shots[anchor_index-1]
        path = run_dir / "storyboard" / f"{anchor_index:03d}_{_safe_filename(anchor.id)}{image_ext}"
        # An alternative can be chronologically later, but must already be an
        # accepted artifact. It never creates a wait or a future dependency.
        fallback = anchor_index != preferred_index
        if fallback and not (run_dir / 'image_attempts' / 'storyboard' / anchor.id / 'current_version.json').is_file():
            continue
        if storyboard_image_reusable(path, run_dir=run_dir, shot_id=anchor.id,
                                     evaluation_enabled=fallback or bool(evaluation.get("enabled", False)),
                                     spatial_required=bool(evaluation.get("semantic_enabled", False))):
            selected = anchor, path
            break
    if selected is None:
        return records
    anchor, path = selected
    # Canonical inputs precede an optional compatible layout image. Its camera
    # and poses are still not authoritative. The shared binder preserves that
    # typed scope and derives the actual transmitted image index.
    layout_record = {"kind":"continuity", "id":f"layout_{anchor.id}", "name":"固定世界站位",
        "role":"world layout only, not pose, camera, or time state", "path":str(path.resolve()),
        "reference_role":"world_layout_only",
        "required":True, **_layout_anchor_fields(anchor)}
    return [*records, layout_record]


def _reference_ids(records: list[dict[str, Any]]) -> list[str]:
    values: list[str] = []
    for record in records:
        kind = str(record.get("kind") or "").strip()
        reference_id = str(record.get("id") or "").strip()
        if kind and reference_id:
            values.append(f"{kind}:{reference_id}")
    return values


def validate_storyboard_reference_inputs(plan: StoryPlan, shot: Shot,
                                         records: list[dict[str, Any]]) -> None:
    """Check declared input IDs against actual attachments before image calls."""
    supplied = {f"{row.get('kind')}:{row.get('id')}" for row in records
                if Path(str(row.get('path') or '')).is_file()}
    missing = set(storyboard_required_reference_ids(plan, shot)) - supplied
    if missing:
        raise ValueError(f'{shot.id}: required storyboard reference images are missing: {sorted(missing)}')


def _storyboard_metadata(
    plan: StoryPlan,
    shot: Shot,
    index: int,
    reference_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    from .image_review import story_review_context
    generation_contract = build_storyboard_generation_contract(plan, shot)
    required_reference_ids = list(generation_contract.get("required_reference_ids") or storyboard_required_reference_ids(plan, shot))
    context_reference_ids = list(generation_contract.get("context_reference_ids") or storyboard_context_reference_ids(plan, shot))
    result = {
        "kind": "storyboard",
        "_image_review_context": story_review_context(plan),
        "_image_review_local": {'story_action': shot.description,
                                'dialogue': [{'speaker': line.speaker, 'text': line.text} for line in shot.dialogues],
                                'registered_prop_uses': [
                                    {'id': prop.id, 'name': prop.name, 'role': prop.role}
                                    for prop in plan.props if prop.id in shot.props and prop.role]},
        "id": shot.id,
        "name": shot.title,
        "shot_id": shot.id,
        "shot_title": shot.title,
        "scene_id": shot.scene_id,
        "subjects": list((generation_contract.get("opening_frame") or {}).get("subject_ids", shot.subjects)),
        "props": list(shot.props),
        "visual_directive": shot.visual_directive,
        "required_reference_ids": required_reference_ids,
        "context_reference_ids": context_reference_ids,
        "generation_contract": generation_contract,
        "reference_policy": "Only required_reference_ids are hard-visible; context_reference_ids are optional continuity references.",
        "index": index,
    }
    if reference_records is not None:
        result.update(reference_count=len(reference_records), reference_ids=_reference_ids(reference_records))
    route = (shot.visual_directive or {}).get('storyboard_derivation') or {}
    if isinstance(route, dict) and route.get('source_shot_id'):
        result['storyboard_derivation'] = {'source_shot_id': route['source_shot_id'], 'applied': False}
    return result


def _dedupe_string_list(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _storyboard_reference_records(
    plan: StoryPlan,
    shot: Shot,
    *,
    subject_images: dict[str, Path],
    prop_images: dict[str, Path],
    scene_images: dict[str, Path],
) -> list[dict[str, Any]]:
    subjects_by_id = {subject.id: subject for subject in plan.subjects}
    props_by_id = {prop.id: prop for prop in plan.props}
    scenes_by_id = {scene.id: scene for scene in plan.scenes}
    records: list[dict[str, Any]] = []
    records.extend(
        _external_reference_manifest(
            "shot_reference",
            shot.id,
            shot.title or shot.id,
            external_reference_paths(shot),
        )
    )
    records.extend(
        _external_reference_manifest(
            "style",
            "global",
            "global style reference",
            [],
            style_paths=external_reference_paths(plan),
        )
    )
    scene = scenes_by_id.get(shot.scene_id)
    if should_promote_asset(plan, "scene", shot.scene_id) and shot.scene_id in scene_images:
        records.append(
            {
                "kind": "scene",
                "id": shot.scene_id,
                "name": scene.name if scene else shot.scene_id,
                "role": scene.description if scene else "shot scene",
                "view": "four_view_board",
                "reference_layout": "scene_four_view_board",
                "path": str(scene_images[shot.scene_id]),
            }
        )
    for subject_id in shot.subjects:
        if not should_promote_asset(plan, "subject", subject_id):
            continue
        if subject_id not in subject_images:
            continue
        subject = subjects_by_id.get(subject_id)
        records.extend(
            _asset_reference_records_with_views(
                kind="subject",
                reference_id=subject_id,
                name=subject.name if subject else subject_id,
                role=subject.role if subject else "shot subject",
                primary_path=subject_images[subject_id],
                subject=subject,
            )
        )
    for prop_id in shot.props:
        if not should_promote_asset(plan, "prop", prop_id):
            continue
        if prop_id not in prop_images:
            continue
        prop = props_by_id.get(prop_id)
        records.extend(
            _asset_reference_records_with_views(
                kind="prop",
                reference_id=prop_id,
                name=prop.name if prop else prop_id,
                role=prop.role if prop else "shot prop",
                primary_path=prop_images[prop_id],
            )
        )
    return records


def _external_reference_manifest(
    kind: str,
    reference_id: str,
    name: str,
    entity_paths: list[Path],
    *,
    style_paths: list[Path] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in entity_paths:
        records.append(
            {
                "kind": kind,
                "id": reference_id,
                "name": name,
                "role": "user-provided external reference",
                "path": str(path),
                "required": True,
                "requirement": "identity_and_composition" if kind == "shot_reference" else "identity_and_design",
            }
        )
    for path in style_paths or []:
        records.append(
            {
                "kind": "style",
                "id": "global",
                "name": "global style reference",
                "role": "user-provided global art direction",
                "path": str(path),
                "required": True,
                "requirement": "style_only",
            }
        )
    return records


def _asset_reference_views(config: dict[str, Any], kind: str) -> list[str]:
    cfg = config.get("asset_reference_views") if isinstance(config.get("asset_reference_views"), dict) else {}
    if not bool(cfg.get("enabled", False)):
        return []
    key = "subject_views" if kind == "subject" else "prop_views"
    raw = cfg.get(key)
    values = raw if isinstance(raw, list) else ["side", "back"]
    allowed = {"front", "side", "back"}
    result: list[str] = []
    for value in values:
        text = str(value or "").strip().lower().replace("_", "-")
        if text in allowed and text not in result:
            result.append(text)
    return result


_subject_supports_turnaround_views = subject_supports_turnaround_views


def _asset_view_path(output_dir: Path, asset_id: str, view: str, ext: str) -> Path:
    return output_dir / f"{_safe_filename(asset_id)}__{_safe_filename(view)}{ext}"


def _asset_reference_records_with_views(
    *,
    kind: str,
    reference_id: str,
    name: str,
    role: str,
    primary_path: Path,
    subject: Any | None = None,
) -> list[dict[str, Any]]:
    subject_form = ""
    if kind == "subject":
        subject_metadata = subject_reference_metadata(subject) if subject is not None else {
            "subject_form": "physical_character",
            "primary_view": "turnaround_board",
            "reference_layout": "character_turnaround_board",
            "included_views": ["face_closeup", "front", "left", "back"],
        }
        subject_form = str(subject_metadata.get("subject_form") or "physical_character")
        primary_view = str(subject_metadata["primary_view"])
        reference_layout = str(subject_metadata["reference_layout"])
        included_views = list(subject_metadata["included_views"])
    elif kind == "prop":
        primary_view = "six_view_board"
        reference_layout = "prop_six_view_board"
        included_views = ["front", "back", "left", "right", "top", "bottom"]
    else:
        primary_view = "primary"
        reference_layout = "primary"
        included_views = []
    records = [
        {
            "kind": kind,
            "id": reference_id,
            "name": name,
            "role": role,
            "view": primary_view,
            "subject_form": subject_form,
            "reference_layout": reference_layout,
            "included_views": included_views,
            "path": str(primary_path),
        }
    ]
    ext = primary_path.suffix
    for view in ("front", "side", "back"):
        variant = _asset_view_path(primary_path.parent, reference_id, view, ext)
        if not variant.exists():
            continue
        records.append(
            {
                "kind": kind,
                "id": reference_id,
                "name": name,
                "role": role,
                "view": view,
                "subject_form": subject_form,
                "path": str(variant),
            }
        )
    return records


def _select_i2v_reference_records(
    records: list[dict[str, Any]],
    *,
    shot: Shot,
    max_images: int,
    allowed_kinds: Any = None,
) -> list[dict[str, Any]]:
    """Use the small Ref2VA image budget for visible identities first.

    Previous storyboard frames help the image model compose a continuous next
    keyframe, but they are unsafe Ref2VA inputs: a video model can interpret the
    previous frame as a later target and animate back to it.  The generated
    storyboard already carries that continuity, so never forward continuity
    records to I2V.
    """
    limit = max(0, min(8, int(max_images)))
    if limit == 0:
        return []
    allowed = {
        str(value or "").strip()
        for value in (allowed_kinds if isinstance(allowed_kinds, list) else [])
        if str(value or "").strip()
    }
    subject_order = {subject_id: index for index, subject_id in enumerate(shot.subjects)}
    # Picture 1 already anchors the opening composition, visible people, and
    # scene.  Extra Ref2VA slots are most valuable for a shot-critical object
    # that is absent, small, or partly occluded in that first frame.  Speaker
    # identity crops are reserved later by _bind_speaker_identity_references,
    # so rank props before the otherwise duplicated subject/scene boards here.
    kind_order = {
        "prop": 0,
        "shot_reference": 1,
        "subject": 2,
        "scene": 3,
        "style": 4,
        "continuity": 5,
    }
    candidates = [
        dict(record)
        for record in records
        if (
            isinstance(record, dict)
            and str(record.get("kind") or "") != "continuity"
            and (
                not allowed
                or str(record.get("kind") or "").strip() in allowed
            )
            and Path(str(record.get("path") or "")).is_file()
        )
    ]
    candidates.sort(
        key=lambda record: (
            kind_order.get(str(record.get("kind") or ""), 9),
            subject_order.get(str(record.get("id") or ""), len(subject_order)),
            0 if bool(record.get("required")) else 1,
            0
            if str(record.get("view") or "")
            in {"turnaround_board", "six_view_board", "four_view_board", "front", "primary"}
            else 1,
        )
    )
    selected: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    seen_subjects: set[str] = set()
    for record in candidates:
        path = str(Path(str(record["path"])).resolve())
        kind = str(record.get("kind") or "")
        reference_id = str(record.get("id") or "")
        if path in seen_paths or (kind == "subject" and reference_id in seen_subjects):
            continue
        selected.append(record)
        seen_paths.add(path)
        if kind == "subject":
            seen_subjects.add(reference_id)
        if len(selected) >= limit:
            break
    return selected


def _bind_speaker_identity_references(
    run_dir: Path,
    plan: StoryPlan,
    shot: Shot,
    all_records: list[dict[str, Any]],
    selected_records: list[dict[str, Any]],
    *,
    max_images: int,
    include_optional_references: bool = True,
) -> list[dict[str, Any]]:
    """Bind each video character, including later arrivals, to an identity image.

    Picture 1 remains the composition/pose anchor. Opening-frame characters
    receive face crops; later arrivals receive single-person full-body crops
    because their wardrobe is not supplied by the opening frame. Never send
    the complete multi-view board as one person's video identity. Scene and
    Props appearing after time zero also require their own design reference;
    optional scene/prop context remains disabled when requested. Audio stays
    bound to actual speakers.
    """
    limit = max(0, min(8, int(max_images)))
    validate_video_reference_budget(plan, limit, shots=[shot])
    speaking_bindings = _speaking_subject_bindings(plan, shot)
    visual_directive = shot.visual_directive if isinstance(shot.visual_directive, dict) else {}
    audio_only = set(visual_directive.get('audio_only_subject_ids', []))
    ordered_speakers = [
        binding
        for binding in speaking_bindings
        if (bool(binding.get("is_visible", True)) or binding.get('subject_id') in audio_only)
        and not bool(binding.get("is_embedded", False))
    ]
    speaker_by_subject = {
        str(binding.get("subject_id") or "").strip(): binding
        for binding in ordered_speakers
        if str(binding.get("subject_id") or "").strip()
    }
    embedded_subject_ids = {
        str(value).strip()
        for value in (visual_directive.get("embedded_subject_ids") or [])
        if str(value).strip()
    }
    ordered_subject_ids: list[str] = []
    # Speakers first preserves audio/visual ordering; other video characters
    # follow, including silent listeners and identities appearing only later.
    video_cast = video_reference_subject_ids(plan, shot)
    opening_cast = set(storyboard_visible_subject_ids(plan, shot))
    for subject_id in [
        *(str(binding.get("subject_id") or "").strip() for binding in ordered_speakers),
        *video_cast,
    ]:
        if (
            subject_id
            and subject_id not in embedded_subject_ids
            and subject_id not in ordered_subject_ids
        ):
            ordered_subject_ids.append(subject_id)
    if len(ordered_subject_ids) > limit:
        raise ValueError(
            f"{shot.id}: video needs {len(ordered_subject_ids)} identity references, "
            f"but max_reference_images={limit}; cannot silently drop characters"
        )
    source_by_subject: dict[str, dict[str, Any]] = {}
    for record in all_records:
        if not isinstance(record, dict) or str(record.get("kind") or "") != "subject":
            continue
        subject_id = str(record.get("id") or "").strip()
        path = Path(str(record.get("path") or ""))
        if not subject_id or not path.is_file():
            continue
        current = source_by_subject.get(subject_id)
        view = str(record.get("view") or "")
        if current is None or view in {"turnaround_board", "front", "primary"}:
            source_by_subject[subject_id] = record

    required: list[dict[str, Any]] = []
    required_ids: set[str] = set()
    for subject_id in ordered_subject_ids:
        binding = speaker_by_subject.get(subject_id, {})
        if (
            not subject_id
            or subject_id in required_ids
        ):
            continue
        source = source_by_subject.get(subject_id)
        if source is None:
            raise ValueError(f"{shot.id}: missing video identity image for {subject_id}")
        identity_view = "face_closeup" if subject_id in opening_cast or subject_id in audio_only else "front"
        required.append(
            {
                **video_identity_reference(run_dir, source, view=identity_view),
                "required": True,
                "required_for_speaker_identity": bool(binding.get("speaker")),
                "required_for_visible_identity": subject_id not in audio_only,
                "speaker": str(binding.get("speaker") or ""),
                **({'reference_role': 'voice_identity_only', 'appears_after_opening': False}
                   if subject_id in audio_only else {}),
            }
        )
        required_ids.add(subject_id)

    future_prop_ids = video_entering_prop_ids(shot)
    prop_sources = {
        str(record.get("id") or ""): record
        for record in reversed(all_records)
        if record.get("kind") == "prop" and Path(str(record.get("path") or "")).is_file()
    }
    for prop_id in dict.fromkeys(future_prop_ids):
        source = prop_sources.get(prop_id)
        if source is None:
            raise ValueError(f"{shot.id}: missing video design reference for later-arriving prop {prop_id}")
        required.append({
            **dict(source), "required": True,
            "requirement": "design_only_after_authored_entry",
            "appears_after_opening": True,
            "required_for_prop_identity": True,
        })
    if len(required) > limit:
        raise ValueError(
            f"{shot.id}: video needs {len(required)} character/entering-prop references, "
            f"but max_reference_images={limit}; cannot silently drop required assets"
        )

    if not include_optional_references:
        return required

    combined = list(required)
    seen_paths = {str(Path(str(item["path"])).resolve()) for item in required}
    for record in selected_records:
        if len(combined) >= limit:
            break
        if not isinstance(record, dict):
            continue
        if str(record.get("kind") or "") == "subject" and str(record.get("id") or "") in required_ids:
            continue
        path = Path(str(record.get("path") or ""))
        if not path.is_file():
            continue
        resolved = str(path.resolve())
        if resolved in seen_paths:
            continue
        combined.append(dict(record))
        seen_paths.add(resolved)
    return combined


def video_identity_reference(
    run_dir: Path, source: dict[str, Any], *, view: str = "face_closeup",
) -> dict[str, Any]:
    """Share the same single-person identity preparation for shots and intros."""
    source_path = Path(str(source["path"])).resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if (source.get("reference_layout") == "character_turnaround_board"
            or source.get("view") == "turnaround_board"):
        identity_path = _speaker_identity_reference_path(
            run_dir, str(source["id"]), source_path, view=view,
        )
        _write_speaker_identity_crop(source_path, identity_path, view=view)
        layout = "speaker_identity_face" if view == "face_closeup" else "character_identity_full_body"
        included_views = [view]
    else:
        identity_path = source_path
        layout = str(source.get("reference_layout") or "primary")
        view = str(source.get("view") or "primary")
        included_views = list(source.get("included_views") or [view])
    return {**source, "path": str(identity_path), "view": view,
            "reference_layout": layout, "included_views": included_views}


def _speaker_identity_reference_path(
    run_dir: Path, subject_id: str, source_path: Path, *, view: str = "face_closeup",
) -> Path:
    suffix = source_path.suffix if source_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} else ".png"
    # Versioned paths exclude old fixed-ratio/face-only cache entries.
    variant = "_full_body_v2" if view == "front" else "_face_v2"
    return ensure_dir(run_dir / "assets" / "speaker_identities") / f"{_safe_filename(subject_id)}{variant}{suffix}"


def _requires_dedicated_speaker_identity_references(plan: StoryPlan, shot: Shot) -> bool:
    """Return whether a multi-person opening needs explicit cast disambiguation."""
    visual_directive = shot.visual_directive if isinstance(shot.visual_directive, dict) else {}
    embedded_ids = {
        str(value).strip()
        for value in (visual_directive.get("embedded_subject_ids") or [])
        if str(value).strip()
    }
    visible_subject_ids = {
        str(subject_id).strip()
        for subject_id in shot.subjects
        if str(subject_id).strip() and str(subject_id).strip() not in embedded_ids
    }
    return len(visible_subject_ids) > 1


def _character_board_dividers(image: Image.Image) -> list[int]:
    """Locate the three long gray rules required by the four-view board layout.

    Image generators vary panel widths. Sample vertical rules rather than
    assuming the authored approximate one-third split is pixel-exact.
    """
    width, height = image.size
    pixels = image.load()
    rows = [round((0.02 + 0.96 * i / 63) * (height - 1)) for i in range(64)]
    groups: list[list[int]] = []
    for x in range(width):
        gray = sum(
            max(rgb) - min(rgb) < 15 and 90 < sum(rgb) / 3 < 245
            for rgb in (pixels[x, y] for y in rows)
        )
        if gray < 0.85 * len(rows):
            continue
        if not groups or x > groups[-1][-1] + 1:
            groups.append([x])
        else:
            groups[-1].append(x)
    rules = [round((g[0] + g[-1]) / 2) for g in groups if len(g) <= max(4, width * 0.02)]
    if len(rules) != 3:
        return []
    boundaries = [0, *rules, width]
    return rules if all(b - a >= width * 0.08 for a, b in zip(boundaries, boundaries[1:])) else []


def _write_speaker_identity_crop(
    source_path: Path, output_path: Path, *, view: str = "face_closeup",
) -> None:
    """Extract one panel from build_subject_prompt's fixed four-view layout."""
    if view not in {"face_closeup", "front"}:
        raise ValueError(f"unsupported character identity crop view: {view}")
    if output_path.exists() and output_path.stat().st_mtime >= source_path.stat().st_mtime:
        try:
            # Legacy interrupted writes may have a fresh timestamp but contain
            # zero bytes or an incomplete image. They are not usable caches.
            with Image.open(output_path) as cached:
                supported_ratio = max(cached.size) <= 4 * min(cached.size)
                cached.verify()
            if supported_ratio:
                return
        except (OSError, ValueError):
            pass
    ensure_dir(output_path.parent)
    with Image.open(source_path) as source:
        image = source.convert("RGB")
        dividers = _character_board_dividers(image)
        if view == "front":
            # Face occupies the left third; front/side/back share the rest.
            left = (dividers[0] if dividers else int(round(image.width / 3.0))) + 2
            right = (dividers[1] if dividers else int(round(image.width * 5.0 / 9.0))) - 2
        else:
            left, right = 0, (dividers[0] if dividers else int(round(image.width / 3.0))) - 2
        if not 0 <= left < right <= image.width:
            raise ValueError(f"character reference board too narrow for {view}: {source_path}")
        panel = image.crop((left, 0, right, image.height))
        # A panel from a portrait turnaround board can be narrower than the
        # H3 reference-image limit of 1:4. Preserve the panel and its white
        # background while extending the short side into the supported range.
        pad_width = max(0, (panel.height + 3) // 4 - panel.width)
        pad_height = max(0, (panel.width + 3) // 4 - panel.height)
        if pad_width or pad_height:
            left_pad, top_pad = pad_width // 2, pad_height // 2
            panel = ImageOps.expand(
                panel, border=(left_pad, top_pad, pad_width - left_pad, pad_height - top_pad),
                fill="white",
            )
        # Several shot-preparation threads may need this same identity image.
        # Never expose a truncated destination while another request reads it.
        # Same-directory rename publishes a complete file atomically, including
        # to filesystem workers running on other nodes.
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(prefix=f'.{output_path.stem}-',
                    suffix=output_path.suffix, dir=output_path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                image_format = Image.registered_extensions().get(output_path.suffix.lower(), 'PNG')
                options = {'quality': 95} if image_format == 'JPEG' else {}
                panel.save(handle, format=image_format, **options)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, output_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def _speaking_subject_bindings(plan: StoryPlan, shot: Shot) -> list[dict[str, Any]]:
    """Bind every dialogue speaker, including off-screen speakers, to the plan."""
    def lookup_key(value: Any) -> str:
        return " ".join(str(value or "").strip().split()).casefold()

    by_name = {lookup_key(subject.name): subject for subject in plan.subjects}
    by_id = {lookup_key(subject.id): subject for subject in plan.subjects}
    visual_directive = shot.visual_directive if isinstance(shot.visual_directive, dict) else {}
    embedded_subject_ids = {
        str(value).strip()
        for value in (visual_directive.get("embedded_subject_ids") or [])
        if str(value).strip()
    }
    bindings: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line in shot.dialogues:
        speaker = str(line.speaker or "").strip()
        subject = by_name.get(lookup_key(speaker)) or by_id.get(lookup_key(speaker))
        if subject is None or subject.id in seen:
            continue
        seen.add(subject.id)
        raw_visual_spec = getattr(subject, "visual_spec", {})
        visual_spec = raw_visual_spec if isinstance(raw_visual_spec, dict) else {}
        voice_profile = _canonical_character_voice_profile(
            subject, fallback=str(getattr(line, "voice_en", "") or getattr(line, "voice", "") or "")
        )
        bindings.append(
            {
                "speaker": speaker,
                "subject_id": str(subject.id),
                "subject_name": str(subject.name),
                "identity_id": str(visual_spec.get("identity_id") or subject.id),
                "manifestation": str(visual_spec.get("manifestation") or ""),
                "is_visible": (subject.id in shot.subjects
                               and subject.id not in visual_directive.get('audio_only_subject_ids', [])),
                "is_embedded": subject.id in embedded_subject_ids,
                "role": str(getattr(subject, "role", "") or ""),
                "appearance": str(
                    visual_spec.get("appearance")
                    or getattr(subject, "description", "")
                    or ""
                ),
                "wardrobe": str(visual_spec.get("wardrobe") or ""),
                "features": str(visual_spec.get("features") or ""),
                "gender": str(visual_spec.get("gender") or ""),
                "voice": voice_profile["voice_en"] or voice_profile["voice_zh"],
                "voice_profile": dict(voice_profile),
            }
        )
    return bindings
