"""Small time-zero composition contracts, independent of image scheduling."""
from __future__ import annotations

import copy
from typing import Any


SHOT_SIZES = ("wide", "medium", "close", "detail")


def spatial_layout_contract(visual: dict[str, Any], scene_layout: str = "") -> dict[str, Any]:
    """Project authored geometry, including later arrivals, without inventing moves."""
    spatial = visual.get("spatial_state") or {}
    opening = visual.get("opening_frame")
    if not isinstance(opening, dict) or not isinstance(spatial, dict) or spatial.get("version") != 1:
        return {}
    starts = spatial.get("opening_positions") or {}
    ends = spatial.get("ending_positions") or {}
    visible = set(opening.get("subject_ids", []))
    moves = [{"subject_id": sid, "from": origin, "to": ends[sid]}
             for sid, origin in starts.items() if sid in ends and ends[sid] != origin]
    positions = {sid: station for sid, station in starts.items() if sid in visible}
    used = set(positions.values()) | {m[key] for m in moves for key in ("from", "to")}
    labels = spatial.get("station_descriptions") or {}
    result = {
        "scene_layout": spatial.get("scene_layout") or scene_layout,
        "opening_positions": positions,
        "station_descriptions": {station: labels.get(station, station) for station in sorted(used)},
        "moves": moves,
    }
    if spatial.get('surrounding_subjects'):
        result['surrounding_subjects'] = copy.deepcopy(spatial['surrounding_subjects'])
    return result


def movement_space_prompt(layout: dict[str, Any]) -> str:
    """Describe empty space needed by later movement, not a later action image."""
    moves = layout.get("moves") or []
    if not moves:
        return ""
    labels = layout.get("station_descriptions") or {}
    routes = "；".join(f"{m['subject_id']}：{labels.get(m['from'], m['from'])}→"
                      f"{labels.get(m['to'], m['to'])}" for m in moves)
    return ("后续走位留空：" + routes + "。首帧构图须容纳可通行的路线及落点，"
            "保持固定障碍两侧关系；只预留空间，不画未来人物、移动过程或结束姿态。")


def validate_opening_composition(opening: dict[str, Any], shot_id: str) -> None:
    composition = opening.get("composition")
    if composition is None:  # Older saved plans remain readable.
        return
    fields = {"focus", "framing", "support_subject_ids", "support_prop_ids"}
    if (not isinstance(composition, dict) or not fields.issubset(composition)
            or set(composition) - fields - {'must_show', 'camera_setup'}):
        raise ValueError(f"{shot_id}: composition requires {sorted(fields)}")
    if "camera_setup" in composition:
        camera = composition["camera_setup"]
        if (not isinstance(camera, dict) or set(camera) != {"same_viewpoint_as_previous", "shot_size"}
                or not isinstance(camera["same_viewpoint_as_previous"], bool)
                or camera["shot_size"] not in SHOT_SIZES):
            raise ValueError(f"{shot_id}: invalid composition.camera_setup")
    for key, limit in (("focus", 40), ("framing", 80)):
        value = composition[key]
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            raise ValueError(f"{shot_id}: composition.{key} must contain 1–{limit} characters")
    details = composition.get("must_show", [])
    if (not isinstance(details, list) or not 0 <= len(details) <= 3
            or any(not isinstance(item, str) or not item.strip() or len(item) > 40 for item in details)):
        raise ValueError(f"{shot_id}: composition.must_show permits 0–3 explicit details, at most 40 characters each")
    for key, source in (("support_subject_ids", "subject_ids"), ("support_prop_ids", "prop_ids")):
        ids = composition[key]
        if (not isinstance(ids, list) or any(not isinstance(sid, str) for sid in ids)
                or len(ids) != len(set(ids)) or not set(ids).issubset(opening.get(source, []))):
            raise ValueError(f"{shot_id}: composition.{key} must be unique visible opening-frame IDs")


def composition_prompt(opening: dict[str, Any]) -> str:
    c = opening.get("composition")
    if not isinstance(c, dict):
        return ""
    lines = [f"重点：{c['focus']}；取景：{c['framing']}"]
    if c.get('must_show'):
        lines.append('必须看清：' + '；'.join(c['must_show']))
    support = c["support_subject_ids"] + c["support_prop_ids"]
    if support:
        lines.append("陪衬：" + "、".join(support) + "；依构图局部入画，保留身份和当前状态，不强求正脸或全貌，不改既定人物可见性。")
    return "\n".join(lines)
