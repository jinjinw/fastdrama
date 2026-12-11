"""Bind actor-owned position descriptions to stable internal spatial IDs."""
from __future__ import annotations

import copy
import hashlib
from typing import Any


def ending_subject_ids(shot: dict[str, Any]) -> set[str]:
    """Boundary visibility is not the inventory of everyone seen in a video."""
    state = shot.get('end_state')
    if isinstance(state, dict) and isinstance(state.get('subject_ids'), list):
        return set(state['subject_ids'])
    return set(shot.get('visible_character_ids', []))


def position_id(scene: str, shot: str, phase: str, subject: str) -> str:
    identity = "\0".join((scene, shot, phase, subject))
    return "pos_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]


def describe_carried_positions(
    scenes: list[dict[str, Any]], carried: dict[str, Any],
) -> dict[str, Any]:
    """Show actual inherited actor locations, never an unoccupied spot menu."""
    result = copy.deepcopy(carried)
    scene = next((row for row in scenes if row["id"] == carried.get("scene_id")), {})
    descriptions = {row["id"]: row["description"] for row in scene.get("stations", [])}
    result["positions"] = {
        actor: descriptions[station] for actor, station in carried.get("positions", {}).items()
    }
    return result


def bind_actor_positions(
    scenes: list[dict[str, Any]], carried: dict[str, Any],
    authored: list[dict[str, Any]], patches: list[dict[str, Any]], *,
    scene_starts: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compile who-and-where pairs without changing the authored action.

    A missing continuous actor entry inherits its exact previous internal ID.
    New/returning actors and authored moves supply a short position description;
    internal IDs are generated here, not chosen from preallocated scene spots.
    """
    updated_scenes = copy.deepcopy(scenes)
    labels: dict[str, dict[str, str]] = {}
    for scene in updated_scenes:
        entries = scene.setdefault("stations", [])
        if not isinstance(entries, list):
            raise ValueError("Internal scene positions must be a list")
        labels[scene["id"]] = {row["id"]: row["description"] for row in entries}
        if len(labels[scene["id"]]) != len(entries):
            raise ValueError("Internal scene positions must have unique IDs")
    result = copy.deepcopy(patches)
    if len(authored) != len(result):
        raise ValueError("Actor positions must match the current authored batch")
    active_scene = carried.get("scene_id")
    positions = dict(carried.get("positions", {}))
    previous_cast = ending_subject_ids(carried.get('previous_shot') or {})
    for source, shot in zip(authored, result):
        if source["id"] != shot["id"] or shot["scene_id"] not in labels:
            raise ValueError("Actor positions changed the shot order or scene")
        scene_id = shot["scene_id"]
        if scene_id != active_scene or source["id"] in scene_starts:
            positions, previous_cast = {}, set()
            active_scene = scene_id
        visible = source["visible_character_ids"]
        opening = set(source["start_state"]["subject_ids"]) if isinstance(source.get("start_state"), dict) else set(visible)
        prior = dict(positions)

        def bind(entries: Any, phase: str) -> list[dict[str, Any]]:
            if not isinstance(entries, list):
                raise ValueError(f"{source['id']}: {phase} must be a list")
            bound, seen = [], set()
            for entry in entries:
                allowed = {"subject_id", "position"} | ({"handoff"} if phase == "initial_positions" else set())
                if (not isinstance(entry, dict) or not {"subject_id", "position"} <= entry.keys()
                        or entry.keys() - allowed):
                    raise ValueError(f"{source['id']}: {phase} requires actor and position, not a station ID")
                actor, description = entry["subject_id"], entry["position"]
                if not isinstance(actor, str) or actor not in visible or actor in seen:
                    raise ValueError(f"{source['id']}: unknown or duplicate {phase} actor")
                if not isinstance(description, str) or not 1 <= len(description.strip()) <= 160:
                    raise ValueError(f"{source['id']}: each position must be a short nonempty description")
                description = description.strip()
                inherited = positions.get(actor)
                if inherited is not None and labels[scene_id].get(inherited) == description:
                    station = inherited
                else:
                    if (phase == "initial_positions" and actor in previous_cast
                            and inherited is not None and "handoff" not in entry):
                        raise ValueError(
                            f"{source['id']}: continuous actor {actor!r} already has a position; "
                            "omit an unchanged actor, or give an authored handoff for a changed opening")
                    station = position_id(scene_id, source["id"], phase, actor)
                    if station in labels[scene_id] and labels[scene_id][station] != description:
                        raise ValueError("An internal position ID cannot redefine a committed location")
                    labels[scene_id][station] = description
                row = {"subject_id": actor, "station_id": station}
                if "handoff" in entry:
                    row["handoff"] = copy.deepcopy(entry["handoff"])
                bound.append(row)
                seen.add(actor)
            return bound

        initial = bind(shot.get("initial_positions"), "initial_positions")
        declared = {row["subject_id"] for row in initial}
        missing = opening - declared - prior.keys()
        if missing:
            raise ValueError(f"{source['id']}: supply positions for newly participating actors {sorted(missing)!r}")
        initial.extend({"subject_id": actor, "station_id": prior[actor]}
                       for actor in visible if actor not in declared and actor in prior)
        positions.update({row["subject_id"]: row["station_id"] for row in initial})
        moves = bind(shot.get("moves"), "moves")
        positions.update({row["subject_id"]: row["station_id"] for row in moves})
        missing = set(visible) - positions.keys()
        if missing:
            raise ValueError(f"{source['id']}: supply an initial position or later entry destination for actors {sorted(missing)!r}")
        shot["initial_positions"], shot["moves"] = initial, moves
        previous_cast = ending_subject_ids(source)
    for scene in updated_scenes:
        scene["stations"] = [{"id": key, "description": value} for key, value in labels[scene["id"]].items()]
    return updated_scenes, result
