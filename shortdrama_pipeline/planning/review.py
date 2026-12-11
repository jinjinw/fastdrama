from __future__ import annotations

from pathlib import Path
from typing import Any

from shortdrama_pipeline.core.io_utils import write_json
from shortdrama_pipeline.core.models import StoryPlan


def build_plan_review(plan: StoryPlan) -> dict[str, Any]:
    """Build the compact, human-facing representation of a production plan."""
    subject_names = {item.id: item.name for item in plan.subjects}
    scene_names = {item.id: item.name for item in plan.scenes}
    prop_names = {item.id: item.name for item in plan.props}

    return {
        "schema_version": 1,
        "title": plan.title,
        "summary": plan.summary,
        "style": {
            "name": plan.art_style.base_style,
            "description": plan.art_style.visual_description,
            "aspect_ratio": plan.art_style.aspect_ratio,
        },
        "language": {
            "dialogue": plan.voiceover_language,
            "subtitles": plan.subtitle_language,
        },
        "intro": {
            "cover_title": plan.intro.cover_title,
            "hook": plan.intro.hook,
            "narration": plan.intro.narration,
            "beats": [
                {
                    "id": beat.id,
                    "duration_seconds": beat.duration_seconds,
                    "visual": beat.visual,
                    "action": beat.action,
                    "sound": beat.sound,
                    "anchor_shot_id": beat.anchor_shot_id,
                    "transition": beat.transition,
                }
                for beat in plan.intro.beats
            ],
        },
        "assets": {
            "characters": [
                {
                    "id": item.id,
                    "name": item.name,
                    "role": item.role,
                    "appearance": item.visual_spec.get("appearance", ""),
                    "wardrobe": item.visual_spec.get("wardrobe", ""),
                    "features": item.visual_spec.get("features", ""),
                    "reference_images": list(item.reference_images),
                }
                for item in plan.subjects
            ],
            "scenes": [
                {
                    "id": item.id,
                    "name": item.name,
                    "purpose": item.description,
                    "location": item.location,
                    "time_of_day": item.time_of_day,
                }
                for item in plan.scenes
            ],
            "props": [
                {
                    "id": item.id,
                    "name": item.name,
                    "purpose": item.role or item.description,
                    "description": item.description,
                }
                for item in plan.props
            ],
        },
        "shots": [
            {
                "index": index,
                "id": shot.id,
                "title": shot.title,
                "duration_seconds": shot.duration_seconds,
                "scene": {
                    "id": shot.scene_id,
                    "name": scene_names.get(shot.scene_id, shot.scene_id),
                },
                "story_task": _story_task(shot.editorial_beat, shot.description),
                "visual": shot.description,
                "camera": " · ".join(
                    value for value in (shot.perspective, shot.composition, shot.camera) if value
                ),
                "characters": [
                    {"id": item_id, "name": subject_names.get(item_id, item_id)}
                    for item_id in shot.subjects
                ],
                "props": [
                    {"id": item_id, "name": prop_names.get(item_id, item_id)}
                    for item_id in shot.props
                ],
                "dialogue": [
                    {
                        "speaker": line.speaker,
                        "text": line.text,
                        "delivery": line.delivery,
                        "emotion": _dialogue_emotion(line.performance),
                    }
                    for line in shot.dialogues
                    if line.text
                ],
                "bridge": {
                    "from_previous": str(shot.editorial_beat.get("incoming_action") or "").strip(),
                    "to_next": str(shot.editorial_beat.get("outgoing_action") or "").strip(),
                },
            }
            for index, shot in enumerate(plan.shots, start=1)
        ],
    }


def write_plan_review(run_dir: Path, plan: StoryPlan) -> None:
    write_json(run_dir / "plan.review.json", build_plan_review(plan))


def _story_task(editorial: dict[str, Any], fallback: str) -> str:
    for key in ("new_information", "visual_change", "beat_role"):
        value = str(editorial.get(key) or "").strip()
        if value:
            return value
    return fallback


def _voice_summary(profile: dict[str, Any]) -> str:
    for key in ("description", "voice_description", "archetype", "pitch"):
        value = str(profile.get(key) or "").strip()
        if value:
            return value
    return ""


def _dialogue_emotion(performance: dict[str, Any]) -> str:
    values = [
        str(performance.get(key) or "").strip()
        for key in ("emotion_start", "emotion_turn", "emotion_end")
    ]
    return " -> ".join(value for value in values if value)
