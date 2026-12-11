from __future__ import annotations

from typing import Any


def narration_tts_metadata(plan: Any, shot: Any) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    narration_style = getattr(plan, "narration_style", {})
    if isinstance(narration_style, dict) and narration_style:
        metadata["narration_style"] = narration_style
    narration_delivery = getattr(shot, "narration_delivery", [])
    if isinstance(narration_delivery, str):
        narration_delivery = [narration_delivery]
    if isinstance(narration_delivery, list):
        tags = [str(item).strip() for item in narration_delivery if str(item).strip()]
        if tags:
            metadata["narration_delivery"] = tags
    return metadata
