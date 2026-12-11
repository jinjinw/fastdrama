"""Validate intro beat bindings and newly authored keyframe instructions."""
from typing import Any

from shortdrama_pipeline.planning.image_prompts import IMAGE_PROMPT_MAX_CHARS, checked_image_prompt


class IntroBeatContractError(ValueError):
    pass


def validate_intro_beats(
    plan: Any, beats: list[dict[str, Any]], *, require_image_prompt: bool = False,
) -> None:
    shots = {shot.id: shot for shot in plan.shots}
    props = {prop.id for prop in plan.props}
    if not isinstance(beats, list) or not beats:
        raise IntroBeatContractError('intro requires explicit dynamic beats')
    seen = set()
    for beat in beats:
        if (not isinstance(beat, dict) or not isinstance(beat.get('id'), str)
                or not beat['id'].strip() or beat['id'] in seen
                or not isinstance(beat.get('anchor_shot_id'), str)):
            raise IntroBeatContractError('intro beats require unique IDs and an anchor shot ID')
        seen.add(beat['id'])
        anchor = shots.get(beat.get('anchor_shot_id'))
        cast = beat.get('subject_ids')
        actor = beat.get('action_subject_id')
        action_props = beat.get('action_prop_ids')
        holders = beat.get('prop_holders')
        if isinstance(cast, list) and actor not in cast:
            raise IntroBeatContractError(
                f"{beat.get('id', '')}: action_subject_id={actor} is absent from subject_ids={cast}; "
                'the intro action must start with its actor visible; revise visual and subject_ids together')
        if (anchor is None or not isinstance(cast, list) or not cast
                or any(not isinstance(sid, str) or sid not in anchor.subjects for sid in cast)
                or len(set(cast)) != len(cast) or not isinstance(actor, str) or actor not in cast
                or not isinstance(action_props, list)
                or any(not isinstance(pid, str) or pid not in props or pid not in anchor.props
                       for pid in action_props) or len(set(action_props)) != len(action_props)
                or not isinstance(holders, dict) or not set(action_props).issubset(holders)
                or any(pid not in props or pid not in anchor.props for pid in holders)
                or any(not isinstance(holder, str) or (holder != '' and holder not in cast)
                       for holder in holders.values())):
            raise IntroBeatContractError(
                f"{beat.get('id', '')}: invalid intro cast/action/prop bindings for anchor {beat.get('anchor_shot_id')}")
        if require_image_prompt:
            prompt = beat.get('image_prompt')
            try:
                checked_image_prompt(prompt)
            except ValueError as error:
                length = len(prompt.strip()) if isinstance(prompt, str) else 0
                raise IntroBeatContractError(
                    f"{beat['id']}: image_prompt has {length} characters. "
                    f"Write a complete opening-frame instruction in 1–{IMAGE_PROMPT_MAX_CHARS} "
                    "characters, including spaces, while preserving the visible cast and starting state."
                ) from error
        # Starting ownership is data, not exclusive permission to touch an
        # object. The authoring LLM decides action plausibility from the local
        # event; equality here would reject ordinary multi-person interaction.
