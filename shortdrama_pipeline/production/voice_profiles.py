"""Format the authored character voice identity for audio and visual reference binding."""
from __future__ import annotations

from typing import Any
from shortdrama_pipeline.planning.voice_casting import cast_bound_voice_profile


def _canonical_character_voice_profile(subject: Any, *, fallback: str = "") -> dict[str, str]:
    """Format the LLM-authored identity shared by reference audio and H3.

    Do not infer casting from names, images, or keywords, and do not strip or
    replace age/gender wording. Those decisions belong to the voice-authoring
    LLM, which receives the character's explicit casting facts.
    """
    profile = getattr(subject, "voice_profile", {})
    profile = profile if isinstance(profile, dict) else {}
    profile = cast_bound_voice_profile(subject, profile)

    def authored(*keys: str) -> str:
        return "; ".join(
            str(profile[key]).strip() for key in keys
            if str(profile.get(key) or "").strip()
        )

    casting = authored("casting_en") or authored("archetype_en")
    sound = authored("sound_en") or authored("pitch_en", "texture_en")
    delivery = authored("delivery_en") or authored("rhythm_en", "articulation_en")
    emotional_range = authored("range_en") or authored("dynamic_range_en", "signature_trait_en")
    description = "; ".join(
        value for value in (casting, sound, delivery, emotional_range) if value
    )
    # New shared-casting profiles send authored Chinese to ElevenLabs and keep
    # English separate for H3. Legacy profiles with both languages but no
    # copied casting gender keep their recorded brief on resume: changing only
    # the cache key must not silently assign a new voice halfway through a run.
    chinese = authored("voice_zh")
    if description and not str(profile.get("gender") or "").strip():
        chinese = description
    chinese = (
        chinese
        or description
        or str(getattr(subject, "voice", "") or "").strip()
        or str(fallback or "").strip()
    )
    return {
        "casting_en": casting,
        "sound_en": sound,
        "delivery_en": delivery,
        "range_en": emotional_range,
        "voice_en": description,
        "voice_zh": chinese,
    }
