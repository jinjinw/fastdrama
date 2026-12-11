"""Share declared age and vocal casting across character art and audio."""
from __future__ import annotations

from typing import Any


class VoiceCastingContractError(ValueError):
    """Voice authoring disagreed with the character's shared casting."""


class VoiceAgeContractError(VoiceCastingContractError):
    """A voice-authoring response changed the shared casting age."""


def age_bound_voice_profile(subject: Any, profile: dict[str, Any]) -> dict[str, Any]:
    """Bind explicit authored age, without inferring age from names or occupations.

    Legacy plans have no age_en and retain their existing voice descriptions.
    New plans copy this field exactly during voice authoring; disagreement is
    repaired by the existing bounded enrichment retry, never by guessing here.
    """
    visual = getattr(subject, "visual_spec", {}) or {}
    age = str(visual.get("age_en") or "").strip()
    result = dict(profile)
    if not age:
        return result
    if str(result.get("age_en") or "").strip() != age:
        raise VoiceAgeContractError(f"{subject.id}: voice age_en must exactly match the authored visual age_en {age!r}")
    if age == "unknown":
        return result
    prefix = f"Audible age: {age.rstrip('.。;； ')}."
    casting = str(result.get("casting_en") or "").strip()
    if not casting.startswith(prefix):
        result["casting_en"] = f"{prefix} {casting}".strip()
    return result


def cast_bound_voice_profile(
    subject: Any, profile: dict[str, Any], *, require_shared_cast: bool = False,
) -> dict[str, Any]:
    """Compare declared fields, without classifying gender or age from prose.

    New enrichment responses must supply a concise Chinese description and
    copy the shared vocal casting. Legacy saved profiles remain readable, but
    an explicitly conflicting gender is never silently rewritten.
    """
    if not isinstance(profile, dict):
        raise VoiceCastingContractError("voice_profile must be an object")
    result = age_bound_voice_profile(subject, profile)
    visual = getattr(subject, "visual_spec", {}) or {}
    expected = str(visual.get("voice_gender") or visual.get("gender") or "").strip()
    actual = str(result.get("gender") or "").strip()
    label = getattr(subject, "id", "character")
    if expected and (require_shared_cast or actual) and actual != expected:
        raise VoiceCastingContractError(
            f"{label}: voice_profile.gender must copy the shared voice casting {expected!r}, got {actual!r}"
        )
    if require_shared_cast:
        brief = str(result.get("voice_zh") or "").strip()
        if not 20 <= len(brief) <= 220:
            raise VoiceCastingContractError(
                f"{label}: voice_zh must contain the authored Chinese voice description (20–220 characters)"
            )
    return result
