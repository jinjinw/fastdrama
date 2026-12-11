"""Carry authored user requirements without interpreting narrative keywords."""
from __future__ import annotations

from typing import Any


def grounded_ending_beat(contract: Any, request: str) -> str:
    if not isinstance(contract, dict) or not isinstance(contract.get("ending_beat"), str):
        return ""
    quote = contract["ending_beat"].strip()
    return quote if quote and quote in request else ""


def indexed_user_requirements(contract: Any) -> dict[str, dict[str, str]] | None:
    """Assign stable local IDs to the already extracted, immutable anchors."""
    if contract is None:
        return None
    if not isinstance(contract, dict) or not isinstance(contract.get('required_anchors'), list):
        raise ValueError('request_contract.required_anchors must be an array')
    result = {}
    for index, anchor in enumerate(contract['required_anchors'], 1):
        if not isinstance(anchor, dict) or any(
            not isinstance(anchor.get(key), str) or not anchor[key].strip()
            for key in ('category', 'value')
        ):
            raise ValueError('User requirement anchors need a category and exact value')
        result[f'u{index}'] = {key: anchor[key] for key in ('category', 'value')}
    return result


def resolve_user_requirements(ids: list[str], contract: Any) -> list[dict[str, str]]:
    requirements = indexed_user_requirements(contract)
    if requirements is None or any(identity not in requirements for identity in ids):
        raise ValueError('Scene user requirements must reference the original request contract')
    return [dict(requirements[identity]) for identity in ids]
