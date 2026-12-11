from __future__ import annotations

import re


def cover_title_source_presentation(title: str) -> tuple[list[str], str]:
    """Provide geometric line layout only; emphasis is authored by the model."""
    raw = str(title or "").strip()
    if not raw:
        return [], ""
    compact = re.sub(r"\s+", "", raw)
    emphasis = ""

    if len(compact) <= 11:
        return [raw], emphasis
    punctuation_matches = list(re.finditer(r"[，,：:；;]", raw))
    for match in punctuation_matches:
        split_at = match.end()
        first, second = raw[:split_at], raw[split_at:]
        first_len = len(re.sub(r"\s+", "", first))
        second_len = len(re.sub(r"\s+", "", second))
        if 4 <= first_len <= 14 and 4 <= second_len <= 14:
            return [first, second], emphasis
    # Balance long titles without interpreting their content.
    split_at = max(4, min(14, len(raw) // 2))
    first, second = raw[:split_at], raw[split_at:]
    if 4 <= len(first) <= 14 and 4 <= len(second) <= 14:
        return [first, second], emphasis
    return [raw], emphasis
