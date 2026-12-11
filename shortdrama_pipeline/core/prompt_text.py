"""Mechanical formatting for composed prose, without rewriting quoted content."""
from __future__ import annotations

import re


_QUOTED_CONTENT = re.compile(
    r"(<d(?:\s+[^>]*)?>.*?</d>"
    r'|"(?:\\.|[^"\\])*"'
    r"|(?<![A-Za-z0-9_])'(?:\\.|[^'\\])*'(?![A-Za-z0-9_])"
    r"|“[^”]*”|‘[^’]*’|「[^」]*」|『[^』]*』|`[^`]*`)",
    re.DOTALL,
)


def normalize_prompt_punctuation(text: str) -> str:
    """Remove duplicated Chinese sentence boundaries introduced by renderers.

    Dialogue tags, quoted text and code remain verbatim. ASCII periods,
    decimals, URLs, ellipses and expressive question/exclamation marks are
    deliberately untouched; this is formatting, not a prose classifier.
    """
    chunks = _QUOTED_CONTENT.split(text)
    for index in range(0, len(chunks), 2):
        value = re.sub(r"。(?:[ \t]*。)+", "。", chunks[index])
        value = re.sub(r"[；;，,][ \t]*。", "。", value)
        value = re.sub(r"。(?:[ \t]*[；;，,])+", "。", value)
        chunks[index] = value
    return "".join(chunks)
