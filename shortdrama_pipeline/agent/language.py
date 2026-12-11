"""Language of the studio conversation, independent of the story language."""

from typing import Any


def reply_language(value: Any) -> str:
    return "en" if value == "en" else "zh"
