"""Loading of machine-local environment files.

The web launcher and tests use the same intentionally small parser.  It is not
a shell interpreter: command substitution and variable interpolation are never
executed.
"""

from __future__ import annotations

import os
import re
from collections.abc import MutableMapping
from pathlib import Path


def parse_local_env_line(line: str) -> tuple[str, str] | None:
    candidate = line.strip()
    if not candidate or candidate.startswith("#"):
        return None
    if candidate.startswith("export "):
        candidate = candidate[7:].lstrip()
    if "=" not in candidate:
        return None
    key, value = candidate.split("=", 1)
    key = key.strip()
    value = value.strip()
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) or not value:
        return None
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    return (key, value) if value else None


def load_local_api_env(
    root: Path,
    environ: MutableMapping[str, str] | None = None,
) -> set[str]:
    """Load ``.env`` then ``api.env`` without overriding exported values."""

    target = os.environ if environ is None else environ
    explicit_keys = set(target)
    loaded: set[str] = set()
    for path, override in ((root / ".env", False), (root / "api.env", True)):
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            parsed = parse_local_env_line(line)
            if parsed is None:
                continue
            key, value = parsed
            if key in explicit_keys or (not override and key in target):
                continue
            target[key] = value
            loaded.add(key)
    return loaded
