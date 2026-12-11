"""Bounded, read-mostly workspace access exposed to the planning agent."""

from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def bounded_int(value: Any, *, default: int, min_value: int, max_value: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(min_value, min(max_value, number))


def bounded_text(text: str, *, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n...[truncated {len(text) - max_chars} chars]"


def redact_secret_text(text: str) -> str:
    redacted = re.sub(r"sk-[A-Za-z0-9_-]{8,}", "sk-[redacted]", text)
    return re.sub(
        r"(?i)((?:api[_-]?key|token|password|secret)\s*[:=]\s*[\"']?)([^\"'\s,}]+)",
        r"\1[redacted]",
        redacted,
    )


@dataclass(frozen=True)
class WorkspaceAccess:
    root: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", self.root.resolve())

    def contains(self, path: Path) -> bool:
        return path == self.root or self.root in path.parents

    def resolve(self, raw: Any) -> Path:
        value = str(raw or ".").strip() or "."
        path = (self.root / value).resolve()
        if not self.contains(path):
            raise ValueError(f"path escapes workspace: {value}")
        return path

    @staticmethod
    def validate_glob_pattern(raw: Any) -> str:
        pattern = str(raw or "").strip()
        if not pattern:
            raise ValueError("glob_files pattern is required")
        path = Path(pattern)
        if path.is_absolute() or any(part == ".." for part in path.parts):
            raise ValueError(f"glob pattern escapes workspace: {pattern}")
        return pattern

    def relative(self, path: Path) -> str:
        resolved = path.resolve()
        if not self.contains(resolved):
            return str(path)
        return str(resolved.relative_to(self.root))

    def read_text(self, path: Path, *, max_chars: int) -> str:
        if path.stat().st_size > 5_000_000:
            raise ValueError(
                f"file is too large to read through agent tool: {self.relative(path)}"
            )
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(f"file is not UTF-8 text: {self.relative(path)}") from error
        return redact_secret_text(bounded_text(text, max_chars=max_chars))

    def search_text(self, base: Path, query: str, *, max_results: int) -> list[str]:
        if not base.exists():
            raise FileNotFoundError(f"path not found: {self.relative(base)}")
        paths = base.rglob("*") if base.is_dir() else [base]
        rows: list[str] = []
        for path in paths:
            if len(rows) >= max_results:
                break
            if not path.is_file() or not self.contains(path.resolve()):
                continue
            with contextlib.suppress(OSError):
                if path.stat().st_size > 2_000_000:
                    continue
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for line_number, line in enumerate(text.splitlines(), start=1):
                if query in line:
                    rows.append(
                        f"{self.relative(path)}:{line_number}: {redact_secret_text(line)}"
                    )
                    if len(rows) >= max_results:
                        break
        return rows
