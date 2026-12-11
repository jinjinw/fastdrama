"""Discovery and presentation of supported frontend configurations."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any


DEFAULT_CONFIG = "configs/h3-pdd8-sol.json"

def list_configs(root: Path) -> list[str]:
    config_dir = root / "configs"
    return [str(path.relative_to(root)) for path in sorted(config_dir.glob("*.json"))]


def config_options(
    root: Path,
    load: Callable[[Path], dict[str, Any]],
) -> list[dict[str, str]]:
    options: list[dict[str, str]] = []
    for value in list_configs(root):
        try:
            raw = load(root / value)
        except (OSError, ValueError, TypeError):
            raw = {}
        ui = raw.get("ui") if isinstance(raw, dict) else {}
        ui = ui if isinstance(ui, dict) else {}
        if bool(ui.get("hidden", False)):
            continue
        options.append(
            {
                "value": value,
                "label": str(ui.get("name") or value),
                "description": str(ui.get("description") or ""),
            }
        )
    return options
