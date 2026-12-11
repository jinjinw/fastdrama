"""Persisted configuration selection for frontend and CLI runs."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from shortdrama_pipeline.app.config_catalog import DEFAULT_CONFIG
from shortdrama_pipeline.core.io_utils import ensure_dir, read_json, write_json


OUTPUT_ASPECT_RATIOS = ("16:9", "9:16")
RUN_CONFIG_OVERRIDES = (
    "shot_duration_min_seconds",
    "shot_duration_max_seconds",
    "reference_image_short_edge",
    "reference_image_allow_upscale",
    "target_aspect_ratio",
)


def validate_target_aspect_ratio(value: Any) -> str:
    if value not in OUTPUT_ASPECT_RATIOS:
        raise ValueError("target_aspect_ratio must be 16:9 or 9:16")
    return str(value)


def apply_target_aspect_ratio(config: dict[str, Any], value: Any) -> None:
    """Keep planning, inference, and delivery on one chosen canvas."""
    ratio = validate_target_aspect_ratio(value)
    portrait = ratio == "9:16"
    config["planner"] = {**(config.get("planner") or {}), "target_aspect_ratio": ratio}
    video = config.get("i2v") or {}
    default_width = int(video.get("width") or 1344)
    default_height = int(video.get("height") or 768)
    for name in ("i2v", "intro", "joiner"):
        section = dict(config.get(name) or {})
        width = int(section.get("width") or default_width)
        height = int(section.get("height") or default_height)
        short, long = sorted((width, height))
        if name == "i2v":
            section["aspect_ratio"] = ratio
        else:
            # Fit an exact 16:9 canvas with even dimensions for video encoding.
            units = max(1, min(short // 18, long // 32))
            short, long = 18 * units, 32 * units
        section["width"], section["height"] = (short, long) if portrait else (long, short)
        config[name] = section


def resolve_config_path(root: Path, config_path: str | Path) -> tuple[Path, bool]:
    """Resolve one of the configuration files available in this checkout."""

    requested = Path(str(config_path))
    path = requested if requested.is_absolute() else root / requested
    path = path.resolve()
    if path.is_file():
        return path, False
    raise FileNotFoundError(f"missing config: {path}")


def public_config_path(root: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def bind_run_config(root: Path, run_dir: Path, body: dict[str, Any]) -> dict[str, Any]:
    """Persist the selected frontend config for every later production stage."""

    bound = dict(body)
    binding_path = ensure_dir(run_dir / "artifacts") / "runtime_config.json"
    saved: dict[str, Any] = {}
    if binding_path.exists():
        loaded = read_json(binding_path)
        if isinstance(loaded, dict):
            saved = loaded
    explicit = str(bound.get("config") or "").strip()
    if bound.get("target_aspect_ratio") is not None:
        bound["target_aspect_ratio"] = validate_target_aspect_ratio(bound["target_aspect_ratio"])
        explicit = explicit or str(saved.get("config") or DEFAULT_CONFIG)
    if explicit:
        config_path, _ = resolve_config_path(root, explicit)
        saved_binding: dict[str, Any] = {
            "config": str(config_path),
            "updated_at": time.time(),
        }
        for key in RUN_CONFIG_OVERRIDES:
            value = bound.get(key, saved.get(key))
            if value is None:
                continue
            if key == "target_aspect_ratio":
                saved_binding[key] = validate_target_aspect_ratio(value)
            elif key == "reference_image_short_edge":
                saved_binding[key] = int(value)
            elif key == "reference_image_allow_upscale":
                saved_binding[key] = bool(value)
            else:
                saved_binding[key] = float(value)
            bound[key] = saved_binding[key]
        write_json(binding_path, saved_binding)
        bound["config"] = str(config_path)
        return bound

    if binding_path.exists():
        config_path = str(saved.get("config") or "").strip()
        if config_path:
            resolved_path, migrated = resolve_config_path(root, config_path)
            bound["config"] = str(resolved_path)
            if migrated:
                saved["config"] = str(resolved_path)
                saved["updated_at"] = time.time()
                write_json(binding_path, saved)
        for key in RUN_CONFIG_OVERRIDES:
            if key in saved and key not in bound:
                bound[key] = saved[key]
    return bound


def runtime_config_payload(root: Path, run_dir: Path) -> dict[str, Any]:
    binding_path = run_dir / "artifacts" / "runtime_config.json"
    if not binding_path.is_file():
        return {"config": DEFAULT_CONFIG, "source": "default"}
    saved = read_json(binding_path)
    raw_path = str(saved.get("config") or "").strip() if isinstance(saved, dict) else ""
    if not raw_path:
        return {"config": DEFAULT_CONFIG, "source": "default"}
    path = Path(raw_path)
    path = (root / path).resolve() if not path.is_absolute() else path.resolve()
    migrated = False
    if not path.is_file():
        try:
            path, migrated = resolve_config_path(root, raw_path)
        except FileNotFoundError:
            path = (root / DEFAULT_CONFIG).resolve()
            migrated = True
    result = {
        "config": public_config_path(root, path),
        "source": "run_binding_migrated" if migrated else "run_binding",
        "updated_at": saved.get("updated_at") if isinstance(saved, dict) else None,
    }
    if saved.get("target_aspect_ratio") in OUTPUT_ASPECT_RATIOS:
        result["target_aspect_ratio"] = saved["target_aspect_ratio"]
    return result
