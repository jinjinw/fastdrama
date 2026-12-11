from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from shortdrama_pipeline.core.io_utils import ensure_dir, read_json, write_json


REFERENCE_MANIFEST = "artifacts/external_references.json"
REFERENCE_IMAGE_DIR = "assets/external_references"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}

def read_external_references(run_dir: Path) -> list[dict[str, Any]]:
    path = Path(run_dir) / REFERENCE_MANIFEST
    if not path.exists():
        return []
    payload = read_json(path)
    values = payload.get("references") if isinstance(payload, dict) else []
    return [dict(item) for item in values if isinstance(item, dict)]


def apply_external_references(plan: Any, references: list[dict[str, Any]]) -> Any:
    if not references:
        return plan
    collections = {
        "subject": {str(item.id): item for item in getattr(plan, "subjects", [])},
        "prop": {str(item.id): item for item in getattr(plan, "props", [])},
        "scene": {str(item.id): item for item in getattr(plan, "scenes", [])},
        "shot": {str(item.id): item for item in getattr(plan, "shots", [])},
    }
    missing: list[str] = []
    for reference in references:
        kind = str(reference.get("kind") or "").strip()
        target_id = str(reference.get("target_id") or "").strip()
        path = str(reference.get("path") or "").strip()
        if not path:
            continue
        if kind == "style":
            values = list(getattr(plan, "reference_images", []) or [])
            if path not in values:
                values.append(path)
            plan.reference_images = values
            continue
        target = collections.get(kind, {}).get(target_id)
        if target is None:
            missing.append(f"{kind}:{target_id}")
            continue
        values = list(getattr(target, "reference_images", []) or [])
        if path not in values:
            values.append(path)
        target.reference_images = values
    if missing:
        raise ValueError(
            "external reference targets were not created by the planner: "
            + ", ".join(sorted(set(missing)))
            + ". Keep the exact IDs from the input reference declarations."
        )
    return plan


def apply_external_references_from_run(plan: Any, run_dir: Path) -> Any:
    return apply_external_references(plan, read_external_references(run_dir))


def materialize_plan_external_references(
    plan: Any,
    run_dir: Path,
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Validate and import reference paths already classified by the planner agent."""

    owners: list[tuple[str, str, Any]] = [("style", "global", plan)]
    owners.extend(("subject", str(item.id), item) for item in getattr(plan, "subjects", []))
    owners.extend(("prop", str(item.id), item) for item in getattr(plan, "props", []))
    owners.extend(("scene", str(item.id), item) for item in getattr(plan, "scenes", []))
    owners.extend(("shot", str(item.id), item) for item in getattr(plan, "shots", []))

    specs: list[dict[str, str]] = []
    for kind, target_id, owner in owners:
        for source_path in getattr(owner, "reference_images", []) or []:
            value = str(source_path or "").strip()
            # Planner-authored semantic placeholders such as
            # ``asset:/references/hero`` are not user uploads and are not a
            # filesystem contract.  Treat unsupported URI schemes as absent
            # instead of resolving them below the repo and failing an
            # otherwise valid plan.  Real uploads/search selections arrive as
            # absolute paths or file:// URIs and still receive strict checks.
            if value and not _unsupported_reference_uri(value):
                specs.append({"kind": kind, "target_id": target_id, "source_path": value, "line": "agent"})

    if not specs:
        for _, _, owner in owners:
            owner.reference_images = []
        write_json(
            Path(run_dir) / REFERENCE_MANIFEST,
            {"schema_version": 2, "source": "planner_agent", "references": []},
        )
        return []

    references = _prepare_reference_specs(specs, run_dir, config)
    for _, _, owner in owners:
        owner.reference_images = []
    apply_external_references(plan, references)
    return references


def reference_paths(value: Any) -> list[Path]:
    values = getattr(value, "reference_images", [])
    if isinstance(values, str):
        values = [values]
    return [Path(str(path)) for path in values if str(path).strip()]


def _prepare_reference_specs(
    specs: list[dict[str, str]],
    run_dir: Path,
    config: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    run_dir = Path(run_dir).resolve()
    cfg = _reference_config(config)
    allowed_roots = _allowed_roots(cfg)
    import_dir = ensure_dir(run_dir / REFERENCE_IMAGE_DIR)
    prepared: list[dict[str, Any]] = []
    counts: dict[tuple[str, str], int] = {}
    for spec in specs:
        source = _resolve_source_path(spec["source_path"], cfg)
        _validate_source_image(source, allowed_roots)
        key = (spec["kind"], spec["target_id"])
        counts[key] = counts.get(key, 0) + 1
        suffix = source.suffix.lower()
        safe_target = _safe_token(spec["target_id"])
        destination = import_dir / spec["kind"] / safe_target / f"{counts[key]:02d}_{_safe_token(source.stem)}{suffix}"
        ensure_dir(destination.parent)
        if _is_relative_to(source, import_dir):
            destination = source
        elif source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        prepared.append(
            {
                **spec,
                "source_path": str(source),
                "path": str(destination.resolve()),
                "filename": source.name,
            }
        )
    write_json(
        run_dir / REFERENCE_MANIFEST,
        {
            "schema_version": 2,
            "source": "planner_agent",
            "references": prepared,
        },
    )
    return prepared


def _reference_config(config: dict[str, Any] | None) -> dict[str, Any]:
    raw = (config or {}).get("external_references")
    return raw if isinstance(raw, dict) else {}


def _allowed_roots(config: dict[str, Any]) -> list[Path]:
    configured = config.get("allowed_roots")
    if isinstance(configured, list) and configured:
        return [Path(str(value)).expanduser().resolve() for value in configured if str(value).strip()]
    return [Path.cwd().resolve(), Path.home().resolve()]


def _resolve_source_path(raw_path: str, config: dict[str, Any]) -> Path:
    value = str(raw_path or "").strip()
    if value.startswith("file://"):
        parsed = urlparse(value)
        value = unquote(parsed.path)
    path = Path(value).expanduser()
    if not path.is_absolute():
        base = Path(str(config.get("base_dir") or Path.cwd())).expanduser()
        path = base / path
    return path.resolve()


def _unsupported_reference_uri(value: str) -> bool:
    parsed = urlparse(str(value or "").strip())
    scheme = str(parsed.scheme or "").lower()
    if not scheme or scheme == "file":
        return False
    # Do not misclassify a Windows drive letter if a plan is moved between
    # environments, even though production currently runs on Linux.
    if len(scheme) == 1 and re.match(r"^[A-Za-z]:[\\/]", str(value or "")):
        return False
    return True


def _validate_source_image(path: Path, allowed_roots: list[Path]) -> None:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"external reference image does not exist: {path}")
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f"unsupported external reference image type: {path.suffix} ({path})")
    if allowed_roots and not any(_is_relative_to(path, root) for root in allowed_roots):
        roots = ", ".join(str(root) for root in allowed_roots)
        raise ValueError(f"external reference image is outside allowed_roots: {path}; allowed: {roots}")
    try:
        from PIL import Image

        with Image.open(path) as image:
            image.verify()
    except ImportError:
        if path.stat().st_size < 128:
            raise ValueError(f"external reference image is too small: {path}")
    except Exception as error:
        raise ValueError(f"invalid external reference image: {path}: {error}") from error


def _safe_token(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "").strip()).strip("._")
    return cleaned or "reference"


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False
