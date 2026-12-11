from __future__ import annotations

import base64
import errno
import hashlib
import json
import os
import re
import threading
import time
import unicodedata
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any


def safe_asset_filename(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "._-" else "_" for char in value.strip())
    return cleaned.strip("._") or "asset"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_json_with_revision(path: Path) -> tuple[dict[str, Any], str]:
    contents = path.read_bytes()
    return json.loads(contents), hashlib.sha256(contents).hexdigest()


def write_json(path: Path, data: Any) -> None:
    ensure_dir(path.parent)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(path)


def write_image_edit_metadata(path: Path, metadata: dict[str, Any]) -> None:
    info = path.stat()
    write_json(
        path.with_suffix(path.suffix + ".metadata.json"),
        {
            **metadata,
            "manual_edit": {
                "accepted_at": time.time(),
                "file": [info.st_ino, info.st_mtime_ns, info.st_size],
            },
        },
    )


def mark_media_complete(path: Path) -> None:
    path = Path(path)
    info = path.stat()
    try:
        write_json(path.with_suffix(path.suffix + ".completion.json"), {
            "accepted_at": time.time(),
            "file": [info.st_ino, info.st_mtime_ns, info.st_size],
        })
    except OSError as error:
        if error.errno not in {errno.ENOSPC, errno.EDQUOT}:
            raise


def media_modified_at(path: Path, info: os.stat_result) -> float:
    """Use the recorded acceptance time of the current media file when available."""
    suffix = path.suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov", ".m4v", ".webm"}:
        with_completion = path.with_suffix(path.suffix + ".completion.json")
        try:
            completion = read_json(with_completion)
            if completion.get("file") == [info.st_ino, info.st_mtime_ns, info.st_size]:
                return max(info.st_mtime, float(completion["accepted_at"]))
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            pass
    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        try:
            metadata = read_json(path.with_suffix(path.suffix + ".metadata.json"))
            edit = metadata.get("manual_edit") if isinstance(metadata, dict) else None
            if isinstance(edit, dict) and edit.get("file") == [info.st_ino, info.st_mtime_ns, info.st_size]:
                return max(info.st_mtime, float(edit["accepted_at"]))
        except (OSError, ValueError, TypeError, KeyError):
            pass
    return info.st_mtime


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def write_base64(path: Path, encoded: str) -> None:
    ensure_dir(path.parent)
    path.write_bytes(base64.b64decode(encoded))


def normalize_extension(value: str, fallback: str) -> str:
    ext = (value or fallback).strip()
    if not ext:
        ext = fallback
    return ext if ext.startswith(".") else f".{ext}"


def relative_path_for_media(path: Path, *, root: Path) -> str:
    """Describe an in-project media path relative to the caller's project root."""
    try:
        resolved = path.resolve()
        if resolved.is_relative_to(root):
            return str(resolved.relative_to(root))
    except Exception:
        pass
    return str(path)


def slugify(text: str, fallback: str = "drama") -> str:
    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", ascii_text).strip("-").lower()
    if not slug:
        slug = fallback
    return slug[:48].strip("-") or fallback


def make_run_id(request: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Several users or agent sessions can submit a project during the same
    # second, and non-Latin requests often collapse to the same fallback slug.
    # A short random component prevents those projects from sharing one output
    # directory while preserving the sortable timestamp and readable suffix.
    return f"{stamp}_{uuid.uuid4().hex[:8]}_{slugify(request)}"
