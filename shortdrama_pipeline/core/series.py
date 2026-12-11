"""Persistent series manifests and immutable, episode-pinned asset revisions."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any
import uuid


KINDS = {"subject": "subjects", "prop": "props", "scene": "scenes"}
EPISODE_PATH = "artifacts/series_episode.json"


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".pending-", delete=False)
    try:
        with handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(handle.name, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(handle.name)


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class SeriesStore:
    def __init__(self, workspace: Path):
        self.workspace = Path(workspace).resolve()
        self.root = self.workspace / "outputs" / ".series"

    def directory(self, series_id: str) -> Path:
        # Identifier validation, not semantic inference from story text.
        if not isinstance(series_id, str) or not series_id.startswith("series_"):
            raise ValueError("invalid series_id")
        suffix = series_id.removeprefix("series_")
        if uuid.UUID(hex=suffix).hex != suffix:
            raise ValueError("invalid series_id")
        return self.root / series_id

    def load(self, series_id: str) -> dict[str, Any]:
        return read_json(self.directory(series_id) / "series.json")

    def list(self) -> list[dict[str, Any]]:
        if not self.root.exists():
            return []
        rows = [read_json(path) for path in self.root.glob("series_*/series.json")]
        return sorted(rows, key=lambda row: row["updated_at"], reverse=True)

    @contextlib.contextmanager
    def edit(self, series_id: str):
        directory = self.directory(series_id)
        if not (directory / "series.json").is_file():
            raise FileNotFoundError("series not found")
        with (directory / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            value = self.load(series_id)
            yield value
            value["updated_at"] = time.time()
            atomic_json(directory / "series.json", value)

    def create(self, title: str, premise: str = "", *, request_id: str = "") -> dict[str, Any]:
        if not isinstance(title, str) or not title.strip() or len(title) > 200:
            raise ValueError("剧集名称需要 1–200 个字符")
        if not isinstance(premise, str) or len(premise) > 4000:
            raise ValueError("剧集设定过长，请控制在 4000 字符内")
        series_id = "series_" + (uuid.UUID(request_id).hex if request_id else uuid.uuid4().hex)
        value = {"schema_version": 1, "series_id": series_id, "title": title.strip(),
                 "premise": premise.strip(), "created_at": time.time(),
                 "updated_at": time.time(), "episodes": [], "assets": []}
        directory = self.directory(series_id)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = directory / "series.json"
            if path.is_file():
                return self.load(series_id)
            atomic_json(path, value)
        return value

    def resolve_file(self, relative: str) -> Path:
        path = (self.workspace / relative).resolve()
        if not path.is_relative_to(self.root.resolve()) or not path.is_file():
            raise ValueError("shared asset is missing or outside the series library")
        return path

    def snapshot(self, series_id: str, asset_id: str, revision: int, *,
                 definition: dict[str, Any], image: Path, voice: Path | None,
                 language: str, run_id: str, previous: dict[str, Any] | None = None) -> dict[str, Any]:
        if not asset_id.startswith("asset_") or uuid.UUID(hex=asset_id[6:]).hex != asset_id[6:]:
            raise ValueError("invalid shared asset id")
        image_hash = file_digest(image)
        voice_hash = file_digest(voice) if voice else ""
        content = json.dumps({"definition": definition, "image": image_hash,
                              "voice": voice_hash, "language": language},
                             ensure_ascii=False, sort_keys=True)
        fingerprint = hashlib.sha256(content.encode()).hexdigest()
        if previous and previous["fingerprint"] == fingerprint:
            return previous
        directory = self.directory(series_id) / "assets" / asset_id / f"v{revision}-{fingerprint[:12]}"
        directory.mkdir(parents=True, exist_ok=True)
        # Snapshot bytes, never hard-link writable episode files into the library.
        def copy(source: Path, name: str) -> str:
            destination = directory / (name + source.suffix.lower())
            if not destination.exists():
                temporary = destination.with_name(destination.name + ".pending-" + uuid.uuid4().hex)
                shutil.copyfile(source, temporary)
                os.replace(temporary, destination)
            return str(destination.relative_to(self.workspace))
        return {"revision": revision, "fingerprint": fingerprint,
                "definition": definition, "image": copy(image, "image"),
                "image_sha256": image_hash, "voice": copy(voice, "voice") if voice else "",
                "voice_sha256": voice_hash, "voice_language": language,
                "source_run_id": run_id, "created_at": time.time()}


def episode_metadata(run_dir: Path) -> dict[str, Any]:
    path = run_dir / EPISODE_PATH
    return read_json(path) if path.is_file() else {}


def compact_catalog(series: dict[str, Any]) -> list[dict[str, Any]]:
    """Only reusable identity/state descriptions; no media bytes or old scripts."""
    rows = []
    for asset in series["assets"]:
        revision = asset["versions"][-1]
        definition = revision["definition"]
        rows.append({"asset_id": asset["asset_id"], "kind": asset["kind"],
                     "name": asset["name"], "revision": revision["revision"],
                     "explicit_version": bool(revision.get("explicit_version")),
                     "has_voice": bool(revision.get("voice")),
                     "identity": {key: definition[key] for key in (
                         "appearance", "description", "age", "gender", "gender_presentation",
                         "costume", "location", "layout", "time_of_day", "voice_profile",
                     ) if key in definition}
                     | {"visual_spec": {key: value for key, value in (definition.get("visual_spec") or {}).items()
                                         if key in {"appearance", "wardrobe", "features", "gender", "age_en",
                                                    "voice_gender", "space_layout", "atmosphere", "reference_state"}}}})
    return rows
