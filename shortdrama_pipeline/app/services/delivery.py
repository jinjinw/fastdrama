"""Acknowledge a finished video without hydrating the production catalog."""
from __future__ import annotations

import copy
from contextlib import suppress
from pathlib import Path
from typing import Any


def delivered_run_payload(run_id: str, run_dir: Path, root: Path,
                          final_video: dict[str, Any]) -> dict[str, Any]:
    """Use already-published facts; full details remain available via GET run."""
    video = copy.deepcopy(final_video)
    if video.get("path"):
        with suppress(OSError):
            info = (root / Path(video["path"])).stat()
            video["media_revision"] = f"{info.st_ino}-{info.st_mtime_ns}"
    return {
        "run_id": run_id,
        "run_dir": str(run_dir.relative_to(root)),
        "exists": True,
        "partial": True,
        "plan_ready": True,
        "final_video": video,
        "final_versions": {"selected_version_id": "latest", "latest": video},
    }
