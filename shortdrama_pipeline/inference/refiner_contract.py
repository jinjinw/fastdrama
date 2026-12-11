from __future__ import annotations

import json
import glob
import shutil
import subprocess
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def ltx_refiner_enabled(config: dict[str, Any]) -> bool:
    refiner = config.get("ltx_refiner")
    return bool(
        isinstance(refiner, dict)
        and refiner.get("enabled", False)
        and str(refiner.get("integration_status") or "") == "frontend_enabled"
    )


def ltx_refiner_applies_to_intro(config: dict[str, Any]) -> bool:
    if not ltx_refiner_enabled(config):
        return False
    return bool(config["ltx_refiner"].get("apply_to_intro", True))


def stage1_master_path(run_dir: Path, source_path: Path) -> Path:
    return run_dir / "clips_stage1" / source_path.name


def preserve_clean_stage1_master(
    run_dir: Path,
    source_path: Path,
    *,
    kind: str,
    force: bool = True,
) -> Path:
    """Snapshot an unburned Stage-1 clip before any display post-processing."""
    source_path = source_path.resolve()
    if not source_path.is_file() or source_path.stat().st_size <= 0:
        raise FileNotFoundError(f"missing clean Stage-1 source: {source_path}")
    target = stage1_master_path(run_dir, source_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if force or not target.exists():
        shutil.copy2(source_path, target)

    prompt_source = source_path.with_suffix(source_path.suffix + ".prompt.txt")
    prompt_target = target.with_suffix(target.suffix + ".prompt.txt")
    if prompt_source.is_file() and (force or not prompt_target.exists()):
        shutil.copy2(prompt_source, prompt_target)

    marker = target.with_suffix(target.suffix + ".stage.json")
    marker.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "kind": kind,
                "source_path": str(source_path),
                "stage": "i2v_stage1_master",
                "subtitle_burned": False,
                "pre_refiner_text_pixels": False,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return target


def require_clean_stage1_master(run_dir: Path, source_path: Path) -> Path:
    master = stage1_master_path(run_dir, source_path)
    marker = master.with_suffix(master.suffix + ".stage.json")
    if not master.is_file() or not marker.is_file():
        raise RuntimeError(
            f"clean Stage-1 master contract missing for {source_path.name}; "
            "regenerate Stage 1 before LTX refinement"
        )
    payload = json.loads(marker.read_text(encoding="utf-8"))
    if (
        payload.get("stage") != "i2v_stage1_master"
        or payload.get("subtitle_burned") is not False
        or payload.get("pre_refiner_text_pixels") is not False
    ):
        raise RuntimeError(f"invalid clean Stage-1 marker: {marker}")
    return master


def run_ltx_refiner(
    run_dir: Path,
    config: dict[str, Any],
    *,
    force: bool = False,
    sources: list[Path] | None = None,
    kind: str = "shot",
) -> None:
    if not ltx_refiner_enabled(config):
        return
    raise RuntimeError(
        "ltx_refiner is not included in this distribution; disable it in the config"
    )


def _normalize_stage1_master_for_refiner(
    run_dir: Path,
    source_path: Path,
    config: dict[str, Any],
) -> Path:
    """Enforce the downstream refiner's clean video input contract."""
    master = require_clean_stage1_master(run_dir, source_path)
    refiner = config["ltx_refiner"]
    width = int(refiner.get("input_width") or 0)
    height = int(refiner.get("input_height") or 0)
    if width <= 0 or height <= 0:
        return master

    media_config = next(
        (
            config[key]
            for key in ("joiner", "intro", "i2v", "final")
            if isinstance(config.get(key), dict)
            and (config[key].get("ffmpeg_binary") or config[key].get("ffmpeg_path"))
        ),
        config,
    )
    configured_ffmpeg = str(
        media_config.get("ffmpeg_binary")
        or media_config.get("ffmpeg_path")
        or ""
    ).strip()
    configured_ffprobe = (
        str(Path(configured_ffmpeg).with_name("ffprobe"))
        if configured_ffmpeg
        else ""
    )
    ffprobe = (
        configured_ffprobe
        if configured_ffprobe and Path(configured_ffprobe).is_file()
        else shutil.which("ffprobe")
    )
    if not ffprobe:
        raise RuntimeError("ffprobe is required to validate the LTX input contract")
    probe = subprocess.run(
        [
            ffprobe,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "json",
            str(master),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(probe.stdout).get("streams") or []
    actual = (
        int(streams[0].get("width") or 0),
        int(streams[0].get("height") or 0),
    ) if streams else (0, 0)
    if actual == (width, height):
        return master

    # Import lazily to keep the lightweight contract module independent during
    # provider initialization.
    from shortdrama_pipeline.providers.local import (
        _ffmpeg_env,
        _ffmpeg_executable,
        _run_command,
        _srun_config,
    )

    ffmpeg = _ffmpeg_executable(media_config)
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to normalize the LTX input contract")
    temporary = master.with_name(f".{master.stem}.ltx-input{master.suffix}")
    temporary.unlink(missing_ok=True)
    _run_command(
        [
            ffmpeg,
            "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(master),
            "-map", "0:v:0", "-map", "0:a?",
            "-vf",
            (
                f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop={width}:{height},setsar=1"
            ),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-c:a", "copy", "-movflags", "+faststart",
            str(temporary),
        ],
        env=_ffmpeg_env(),
        srun=_srun_config(media_config),
        job_name="shortdrama_ltx_input",
    )
    temporary.replace(master)
    marker = master.with_suffix(master.suffix + ".stage.json")
    payload = json.loads(marker.read_text(encoding="utf-8"))
    payload.update(
        {
            "refiner_input_width": width,
            "refiner_input_height": height,
            "normalized_from": {"width": actual[0], "height": actual[1]},
        }
    )
    marker.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return master


def _release_idle_stage1_workers(config: dict[str, Any]) -> None:
    """Hand GPU nodes from a completed H3 stage to its downstream refiner."""
    i2v = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
    raw_dirs = i2v.get("service_dirs") or []
    if isinstance(raw_dirs, str):
        raw_dirs = [raw_dirs]
    worker_dirs = [Path(str(value)).expanduser().resolve() for value in raw_dirs]
    raw_globs = i2v.get("service_dir_globs") or []
    if isinstance(raw_globs, str):
        raw_globs = [raw_globs]
    for pattern in raw_globs:
        worker_dirs.extend(Path(value).resolve() for value in glob.glob(str(pattern)))
    worker_dirs = list(dict.fromkeys(worker_dirs))

    pending = [
        request
        for worker in worker_dirs
        for request in (worker / "requests").glob("*.json")
    ]
    if pending:
        raise RuntimeError(
            "cannot release H3 Stage-1 workers while requests remain queued: "
            + ", ".join(path.name for path in pending[:5])
        )

    job_ids: set[str] = set()
    for worker in worker_dirs:
        try:
            state = json.loads((worker / "worker.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError):
            continue
        job_id = str(state.get("slurm_job_id") or "").strip()
        if job_id:
            job_ids.add(job_id)
    if job_ids:
        subprocess.run(["scancel", *sorted(job_ids)], check=True)
