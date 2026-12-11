"""Regenerate intro beats and manage their selected versions."""
from __future__ import annotations

import contextlib
import shutil
import time
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.core.run_artifacts import IMAGE_EXTENSIONS
from shortdrama_pipeline.core.workflow_errors import UserInputError


def intro_keyframe_files(paths: Iterable[Path]) -> list[Path]:
    return sorted(path for path in paths if path.suffix.lower() in IMAGE_EXTENSIONS
                  and path.is_file() and path.stat().st_size > 0)


class IntroService:
    def __init__(self, application: Any) -> None:
        self.application = application

    def _regenerate_intro_beat(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        run_dir = app._run_dir(run_id)
        plan = app._intro_regeneration_plan(run_dir)
        plan.validate()
        beat_id = str(body.get("beat_id") or "").strip()
        target = str(body.get("target") or "keyframe").strip().lower()
        index, safe_id = app._intro_beat_identity(plan, beat_id)
        requested_version = str(body.get("version_id") or "").strip()
        keyframe_path = (
            self._require_intro_beat_keyframe(run_dir, index, safe_id, requested_version)
            if target == "video" else None
        )
        config = app._config_from_body(body)
        job_id = app._attach_job_cancel_check(config, body)
        image_ext = str(config.get("image", {}).get("extension") or ".png")
        if not image_ext.startswith("."):
            image_ext = f".{image_ext}"
        video_ext = str(config.get("i2v", {}).get("extension") or ".mp4")
        if not video_ext.startswith("."):
            video_ext = f".{video_ext}"
        version_id = app._safe_filename(requested_version) if requested_version else f"v{int(time.time())}_{uuid.uuid4().hex[:6]}"
        version_dir = app.ensure_dir(run_dir / "intro" / "variants" / safe_id / version_id)

        if target == "keyframe":
            pipeline = app.ShortDramaPipeline(config)
            result = app.regenerate_intro_beat_keyframe(
                run_dir,
                plan,
                config=config,
                image_provider=pipeline.providers.image,
                beat_id=beat_id,
                output_path=version_dir / f"keyframe{image_ext}",
            )
            app._append_job_event(
                job_id,
                "item_complete",
                f"完成片头首帧：{beat_id}",
                stage="intro",
                metadata={"beat_id": beat_id, "path": str(result.path)},
            )
        else:
            pipeline = app.ShortDramaPipeline(config)
            result = app.regenerate_intro_beat_video(
                run_dir,
                plan,
                config=config,
                i2v_provider=pipeline.providers.i2v,
                beat_id=beat_id,
                output_path=version_dir / f"video{video_ext}",
                keyframe_path=keyframe_path,
            )
            app._append_job_event(
                job_id,
                "item_complete",
                f"完成片头候选片段：{beat_id}",
                stage="intro",
                metadata={"beat_id": beat_id, "path": str(result.path), "version_id": version_id},
            )
        app.write_json(
            version_dir / "metadata.json",
            {
                "version_id": version_id,
                "beat_id": beat_id,
                "target": target,
                "created_at": time.time(),
            },
        )
        return {"asset": result.to_dict(), "version_id": version_id, "run": app._run_payload(run_id)}

    def _update_intro_beat_version(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        run_dir = app._run_dir(app._clean_run_id(run_id))
        plan = app._intro_regeneration_plan(run_dir)
        beat_id = str(body.get("beat_id") or "").strip()
        raw_version_id = str(body.get("version_id") or "").strip()
        if not raw_version_id:
            raise ValueError("version_id is required")
        version_id = app._safe_filename(raw_version_id)
        action = str(body.get("action") or "").strip().lower()
        if action not in {"accept", "delete"}:
            raise ValueError("version_id and action=accept|delete are required")
        index, safe_id = app._intro_beat_identity(plan, beat_id)
        version_dir = run_dir / "intro" / "variants" / safe_id / version_id
        if not version_dir.is_dir():
            raise FileNotFoundError(f"missing intro beat version: {version_id}")
        if action == "delete":
            current_path = version_dir.parent / "current_version.json"
            if current_path.is_file():
                with contextlib.suppress(Exception):
                    current = app.read_json(current_path)
                    if str(current.get("version_id") or "") == version_id:
                        current_path.unlink(missing_ok=True)
            shutil.rmtree(version_dir)
            return {"deleted": version_id, "run": app._run_payload(run_id)}

        keyframes = intro_keyframe_files(version_dir.glob("keyframe.*"))
        videos = sorted(version_dir.glob("video.*"))
        raw_videos = sorted(version_dir.glob("video_raw.*"))
        if not keyframes and not videos:
            raise FileNotFoundError(f"intro beat version has no media: {version_id}")
        if app._active_project_jobs(run_id):
            raise UserInputError("本项目正在生成，请等任务结束后再采用片头候选。", status=409)
        config = app._config_from_body(app._bind_run_config(run_dir, body))
        app._invalidate_intro_beat_outputs(run_dir, index, safe_id, remove_keyframe=bool(keyframes))
        if keyframes:
            destination = app.ensure_dir(run_dir / "intro" / "keyframes") / f"{index:02d}_{safe_id}{keyframes[0].suffix}"
            shutil.copy2(keyframes[0], destination)
        if videos:
            destination = app.ensure_dir(run_dir / "intro" / "beats") / f"{index:02d}_{safe_id}{videos[0].suffix}"
            shutil.copy2(videos[0], destination)
            if raw_videos:
                raw_destination = destination.with_name(f"{destination.stem}_raw{raw_videos[0].suffix}")
                shutil.copy2(raw_videos[0], raw_destination)
        app.sync_run_artifacts(run_dir, config)
        app.write_json(
            version_dir.parent / "current_version.json",
            {"version_id": version_id, "beat_id": beat_id, "accepted_at": time.time()},
        )
        return {"accepted": version_id, "requires_final_rebuild": True, "run": app._run_payload(run_id)}

    def _intro_regeneration_plan(self, run_dir: Path) -> StoryPlan:
        """Load enriched intro beats when production preparation created them."""
        app = self.application
        cache_path = run_dir / "artifacts" / "production_plan.json"
        if cache_path.is_file():
            with contextlib.suppress(OSError, TypeError, ValueError):
                cached = app.read_json(cache_path)
                payload = cached.get("plan") if isinstance(cached, dict) else None
                if isinstance(payload, dict):
                    plan = app.StoryPlan.from_dict(payload)
                    plan.validate()
                    return plan
        plan = app.StoryPlan.from_dict(app.read_json(run_dir / "plan.json"))
        plan.validate()
        return plan

    def _intro_beat_identity(self, plan: StoryPlan, beat_id: str) -> tuple[int, str]:
        app = self.application
        for index, beat in enumerate(plan.intro.beats, start=1):
            if str(beat.id or "").strip() == beat_id:
                return index, app._safe_filename(beat.id or f"beat_{index:02d}")
        raise ValueError(f"unknown intro beat: {beat_id}")

    def _require_intro_beat_keyframe(
        self, run_dir: Path, index: int, safe_id: str, version_id: str = "",
    ) -> Path:
        app = self.application
        intro = run_dir / "intro"
        if version_id:
            directory = intro / "variants" / safe_id / app._safe_filename(version_id)
            candidates = intro_keyframe_files(directory.glob("keyframe.*"))
        else:
            directory = intro / "keyframes"
            candidates = intro_keyframe_files(directory.glob(f"{index:02d}_{safe_id}.*"))
            if not candidates:
                # Earlier deletions or edits may have moved this beat within
                # the sequence. Its accepted image still belongs to its ID.
                candidates = intro_keyframe_files(
                    path for path in directory.glob(f"*_{safe_id}.*")
                    if path.stem.split("_", 1)[0].isdigit()
                    and path.stem.partition("_")[2] == safe_id
                )
        if candidates:
            return candidates[0]
        if version_id:
            raise UserInputError("所选片头候选缺少首帧，请先生成该候选的首帧。", status=409)
        raise UserInputError("该片头节拍缺少当前首帧，请先生成首帧，再从候选生成片段。", status=409)

    def _invalidate_intro_beat_outputs(self,
        run_dir: Path,
        index: int,
        safe_id: str,
        *,
        remove_keyframe: bool,
    ) -> None:
        prefix = f"{index:02d}_{safe_id}"
        if remove_keyframe:
            for path in (run_dir / "intro" / "keyframes").glob(f"{prefix}.*"):
                if path.is_file():
                    path.unlink(missing_ok=True)
        for path in (run_dir / "intro" / "beats").glob(f"{prefix}*"):
            if path.is_file():
                path.unlink(missing_ok=True)
        for path in (run_dir / "intro").glob("000_intro*"):
            if path.is_file():
                path.unlink(missing_ok=True)
