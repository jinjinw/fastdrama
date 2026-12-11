"""Resolve run paths, describe media, and locate plan assets."""
from __future__ import annotations

import base64
import contextlib
import os
from pathlib import Path
from typing import Any
from shortdrama_pipeline.core.io_utils import media_modified_at
from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.core.run_artifacts import media_file_stem, shot_media_stem


def current_shot_media(records: list[dict[str, Any]], shots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep storyboard and clip records matching a shot's current position."""
    ids_by_stem = {
        shot_media_stem(shot["id"], index): shot["id"]
        for index, shot in enumerate(shots, 1)
        if isinstance(shot, dict) and isinstance(shot.get("id"), str) and shot["id"]
    }
    current = []
    for record in records:
        stem = media_file_stem(Path(str(record.get("path") or "")))
        if stem in ids_by_stem:
            current.append({**record, "id": ids_by_stem[stem]})
    return current


class MediaCatalogService:
    def __init__(self, application: Any) -> None:
        self.application = application

    def _run_dir(self, run_id: str) -> Path:
        app = self.application
        return app.ROOT / "outputs" / app._clean_run_id(run_id)

    def _clean_run_id(self, run_id: str) -> str:
        cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in run_id.strip())
        cleaned = cleaned.strip("._-")
        if not cleaned:
            raise ValueError("run_id is required")
        return cleaned

    def _image_records(self, directory: Path, kind: str) -> list[dict[str, Any]]:
        app = self.application
        if not directory.exists():
            return []
        records = []
        for path in sorted(directory.glob("*")):
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".svg"}:
                continue
            records.append(app._media_record(path, kind))
        return records

    def _video_records(self, directory: Path, kind: str) -> list[dict[str, Any]]:
        app = self.application
        if not directory.exists():
            return []
        records = []
        for path in sorted(directory.glob("*")):
            if not app._is_video_file(path):
                continue
            records.append(app._media_record(path, kind))
        return records

    def _planning_state_from_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        plan = payload.get("plan") if isinstance(payload.get("plan"), dict) else {}
        shots = plan.get("shots") if isinstance(plan.get("shots"), list) else []
        lifecycle = payload.get("planning_lifecycle") if isinstance(payload.get("planning_lifecycle"), dict) else {}
        progress = payload.get("planning_progress") or {}
        if progress.get("status") == "draft":
            screenplay = next((step.get("result") or {} for step in progress["steps"]
                               if step.get("id") == "screenplay"), {})
            return {
                "target_shot_count": len(screenplay.get("shots") or []),
                "storyboard_shots_done": 0,
                "completed": [step["id"] for step in progress["steps"] if step.get("result")],
                "validated": False,
                "status": "draft",
                "message": str(lifecycle.get("message") or ""),
                "next": {},
            }
        if plan:
            phase = str(lifecycle.get("phase") or "ready").strip()
            ready = bool(lifecycle.get("ready_for_production", phase == "ready"))
            return {
                "target_shot_count": len(shots),
                "storyboard_shots_done": len(shots),
                "completed": ["canvas_draft"] if not ready else ["canvas_draft", "production_plan"],
                "validated": ready,
                "status": "complete" if ready else phase,
                "message": str(lifecycle.get("message") or ""),
                "next": {} if ready else {"tool": "wait_for_plan_enrichment", "args": {}, "reason": "production fields are still being enriched"},
            }
        return {
            "target_shot_count": 0,
            "storyboard_shots_done": 0,
            "completed": [],
            "validated": False,
            "status": "not_started",
            "next": {"tool": "create_plan", "args": {}, "reason": "missing complete plan.json"},
        }

    def _find_final_video(self, run_dir: Path) -> Path | None:
        app = self.application
        final_dir = run_dir / "final"
        if not final_dir.exists():
            return None
        videos = sorted(path for path in final_dir.glob("*") if path.is_file() and app._is_video_file(path))
        return videos[-1] if videos else None

    def _default_final_video_path(self, run_dir: Path) -> Path | None:
        app = self.application
        manifest_path = run_dir / "manifest.json"
        if manifest_path.exists():
            with contextlib.suppress(Exception):
                manifest = app.read_json(manifest_path)
                for key in ("final_video", "final_video_with_bgm", "final_video_without_bgm"):
                    record = manifest.get(key)
                    if not isinstance(record, dict):
                        continue
                    path_value = record.get("path")
                    if not path_value:
                        continue
                    path = Path(str(path_value))
                    if not path.is_absolute():
                        path = app.ROOT / path
                    if path.exists() and app._is_video_file(path):
                        return path
        final_dir = run_dir / "final"
        if not final_dir.exists():
            return None
        videos = sorted(path for path in final_dir.glob("*") if path.is_file() and app._is_video_file(path))
        with_bgm = [path for path in videos if "_bgm" in path.stem]
        if with_bgm:
            return with_bgm[-1]
        return videos[-1] if videos else None

    def _media_record(self, path: Path, kind: str | None = None) -> dict[str, Any]:
        # Keep the project-local logical path for a final-video spool symlink.
        # Resolving first would turn it into /tmp/... and make an otherwise safe,
        # explicitly whitelisted media URL impossible to express.
        app = self.application
        rel = app._logical_media_relative_path(path)
        info = path.stat()
        record = {
            "name": path.name,
            "path": str(rel),
            "url": "/media/" + str(rel).replace(os.sep, "/"),
            "size": info.st_size,
            "mtime": media_modified_at(path, info),
        }
        if kind:
            record["kind"] = kind
            record["id"] = app._asset_id_from_path(path, kind)
        prompt_path = path.with_suffix(path.suffix + ".prompt.txt")
        if prompt_path.exists() and prompt_path.stat().st_size < 200_000:
            record["prompt"] = prompt_path.read_text(encoding="utf-8")
            prompt_rel = app._logical_media_relative_path(prompt_path)
            record["prompt_url"] = "/media/" + str(prompt_rel).replace(os.sep, "/")
        preview_path = path.with_suffix(path.suffix + ".official_preview.prompt.txt")
        if preview_path.exists() and preview_path.stat().st_size < 200_000:
            record["prompt_preview"] = preview_path.read_text(encoding="utf-8")
            preview_rel = app._logical_media_relative_path(preview_path)
            record["prompt_preview_url"] = "/media/" + str(preview_rel).replace(os.sep, "/")
        director_path = path.with_suffix(path.suffix + ".director.prompt.txt")
        if director_path.exists() and director_path.stat().st_size < 200_000:
            record["director_prompt"] = director_path.read_text(encoding="utf-8")
            director_rel = app._logical_media_relative_path(director_path)
            record["director_prompt_url"] = "/media/" + str(director_rel).replace(os.sep, "/")
        pre_context_path = path.with_suffix(path.suffix + ".pre-context-ir.prompt.txt")
        if pre_context_path.exists() and pre_context_path.stat().st_size < 200_000:
            record["pre_context_ir_prompt"] = pre_context_path.read_text(encoding="utf-8")
            pre_context_rel = app._logical_media_relative_path(pre_context_path)
            record["pre_context_ir_prompt_url"] = "/media/" + str(pre_context_rel).replace(os.sep, "/")
        compiler_path = path.with_suffix(path.suffix + ".prompt-compiler.json")
        compiler_payload: dict[str, Any] = {}
        if compiler_path.exists() and compiler_path.stat().st_size < 200_000:
            with contextlib.suppress(Exception):
                loaded_compiler = app.read_json(compiler_path)
                if isinstance(loaded_compiler, dict):
                    compiler_payload = loaded_compiler
                    record["prompt_compiler"] = loaded_compiler
                    compiler_rel = app._logical_media_relative_path(compiler_path)
                    record["prompt_compiler_url"] = "/media/" + str(compiler_rel).replace(os.sep, "/")
        context_path = path.with_suffix(path.suffix + ".context-ir.json")
        local_compiler_is_current = bool(
            str(compiler_payload.get("mode") or "").lower() == "local"
            and compiler_path.exists()
            and (
                not context_path.exists()
                or compiler_path.stat().st_mtime >= context_path.stat().st_mtime
            )
        )
        if (
            context_path.exists()
            and context_path.stat().st_size < 500_000
            and not local_compiler_is_current
        ):
            with contextlib.suppress(Exception):
                context_payload = app.read_json(context_path)
                task = context_payload.get("task") if isinstance(context_payload.get("task"), dict) else {}
                record["context_ir"] = {
                    "status": str(task.get("status") or "cached"),
                    "task_id": str(context_payload.get("task_id") or task.get("id") or ""),
                    "usage": task.get("usage") if isinstance(task.get("usage"), dict) else {},
                    "input_signature": str(context_payload.get("input_signature") or ""),
                }
                context_rel = app._logical_media_relative_path(context_path)
                record["context_ir_url"] = "/media/" + str(context_rel).replace(os.sep, "/")
        if kind == "clip":
            for field, pattern in (
                ("dialogue_qa", f"{path.name}.dialogue-qa*.json"),
                ("voice_qa", f"{path.name}.voice-qa-*.json"),
            ):
                attempts = sorted(
                    path.parent.glob(pattern),
                    key=lambda candidate: (candidate.stat().st_mtime, candidate.name),
                )
                if not attempts:
                    continue
                latest = attempts[-1]
                if latest.stat().st_size >= 500_000:
                    continue
                with contextlib.suppress(Exception):
                    record[field] = app.read_json(latest)
                    record[f"{field}_attempts"] = sum(
                        item.name != f'{path.name}.dialogue-qa.json' for item in attempts)
                    rel = app._logical_media_relative_path(latest)
                    record[f"{field}_url"] = "/media/" + str(rel).replace(os.sep, "/")
        return record

    def _logical_media_relative_path(self, path: Path) -> Path:
        """Return the browser-visible project path without resolving spool links."""
        app = self.application
        logical_path = path if path.is_absolute() else app.ROOT / path
        return logical_path.absolute().relative_to(app.ROOT)

    def _asset_id_from_path(self, path: Path, kind: str) -> str:
        app = self.application
        if kind in {"storyboard", "clip"}:
            stem = app._asset_stem(path)
            parts = stem.split("_", 1)
            return parts[1] if len(parts) == 2 and parts[0].isdigit() else stem
        return app._asset_stem(path)

    def _asset_stem(self, path: Path) -> str:
        return media_file_stem(path)

    def _is_video_file(self, path: Path) -> bool:
        if path.suffix.lower() in {".mp4", ".mov", ".m4v", ".webm"}:
            return True
        return path.name.lower().endswith((".mock_video.json", ".mock_film.json"))

    def _asset_path(self, run_dir: Path, plan: StoryPlan, kind: str, asset_id: str, image_ext: str) -> Path:
        app = self.application
        if kind == "cover":
            if asset_id != "cover":
                raise ValueError("unknown cover asset")
            return run_dir / "cover" / f"cover{image_ext}"
        if kind == "subject":
            subject = app._find_by_id(plan.subjects, asset_id, "subject")
            return run_dir / "assets" / "subjects" / f"{subject.id}{image_ext}"
        if kind == "prop":
            prop = app._find_by_id(plan.props, asset_id, "prop")
            return run_dir / "assets" / "props" / f"{prop.id}{image_ext}"
        if kind == "scene":
            scene = app._find_by_id(plan.scenes, asset_id, "scene")
            return run_dir / "assets" / "scenes" / f"{scene.id}{image_ext}"
        if kind == "storyboard":
            shot, index = app._find_shot(plan, asset_id)
            return app._storyboard_path(run_dir, shot, index, image_ext)
        raise ValueError("kind must be subject, prop, scene, storyboard, or cover")

    def _storyboard_path(self, run_dir: Path, shot, index: int, image_ext: str) -> Path:
        return run_dir / "storyboard" / f"{shot_media_stem(shot.id, index)}{image_ext}"

    def _find_by_id(self, items: list[Any], item_id: str, kind: str) -> Any:
        for item in items:
            if item.id == item_id:
                return item
        raise KeyError(f"unknown {kind}: {item_id}")

    def _find_shot(self, plan: StoryPlan, shot_id: str):
        if shot_id.isdigit():
            index = int(shot_id)
            if 1 <= index <= len(plan.shots):
                return plan.shots[index - 1], index
        for index, shot in enumerate(plan.shots, start=1):
            if shot.id == shot_id:
                return shot, index
        raise KeyError(f"unknown shot: {shot_id}")

    def _append_instruction(self, prompt: str, instruction: str) -> str:
        if not instruction:
            return prompt
        return "\n".join([prompt, f"用户修改要求：{instruction}"])

    def _decode_data_url(self, data_url: str) -> bytes:
        if "," in data_url and data_url.startswith("data:"):
            _, encoded = data_url.split(",", 1)
        else:
            encoded = data_url
        return base64.b64decode(encoded)

    def _image_extension(self, config: dict[str, Any]) -> str:
        app = self.application
        return app._extension(config.get("image", {}).get("extension", ".png"), ".png")

    def _audio_extension(self, config: dict[str, Any]) -> str:
        app = self.application
        return app._extension(config.get("tts", {}).get("extension", ".mp3"), ".mp3")

    def _video_extension(self, config: dict[str, Any]) -> str:
        app = self.application
        return app._extension(config.get("i2v", {}).get("extension", ".mp4"), ".mp4")
