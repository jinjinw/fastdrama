"""Series library, episode creation, semantic reuse binding, and pinned inputs."""
from __future__ import annotations

import copy
from dataclasses import asdict
import fcntl
import json
from pathlib import Path
import shutil
import time
from typing import Any
import uuid

from shortdrama_pipeline.core.series import (
    EPISODE_PATH, KINDS, SeriesStore, atomic_json, compact_catalog, episode_metadata,
)


class SeriesService:
    def __init__(self, application: Any):
        self.application = application

    @property
    def store(self) -> SeriesStore:
        return SeriesStore(self.application.ROOT)

    def _list_series(self) -> list[dict[str, Any]]:
        return [{key: value[key] for key in ("series_id", "title", "premise", "updated_at")}
                | {"episode_count": len(value["episodes"]), "asset_count": len(value["assets"]),
                   "episodes": [{key: row[key] for key in ("run_id", "number", "title")}
                                for row in value["episodes"]]}
                for value in self.store.list()]

    def _series_payload(self, series_id: str) -> dict[str, Any]:
        app = self.application
        value = self.store.load(series_id)
        uses: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for episode in value["episodes"]:
            run_dir = app._run_dir(episode["run_id"])
            plan_path = run_dir / "plan.json"
            plan = app.read_json(plan_path) if plan_path.is_file() else {}
            episode.update(title=plan.get("title") or episode["title"],
                           has_plan=bool(plan), has_video=bool(app._default_final_video_path(run_dir)))
            for binding in episode_metadata(run_dir).get("bindings", []):
                key = (binding["asset_id"], binding["revision"])
                uses.setdefault(key, []).append({
                    "number": episode["number"],
                    "image": binding.get("reuse_image", True),
                    "voice": bool(binding.get("voice")),
                })
        for asset in value["assets"]:
            revision = asset["versions"][-1]
            asset["image"] = app._media_record(self.store.resolve_file(revision["image"]))
            asset["voice"] = (app._media_record(self.store.resolve_file(revision["voice"]))
                              if revision.get("voice") else None)
            asset["revision"] = revision["revision"]
            asset["version_use"] = [
                {"revision": row["revision"], "episodes": uses.get((asset["asset_id"], row["revision"]), [])}
                for row in asset["versions"]
            ]
        return {"series": value}

    def _create_series(self, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        source = str(body.get("source_run_id") or "")
        if not source:
            value = self.store.create(str(body.get("title") or ""), str(body.get("premise") or ""),
                                      request_id=str(body.get("client_request_id") or ""))
            return self._series_payload(value["series_id"])
        source = app._clean_run_id(source)
        source_dir = app._run_dir(source)
        if not (source_dir / "plan.json").is_file():
            raise ValueError("请先选择已有策划的项目，再加入剧集")
        if app._active_project_jobs(source):
            raise ValueError("请等待当前项目的生成任务结束，再将素材登记到剧集")
        # Registration is idempotent across tool retries and concurrent requests.
        lock_path = source_dir / "artifacts" / ".series-registration.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            meta = episode_metadata(source_dir)
            if meta:
                series_id = meta["series_id"]
            else:
                plan = app.read_json(source_dir / "plan.json")
                title = app._project_metadata(source_dir).get("display_name") or plan.get("title", "第 1 集")
                value = self.store.create(str(body.get("title") or title),
                                          str(body.get("premise") or plan.get("summary") or ""))
                series_id = value["series_id"]
                self._attach_series_episode(series_id, source, title=title, brief="")
            # Also completes publication if an earlier registration was interrupted.
            self._publish_series_assets(series_id, {"run_id": source})
            return self._series_payload(series_id)

    def _attach_series_episode(self, series_id: str, run_id: str, *, title: str,
                               brief: str, request_id: str = "",
                               asset_versions: dict[str, int] | None = None) -> str:
        app = self.application
        run_dir = app._run_dir(run_id)
        with self.store.edit(series_id) as series:
            if request_id:
                existing = next((row for row in series["episodes"] if row.get("client_request_id") == request_id), None)
                if existing is not None:
                    return existing["run_id"]
            if episode_metadata(run_dir):
                raise ValueError("项目已有剧集归属")
            number = len(series["episodes"]) + 1
            previous = series["episodes"][-1]["run_id"] if series["episodes"] else ""
            # Pin the available library at episode creation, not at generation time.
            requested = dict(asset_versions or {})
            catalog = []
            for asset in series["assets"]:
                asset_id = asset["asset_id"]
                explicit = asset_id in requested
                revision = requested.pop(asset_id, asset["versions"][-1]["revision"])
                version = next((row for row in asset["versions"] if row["revision"] == revision), None)
                if version is None:
                    raise ValueError(f"没有 {asset['name']} 的 v{revision}，请选择已有版本")
                catalog.append({
                    "asset_id": asset_id, "kind": asset["kind"], "name": asset["name"],
                    **copy.deepcopy(version), "explicit_version": explicit,
                })
            if requested:
                raise ValueError("本剧集找不到所选的共享素材")
            meta = {"series_id": series_id, "series_title": series["title"],
                    "episode_number": number, "previous_run_id": previous,
                    "catalog": catalog, "bindings": [], "brief": brief,
                    "binding_status": "pending" if catalog else "not_required",
                    "created_at": time.time()}
            run_dir.mkdir(parents=True, exist_ok=True)
            atomic_json(run_dir / EPISODE_PATH, meta)
            project = app._project_metadata(run_dir)
            project.update(series_id=series_id, series_title=series["title"], episode_number=number)
            if title:
                project["display_name"] = title
            atomic_json(run_dir / "project.json", project)
            episode = {"run_id": run_id, "number": number, "title": title or f"第 {number} 集",
                       "brief": brief, "summary": "", "created_at": time.time()}
            if request_id:
                episode["client_request_id"] = request_id
            series["episodes"].append(episode)
        return run_id

    def _create_series_episode(self, series_id: str, body: dict[str, Any], *, include_series: bool = True) -> dict[str, Any]:
        app = self.application
        title = str(body.get("title") or "").strip()
        brief = str(body.get("brief") or "").strip()
        if len(title) > 200 or len(brief) > 4000:
            raise ValueError("请缩短分集名称或本集需求")
        request_id = str(body.get("client_request_id") or "")
        if request_id:
            request_id = uuid.UUID(request_id).hex
        selections = body.get("asset_versions")
        if selections is None:
            selections = []
        if not isinstance(selections, list):
            raise ValueError("共享素材版本必须逐项指定")
        asset_versions: dict[str, int] = {}
        for selection in selections:
            if not isinstance(selection, dict):
                raise ValueError("共享素材版本格式无效")
            asset_id = selection.get("asset_id")
            revision = selection.get("revision")
            if (not isinstance(asset_id, str) or not asset_id or asset_id in asset_versions
                    or type(revision) is not int or revision < 1):
                raise ValueError("每项共享素材只能指定一个有效版本")
            asset_versions[asset_id] = revision
        run_id = self._attach_series_episode(
            series_id, app.make_run_id("episode_" + uuid.uuid4().hex[:8]),
            title=title, brief=brief, request_id=request_id, asset_versions=asset_versions,
        )
        return {"run_id": run_id, **(self._series_payload(series_id) if include_series else {})}

    def _publish_series_assets(self, series_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        run_id = app._clean_run_id(str(body.get("run_id") or ""))
        run_dir = app._run_dir(run_id)
        meta = episode_metadata(run_dir)
        if meta.get("series_id") != series_id:
            raise ValueError("这个项目不属于所选剧集")
        if meta.get("binding_status") == "pending":
            raise ValueError("请先完成本集的剧集素材匹配，再发布共享素材")
        plan = app.StoryPlan.from_dict(app.read_json(run_dir / "plan.json"))
        voices = app._character_voice_reference_records(run_dir)
        voice_by_id = {}
        for record in voices:
            subject_id = record.get("subject_id")
            path = (app.ROOT / record["path"]).resolve()
            if not path.is_relative_to(app.ROOT.resolve()):
                raise ValueError("voice reference is outside workspace")
            if subject_id and path.is_file():
                previous = voice_by_id.get(subject_id)
                if previous is None or path.stat().st_mtime > previous.stat().st_mtime:
                    voice_by_id[subject_id] = path
        bindings = {(row["kind"], row["local_id"]): row for row in meta["bindings"]}
        update_existing = bool(body.get("update_existing", False))
        with self.store.edit(series_id) as series:
            for kind, plural in KINDS.items():
                for item in getattr(plan, plural):
                    if Path(item.id).name != item.id or item.id in {".", ".."}:
                        raise ValueError("invalid asset id")
                    image_dir = run_dir / "assets" / plural
                    candidates = [path for path in image_dir.iterdir()
                                  if path.stem == item.id and path.is_file()
                                  and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".svg"}] if image_dir.is_dir() else []
                    if not candidates:
                        continue
                    image = candidates[0].resolve()
                    if not image.is_relative_to(app.ROOT.resolve()):
                        raise ValueError("asset file is outside workspace")
                    existing = bindings.get((kind, item.id))
                    asset = next((row for row in series["assets"]
                                  if existing and row["asset_id"] == existing.get("asset_id")), None)
                    if asset is not None and not update_existing:
                        continue
                    asset_id = asset["asset_id"] if asset else "asset_" + uuid.uuid4().hex
                    revision = self.store.snapshot(series_id, asset_id,
                        len(asset["versions"]) + 1 if asset else 1,
                        definition=asdict(item), image=image, voice=voice_by_id.get(item.id) if kind == "subject" else None,
                        language=plan.voiceover_language, run_id=run_id,
                        previous=asset["versions"][-1] if asset else None)
                    if asset and revision["fingerprint"] == asset["versions"][-1]["fingerprint"]:
                        revision = asset["versions"][-1]
                    elif asset:
                        asset["versions"].append(revision)
                    else:
                        asset = {"asset_id": asset_id, "kind": kind, "name": item.name, "versions": [revision]}
                        series["assets"].append(asset)
                    bindings[(kind, item.id)] = {"kind": kind, "local_id": item.id,
                                                "asset_id": asset_id, "name": item.name, **copy.deepcopy(revision)}
            for episode in series["episodes"]:
                if episode["run_id"] == run_id:
                    episode["title"] = plan.title
                    episode["summary"] = str(body.get("summary") or plan.summary)
            if "art_style" not in series:
                series["art_style"] = asdict(plan.art_style)
            meta["bindings"] = list(bindings.values())
            atomic_json(run_dir / EPISODE_PATH, meta)
        return self._series_payload(series_id)

    def _series_context(self, run_id: str) -> dict[str, Any]:
        meta = episode_metadata(self.application._run_dir(run_id))
        if not meta:
            return {}
        series = self.store.load(meta["series_id"])
        previous = next((row for row in series["episodes"] if row["run_id"] == meta["previous_run_id"]), {})
        previous_summary = previous.get("summary", "")
        if not previous_summary and meta["previous_run_id"]:
            previous_plan = self.application._run_dir(meta["previous_run_id"]) / "plan.json"
            if previous_plan.is_file():
                previous_summary = self.application.read_json(previous_plan).get("summary", "")
        # Never pass the entire episode history into a model call.
        return {"title": series["title"], "premise": series["premise"],
                "episode_number": meta["episode_number"], "previous_summary": previous_summary,
                "episode_brief": meta["brief"], "art_style": series.get("art_style", {}),
                "assets": compact_catalog({"assets": [
                    {"asset_id": row["asset_id"], "kind": row["kind"], "name": row["name"], "versions": [row]}
                    for row in meta["catalog"]]})}

    def _bind_series_plan(self, run_id: str, pipeline: Any, config: dict[str, Any]) -> None:
        app = self.application
        run_dir = app._run_dir(run_id)
        meta = episode_metadata(run_dir)
        if not meta or not meta["catalog"]:
            return
        plan = app.StoryPlan.from_dict(app.read_json(run_dir / "plan.json"))
        local = [{"kind": kind, **{key: value for key, value in asdict(item).items()
                                  if key in {"id", "name", "description", "visual_spec", "location", "time_of_day"}}}
                 for kind, plural in KINDS.items()
                 for item in getattr(plan, plural)]
        expected = {(row["kind"], row["id"]) for row in local}
        catalog = {row["asset_id"]: row for row in meta["catalog"]}
        def validate(result):
            rows = result.get("bindings", [])
            seen = set()
            for row in rows:
                key = (row["kind"], row["local_id"])
                if key not in expected or key in seen:
                    raise ValueError("bindings must cover each local asset exactly once")
                seen.add(key)
                shared = row["asset_id"]
                if shared is not None and (shared not in catalog or catalog[shared]["kind"] != row["kind"]):
                    raise ValueError("binding has an unknown or incompatible shared asset")
                if shared and row.get("reuse_image", True) is False:
                    if row["kind"] != "subject" or not catalog[shared].get("voice"):
                        raise ValueError("仅沿用音色需要绑定有音色的角色素材")
            if seen != expected:
                raise ValueError("some local assets are missing from bindings")
        item_schema = {"type": "object", "additionalProperties": False,
            "properties": {"kind": {"type": "string", "enum": list(KINDS)},
                "local_id": {"type": "string", "enum": [row["id"] for row in local]},
                "asset_id": {"type": ["string", "null"], "enum": [None, *catalog]},
                "reuse_image": {"type": "boolean"}},
            "required": ["kind", "local_id", "asset_id", "reuse_image"]}
        from shortdrama_pipeline.planning.context import planner_options_from_config
        result = pipeline.providers.planner._request_atomic_screenplay_stage(
            stage="series_asset_binding", system_prompt="你是剧集资产管理员。只匹配可直接复用的既有素材，不改剧本。输出JSON。",
            user_prompt=("为本集每个实体选择同一身份的已有 asset_id。外观不变时复用图片。"
                         "同一角色换装、仍需同一音色时选择原角色，reuse_image=false。"
                         "新身份或不能沿用任何素材时 asset_id=null。用户选定的版本已在 catalog 中。\n"
                         + json.dumps({"global": self._series_context(run_id), "local": local}, ensure_ascii=False, separators=(",", ":"))),
            schema={"type": "object", "additionalProperties": False,
                    "properties": {"bindings": {"type": "array", "items": item_schema}}, "required": ["bindings"]},
            options=planner_options_from_config(config, run_dir=str(run_dir), append_usage=True),
            max_tokens=max(1200, len(local) * 100), validate_result=validate)
        selected = []
        for row in result["bindings"]:
            if row["asset_id"] is None:
                continue
            shared = catalog[row["asset_id"]]
            target = next(item for item in getattr(plan, KINDS[row["kind"]]) if item.id == row["local_id"])
            # Keep local IDs, references, and authored actions. Reuse only asset definitions.
            definition = asdict(target)
            reuse_image = row.get("reuse_image", True)
            reusable_fields = ("name", "description", "voice_profile", "location", "time_of_day", "image_prompt", "prompt")
            for key in reusable_fields if reuse_image else ("voice_profile",):
                if key in shared["definition"]:
                    definition[key] = copy.deepcopy(shared["definition"][key])
            # Dependency IDs and episode-specific blocking must stay local.
            if reuse_image:
                visual = copy.deepcopy(shared["definition"].get("visual_spec") or {})
                for key in ("referenced_prop_ids", "independent_prop_ids", "fixed_prop_identity_anchors", "character_blocking"):
                    visual.pop(key, None)
                    if key in (definition.get("visual_spec") or {}):
                        visual[key] = definition["visual_spec"][key]
                definition["visual_spec"] = visual
            else:
                identity_reference = str(self.store.resolve_file(shared["image"]))
                definition["reference_images"] = list(dict.fromkeys([*target.reference_images, identity_reference]))
            restored = type(target).from_dict(definition)
            items = getattr(plan, KINDS[row["kind"]])
            items[items.index(target)] = restored
            selected.append({**copy.deepcopy(shared), "local_id": row["local_id"], "reuse_image": reuse_image})
        plan.validate()
        style = self.store.load(meta["series_id"]).get("art_style")
        if style:
            ratio = plan.art_style.aspect_ratio
            plan.art_style = type(plan.art_style).from_dict(style)
            plan.art_style.aspect_ratio = ratio
        atomic_json(run_dir / "plan.json", plan.to_core_dict())
        app.write_text(run_dir / "plan.md", plan.to_markdown())
        meta["bindings"] = selected
        atomic_json(run_dir / EPISODE_PATH, meta)
        self._materialize_series_assets(run_id, config)
        meta["binding_status"] = "complete"
        atomic_json(run_dir / EPISODE_PATH, meta)

    def _materialize_series_assets(self, run_id: str, config: dict[str, Any], *, images: bool = True) -> None:
        app = self.application
        run_dir = app._run_dir(run_id)
        meta = episode_metadata(run_dir)
        for row in meta.get("bindings", []):
            local_id = row["local_id"]
            if Path(local_id).name != local_id or local_id in {".", ".."}:
                raise ValueError("invalid local asset id")
            if images and row.get("reuse_image", True):
                image = self.store.resolve_file(row["image"])
                destination = run_dir / "assets" / KINDS[row["kind"]] / (local_id + app._image_extension(config))
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.exists():
                    if image.suffix.lower() != destination.suffix.lower() and image.suffix.lower() != ".svg":
                        from PIL import Image
                        with Image.open(image) as picture:
                            picture.convert("RGB").save(destination)
                    else:
                        shutil.copyfile(image, destination)
            if row.get("voice"):
                voice = self.store.resolve_file(row["voice"])
                local_voice = run_dir / "audio" / "voice_references" / f"{local_id}_seriesv{row['revision']}{voice.suffix}"
                local_voice.parent.mkdir(parents=True, exist_ok=True)
                if not local_voice.exists():
                    shutil.copyfile(voice, local_voice)

    def _series_runtime_config(self, run_id: str, config: dict[str, Any]) -> None:
        meta = episode_metadata(self.application._run_dir(run_id))
        if not meta:
            return
        run_dir = self.application._run_dir(run_id)
        plan_path = run_dir / "plan.json"
        plan = self.application.read_json(plan_path) if plan_path.is_file() else {}
        subjects = ({item.id: asdict(item) for item in self.application.StoryPlan.from_dict(plan).subjects}
                    if plan else {})
        references = {}
        for row in meta["bindings"]:
            subject = subjects.get(row["local_id"], {})
            if (row["kind"] == "subject" and row.get("voice") and
                    (subject.get("voice_profile") or {}) == (row["definition"].get("voice_profile") or {})):
                source = self.store.resolve_file(row["voice"])
                local = run_dir / "audio" / "voice_references" / f"{row['local_id']}_seriesv{row['revision']}{source.suffix}"
                # Downstream code may write diagnostics beside an audio input.
                # Keep those writes episode-local, away from immutable snapshots.
                references[row["local_id"]] = {"path": str(local), "language": row["voice_language"]}
        if references:
            config.setdefault("i2v", {})["series_voice_references"] = references

    def _series_draft_target(self, run_id: str) -> str:
        app = self.application
        if not run_id:
            return ""
        run_dir = app._run_dir(run_id)
        return run_id if episode_metadata(run_dir) and not (run_dir / "plan.json").exists() else ""

    def _series_auto_publish(self, run_id: str) -> None:
        meta = episode_metadata(self.application._run_dir(run_id))
        if meta:
            self._publish_series_assets(meta["series_id"], {"run_id": run_id})

    def _series_public_episode(self, run_id: str) -> dict[str, Any]:
        meta = episode_metadata(self.application._run_dir(run_id))
        if not meta:
            return {}
        series = self.store.load(meta["series_id"])
        return ({key: meta[key] for key in ("series_id", "series_title", "episode_number", "previous_run_id", "brief")}
                | {"episode_count": len(series["episodes"]),
                   "latest_episode": ({key: series["episodes"][-1][key] for key in ("run_id", "number", "title")}
                                      if series["episodes"] else {})}
                | {"binding_status": meta.get("binding_status", "not_required")}
                | {"bindings": [
                                    {key: row[key] for key in ("kind", "local_id", "asset_id", "revision", "name")}
                                    | {"reuse_image": row.get("reuse_image", True), "reuse_voice": bool(row.get("voice"))}
                                for row in meta["bindings"]]})
