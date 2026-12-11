"""Materialize uploaded references and bind them to production assets and shots."""
from __future__ import annotations

import contextlib
import filecmp
import time
import uuid
from pathlib import Path
from typing import Any
from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.production.references import (
    _dedupe_string_list as dedupe_string_list,
    _reference_ids as reference_ids,
    _storyboard_metadata as storyboard_metadata,
    validate_storyboard_reference_inputs,
)


class ReferenceInputService:
    def __init__(self, application: Any) -> None:
        self.application = application

    def _materialize_node_reference_uploads(self,
        run_dir: Path,
        kind: str,
        asset_id: str,
        records: Any,
    ) -> list[Path]:
        app = self.application
        items = records if isinstance(records, list) else []
        if not items:
            return []
        output_dir = app.ensure_dir(
            run_dir / "references" / "node_uploads" / app._safe_filename(kind) / app._safe_filename(asset_id)
        )
        extensions = {
            "image/jpeg": ".jpg",
            "image/png": ".png",
            "image/webp": ".webp",
            "image/gif": ".gif",
        }
        paths: list[Path] = []
        for index, item in enumerate(items[:6], start=1):
            if not isinstance(item, dict):
                continue
            data_url = str(item.get("data_url") or "").strip()
            if not data_url.startswith("data:image/"):
                raise ValueError("node reference upload must be an image data URL")
            mime_type = data_url[5:].split(";", 1)[0].lower()
            extension = extensions.get(mime_type)
            if not extension:
                raise ValueError(f"unsupported node reference image type: {mime_type}")
            payload = app._decode_data_url(data_url)
            if len(payload) > 20 * 1024 * 1024:
                raise ValueError("node reference image must be 20 MB or smaller")
            original_stem = Path(str(item.get("name") or f"reference_{index}")).stem
            filename = f"{int(time.time() * 1000)}_{index}_{uuid.uuid4().hex[:8]}_{app._safe_filename(original_stem)}{extension}"
            path = output_dir / filename
            path.write_bytes(payload)
            paths.append(path)
        return paths

    def _selected_agent_reference_paths(self, body: dict[str, Any], kind: str) -> list[Path]:
        app = self.application
        accepted = {"auto", str(kind or "").strip().lower()}
        paths: list[Path] = []
        for item in body.get("selected_assets") or []:
            if not isinstance(item, dict) or str(item.get("media_type") or "").lower() != "image":
                continue
            if app._reference_purpose(item.get("reference_usage")) not in accepted:
                continue
            if str(item.get("source") or "") == "web_search" and not bool(item.get("approved")):
                continue
            raw_path = str(item.get("path") or "").strip()
            if not raw_path:
                continue
            path = (app.ROOT / raw_path).resolve() if not Path(raw_path).is_absolute() else Path(raw_path).resolve()
            if not path.is_relative_to(app.ROOT) or not path.is_file():
                continue
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            if path not in paths:
                paths.append(path)
        return paths[:6]

    def _reference_target_key(self, value: Any) -> str:
        return "".join(char for char in str(value or "").casefold() if char.isalnum())

    def _bind_selected_agent_references_to_plan(self,
        run_dir: Path,
        body: dict[str, Any],
        config: dict[str, Any],
    ) -> list[dict[str, str]]:
        """Persist uploaded Agent references before any existing-run stage starts.

    Planning already classifies references into ``plan.reference_images``.
    Continuations used to carry the same records only in the transient stage
    body, where bulk asset generation ignored them.  Resolve those records
    deterministically against the existing plan, then use the normal external
    reference materializer so every downstream stage sees stable project-local
    paths.
    """

        app = self.application
        selected = [
            item for item in (body.get("selected_assets") or [])
            if isinstance(item, dict)
            and str(item.get("media_type") or "").lower() == "image"
            and str(item.get("path") or "").strip()
            and not (
                str(item.get("source") or "") == "web_search"
                and not bool(item.get("approved"))
            )
        ]
        if not selected:
            return []

        plan_path = run_dir / "plan.json"
        plan = app.StoryPlan.from_dict(app.read_json(plan_path))
        collections: dict[str, list[Any]] = {
            "subject": list(plan.subjects),
            "prop": list(plan.props),
            "scene": list(plan.scenes),
            "shot": list(plan.shots),
        }
        existing = app.read_external_references(run_dir)
        added: list[dict[str, str]] = []

        for item in selected:
            usage = app._reference_purpose(item.get("reference_usage"))
            target_text = str(item.get("reference_target") or "").strip()
            raw_path = str(item.get("path") or "").strip()
            source_path = (
                (app.ROOT / raw_path).resolve()
                if not Path(raw_path).is_absolute()
                else Path(raw_path).resolve()
            )
            if not source_path.is_relative_to(app.ROOT) or not source_path.is_file():
                raise ValueError(f"参考图不存在或不在项目目录内：{raw_path}")

            def matches_selected_source(candidate_value: Any) -> bool:
                candidate_text = str(candidate_value or "").strip()
                if not candidate_text:
                    return False
                candidate_path = Path(candidate_text)
                if not candidate_path.is_absolute():
                    candidate_path = app.ROOT / candidate_path
                with contextlib.suppress(OSError):
                    candidate_path = candidate_path.resolve()
                    if candidate_path == source_path:
                        return True
                    if candidate_path.is_file() and filecmp.cmp(candidate_path, source_path, shallow=False):
                        return True
                return False

            if usage == "style":
                kind, target_id, owner = "style", "global", plan
            else:
                candidate_kinds = [usage] if usage in collections else list(collections)
                target_key = app._reference_target_key(target_text)
                matches: list[tuple[str, Any]] = []
                for kind_name in candidate_kinds:
                    for candidate in collections[kind_name]:
                        keys = {
                            app._reference_target_key(getattr(candidate, "id", "")),
                            app._reference_target_key(getattr(candidate, "name", "")),
                        }
                        if target_key and target_key in keys:
                            matches.append((kind_name, candidate))
                if not target_text and usage in collections and len(collections[usage]) == 1:
                    matches = [(usage, collections[usage][0])]
                if not matches:
                    # Planning may already have resolved an automatic upload
                    # from the user's free text. Follow that explicit path/ID
                    # association rather than demanding a second manual name.
                    matches = [
                        (kind_name, candidate)
                        for kind_name in candidate_kinds
                        for candidate in collections[kind_name]
                        if any(matches_selected_source(value) for value in (getattr(candidate, "reference_images", []) or []))
                        or any(
                            str(record.get("kind") or "") == kind_name
                            and str(record.get("target_id") or "") == str(getattr(candidate, "id", ""))
                            and matches_selected_source(record.get("source_path") or record.get("path"))
                            for record in existing
                        )
                    ]
                if len(matches) != 1:
                    available = [
                        f"{kind_name}:{getattr(candidate, 'name', '') or getattr(candidate, 'id', '')}"
                        for kind_name in candidate_kinds
                        for candidate in collections[kind_name]
                    ]
                    reason = "没有匹配目标" if not matches else "目标名匹配到多个对象"
                    raise ValueError(
                        f"参考图 {Path(raw_path).name} {reason}：{target_text or '未填写'}；"
                    f"可用目标：{', '.join(available)}"
                    )
                kind, owner = matches[0]
                target_id = str(getattr(owner, "id", ""))

            owner_references = list(getattr(owner, "reference_images", []) or [])
            already_bound = any(matches_selected_source(value) for value in owner_references) or any(
                str(record.get("kind") or "") == kind
                and str(record.get("target_id") or "") == target_id
                and matches_selected_source(
                    record.get("source_path") or record.get("path")
                )
                for record in existing
            )
            if already_bound:
                continue
            values = owner_references
            if str(source_path) not in values:
                values.append(str(source_path))
                owner.reference_images = values
            added.append({
                "kind": kind,
                "target_id": target_id,
                "target_name": str(getattr(owner, "name", "") or target_id),
                "source_path": str(source_path),
            })

        if not added:
            return []
        app.materialize_plan_external_references(plan, run_dir, config)
        plan.validate()
        app.write_json(plan_path, plan.to_core_dict())
        app.write_plan_review(run_dir, plan)
        app.write_text(run_dir / "plan.md", plan.to_markdown())
        return added

    def _reference_images_for_shot(self,
        run_dir: Path,
        plan: StoryPlan,
        shot,
        image_ext: str,
        *,
        config: dict[str, Any] | None = None,
    ) -> list[Path]:
        app = self.application
        records = app.select_storyboard_references(
            app.annotate_storyboard_reference_requirements(
                plan,
                shot,
                app._reference_records_for_shot(run_dir, plan, shot, image_ext),
            ),
            config=config,
            shot_id=str(getattr(shot, "id", "") or ""),
        )
        validate_storyboard_reference_inputs(plan, shot, records)
        return [Path(str(record["path"])) for record in records]

    def _i2v_reference_records_for_shot(self,
        run_dir: Path,
        plan: StoryPlan,
        shot,
        image_ext: str,
        *,
        config: dict[str, Any],
    ) -> list[dict[str, Any]]:
        # Never apply the first-frame image filter to the whole video's cast.
        app = self.application
        i2v_cfg = config.get("i2v") if isinstance(config.get("i2v"), dict) else {}
        from shortdrama_pipeline.planning.reference_budget import video_reference_limit

        max_images = video_reference_limit(config)
        if max_images is None:
            return []
        records = app._reference_records_for_shot(run_dir, plan, shot, image_ext)
        selected = app._select_i2v_reference_records(
            records,
            shot=shot,
            max_images=max_images,
        )
        # Keep web-triggered clip generation identical to the full pipeline path.
        # Bind every visible planned character to one compact identity portrait;
        # only actual speakers receive an audio reference.
        return app._bind_speaker_identity_references(
            run_dir,
            plan,
            shot,
            records,
            selected,
            max_images=max_images,
            include_optional_references=bool(i2v_cfg.get("include_reference_images", True)),
        )

    def _storyboard_prompt_and_references(self,
        run_dir: Path,
        plan: StoryPlan,
        shot,
        index: int,
        image_ext: str,
        *,
        config: dict[str, Any],
        allow_previous_storyboard: bool = False,
    ) -> tuple[str, list[Path], list[dict[str, Any]]]:
        app = self.application
        records = app.annotate_storyboard_reference_requirements(
            plan,
            shot,
            app._reference_records_for_shot(run_dir, plan, shot, image_ext),
        )
        from shortdrama_pipeline.production.references import with_storyboard_layout_anchor
        records = with_storyboard_layout_anchor(
            records, plan=plan, shot=shot, index=index, run_dir=run_dir,
            image_ext=image_ext, config=config,
        )
        previous_path = None
        if index > 1:
            previous_path = app._storyboard_path(run_dir, plan.shots[index - 2], index - 1, image_ext)
        reference_manifest = app.select_storyboard_references(
            records,
            config=config,
            shot_id=str(getattr(shot, "id", "") or ""),
            previous_storyboard_path=previous_path,
            allow_previous_storyboard=allow_previous_storyboard,
        )
        reference_manifest = app.annotate_storyboard_reference_requirements(plan, shot, reference_manifest)
        validate_storyboard_reference_inputs(plan, shot, reference_manifest)
        reference_images = [Path(str(record["path"])) for record in reference_manifest]
        prompt = app.append_reference_image_binding(app.build_storyboard_prompt(plan, shot), reference_manifest)
        return prompt, reference_images, reference_manifest

    def _storyboard_depends_on_previous(self,
        plan: StoryPlan,
        shot: Any,
        index: int,
        *,
        config: dict[str, Any],
    ) -> bool:
        """Return whether a storyboard has an explicit predecessor dependency."""
        app = self.application
        return app.storyboard_requires_previous_reference(
            plan,
            shot,
            index,
            config=config,
        )

    def _reference_ids(self, records: list[dict[str, Any]]) -> list[str]:
        return reference_ids(records)

    def _storyboard_metadata(self, plan: StoryPlan, shot, index: int) -> dict[str, Any]:
        return storyboard_metadata(plan, shot, index)

    def _dedupe_string_list(self, values: list[str]) -> list[str]:
        return dedupe_string_list(values)

    def _reference_records_for_shot(self, run_dir: Path, plan: StoryPlan, shot, image_ext: str) -> list[dict[str, Any]]:
        app = self.application
        subjects_by_id = {subject.id: subject for subject in plan.subjects}
        props_by_id = {prop.id: prop for prop in plan.props}
        scenes_by_id = {scene.id: scene for scene in plan.scenes}
        records: list[dict[str, Any]] = []
        records.extend(
            app._external_reference_manifest(
                "shot_reference",
                shot.id,
                shot.title or shot.id,
                app.external_reference_paths(shot),
            )
        )
        records.extend(
            app._external_reference_manifest(
                "style",
                "global",
                "global style reference",
                [],
                style_paths=app.external_reference_paths(plan),
            )
        )

        scene = scenes_by_id.get(shot.scene_id)
        if app.should_promote_asset(plan, "scene", shot.scene_id):
            app._append_reference_record(
                records,
                kind="scene",
                reference_id=shot.scene_id,
                name=scene.name if scene else shot.scene_id,
                role=scene.description if scene else "shot scene",
                path=run_dir / "assets" / "scenes" / f"{shot.scene_id}{image_ext}",
            )
        for subject_id in shot.subjects:
            if not app.should_promote_asset(plan, "subject", subject_id):
                continue
            subject = subjects_by_id.get(subject_id)
            primary_path = run_dir / "assets" / "subjects" / f"{subject_id}{image_ext}"
            if primary_path.exists():
                records.extend(
                    app._asset_reference_records_with_views(
                        kind="subject",
                        reference_id=subject_id,
                        name=subject.name if subject else subject_id,
                        role=subject.role if subject else "shot subject",
                        primary_path=primary_path.resolve(),
                        subject=subject,
                    )
                )
        for prop_id in shot.props:
            if not app.should_promote_asset(plan, "prop", prop_id):
                continue
            prop = props_by_id.get(prop_id)
            primary_path = run_dir / "assets" / "props" / f"{prop_id}{image_ext}"
            if primary_path.exists():
                records.extend(
                    app._asset_reference_records_with_views(
                        kind="prop",
                        reference_id=prop_id,
                        name=prop.name if prop else prop_id,
                        role=prop.role if prop else "shot prop",
                        primary_path=primary_path.resolve(),
                    )
                )
        return records

    def _append_reference_record(self,
        records: list[dict[str, Any]],
        *,
        kind: str,
        reference_id: str,
        name: str,
        role: str,
        path: Path,
    ) -> None:
        if not path.exists():
            return
        records.append(
            {
                "kind": kind,
                "id": reference_id,
                "name": name,
                "role": role,
                "path": str(path.resolve()),
            }
        )
