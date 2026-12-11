from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

from shortdrama_pipeline.core.io_utils import media_modified_at, read_json
from shortdrama_pipeline.core.models import StoryPlan
from .clip_continuity import previous_clip_tail_index
from .reference_selector import storyboard_layout_anchor_index, storyboard_derivation_source_index
from .image_reuse import matching_storyboard_attempt


GRAPH_PATH = "artifacts/production_graph.json"
GRAPH_SCHEMA_VERSION = 4


class _DependencyIssue(NamedTuple):
    code: str
    message: str
    source_id: str = ""


def build_production_graph(
    run_dir: Path,
    plan: StoryPlan,
    *,
    subjects: list[dict[str, Any]],
    props: list[dict[str, Any]],
    scenes: list[dict[str, Any]],
    shots: list[dict[str, Any]],
    final_video: dict[str, Any] | None,
    character_voice_references: bool | None = None,
) -> dict[str, Any]:
    """Build a read-only dependency graph from the run's authoritative artifacts."""
    run_dir = Path(run_dir)
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    node_by_id: dict[str, dict[str, Any]] = {}

    def add_node(node: dict[str, Any]) -> None:
        nodes.append(node)
        node_by_id[str(node["id"])] = node

    def add_edge(source: str, target: str, relation: str = "requires", *, optional: bool = False) -> None:
        if source in node_by_id and target in node_by_id:
            edges.append({"source": source, "target": target, "relation": relation, "optional": optional})

    plan_mtime = _mtime(run_dir / "plan.json")
    add_node(
        _node(
            "plan",
            "plan",
            "策划",
            "complete",
            "plan",
            artifacts=[_file_record(run_dir, run_dir / "plan.json")],
            modified_at=plan_mtime,
            retry={"tool": "create_plan"},
        )
    )

    asset_nodes: dict[tuple[str, str], str] = {}
    for stage, kind, records, tool in (
        ("subjects", "subject", subjects, "generate_subject_images"),
        ("props", "prop", props, "generate_prop_images"),
        ("scenes", "scene", scenes, "generate_scene_images"),
    ):
        for record in records:
            asset_id = str(record.get("id") or "")
            node_id = f"{kind}:{asset_id}"
            asset_nodes[(kind, asset_id)] = node_id
            status = str(record.get("status") or "missing")
            stale_reasons = (
                [_DependencyIssue("asset_definition_changed", "策划或资产定义比当前文件更新")]
                if status == "stale" else []
            )
            artifact = record.get("asset") if isinstance(record.get("asset"), dict) else None
            add_node(
                _node(
                    node_id,
                    kind,
                    str(record.get("name") or asset_id),
                    status,
                    stage,
                    artifacts=[artifact] if artifact else [],
                    modified_at=float((artifact or {}).get("mtime") or 0),
                    stale_reasons=stale_reasons,
                    retry={"tool": tool, "kind": kind, "id": asset_id},
                    metadata={
                        "asset_required": bool(record.get("asset_required")),
                        "policy": record.get("asset_policy") or "",
                    },
                )
            )
            add_edge("plan", node_id, "defines")

    voice_nodes = (
        _voice_nodes(run_dir, plan, include_pending=character_voice_references is True)
        if character_voice_references is not False else []
    )
    for node in voice_nodes:
        add_node(node)
        add_edge("plan", node["id"], "defines")

    shot_records = {str(item.get("id") or ""): item for item in shots}
    storyboard_nodes: dict[str, str] = {}
    clip_nodes: dict[str, str] = {}
    qa_nodes: dict[str, str] = {}
    visual_qa_nodes: dict[str, str] = {}
    layout_reference_edges: list[tuple[str, str]] = []
    for index, shot in enumerate(plan.shots, start=1):
        record = shot_records.get(shot.id, {})
        storyboard_id = f"storyboard:{shot.id}"
        clip_id = f"clip:{shot.id}"
        qa_id = f"qa:{shot.id}"
        visual_qa_id = f"visual_qa:{shot.id}"
        storyboard_nodes[shot.id] = storyboard_id
        clip_nodes[shot.id] = clip_id
        qa_nodes[shot.id] = qa_id
        visual_qa_nodes[shot.id] = visual_qa_id

        storyboard = record.get("storyboard_image") if isinstance(record.get("storyboard_image"), dict) else None
        storyboard_deps = ["plan"]
        storyboard_deps.extend(_shot_asset_dependencies(shot, asset_nodes, opening_only=True))
        layout_anchor = storyboard_layout_anchor_index(plan, shot, index)
        edit_base = storyboard_derivation_source_index(plan, shot, index)
        # Layout exemplars are optional context, not required scene/identity
        # inputs. Their failure must not invalidate a separately accepted
        # storyboard. Draw actual provenance once artifacts exist; a fallback
        # may have consumed an already accepted later shot.
        if storyboard and storyboard.get('path'):
            attempt = matching_storyboard_attempt(
                run_dir / str(storyboard['path']), run_dir=run_dir, shot_id=shot.id,
            )
            for reference in (attempt or {}).get('reference_manifest') or []:
                reference_id = str(reference.get('id') or '')
                if reference.get('reference_role') == 'storyboard_edit_base':
                    source_id = (reference.get('storyboard_derivation') or {}).get('source_shot_id')
                    if source_id:
                        layout_reference_edges.append((f"storyboard:{source_id}", storyboard_id))
                elif reference.get('spatial_anchor') and reference_id.startswith('layout_'):
                    layout_reference_edges.append((f"storyboard:{reference_id[len('layout_'):]}", storyboard_id))
        elif edit_base is not None:
            layout_reference_edges.append((f"storyboard:{plan.shots[edit_base-1].id}", storyboard_id))
        elif layout_anchor is not None:
            layout_reference_edges.append((f"storyboard:{plan.shots[layout_anchor-1].id}", storyboard_id))
        # run_artifacts already applies a content-scoped plan fingerprint to
        # storyboard_status. Keep the plan edge for DAG meaning, but do not
        # reintroduce the old global plan-mtime invalidation here.
        storyboard_status, storyboard_reasons = _dependency_aware_status(
            str(record.get("storyboard_status") or "missing"),
            float((storyboard or {}).get("mtime") or 0),
            [dependency for dependency in storyboard_deps if dependency != "plan"],
            node_by_id,
        )
        add_node(
            _node(
                storyboard_id,
                "storyboard",
                f"{index:02d} {shot.title or shot.id}",
                storyboard_status,
                "storyboards",
                shot_id=shot.id,
                artifacts=[storyboard] if storyboard else [],
                modified_at=float((storyboard or {}).get("mtime") or 0),
                stale_reasons=storyboard_reasons,
                retry={"tool": "generate_storyboard_images", "shot_id": shot.id},
                metadata=_shot_metadata(shot),
            )
        )
        for dependency in storyboard_deps:
            add_edge(dependency, storyboard_id)

        clip = record.get("clip") if isinstance(record.get("clip"), dict) else None
        clip_path = run_dir / str((clip or {}).get("path") or "") if clip else None
        job = _latest_json_for_clip(clip_path, ".job.json") if clip_path else None
        clip_status = str(record.get("clip_status") or "missing")
        if not clip and job and str(job.get("state") or "").lower() in {"failed", "error"}:
            clip_status = "failed"
        clip_deps = [storyboard_id]
        source = previous_clip_tail_index(plan, shot, index)
        if source is not None:
            clip_deps.append(f"clip:{plan.shots[source - 1].id}")
        # Later arrivals are not image prerequisites, but their identities and
        # prop designs are required before the video request can be prepared.
        clip_deps.extend(_shot_asset_dependencies(shot, asset_nodes))
        clip_deps.extend(_speaking_voice_dependencies(shot, plan, voice_nodes))
        clip_status, clip_reasons = _dependency_aware_status(
            clip_status,
            float((clip or {}).get("mtime") or 0),
            clip_deps,
            node_by_id,
        )
        if clip_status == "failed" and job:
            clip_reasons.append(str(job.get("error") or job.get("message") or "视频生成任务失败"))
        add_node(
            _node(
                clip_id,
                "clip",
                f"{index:02d} {shot.title or shot.id}",
                clip_status,
                "clips",
                shot_id=shot.id,
                artifacts=[clip] if clip else [],
                modified_at=float((clip or {}).get("mtime") or 0),
                stale_reasons=clip_reasons,
                retry={"tool": "generate_clip_videos", "shot_id": shot.id},
                metrics=_job_metrics(job),
                metadata=_shot_metadata(shot),
            )
        )
        for dependency in clip_deps:
            add_edge(dependency, clip_id)

        qa = _latest_json_for_clip(clip_path, ".dialogue-qa*.json") if clip_path else None
        qa_status = _qa_status(qa, clip_status, has_dialogue=bool(shot.dialogues))
        qa_artifact = _json_file_record(run_dir, qa) if qa else None
        add_node(
            _node(
                qa_id,
                "quality_gate",
                f"{index:02d} 对白 QA",
                qa_status,
                "clips",
                shot_id=shot.id,
                artifacts=[qa_artifact] if qa_artifact else [],
                modified_at=float((qa_artifact or {}).get("mtime") or 0),
                stale_reasons=_qa_reasons(qa),
                retry={"tool": "generate_clip_videos", "shot_id": shot.id},
                qa=_qa_summary(qa),
            )
        )
        add_edge(clip_id, qa_id, "validates")

        visual_qa_path = run_dir / "qa" / "clips" / f"{_safe_id(shot.id)}.visual-qa.json"
        visual_qa = _safe_read_json(visual_qa_path) if visual_qa_path.exists() else None
        visual_status = _visual_qa_status(visual_qa, clip_status)
        visual_artifacts: list[dict[str, Any] | None] = []
        if visual_qa:
            contact_sheet_path = str(visual_qa.get("contact_sheet_path") or "").strip()
            if contact_sheet_path:
                visual_artifacts.append(_file_record(run_dir, run_dir / contact_sheet_path))
            visual_artifacts.append(_file_record(run_dir, visual_qa_path))
        add_node(
            _node(
                visual_qa_id,
                "visual_quality_gate",
                f"{index:02d} 视觉 QA",
                visual_status,
                "clips",
                shot_id=shot.id,
                artifacts=visual_artifacts,
                modified_at=max((float((item or {}).get("mtime") or 0) for item in visual_artifacts), default=0),
                stale_reasons=[str(item) for item in (visual_qa or {}).get("issues", [])],
                retry={"tool": "rebuild_clip", "id": shot.id},
                qa=_visual_qa_summary(visual_qa),
            )
        )
        add_edge(clip_id, visual_qa_id, "validates")

    for source, target in layout_reference_edges:
        add_edge(source, target, 'layout_reference', optional=True)

    cover = _latest_file(run_dir / "cover", {".png", ".jpg", ".jpeg", ".webp"})
    cover_dependencies = ["plan"]
    cover_reference_edges = _reference_dependency_edges(
        cover,
        asset_nodes=asset_nodes,
        storyboard_nodes=storyboard_nodes,
    )
    cover_dependencies.extend(source for source, _relation in cover_reference_edges)
    cover_dependencies = list(dict.fromkeys(cover_dependencies))
    cover_status_dependencies = list(cover_dependencies)
    if cover and _safe_read_json(Path(str(cover) + ".metadata.json")).get("provider") == "user_upload":
        # User acceptance owns the image. Plan/intro refreshes may rebuild the
        # delivery video, but cannot silently replace an uploaded cover.
        cover_status_dependencies = []
    if _cover_title_only_change_matches_existing_cover(run_dir, plan, cover):
        # A user may preview a stronger title and then return to the already
        # rendered wording. The plan file is newer, but the existing pixels are
        # once again semantically current, so only real reference changes can
        # make the cover stale.
        cover_status_dependencies = [
            dependency for dependency in cover_dependencies if dependency != "plan"
        ]
    cover_status, cover_reasons = _dependency_aware_status(
        "complete" if cover else "missing",
        _mtime(cover),
        cover_status_dependencies,
        node_by_id,
    )
    add_node(
        _node(
            "cover",
            "cover",
            "封面",
            cover_status,
            "intro",
            artifacts=[_file_record(run_dir, cover)] if cover else [],
            modified_at=_mtime(cover),
            stale_reasons=cover_reasons,
            retry={"tool": "compose_final_video"},
        )
    )
    add_edge("plan", "cover", "defines")
    for dependency, relation in cover_reference_edges:
        add_edge(dependency, "cover", relation)

    intro = _preferred_intro(run_dir)
    intro_dependencies = ["cover"]
    intro_dependencies.extend(
        storyboard_nodes[shot_id]
        for shot_id in _intro_dependency_shot_ids(run_dir, plan)
        if shot_id in storyboard_nodes
    )
    intro_status, intro_reasons = _dependency_aware_status(
        "complete" if intro else "missing",
        _mtime(intro),
        intro_dependencies,
        node_by_id,
    )
    add_node(
        _node(
            "intro",
            "intro",
            "动态片头",
            intro_status,
            "intro",
            artifacts=[_file_record(run_dir, intro)] if intro else [],
            modified_at=_mtime(intro),
            stale_reasons=intro_reasons,
            retry={"tool": "compose_final_video"},
        )
    )
    add_edge("cover", "intro", "title_source")
    for dependency in intro_dependencies[1:]:
        add_edge(dependency, "intro", "keyframe_source")

    bgm = _preferred_bgm(run_dir)
    bgm_dependencies = ["plan", "intro", *clip_nodes.values()]
    bgm_status_dependencies = list(bgm_dependencies)
    if _last_plan_change_is_cover_title_only(run_dir):
        # Title wording does not alter the generated score itself. Timeline
        # invalidation still propagates through the intro dependency whenever
        # a genuinely new title card has not yet been rebuilt.
        bgm_status_dependencies = [
            dependency for dependency in bgm_dependencies if dependency != "plan"
        ]
    bgm_status, bgm_reasons = _dependency_aware_status(
        "complete" if bgm else "missing",
        _mtime(bgm),
        bgm_status_dependencies,
        node_by_id,
    )
    add_node(
        _node(
            "bgm",
            "audio",
            "背景音乐",
            bgm_status,
            "final",
            artifacts=[_file_record(run_dir, bgm)] if bgm else [],
            modified_at=_mtime(bgm),
            stale_reasons=bgm_reasons,
            retry={"tool": "compose_final_video"},
        )
    )
    add_edge("plan", "bgm", "defines_score")
    add_edge("intro", "bgm", "sets_timeline")
    for clip_id in clip_nodes.values():
        add_edge(clip_id, "bgm", "sets_timeline")

    final_status = "complete" if final_video else "missing"
    final_mtime = float((final_video or {}).get("mtime") or 0)
    final_dependencies = [
        "intro",
        "bgm",
        *clip_nodes.values(),
        *qa_nodes.values(),
        *visual_qa_nodes.values(),
    ]
    final_status, final_reasons = _dependency_aware_status(
        final_status, final_mtime, final_dependencies, node_by_id, allow_missing={"bgm"}
    )
    add_node(
        _node(
            "final",
            "final_video",
            "最终视频",
            final_status,
            "final",
            artifacts=[final_video] if final_video else [],
            modified_at=final_mtime,
            stale_reasons=final_reasons,
            retry={"tool": "compose_final_video"},
        )
    )
    add_edge("intro", "final", "prepends")
    add_edge("bgm", "final", "mixes", optional=True)
    for clip_id in clip_nodes.values():
        add_edge(clip_id, "final", "concatenates")
    for dependency in [*qa_nodes.values(), *visual_qa_nodes.values()]:
        add_edge(dependency, "final", "gates")

    status_counts: dict[str, int] = {}
    for node in nodes:
        status = str(node.get("status") or "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1
    blocking = [
        node["id"]
        for node in nodes
        if node.get("status") in {"missing", "failed", "stale", "blocked"}
        and node.get("id") not in {"bgm"}
    ]
    return {
        "schema_version": GRAPH_SCHEMA_VERSION,
        "run_id": run_dir.name,
        "updated_at": time.time(),
        "summary": {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "status_counts": status_counts,
            "blocking_node_ids": blocking,
            "ready": not blocking and final_status == "complete",
        },
        "nodes": nodes,
        "edges": edges,
    }


def _intro_dependency_shot_ids(run_dir: Path, plan: StoryPlan) -> list[str]:
    """Return the storyboard anchors used by the production-time intro plan."""
    candidates: list[str] = []

    def append_from(candidate_plan: StoryPlan) -> None:
        for beat in candidate_plan.intro.beats:
            candidates.append(str(beat.anchor_shot_id or "").strip())
        candidates.append(str(candidate_plan.intro.cold_open_shot_id or "").strip())
        candidates.extend(str(item or "").strip() for item in candidate_plan.intro.flashback_shot_ids)

    append_from(plan)
    cache = _safe_read_json(run_dir / "artifacts" / "production_plan.json")
    if isinstance(cache, dict) and isinstance(cache.get("plan"), dict):
        fingerprint = hashlib.sha256(
            json.dumps(plan.to_core_dict(), ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        if str(cache.get("source_fingerprint") or "") == fingerprint:
            try:
                append_from(StoryPlan.from_dict(cache["plan"]))
            except (TypeError, ValueError, KeyError):
                pass

    intro = _preferred_intro(run_dir)
    if intro is not None:
        saved = _safe_read_json(Path(str(intro) + ".metadata.json"))
        metadata = saved.get("metadata") if isinstance(saved, dict) else None
        beats = metadata.get("beats") if isinstance(metadata, dict) else None
        if isinstance(beats, list):
            for beat in beats:
                if isinstance(beat, dict):
                    candidates.append(str(beat.get("anchor_shot_id") or "").strip())

    valid = {shot.id for shot in plan.shots}
    return list(dict.fromkeys(item for item in candidates if item in valid))


def _node(
    node_id: str,
    kind: str,
    label: str,
    status: str,
    stage: str,
    *,
    shot_id: str = "",
    artifacts: list[dict[str, Any] | None] | None = None,
    modified_at: float = 0,
    stale_reasons: Sequence[str | _DependencyIssue] | None = None,
    retry: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    qa: dict[str, Any] | None = None,
) -> dict[str, Any]:
    reasons = stale_reasons or []
    messages = [reason.message if isinstance(reason, _DependencyIssue) else reason for reason in reasons]
    return {
        "id": node_id,
        "kind": kind,
        "label": label,
        "stage": stage,
        "shot_id": shot_id,
        "status": status,
        "modified_at": modified_at,
        "artifacts": [item for item in (artifacts or []) if item],
        "stale_reasons": list(dict.fromkeys(filter(None, messages))),
        "dependency_issues": [
            {"code": reason.code, "source_id": reason.source_id}
            for reason in reasons if isinstance(reason, _DependencyIssue)
        ],
        "retry": retry or {},
        "metadata": metadata or {},
        "metrics": metrics or {},
        "qa": qa or {},
    }


def _dependency_aware_status(
    status: str,
    modified_at: float,
    dependency_ids: list[str],
    node_by_id: dict[str, dict[str, Any]],
    *,
    allow_missing: set[str] | None = None,
) -> tuple[str, list[str | _DependencyIssue]]:
    reasons: list[str | _DependencyIssue] = []
    allow_missing = allow_missing or set()
    for dependency_id in dependency_ids:
        dependency = node_by_id.get(dependency_id)
        if not dependency:
            continue
        dependency_status = str(dependency.get("status") or "missing")
        source = dependency.get("label") or dependency_id
        if dependency_status in {"missing", "failed", "blocked"} and dependency_id not in allow_missing:
            reasons.append(_DependencyIssue("input_unavailable", f"依赖 {source} 尚未就绪", dependency_id))
        elif dependency_status == "stale":
            reasons.append(_DependencyIssue("input_stale", f"依赖 {source} 已过期", dependency_id))
        dependency_mtime = float(dependency.get("modified_at") or 0)
        if modified_at and dependency_mtime > modified_at:
            reasons.append(_DependencyIssue("input_changed", f"依赖 {source} 比当前产物更新", dependency_id))
    if status == "stale" and not reasons:
        reasons.append(_DependencyIssue("input_changed", "上游策划或参考资产比当前产物更新"))
    if status == "complete" and reasons:
        status = "stale"
    return status, reasons


def _shot_asset_dependencies(shot: Any, asset_nodes: dict[tuple[str, str], str], *, opening_only: bool = False) -> list[str]:
    dependencies: list[str] = []
    opening = (getattr(shot, "visual_directive", None) or {}).get("opening_frame") or {}
    subjects = opening.get("subject_ids", shot.subjects) if opening_only else shot.subjects
    props = opening.get("prop_ids", shot.props) if opening_only else shot.props
    for subject_id in subjects:
        node_id = asset_nodes.get(("subject", subject_id))
        if node_id:
            dependencies.append(node_id)
    for prop_id in props:
        node_id = asset_nodes.get(("prop", prop_id))
        if node_id:
            dependencies.append(node_id)
    scene_node = asset_nodes.get(("scene", shot.scene_id))
    if scene_node:
        dependencies.append(scene_node)
    return list(dict.fromkeys(dependencies))


def _shot_metadata(shot: Any) -> dict[str, Any]:
    """Expose concise director-facing fields without duplicating the full plan."""
    dialogues = []
    for line in shot.dialogues:
        text = str(getattr(line, "text", "") or "").strip()
        if not text:
            continue
        dialogues.append(
            {
                "speaker": str(getattr(line, "speaker", "") or "").strip(),
                "text": text,
                "intent": str(getattr(line, "intent", "") or "").strip(),
                "performance": getattr(line, "performance", {}) or {},
            }
        )
    visual = shot.visual_directive if isinstance(shot.visual_directive, dict) else {}
    editorial = shot.editorial_beat if isinstance(shot.editorial_beat, dict) else {}
    return {
        "duration_seconds": shot.duration_seconds,
        "plot_description": shot.description,
        "narration": shot.narration,
        "perspective": shot.perspective,
        "composition": shot.composition,
        "camera": shot.camera,
        "emotion": visual.get("emotion") or visual.get("performance") or "",
        "character_action": visual.get("action") or visual.get("character_action") or "",
        "lighting_and_atmosphere": visual.get("lighting") or visual.get("atmosphere") or "",
        "audio_effects": editorial.get("sound") or editorial.get("audio_effects") or "",
        "dialogues": dialogues,
        "image_prompt": shot.image_prompt,
        "video_prompt": shot.video_prompt,
        "reference_images": list(shot.reference_images),
    }


def _voice_nodes(run_dir: Path, plan: StoryPlan, *, include_pending: bool) -> list[dict[str, Any]]:
    voice_map_path = run_dir / "audio" / "character_voices.json"
    voice_map = _safe_read_json(voice_map_path)
    assignments = voice_map.get("assignments") if isinstance(voice_map, dict) else {}
    assignments = assignments if isinstance(assignments, dict) else {}
    reference_dir = run_dir / "audio" / "voice_references"
    files = list(reference_dir.iterdir()) if reference_dir.exists() else []
    nodes: list[dict[str, Any]] = []
    aliases: dict[str, str] = {}
    for subject in plan.subjects:
        aliases[subject.id.casefold()] = subject.id
        aliases[subject.name.casefold()] = subject.id
    speaking_subject_ids = {
        subject_id
        for shot in plan.shots
        for line in shot.dialogues
        if (subject_id := aliases.get(str(line.speaker or "").strip().casefold()))
    }
    for subject in plan.subjects:
        if subject.id not in speaking_subject_ids:
            continue
        assignment = assignments.get(subject.id) or assignments.get(subject.name) or {}
        assignment = assignment if isinstance(assignment, dict) else {}
        explicit = str(assignment.get("reference_audio") or assignment.get("path") or "").strip()
        path = Path(explicit) if explicit else None
        if path and not path.is_absolute():
            path = run_dir / path
        if not path or not path.exists():
            # Stable-ID filenames are current; names remain supported for
            # existing projects. Do not mistake prompt/metadata sidecars for audio.
            path = next((
                item
                for key in (subject.id.casefold(), subject.name.casefold())
                for item in sorted(files)
                if item.is_file()
                and item.suffix.lower() in {".mp3", ".wav", ".m4a", ".ogg", ".aac"}
                and item.stem.rsplit("_", 1)[0].casefold() == key
            ), None)
        artifact = _file_record(run_dir, path) if path and path.is_file() else None
        if not artifact and not include_pending:
            continue
        nodes.append(
            _node(
                f"voice:{subject.id}",
                "voice_reference",
                f"{subject.name} 音色",
                "complete" if artifact else "pending",
                "voices",
                artifacts=[artifact] if artifact else [],
                modified_at=float((artifact or {}).get("mtime") or 0),
                retry={"tool": "generate_clip_videos", "subject_id": subject.id},
                metadata={"subject_id": subject.id, "generated_on_demand": True},
            )
        )
    return nodes


def _speaking_voice_dependencies(shot: Any, plan: StoryPlan, voice_nodes: list[dict[str, Any]]) -> list[str]:
    available = {str(node["id"]).split(":", 1)[-1] for node in voice_nodes}
    aliases: dict[str, str] = {}
    for subject in plan.subjects:
        aliases[subject.id.casefold()] = subject.id
        aliases[subject.name.casefold()] = subject.id
    dependencies: list[str] = []
    for line in shot.dialogues:
        subject_id = aliases.get(str(line.speaker or "").strip().casefold())
        if subject_id in available:
            dependencies.append(f"voice:{subject_id}")
    return list(dict.fromkeys(dependencies))


def _qa_status(qa: dict[str, Any] | None, clip_status: str, *, has_dialogue: bool) -> str:
    if clip_status not in {"complete", "stale"}:
        return "blocked" if clip_status == "missing" else clip_status
    if not has_dialogue:
        return "not_applicable"
    if not qa:
        return "not_run"
    status = str(qa.get("status") or "").strip().lower()
    if status in {"pass", "passed", "ok", "complete"}:
        return "complete"
    if status in {"fail", "failed", "error", "rejected"}:
        if qa.get('accepted_with_warning') is True:
            return 'warning'
        issues = {
            str(item).strip()
            for item in (qa.get("issues") or [])
            if str(item).strip()
        }
        # The generation pipeline intentionally treats a prosody-only miss as
        # advisory after its retry budget. Reflect that same policy in the DAG
        # instead of making a valid, delivered video appear blocked.
        if issues and issues <= {"flat_audio_dynamics"}:
            return "warning"
        return "failed"
    return "warning"


def _visual_qa_status(qa: dict[str, Any] | None, clip_status: str) -> str:
    if clip_status not in {"complete", "stale"}:
        return "blocked" if clip_status == "missing" else clip_status
    if not qa:
        return "not_run"
    status = str(qa.get("status") or "").strip().lower()
    if status in {"pass", "passed", "ok", "complete"}:
        return "complete"
    if status in {"fail", "failed", "error"}:
        return "failed"
    return "warning"


def _visual_qa_summary(qa: dict[str, Any] | None) -> dict[str, Any]:
    if not qa:
        return {}
    return {
        "status": qa.get("status") or "",
        "duration_seconds": qa.get("duration_seconds"),
        "sample_frame_count": qa.get("sample_frame_count"),
        "contact_sheet_path": qa.get("contact_sheet_path") or "",
        "black_segment_count": len(qa.get("black_segments") or []),
        "freeze_segment_count": len(qa.get("freeze_segments") or []),
        "issues": qa.get("issues") if isinstance(qa.get("issues"), list) else [],
        "checks": qa.get("checks") if isinstance(qa.get("checks"), dict) else {},
    }


def _qa_summary(qa: dict[str, Any] | None) -> dict[str, Any]:
    if not qa:
        return {}
    dynamics = qa.get("audio_dynamics") if isinstance(qa.get("audio_dynamics"), dict) else {}
    return {
        "status": qa.get("status") or "",
        "wer": qa.get("wer"),
        "length_ratio": qa.get("length_ratio"),
        "issues": qa.get("issues") if isinstance(qa.get("issues"), list) else [],
        "integrated_lufs": dynamics.get("integrated_lufs"),
        "lra_lu": dynamics.get("lra_lu"),
        "accepted_with_warning": qa.get('accepted_with_warning') is True,
        "selected_attempt": qa.get('selected_attempt'),
    }


def _qa_reasons(qa: dict[str, Any] | None) -> list[str]:
    if not qa:
        return []
    issues = qa.get("issues") if isinstance(qa.get("issues"), list) else []
    return [str(item.get("message") if isinstance(item, dict) else item) for item in issues if item]


def _job_metrics(job: dict[str, Any] | None) -> dict[str, Any]:
    if not job:
        return {}
    return {
        "state": job.get("state") or "",
        "provider": job.get("provider") or "",
        "profile": job.get("profile") or "",
        "worker_total_wall_s": job.get("worker_total_wall_s"),
        "inference_time_s": job.get("inference_time_s"),
        "queue_wait_s": job.get("queue_wait_s"),
        "peak_memory_mb_per_gpu": job.get("peak_memory_mb_per_gpu"),
        "host": job.get("host") or "",
    }


def _latest_json_for_clip(clip_path: Path | None, suffix_pattern: str) -> dict[str, Any] | None:
    if not clip_path:
        return None
    matches = sorted(clip_path.parent.glob(f"{clip_path.name}{suffix_pattern}"), key=lambda item: item.stat().st_mtime)
    return _safe_read_json(matches[-1]) if matches else None


def _json_file_record(run_dir: Path, payload: dict[str, Any]) -> dict[str, Any] | None:
    source_path = str(payload.get("_source_path") or "")
    return _file_record(run_dir, Path(source_path)) if source_path else None


def _safe_read_json(path: Path) -> dict[str, Any]:
    try:
        payload = read_json(path)
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    return {**payload, "_source_path": str(path)}


def _reference_dependency_edges(
    asset_path: Path | None,
    *,
    asset_nodes: dict[tuple[str, str], str],
    storyboard_nodes: dict[str, str],
) -> list[tuple[str, str]]:
    if asset_path is None:
        return []
    metadata_path = Path(str(asset_path) + ".metadata.json")
    payload = _safe_read_json(metadata_path) if metadata_path.is_file() else {}
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    records = metadata.get("reference_records") if isinstance(metadata.get("reference_records"), list) else []
    edges: list[tuple[str, str]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        kind = str(record.get("kind") or "").strip().lower()
        reference_id = str(record.get("id") or "").strip()
        dependency = asset_nodes.get((kind, reference_id))
        relation = "identity_reference"
        if dependency is None and kind in {"continuity", "storyboard"}:
            dependency = storyboard_nodes.get(reference_id)
            relation = "composition_reference"
        if dependency and (dependency, relation) not in edges:
            edges.append((dependency, relation))
    return edges


def _cover_title_only_change_matches_existing_cover(
    run_dir: Path,
    plan: StoryPlan,
    cover: Path | None,
) -> bool:
    if cover is None:
        return False
    if not _last_plan_change_is_cover_title_only(run_dir):
        return False
    saved = _safe_read_json(Path(str(cover) + ".metadata.json"))
    metadata = saved.get("metadata") if isinstance(saved.get("metadata"), dict) else {}
    saved_title = str(metadata.get("cover_title") or "").strip()
    expected_title = str(plan.intro.cover_title or plan.title or "").strip()
    qa = metadata.get("cover_text_qa") if isinstance(metadata.get("cover_text_qa"), dict) else {}
    return bool(
        saved_title
        and saved_title == expected_title
        and str(qa.get("status") or "").strip().lower() in {"pass", "passed", "ok"}
    )


def _last_plan_change_is_cover_title_only(run_dir: Path) -> bool:
    change = _safe_read_json(
        run_dir / "artifacts" / "planning" / "last_plan_change.json"
    )
    return change.get("changed_fields") == ["intro.cover_title"]


def _preferred_intro(run_dir: Path) -> Path | None:
    candidates = [
        run_dir / "intro" / "000_intro_dynamic_narrated.mp4",
        run_dir / "intro" / "000_intro_dynamic_sequence.mp4",
        run_dir / "intro" / "000_intro.mp4",
    ]
    return next((path for path in candidates if path.exists()), None)


def _preferred_bgm(run_dir: Path) -> Path | None:
    final_dir = run_dir / "final"
    if not final_dir.exists():
        return None
    candidates = [
        path
        for path in final_dir.glob("*.mp3")
        if "bgm" in path.stem.casefold() and "_act_" not in path.stem.casefold()
    ]
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def _latest_file(directory: Path, extensions: set[str]) -> Path | None:
    if not directory.exists():
        return None
    candidates = [path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in extensions]
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def _file_record(run_dir: Path, path: Path | None) -> dict[str, Any] | None:
    if not path or not path.exists():
        return None
    try:
        relative = str(path.relative_to(run_dir))
    except ValueError:
        relative = str(path)
    info = path.stat()
    return {
        "path": relative,
        "name": path.name,
        "size": info.st_size,
        "mtime": media_modified_at(path, info),
    }


def _mtime(path: Path | None) -> float:
    return media_modified_at(path, path.stat()) if path and path.exists() else 0


def _safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "")).strip("_") or "shot"
