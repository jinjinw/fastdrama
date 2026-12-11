from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from shortdrama_pipeline.production.asset_policy import (
    asset_policy_payload,
    asset_record_policy,
    scene_reference_metadata,
    subject_reference_metadata,
    subject_supports_turnaround_views,
)
from shortdrama_pipeline.core.contracts import read_decision_log, sync_contract_artifacts
from shortdrama_pipeline.core.io_utils import (
    ensure_dir, media_modified_at, read_json, read_json_with_revision, safe_asset_filename, write_json,
)
from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.production.clip_continuity import clip_tail_input_is_current, previous_clip_tail_index
from shortdrama_pipeline.production.dialogue import _i2v_dialogue_reference_mode
from shortdrama_pipeline.production.graph import GRAPH_PATH, GRAPH_SCHEMA_VERSION, build_production_graph


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".svg"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".ogg"}
MOCK_VIDEO_SUFFIXES = (".mock_video.json", ".mock_film.json")
MOCK_AUDIO_SUFFIXES = (".mock_audio.txt",)

ARTIFACT_DIRNAME = "artifacts"
STORY_PATH = f"{ARTIFACT_DIRNAME}/story.json"
SUBJECTS_PATH = f"{ARTIFACT_DIRNAME}/subjects.json"
PROPS_PATH = f"{ARTIFACT_DIRNAME}/props.json"
SCENES_PATH = f"{ARTIFACT_DIRNAME}/scenes.json"
SHOTS_PATH = f"{ARTIFACT_DIRNAME}/shots.json"
CHECKLIST_PATH = f"{ARTIFACT_DIRNAME}/checklist.json"
ASSET_POLICY_PATH = f"{ARTIFACT_DIRNAME}/asset_policy.json"
GENERATION_REQUIREMENTS_PATH = f"{ARTIFACT_DIRNAME}/generation_requirements.json"
VISUAL_PLAN_STATE_PATH = f"{ARTIFACT_DIRNAME}/planning/visual_plan_state.json"
CLIP_PLAN_STATE_PATH = f"{ARTIFACT_DIRNAME}/planning/clip_plan_state.json"
LAST_PLAN_CHANGE_PATH = f"{ARTIFACT_DIRNAME}/planning/last_plan_change.json"


def shot_media_stem(shot_id: str, index: int) -> str:
    return f"{index:03d}_{safe_asset_filename(shot_id)}"


def sync_run_artifacts(run_dir: Path, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Derive planning artifacts and a production checklist from run files."""
    run_dir = Path(run_dir)
    artifact_dir = ensure_dir(run_dir / ARTIFACT_DIRNAME)
    _sync_generation_requirements(run_dir, config)
    plan_path = run_dir / "plan.json"
    if not plan_path.exists():
        checklist = _empty_checklist(run_dir)
        contract_payload = sync_contract_artifacts(run_dir)
        write_json(artifact_dir / "checklist.json", checklist)
        return {"checklist": checklist, "paths": _artifact_paths(), **contract_payload}

    raw_plan, plan_revision = read_json_with_revision(plan_path)
    plan = StoryPlan.from_dict(raw_plan)
    plan_mtime = plan_path.stat().st_mtime
    last_change = _read_artifact_json(run_dir / LAST_PLAN_CHANGE_PATH)
    if isinstance(last_change, dict) and last_change.get("plan_revision") == plan_revision:
        changed_at = last_change.get("changed_at")
        if isinstance(changed_at, (int, float)):
            plan_mtime = max(plan_mtime, changed_at)
    # Lustre negative lookups and directory enumeration are expensive.  The
    # old implementation rescanned the same six media directories for every
    # subject, prop, scene and shot (often 80+ scans for a 20-shot plan).
    # Snapshot each directory once and share that immutable view throughout
    # this synchronization pass.
    media_index = _build_media_index(run_dir)
    node_mtimes = _node_plan_dependency_mtimes(run_dir, plan, plan_mtime, media_index)
    visual_plan_mtime = _visual_asset_plan_mtime(
        run_dir, plan, plan_mtime, media_index=media_index
    )
    clip_plan_mtime = _clip_plan_mtime(
        run_dir, plan, plan_mtime, media_index=media_index
    )
    story = _story_artifact(plan)
    subjects = _subject_artifacts(
        run_dir, plan, visual_plan_mtime, media_index=media_index, node_mtimes=node_mtimes
    )
    props = _prop_artifacts(
        run_dir, plan, visual_plan_mtime, media_index=media_index, node_mtimes=node_mtimes
    )
    scenes = _scene_artifacts(
        run_dir, plan, visual_plan_mtime, media_index=media_index, node_mtimes=node_mtimes
    )
    shots = _shot_artifacts(
        run_dir,
        plan,
        visual_plan_mtime,
        clip_plan_mtime,
        media_index=media_index,
        node_mtimes=node_mtimes,
    )
    checklist = _checklist_artifact(
        run_dir,
        plan,
        subjects,
        props,
        scenes,
        shots,
        plan_mtime,
        media_index=media_index,
    )
    asset_policy = asset_policy_payload(plan)
    requirements = _read_artifact_json(run_dir / GENERATION_REQUIREMENTS_PATH)
    production_graph = build_production_graph(
        run_dir,
        plan,
        subjects=subjects,
        props=props,
        scenes=scenes,
        shots=shots,
        final_video=checklist.get("final_video"),
        character_voice_references=(
            requirements.get("character_voice_references") if isinstance(requirements, dict) else None
        ),
    )
    production_graph["plan_revision"] = plan_revision

    write_json(run_dir / STORY_PATH, story)
    write_json(run_dir / SUBJECTS_PATH, subjects)
    write_json(run_dir / PROPS_PATH, props)
    write_json(run_dir / SCENES_PATH, scenes)
    write_json(run_dir / SHOTS_PATH, shots)
    write_json(run_dir / ASSET_POLICY_PATH, asset_policy)
    write_json(run_dir / CHECKLIST_PATH, checklist)
    write_json(run_dir / GRAPH_PATH, production_graph)
    contract_payload = sync_contract_artifacts(run_dir)
    return {
        "story": story,
        "subjects": subjects,
        "props": props,
        "scenes": scenes,
        "shots": shots,
        "checklist": checklist,
        "asset_policy": asset_policy,
        "production_graph": production_graph,
        "paths": _artifact_paths(),
        **contract_payload,
    }


def read_run_artifacts(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    paths = _artifact_paths()
    payload: dict[str, Any] = {"paths": paths}
    for key, rel_path in (
        ("story", STORY_PATH),
        ("subjects", SUBJECTS_PATH),
        ("props", PROPS_PATH),
        ("scenes", SCENES_PATH),
        ("shots", SHOTS_PATH),
        ("asset_policy", ASSET_POLICY_PATH),
        ("checklist", CHECKLIST_PATH),
        ("production_graph", GRAPH_PATH),
    ):
        path = run_dir / rel_path
        if path.exists():
            data = _read_artifact_json(path)
            if data is not None:
                payload[key] = data
    for key, rel_path in (
        ("pipeline_contract", "artifacts/pipeline_contract.json"),
        ("tool_contracts", "artifacts/tool_contracts.json"),
    ):
        path = run_dir / rel_path
        if path.exists():
            data = _read_artifact_json(path)
            if data is not None:
                payload[key] = data
    payload["decision_log"] = read_decision_log(run_dir)
    return payload


def run_artifacts_need_sync(run_dir: Path, *, plan_revision: str | None = None) -> bool:
    """Return whether canonical artifacts are missing or older than inputs.

    Run payloads are polled frequently by the UI.  Rebuilding unchanged JSON
    snapshots on every read is especially expensive on Lustre and also makes
    a completed planning job pay for the same synchronization twice.  The
    production graph is written near the end of a successful sync, so it is a
    suitable completion sentinel.  New or atomically replaced media changes
    its containing directory mtime and therefore invalidates the sentinel.
    """
    run_dir = Path(run_dir)
    required = (
        run_dir / STORY_PATH,
        run_dir / SUBJECTS_PATH,
        run_dir / PROPS_PATH,
        run_dir / SCENES_PATH,
        run_dir / SHOTS_PATH,
        run_dir / ASSET_POLICY_PATH,
        run_dir / CHECKLIST_PATH,
        run_dir / GRAPH_PATH,
        run_dir / "artifacts" / "pipeline_contract.json",
        run_dir / "artifacts" / "tool_contracts.json",
    )
    if any(not path.is_file() for path in required):
        return True
    graph = _read_artifact_json(run_dir / GRAPH_PATH)
    if not isinstance(graph, dict) or graph.get("schema_version") != GRAPH_SCHEMA_VERSION:
        return True
    if plan_revision is not None and graph.get("plan_revision") != plan_revision:
        return True
    try:
        synced_at = (run_dir / GRAPH_PATH).stat().st_mtime_ns
    except OSError:
        return True
    sources = [
        run_dir / "plan.json", run_dir / "audio" / "character_voices.json",
        run_dir / "artifacts" / "runtime_config.json",
    ]
    sources.extend(_build_media_index(run_dir).keys())
    for path in sources:
        try:
            if path.exists() and path.stat().st_mtime_ns > synced_at:
                return True
        except OSError:
            return True
    return False


def _read_artifact_json(path: Path) -> Any | None:
    try:
        return read_json(path)
    except Exception:
        return None


def _story_artifact(plan: StoryPlan) -> dict[str, Any]:
    policy = asset_policy_payload(plan)
    return {
        "title": plan.title,
        "request": plan.request,
        "summary": plan.summary,
        "highlights": list(plan.highlights),
        "art_style": asdict(plan.art_style),
        "reference_images": list(plan.reference_images),
        "subject_count": len(plan.subjects),
        "prop_count": len(plan.props),
        "scene_count": len(plan.scenes),
        "subject_asset_count": len(policy["promoted"]["subjects"]),
        "prop_asset_count": len(policy["promoted"]["props"]),
        "scene_asset_count": len(policy["promoted"]["scenes"]),
        "shot_count": len(plan.shots),
        "asset_policy": policy,
    }


def _subject_artifacts(
    run_dir: Path,
    plan: StoryPlan,
    plan_mtime: float,
    *,
    media_index: dict[Path, tuple[Path, ...]] | None = None,
    node_mtimes: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    records = []
    reference_views = _asset_reference_view_names(
        run_dir, "subject", media_index=media_index
    )
    for subject in plan.subjects:
        dependency_mtime = (node_mtimes or {}).get(f'subject:{subject.id}', plan_mtime)
        policy = asset_record_policy(plan, "subject", subject.id)
        reference_metadata = subject_reference_metadata(subject)
        asset = _asset_record(run_dir, _find_by_stem(run_dir / "assets" / "subjects", subject.id, IMAGE_EXTENSIONS, media_index=media_index), "subject", subject.id)
        records.append(
            {
                "id": subject.id,
                "name": subject.name,
                "role": subject.role,
                "description": subject.description,
                "prompt": subject.prompt,
                "visual_spec": subject.visual_spec,
                "reference_images": list(subject.reference_images),
                "reference_layout": reference_metadata["reference_layout"],
                "included_views": reference_metadata["included_views"],
                **policy,
                "status": _asset_status(asset, dependency_mtime) if policy["asset_required"] else "inline",
                "asset": asset,
                "reference_views": _reference_view_artifacts(
                    run_dir, "subjects", "subject", subject.id, reference_views, dependency_mtime,
                    media_index=media_index,
                )
                if policy["asset_required"] and subject_supports_turnaround_views(subject)
                else [],
            }
        )
    return records


def _prop_artifacts(
    run_dir: Path,
    plan: StoryPlan,
    plan_mtime: float,
    *,
    media_index: dict[Path, tuple[Path, ...]] | None = None,
    node_mtimes: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    records = []
    reference_views = _asset_reference_view_names(
        run_dir, "prop", media_index=media_index
    )
    for prop in plan.props:
        dependency_mtime = (node_mtimes or {}).get(f'prop:{prop.id}', plan_mtime)
        policy = asset_record_policy(plan, "prop", prop.id)
        asset = _asset_record(run_dir, _find_by_stem(run_dir / "assets" / "props", prop.id, IMAGE_EXTENSIONS, media_index=media_index), "prop", prop.id)
        records.append(
            {
                "id": prop.id,
                "name": prop.name,
                "role": prop.role,
                "description": prop.description,
                "prompt": prop.prompt,
                "visual_spec": prop.visual_spec,
                "reference_images": list(prop.reference_images),
                "reference_layout": "prop_six_view_board",
                "included_views": ["front", "back", "left", "right", "top", "bottom"],
                **policy,
                "status": _asset_status(asset, dependency_mtime) if policy["asset_required"] else "inline",
                "asset": asset,
                "reference_views": _reference_view_artifacts(
                    run_dir, "props", "prop", prop.id, reference_views, dependency_mtime,
                    media_index=media_index,
                ) if policy["asset_required"] else [],
            }
        )
    return records


def _scene_artifacts(
    run_dir: Path,
    plan: StoryPlan,
    plan_mtime: float,
    *,
    media_index: dict[Path, tuple[Path, ...]] | None = None,
    node_mtimes: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    records = []
    for scene in plan.scenes:
        dependency_mtime = (node_mtimes or {}).get(f'scene:{scene.id}', plan_mtime)
        policy = asset_record_policy(plan, "scene", scene.id)
        asset = _asset_record(run_dir, _find_by_stem(run_dir / "assets" / "scenes", scene.id, IMAGE_EXTENSIONS, media_index=media_index), "scene", scene.id)
        records.append(
            {
                "id": scene.id,
                "name": scene.name,
                "location": scene.location,
                "time_of_day": scene.time_of_day,
                "description": scene.description,
                "prompt": scene.prompt,
                "visual_spec": scene.visual_spec,
                "reference_images": list(scene.reference_images),
                **scene_reference_metadata(),
                **policy,
                "status": _asset_status(asset, dependency_mtime) if policy["asset_required"] else "inline",
                "asset": asset,
            }
        )
    return records


def _shot_artifacts(
    run_dir: Path,
    plan: StoryPlan,
    storyboard_plan_mtime: float,
    clip_plan_mtime: float,
    *,
    media_index: dict[Path, tuple[Path, ...]] | None = None,
    node_mtimes: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    records = []
    for index, shot in enumerate(plan.shots, start=1):
        media_stem = shot_media_stem(shot.id, index)
        storyboard = _asset_record(
            run_dir,
            _find_by_stem(run_dir / "storyboard", media_stem, IMAGE_EXTENSIONS, media_index=media_index),
            "storyboard",
            shot.id,
        )
        clip = _asset_record(
            run_dir,
            _find_by_stem(run_dir / "clips", media_stem, VIDEO_EXTENSIONS, media_index=media_index),
            "clip",
            shot.id,
        )
        audio = [
            _asset_record(run_dir, path, "audio", shot.id)
            for path in _find_indexed_assets(run_dir / "audio", shot.id, AUDIO_EXTENSIONS, media_index=media_index)
        ]
        dependency_paths = [
            _find_by_stem(run_dir / "assets" / "scenes", shot.scene_id, IMAGE_EXTENSIONS, media_index=media_index),
            *(
                _find_by_stem(run_dir / "assets" / "subjects", subject_id, IMAGE_EXTENSIONS, media_index=media_index)
                for subject_id in shot.subjects
            ),
            *(
                _find_by_stem(run_dir / "assets" / "props", prop_id, IMAGE_EXTENSIONS, media_index=media_index)
                for prop_id in shot.props
            ),
        ]
        storyboard_dependency_mtime = max(
            [(node_mtimes or {}).get(f'storyboard:{shot.id}', storyboard_plan_mtime),
             *(_path_mtime(path) for path in dependency_paths)],
        )
        storyboard_status = _asset_status(storyboard, storyboard_dependency_mtime)
        clip_dependency_mtime = max(
            [
                (node_mtimes or {}).get(f'clip:{shot.id}', clip_plan_mtime),
                float((storyboard or {}).get("mtime") or 0),
                *(float((item or {}).get("mtime") or 0) for item in audio),
            ]
        )
        clip_status = _asset_status(clip, clip_dependency_mtime)
        if storyboard_status != "complete" and clip_status == "complete":
            clip_status = "stale"
        source = previous_clip_tail_index(plan, shot, index)
        if source is not None and clip_status == "complete":
            previous = records[source - 1]
            previous_clip = previous.get("clip") or {}
            if previous.get("clip_status") != "complete":
                clip_status = "stale"
            elif not clip_tail_input_is_current(run_dir / clip["path"], run_dir / previous_clip["path"]):
                clip_status = "stale"
        records.append(
            {
                "index": index,
                "id": shot.id,
                "act": shot.act,
                "scene_id": shot.scene_id,
                "title": shot.title,
                "description": shot.description,
                "narration": shot.narration,
                "composition": shot.composition,
                "camera": shot.camera,
                "subjects": list(shot.subjects),
                "props": list(shot.props),
                "dialogues": [asdict(line) for line in shot.dialogues],
                "image_prompt": shot.image_prompt,
                "video_prompt": shot.video_prompt,
                "duration_seconds": shot.duration_seconds,
                "frame_type": shot.frame_type,
                "visual_directive": shot.visual_directive,
                "transition_to_next": shot.transition_to_next,
                "narration_delivery": list(shot.narration_delivery),
                "music_cue": shot.music_cue,
                "reference_images": list(shot.reference_images),
                "storyboard_status": storyboard_status,
                "clip_status": clip_status,
                "storyboard_image": storyboard,
                "audio": [item for item in audio if item],
                "clip": clip,
            }
        )
    return records


def _node_plan_dependency_mtimes(
    run_dir: Path, plan: StoryPlan, plan_mtime: float,
    media_index: dict[Path, tuple[Path, ...]],
) -> dict[str, float]:
    """Version actual node inputs, not the timestamp of an unrelated plan edit."""
    path = run_dir / ARTIFACT_DIRNAME / 'planning' / 'node_plan_state.json'
    previous = _read_artifact_json(path) or {}
    previous_nodes = previous.get('nodes') or {}
    payload = plan.to_dict()
    style = payload['art_style']
    assets = {kind: {item['id']: item for item in payload[plural]}
              for kind, plural in (('subject', 'subjects'), ('prop', 'props'), ('scene', 'scenes'))}
    inputs = {}
    for kind, records in assets.items():
        for asset_id, record in records.items():
            visual = {key: value for key, value in record.items() if key != 'voice_profile'}
            inputs[f'{kind}:{asset_id}'] = {'style': style, 'asset': visual}
    for shot in payload['shots']:
        dependencies = {
            'subjects': [assets['subject'][key] for key in shot.get('subjects', [])
                         if key in assets['subject']],
            'props': [assets['prop'][key] for key in shot.get('props', []) if key in assets['prop']],
            'scene': assets['scene'].get(shot.get('scene_id')),
        }
        visual_dependencies = {**dependencies, 'subjects': [
            {key: value for key, value in subject.items() if key != 'voice_profile'}
            for subject in dependencies['subjects']]}
        inputs[f'storyboard:{shot["id"]}'] = _drop_visual_irrelevant_fields(
            {'style': style, 'shot': shot, 'dependencies': visual_dependencies})
        inputs[f'clip:{shot["id"]}'] = {
            'style': style, 'shot': shot, 'dependencies': dependencies,
            'voiceover_language': plan.voiceover_language, 'subtitle_language': plan.subtitle_language,
            'dialogue_strategy': plan.dialogue_strategy,
        }
    # First sync of an older project adopts its existing files, just as the
    # previous migration logic did. Future changes advance only affected nodes.
    baseline = min((p.stat().st_mtime for directory, files in media_index.items()
                    if directory.name in {'subjects', 'props', 'scenes', 'storyboard', 'clips'}
                    for p in files if p.suffix.lower() in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS),
                   default=plan_mtime)
    nodes = {}
    for node_id, value in inputs.items():
        signature = hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        old = previous_nodes.get(node_id) or {}
        timestamp = (float(old['dependency_mtime']) if old.get('signature') == signature
                     else plan_mtime if previous_nodes else baseline)
        nodes[node_id] = {'signature': signature, 'dependency_mtime': timestamp}
    state = {'schema_version': 1, 'nodes': nodes}
    if state != previous:
        write_json(path, state)
    return {key: value['dependency_mtime'] for key, value in nodes.items()}


def _visual_asset_plan_mtime(
    run_dir: Path,
    plan: StoryPlan,
    plan_mtime: float,
    *,
    media_index: dict[Path, tuple[Path, ...]] | None = None,
) -> float:
    assembled_path = run_dir / ARTIFACT_DIRNAME / "planning" / "assembled_plan.json"
    if not assembled_path.exists():
        return _persisted_visual_plan_mtime(
            run_dir, plan, plan_mtime, media_index=media_index
        )
    try:
        assembled_plan = StoryPlan.from_dict(read_json(assembled_path))
    except Exception:
        return _persisted_visual_plan_mtime(
            run_dir, plan, plan_mtime, media_index=media_index
        )
    if _visual_plan_signature(plan) == _visual_plan_signature(assembled_plan):
        return assembled_path.stat().st_mtime
    return plan_mtime


def _persisted_visual_plan_mtime(
    run_dir: Path,
    plan: StoryPlan,
    plan_mtime: float,
    *,
    media_index: dict[Path, tuple[Path, ...]] | None = None,
) -> float:
    """Track visual invalidation by content instead of filesystem copy times.

    Older runs do not have the assembled planning snapshot.  On their first
    sync, existing visual outputs form the migration baseline.  Subsequent
    changes to visual plan content advance the dependency timestamp normally.
    """
    state_path = run_dir / VISUAL_PLAN_STATE_PATH
    signature = hashlib.sha256(
        json.dumps(_visual_plan_signature(plan), ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    state = _read_artifact_json(state_path)
    if isinstance(state, dict) and state.get("signature") == signature:
        try:
            return float(state.get("dependency_mtime") or plan_mtime)
        except (TypeError, ValueError):
            return plan_mtime

    if isinstance(state, dict) and int(state.get("schema_version") or 1) >= 2:
        dependency_mtime = plan_mtime
    else:
        existing_mtimes = [
            path.stat().st_mtime
            for directory in ("assets/subjects", "assets/props", "assets/scenes", "storyboard")
            for path in _media_directory_entries(run_dir / directory, media_index)
            if path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        dependency_mtime = min(existing_mtimes) if existing_mtimes else plan_mtime
    write_json(
        state_path,
        {
            "schema_version": 2,
            "signature": signature,
            "dependency_mtime": dependency_mtime,
            "source_plan_mtime": plan_mtime,
        },
    )
    return dependency_mtime


def _visual_plan_signature(plan: StoryPlan) -> dict[str, Any]:
    payload = plan.to_dict()
    # Intro copy and cover typography do not alter reusable character, prop,
    # scene, or storyboard pixels. Keeping them in this signature made a title
    # edit falsely invalidate the entire visual DAG.
    payload.pop("intro", None)
    return _drop_visual_irrelevant_fields(payload)


def _clip_plan_mtime(
    run_dir: Path,
    plan: StoryPlan,
    plan_mtime: float,
    *,
    media_index: dict[Path, tuple[Path, ...]] | None = None,
) -> float:
    """Track only plan content that can change an existing shot video."""
    state_path = run_dir / CLIP_PLAN_STATE_PATH
    payload = plan.to_dict()
    # Cover, hook, and intro narration are produced on their own delivery
    # branch. They never enter a regular shot's H3 prompt or audio contract.
    payload.pop("intro", None)
    signature = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    state = _read_artifact_json(state_path)
    if isinstance(state, dict) and state.get("signature") == signature:
        try:
            return float(state.get("dependency_mtime") or plan_mtime)
        except (TypeError, ValueError):
            return plan_mtime

    if isinstance(state, dict):
        dependency_mtime = plan_mtime
    else:
        existing_mtimes = [
            path.stat().st_mtime
            for path in _media_directory_entries(run_dir / "clips", media_index)
            if path.suffix.lower() in VIDEO_EXTENSIONS
        ]
        dependency_mtime = min(existing_mtimes) if existing_mtimes else plan_mtime
    write_json(
        state_path,
        {
            "schema_version": 1,
            "signature": signature,
            "dependency_mtime": dependency_mtime,
            "source_plan_mtime": plan_mtime,
        },
    )
    return dependency_mtime


def _drop_visual_irrelevant_fields(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _drop_visual_irrelevant_fields(item)
            for key, item in value.items()
            if key not in {"duration_seconds", "continue_previous_clip_tail"}
        }
    if isinstance(value, list):
        return [_drop_visual_irrelevant_fields(item) for item in value]
    return value


def _sync_generation_requirements(run_dir: Path, config: dict[str, Any] | None) -> None:
    if not isinstance(config, dict):
        return
    path = run_dir / GENERATION_REQUIREMENTS_PATH
    saved = _read_artifact_json(path)
    payload = dict(saved) if isinstance(saved, dict) else {}
    raw = config.get("asset_reference_views")
    if isinstance(raw, dict):
        payload["asset_reference_views"] = {
            "enabled": bool(raw.get("enabled", False)),
            "subject_views": _normalized_reference_views(raw.get("subject_views")),
            "prop_views": _normalized_reference_views(raw.get("prop_views")),
        }
    i2v = config.get("i2v")
    if isinstance(i2v, dict):
        reference = i2v.get("dialogue_audio_reference")
        payload["character_voice_references"] = (
            isinstance(reference, dict) and bool(reference.get("enabled"))
            and _i2v_dialogue_reference_mode(i2v) == "character_voice"
        )
    if payload != saved:
        write_json(path, payload)


def _asset_reference_view_names(
    run_dir: Path,
    kind: str,
    *,
    media_index: dict[Path, tuple[Path, ...]] | None = None,
) -> list[str]:
    requirements = _read_artifact_json(run_dir / GENERATION_REQUIREMENTS_PATH)
    config = requirements.get("asset_reference_views") if isinstance(requirements, dict) else None
    if isinstance(config, dict):
        if not bool(config.get("enabled", False)):
            return []
        key = "subject_views" if kind == "subject" else "prop_views"
        return _normalized_reference_views(config.get(key))

    # Backfill older runs that predate persisted generation requirements.
    directory = run_dir / "assets" / ("subjects" if kind == "subject" else "props")
    inferred: list[str] = []
    for path in _media_directory_entries(directory, media_index):
        if "__" not in path.stem:
            continue
        view = path.stem.rsplit("__", 1)[-1].lower()
        if view in {"front", "side", "back"} and view not in inferred:
            inferred.append(view)
    return [view for view in ("front", "side", "back") if view in inferred]


def _normalized_reference_views(value: Any) -> list[str]:
    values = value if isinstance(value, list) else ["side", "back"]
    result: list[str] = []
    for item in values:
        view = str(item or "").strip().lower()
        if view in {"front", "side", "back"} and view not in result:
            result.append(view)
    return result


def _reference_view_artifacts(
    run_dir: Path,
    directory_name: str,
    kind: str,
    asset_id: str,
    views: list[str],
    plan_mtime: float,
    *,
    media_index: dict[Path, tuple[Path, ...]] | None = None,
) -> list[dict[str, Any]]:
    directory = run_dir / "assets" / directory_name
    records = []
    for view in views:
        view_id = f"{asset_id}__{view}"
        asset = _asset_record(
            run_dir,
            _find_by_stem(
                directory, view_id, IMAGE_EXTENSIONS, media_index=media_index
            ),
            f"{kind}_view",
            view_id,
        )
        records.append({"view": view, "status": _asset_status(asset, plan_mtime), "asset": asset})
    return records


def _checklist_artifact(
    run_dir: Path,
    plan: StoryPlan,
    subjects: list[dict[str, Any]],
    props: list[dict[str, Any]],
    scenes: list[dict[str, Any]],
    shots: list[dict[str, Any]],
    plan_mtime: float,
    *,
    media_index: dict[Path, tuple[Path, ...]] | None = None,
) -> dict[str, Any]:
    required_subjects = [item for item in subjects if item.get("asset_required")]
    required_props = [item for item in props if item.get("asset_required")]
    required_scenes = [item for item in scenes if item.get("asset_required")]
    subject_progress = _asset_stage_progress(required_subjects)
    prop_progress = _asset_stage_progress(required_props)
    scene_done = sum(1 for item in required_scenes if item.get("status") == "complete")
    scene_stale = sum(1 for item in required_scenes if item.get("status") == "stale")
    storyboard_done = sum(1 for item in shots if item.get("storyboard_status") == "complete")
    storyboard_stale = sum(1 for item in shots if item.get("storyboard_status") == "stale")
    clip_done = sum(1 for item in shots if item.get("clip_status") == "complete")
    clip_stale = sum(1 for item in shots if item.get("clip_status") == "stale")
    final_asset = _asset_record(
        run_dir,
        _find_latest_video(run_dir / "final", media_index=media_index),
        "final_video",
        run_dir.name,
    )
    final_dependency_mtime = max(
        [plan_mtime, *(float((item.get("clip") or {}).get("mtime") or 0) for item in shots)]
    )
    final_status = _asset_status(final_asset, final_dependency_mtime)
    if any(item.get("clip_status") != "complete" for item in shots) and final_status == "complete":
        final_status = "stale"
    stages = [
        _stage("plan", "策划", "create_plan", 1, 1, [STORY_PATH, SUBJECTS_PATH, PROPS_PATH, SCENES_PATH, SHOTS_PATH]),
        _stage(
            "subjects", "主体图", "generate_subject_images",
            subject_progress["expected"], subject_progress["done"], [SUBJECTS_PATH],
            stale=subject_progress["stale"], breakdown=subject_progress,
        ),
        _stage(
            "props", "道具图", "generate_prop_images",
            prop_progress["expected"], prop_progress["done"], [PROPS_PATH],
            stale=prop_progress["stale"], breakdown=prop_progress,
        ),
        _stage("scenes", "场景图", "generate_scene_images", len(required_scenes), scene_done, [SCENES_PATH], stale=scene_stale),
        _stage("storyboards", "分镜图", "generate_storyboard_images", len(plan.shots), storyboard_done, [SHOTS_PATH], stale=storyboard_stale),
        _stage("clips", "片段视频", "generate_clip_videos", len(plan.shots), clip_done, [SHOTS_PATH], stale=clip_stale),
        _stage("final", "最终视频", "compose_final_video", 1, 1 if final_status == "complete" else 0, ["final/"]),
    ]
    return {
        "schema_version": 1,
        "run_id": run_dir.name,
        "updated_at": time.time(),
        "stages": stages,
        "next": _next_step(stages),
        "final_video": final_asset,
        "final_status": final_status,
        "asset_policy": asset_policy_payload(plan),
        "artifact_paths": _artifact_paths(),
    }


def _empty_checklist(run_dir: Path) -> dict[str, Any]:
    stages = [
        _stage("plan", "策划", "create_plan", 1, 0, ["plan.json", "plan.md"]),
        _stage("subjects", "主体图", "generate_subject_images", 0, 0, [SUBJECTS_PATH], block_when_empty=True),
        _stage("props", "道具图", "generate_prop_images", 0, 0, [PROPS_PATH], block_when_empty=True),
        _stage("scenes", "场景图", "generate_scene_images", 0, 0, [SCENES_PATH], block_when_empty=True),
        _stage("storyboards", "分镜图", "generate_storyboard_images", 0, 0, [SHOTS_PATH], block_when_empty=True),
        _stage("clips", "片段视频", "generate_clip_videos", 0, 0, [SHOTS_PATH], block_when_empty=True),
        _stage("final", "最终视频", "compose_final_video", 0, 0, ["final/"], block_when_empty=True),
    ]
    return {
        "schema_version": 1,
        "run_id": run_dir.name,
        "updated_at": time.time(),
        "stages": stages,
        "next": _next_step(stages),
        "final_video": None,
        "artifact_paths": _artifact_paths(),
    }


def _stage(
    stage: str,
    label: str,
    tool: str,
    expected: int,
    done: int,
    artifacts: list[str],
    *,
    stale: int = 0,
    block_when_empty: bool = False,
    breakdown: dict[str, int] | None = None,
) -> dict[str, Any]:
    status = "complete" if expected > 0 and done >= expected else "pending"
    if stale:
        status = "stale"
    if expected == 0:
        status = "blocked" if block_when_empty and stage != "plan" else "complete"
    result = {
        "stage": stage,
        "label": label,
        "tool": tool,
        "expected": expected,
        "done": min(done, expected) if expected else done,
        "stale": stale,
        "status": status,
        "artifacts": artifacts,
    }
    if breakdown:
        result["breakdown"] = breakdown
    return result


def _asset_stage_progress(items: list[dict[str, Any]]) -> dict[str, int]:
    main_statuses = [str(item.get("status") or "pending") for item in items]
    view_statuses = [
        str(view.get("status") or "pending")
        for item in items
        for view in (item.get("reference_views") or [])
        if isinstance(view, dict)
    ]
    return {
        "expected": len(main_statuses) + len(view_statuses),
        "done": sum(status == "complete" for status in main_statuses + view_statuses),
        "stale": sum(status == "stale" for status in main_statuses + view_statuses),
        "main_expected": len(main_statuses),
        "main_done": sum(status == "complete" for status in main_statuses),
        "view_expected": len(view_statuses),
        "view_done": sum(status == "complete" for status in view_statuses),
    }


def _next_step(stages: list[dict[str, Any]]) -> dict[str, Any]:
    for stage in stages:
        if stage.get("status") != "complete":
            stale = int(stage.get("stale") or 0)
            reason = f"{stage.get('label', '')} {stage.get('done', 0)}/{stage.get('expected', 0)}"
            if stale:
                reason = f"{reason}，stale {stale}"
            return {
                "stage": stage.get("stage", ""),
                "label": stage.get("label", ""),
                "tool": stage.get("tool", ""),
                "reason": reason,
            }
    return {"stage": "", "label": "", "tool": "", "reason": "all stages complete"}


def _artifact_paths() -> dict[str, str]:
    return {
        "story": STORY_PATH,
        "subjects": SUBJECTS_PATH,
        "props": PROPS_PATH,
        "scenes": SCENES_PATH,
        "shots": SHOTS_PATH,
        "checklist": CHECKLIST_PATH,
        "asset_policy": ASSET_POLICY_PATH,
        "generation_requirements": GENERATION_REQUIREMENTS_PATH,
        "production_graph": GRAPH_PATH,
        "pipeline_contract": "artifacts/pipeline_contract.json",
        "tool_contracts": "artifacts/tool_contracts.json",
        "decision_log": "artifacts/decision_log.json",
    }


def _build_media_index(run_dir: Path) -> dict[Path, tuple[Path, ...]]:
    directories = (
        run_dir / "assets" / "subjects",
        run_dir / "assets" / "props",
        run_dir / "assets" / "scenes",
        run_dir / "storyboard",
        run_dir / "clips",
        run_dir / "audio",
        run_dir / "audio" / "voice_references",
        run_dir / "final",
    )
    return {
        directory: _media_directory_entries(directory, None)
        for directory in directories
    }


def _media_directory_entries(
    directory: Path,
    media_index: dict[Path, tuple[Path, ...]] | None,
) -> tuple[Path, ...]:
    if media_index is not None:
        return media_index.get(directory, ())
    if not directory.exists():
        return ()
    return tuple(sorted(path for path in directory.iterdir() if path.is_file()))


def _find_by_stem(
    directory: Path,
    stem: str,
    extensions: set[str],
    *,
    media_index: dict[Path, tuple[Path, ...]] | None = None,
) -> Path | None:
    for path in _media_directory_entries(directory, media_index):
        if media_file_stem(path) == stem and _matches_media_extension(path, extensions):
            return path
    return None


def _find_indexed_assets(
    directory: Path,
    asset_id: str,
    extensions: set[str],
    *,
    media_index: dict[Path, tuple[Path, ...]] | None = None,
) -> list[Path]:
    matches = []
    for path in _media_directory_entries(directory, media_index):
        if not _matches_media_extension(path, extensions):
            continue
        if _asset_id_from_path(path) == asset_id:
            matches.append(path)
    return matches


def _find_latest_video(
    directory: Path,
    *,
    media_index: dict[Path, tuple[Path, ...]] | None = None,
) -> Path | None:
    videos = [
        path
        for path in _media_directory_entries(directory, media_index)
        if _matches_media_extension(path, VIDEO_EXTENSIONS)
    ]
    if not videos:
        return None
    bgm_videos = [path for path in videos if "_bgm" in path.stem]
    return max(bgm_videos or videos, key=lambda path: path.stat().st_mtime)


def _asset_record(run_dir: Path, path: Path | None, kind: str, asset_id: str) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    info = path.stat()
    record: dict[str, Any] = {
        "id": asset_id,
        "kind": kind,
        "path": str(path.relative_to(run_dir)),
        "size": info.st_size,
        "mtime": media_modified_at(path, info),
    }
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        record["media_type"] = "image"
    elif _matches_media_extension(path, VIDEO_EXTENSIONS):
        record["media_type"] = "video"
    elif _matches_media_extension(path, AUDIO_EXTENSIONS):
        record["media_type"] = "audio"
    for field, sidecar_suffix in (
        ("prompt", ".prompt.txt"),
        ("director_prompt", ".director.prompt.txt"),
        ("prompt_preview", ".official_preview.prompt.txt"),
    ):
        sidecar = path.with_suffix(path.suffix + sidecar_suffix)
        if sidecar.exists() and sidecar.stat().st_size < 200_000:
            record[field] = sidecar.read_text(encoding="utf-8")
            record[f"{field}_path"] = str(sidecar.relative_to(run_dir))
    return record


def _asset_status(asset: dict[str, Any] | None, plan_mtime: float) -> str:
    if not asset:
        return "pending"
    return "complete" if float(asset.get("mtime") or 0) >= plan_mtime else "stale"


def _path_mtime(path: Path | None) -> float:
    return media_modified_at(path, path.stat()) if path is not None and path.exists() else 0.0


def _asset_id_from_path(path: Path) -> str:
    stem = media_file_stem(path)
    parts = stem.split("_", 1)
    return parts[1] if len(parts) == 2 and parts[0].isdigit() else stem


def media_file_stem(path: Path) -> str:
    name = path.name
    lowered = name.lower()
    for suffix in (*MOCK_VIDEO_SUFFIXES, *MOCK_AUDIO_SUFFIXES):
        if lowered.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def _matches_media_extension(path: Path, extensions: set[str]) -> bool:
    suffix = path.suffix.lower()
    if suffix in extensions:
        return True
    lowered = path.name.lower()
    if extensions == VIDEO_EXTENSIONS:
        return lowered.endswith(MOCK_VIDEO_SUFFIXES)
    if extensions == AUDIO_EXTENSIONS:
        return lowered.endswith(MOCK_AUDIO_SUFFIXES)
    return False
