from __future__ import annotations

import time
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any

from shortdrama_pipeline.core.io_utils import ensure_dir, read_json, write_json


DECISION_LOG_REL_PATH = "artifacts/decision_log.json"
PIPELINE_CONTRACT_REL_PATH = "artifacts/pipeline_contract.json"
TOOL_CONTRACTS_REL_PATH = "artifacts/tool_contracts.json"


_PIPELINE_CONTRACT: dict[str, Any] = {
    "schema_version": 1,
    "name": "shortdrama-image-to-video",
    "mode": "agentic_contract",
    "goal": "Generate a short-drama video from a user brief using canonical artifacts and explicit tools.",
    "principles": [
        "The agent chooses tools from the registered menu, but must use artifacts as progress evidence.",
        "Do not treat checklist.next.tool as a hard command; treat it as derived state to consider.",
        "Do not silently change the delivery promise, provider family, BGM policy, or generation scope.",
        "Run pending assets at the configured concurrency by default; use sample-only generation only when the user explicitly requests a preview.",
    ],
    "delivery_promise_types": {
        "generated_motion": {
            "description": "Storyboard/keyframe images become per-shot generated video clips, then final composition.",
            "still_fallback_allowed": False,
            "completion_condition": "final_video exists and clips are complete",
        },
        "still_animatic": {
            "description": "Images/slides are composed into a video-like animatic.",
            "still_fallback_allowed": True,
            "completion_condition": "final_video exists",
        },
        "planning_only": {
            "description": "Only planning artifacts are requested.",
            "still_fallback_allowed": True,
            "completion_condition": "plan.json exists",
        },
    },
    "stages": [
        {
            "stage": "plan",
            "label": "策划",
            "tools": ["create_plan", "create_series_episode"],
            "required_artifacts": [],
            "produces": [
                "plan.json",
                "plan.md",
                "artifacts/story.json",
                "artifacts/subjects.json",
                "artifacts/props.json",
                "artifacts/scenes.json",
                "artifacts/shots.json",
            ],
            "success_criteria": [
                "完整策划目标只有在策划任务成功并写出 plan.json 后才算完成。",
                "每个主体/道具/场景/分镜都有稳定 id，可被后续素材阶段引用。",
                "shot_count 和用户目标一致，除非用户批准修改范围。",
            ],
            "review_focus": [
                "主体、道具、场景和分镜引用关系完整。",
                "分镜有清楚动作、构图、主体/道具/场景引用。",
                "用户要求动漫化/改编时忠实保留其明确指定的虚构人物、关系、场景与核心事件；避免大段逐字对白和逐镜画面复制，但不得用无关原创故事替代。",
            ],
            "human_approval_default": False,
            "sample_gate": {"enabled": False},
        },
        {
            "stage": "reference_assets",
            "label": "参考素材并发波次",
            "tools": ["generate_reference_assets"],
            "required_artifacts": ["plan.json"],
            "produces": ["assets/subjects/*", "assets/props/*", "assets/scenes/*"],
            "success_criteria": [
                "人物、道具和场景参考素材均达到策划清单要求。",
                "各类别失败可独立重试，不阻塞其他类别完成。",
            ],
            "review_focus": ["人物一致性", "道具可辨识度", "场景空间与光照一致性"],
            "human_approval_default": False,
            "sample_gate": {"enabled": False},
        },
        {
            "stage": "subjects",
            "label": "主体图",
            "tools": ["generate_subject_images"],
            "required_artifacts": ["plan.json", "artifacts/subjects.json"],
            "produces": ["assets/subjects/*"],
            "success_criteria": [
                "对策划中的全部主体生成并保存独立参考图；reference_count 只影响复用优先级。",
                "每个需要保存的单人角色默认只生成一张四视图设定板，包含面部特写、全身正面、左侧面和背面；群体角色生成一张正面全身阵容设定板。",
                "同一张设定板内的角色身份、服装、比例和独特标记保持一致，后续分镜只提取身份而不复制网格。",
            ],
            "review_focus": ["身份一致性", "单人四视图或群体阵容设定板是否完整可辨认", "是否符合 plan 中的 visual_spec"],
            "human_approval_default": False,
            "sample_gate": {
                "enabled": False,
                "recommended_when_expected_gte": 2,
                "sample_count": 1,
                "reason": "主体设计会影响全部后续分镜，先确认一组样张可减少整批返工。",
            },
        },
        {
            "stage": "props",
            "label": "道具图",
            "tools": ["generate_prop_images"],
            "required_artifacts": ["plan.json", "artifacts/props.json"],
            "produces": ["assets/props/*"],
            "success_criteria": [
                "对策划中的全部道具生成并保存独立参考图；reference_count 只影响复用优先级。",
                "每个需要保存的关键道具默认只生成一张六视图设定板。",
                "同一张设定板内的道具形状、颜色、材质、比例和正反面结构保持一致。",
            ],
            "review_focus": ["单张六视图设定板完整性", "道具可读性", "后续分镜引用可用性"],
            "human_approval_default": False,
            "sample_gate": {
                "enabled": False,
                "recommended_when_expected_gte": 4,
                "sample_count": 1,
                "reason": "道具批量多，先跑一个样例能验证三视图提示词是否稳定。",
            },
        },
        {
            "stage": "scenes",
            "label": "场景图",
            "tools": ["generate_scene_images"],
            "required_artifacts": ["plan.json", "artifacts/scenes.json"],
            "produces": ["assets/scenes/*"],
            "success_criteria": [
                "对策划中的全部场景生成并保存独立参考图；reference_count 只影响复用优先级。",
                "需要保存的场景图清楚呈现地点、时间、氛围和可复用空间锚点。",
                "每个需要保存的场景默认只生成一张四视角空间设定板，四格保持同一空间结构。",
            ],
            "review_focus": ["场景可识别性", "空间连续性", "是否支持后续镜头调度"],
            "human_approval_default": False,
            "sample_gate": {
                "enabled": False,
                "recommended_when_expected_gte": 4,
                "sample_count": 1,
                "reason": "场景风格不准会污染后续全部分镜图。",
            },
        },
        {
            "stage": "storyboards",
            "label": "分镜图",
            "tools": ["generate_storyboard_images"],
            "required_artifacts": ["plan.json", "artifacts/shots.json", "assets/subjects/*", "assets/scenes/*"],
            "produces": ["storyboard/*"],
            "success_criteria": [
                "每张图满足 required_reference_ids 的硬可见要求，并使用所有相关主体、道具和场景的独立参考资产。",
                "图像是单个完成镜头，不是拼贴、设定表、UI 或多格漫画。",
            ],
            "review_focus": ["引用主体是否都可见", "动作瞬间是否明确", "构图是否可转视频"],
            "human_approval_default": False,
            "sample_gate": {
                "enabled": False,
                "recommended_when_expected_gte": 3,
                "sample_count": 1,
                "reason": "分镜图最容易因主体过多或参考图冲突返工。",
            },
        },
        {
            "stage": "clips",
            "label": "片段视频",
            "tools": ["generate_clip_videos"],
            "required_artifacts": ["plan.json", "storyboard/*"],
            "produces": ["clips/*", "audio/*"],
            "success_criteria": ["每个分镜都有可播放片段，片段长度与分镜计划接近。"],
            "review_focus": ["动作是否延续分镜", "主体身份是否崩坏", "音频/字幕是否存在且同步"],
            "human_approval_default": False,
            "sample_gate": {
                "enabled": False,
                "recommended_when_expected_gte": 3,
                "sample_count": 1,
                "reason": "视频生成成本高，先跑一个片段验证运动风格。",
            },
        },
        {
            "stage": "final",
            "label": "最终拼接",
            "tools": ["compose_final_video"],
            "required_artifacts": ["clips/*"],
            "produces": ["final/*", "manifest.json"],
            "success_criteria": [
                "默认跟随配置交付 final_video；如果 BGM 启用且混音成功，final_video 应指向 BGM 版本，同时保留 final_video_without_bgm。",
                "最终视频可播放，时长和片段总时长一致。",
            ],
            "review_focus": ["是否存在最终视频", "是否误把 BGM 版当默认展示", "缺片段时必须失败而不是静默跳过"],
            "human_approval_default": False,
            "sample_gate": {"enabled": False},
        },
    ],
}


_TOOL_CONTRACT_OVERRIDES: dict[str, dict[str, Any]] = {
    "patch_plan": {"capability": "planning_edit", "runtime": "local", "cost_risk": "none", "best_for": ["safe structured edits"]},
    "create_plan": {"capability": "planning", "runtime": "api", "cost_risk": "medium", "best_for": ["complete single-pass planning"]},
    "create_series_episode": {"capability": "planning", "runtime": "api", "cost_risk": "medium", "best_for": ["new episode with pinned shared assets"]},
    "generate_reference_assets": {"capability": "image_generation", "runtime": "api", "cost_risk": "medium", "sample_gate": False, "best_for": ["concurrent subject, prop, and scene generation"]},
    "generate_subject_images": {"capability": "image_generation", "runtime": "api", "cost_risk": "medium", "sample_gate": True},
    "generate_prop_images": {"capability": "image_generation", "runtime": "api", "cost_risk": "medium", "sample_gate": True},
    "generate_scene_images": {"capability": "image_generation", "runtime": "api", "cost_risk": "medium", "sample_gate": True},
    "generate_storyboard_images": {"capability": "image_generation", "runtime": "api", "cost_risk": "high", "sample_gate": True},
    "generate_clip_videos": {"capability": "video_generation", "runtime": "api", "cost_risk": "high", "sample_gate": True},
    "compose_final_video": {"capability": "composition", "runtime": "local", "cost_risk": "none", "best_for": ["final assembly"]},
    "generate_full": {"capability": "orchestration", "runtime": "mixed", "cost_risk": "high", "best_for": ["explicit monolithic run"]},
    "regenerate_subject_image": {"capability": "image_regeneration", "runtime": "api", "cost_risk": "medium"},
    "regenerate_prop_image": {"capability": "image_regeneration", "runtime": "api", "cost_risk": "medium"},
    "regenerate_scene_image": {"capability": "image_regeneration", "runtime": "api", "cost_risk": "medium"},
    "regenerate_storyboard_image": {"capability": "image_regeneration", "runtime": "api", "cost_risk": "high"},
    "rebuild_clip": {"capability": "video_regeneration", "runtime": "api", "cost_risk": "high"},
    "get_status": {"capability": "inspection", "runtime": "local", "cost_risk": "none"},
    "list_runs": {"capability": "inspection", "runtime": "local", "cost_risk": "none"},
    "list_series": {"capability": "inspection", "runtime": "local", "cost_risk": "none"},
    "read_file": {"capability": "workspace_inspection", "runtime": "local", "cost_risk": "none"},
    "read_json": {"capability": "workspace_inspection", "runtime": "local", "cost_risk": "none"},
    "write_json": {"capability": "workspace_edit", "runtime": "local", "cost_risk": "none"},
    "list_files": {"capability": "workspace_inspection", "runtime": "local", "cost_risk": "none"},
    "glob_files": {"capability": "workspace_inspection", "runtime": "local", "cost_risk": "none"},
    "search_text": {"capability": "workspace_inspection", "runtime": "local", "cost_risk": "none"},
}


def pipeline_contract() -> dict[str, Any]:
    return deepcopy(_PIPELINE_CONTRACT)


def stage_contract(stage: str) -> dict[str, Any]:
    normalized = str(stage or "").strip()
    for item in _PIPELINE_CONTRACT["stages"]:
        if item.get("stage") == normalized:
            return deepcopy(item)
    return {}


def tool_contracts() -> dict[str, Any]:
    from shortdrama_pipeline.agent.tools import available_tools, is_background_job_tool

    contracts: list[dict[str, Any]] = []
    for tool in available_tools():
        name = str(tool.get("name") or "")
        override = dict(_TOOL_CONTRACT_OVERRIDES.get(name) or {})
        contracts.append(
            {
                "name": name,
                "description": tool.get("description", ""),
                "input_schema": tool.get("input_schema", {}),
                "parameters": tool.get("parameters", []),
                "background_job": is_background_job_tool(name),
                "capability": override.pop("capability", "generic"),
                "runtime": override.pop("runtime", "local"),
                "cost_risk": override.pop("cost_risk", "unknown"),
                "supports_sample_gate": bool(override.pop("sample_gate", False)),
                **override,
            }
        )
    return {"schema_version": 1, "tools": contracts}


def sync_contract_artifacts(run_dir: Path) -> dict[str, Any]:
    artifact_dir = ensure_dir(Path(run_dir) / "artifacts")
    contract = pipeline_contract()
    tools = tool_contracts()
    write_json(artifact_dir / "pipeline_contract.json", contract)
    write_json(artifact_dir / "tool_contracts.json", tools)
    return {"pipeline_contract": contract, "tool_contracts": tools}


def read_decision_log(run_dir: Path) -> dict[str, Any]:
    path = Path(run_dir) / DECISION_LOG_REL_PATH
    if not path.exists():
        return {"schema_version": 1, "decisions": []}
    try:
        data = read_json(path)
    except Exception:
        return {"schema_version": 1, "decisions": []}
    if not isinstance(data, dict):
        return {"schema_version": 1, "decisions": []}
    decisions = data.get("decisions") if isinstance(data.get("decisions"), list) else []
    return {"schema_version": int(data.get("schema_version") or 1), "decisions": decisions}


def append_decision_log(
    run_dir: Path,
    *,
    category: str,
    subject: str,
    choice: str,
    reason: str,
    options_considered: list[dict[str, Any]] | None = None,
    confidence: float = 0.7,
    user_visible: bool = False,
    source: str = "agent",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    log = read_decision_log(run_dir)
    entry = {
        "decision_id": uuid.uuid4().hex[:12],
        "created_at": time.time(),
        "category": str(category or "general"),
        "subject": str(subject or ""),
        "choice": str(choice or ""),
        "reason": str(reason or ""),
        "options_considered": list(options_considered or []),
        "confidence": max(0.0, min(float(confidence), 1.0)),
        "user_visible": bool(user_visible),
        "source": str(source or "agent"),
    }
    if metadata:
        entry["metadata"] = metadata
    decisions = log.setdefault("decisions", [])
    decisions.append(entry)
    log["updated_at"] = time.time()
    path = run_dir / DECISION_LOG_REL_PATH
    ensure_dir(path.parent)
    write_json(path, log)
    return entry


def delivery_promise(promise_type: str = "generated_motion") -> dict[str, Any]:
    """Describe an explicit delivery mode, never infer it from story text."""
    modes = _PIPELINE_CONTRACT['delivery_promise_types']
    if promise_type not in modes:
        raise ValueError(f'Unknown delivery_promise_type: {promise_type!r}')
    return {'type': promise_type, **deepcopy(modes[promise_type])}


def sample_gate_recommendations(checklist: dict[str, Any]) -> list[dict[str, Any]]:
    stages = checklist.get("stages") if isinstance(checklist.get("stages"), list) else []
    by_stage = {str(item.get("stage") or ""): item for item in stages if isinstance(item, dict)}
    recommendations: list[dict[str, Any]] = []
    for contract in _PIPELINE_CONTRACT["stages"]:
        stage = str(contract.get("stage") or "")
        gate = contract.get("sample_gate") if isinstance(contract.get("sample_gate"), dict) else {}
        if not gate.get("enabled"):
            continue
        state = by_stage.get(stage) or {}
        expected = int(state.get("expected") or 0)
        done = int(state.get("done") or 0)
        threshold = int(gate.get("recommended_when_expected_gte") or 0)
        if expected >= threshold and done == 0:
            recommendations.append(
                {
                    "stage": stage,
                    "label": contract.get("label", stage),
                    "tool": (contract.get("tools") or [""])[0],
                    "sample_count": int(gate.get("sample_count") or 1),
                    "reason": gate.get("reason", ""),
                }
            )
    return recommendations
