from __future__ import annotations

import json
import math
import base64
import io
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from shortdrama_pipeline.core.io_utils import ensure_dir, read_json, write_json
from shortdrama_pipeline.core.usage import api_usage_from_response
from .spatial_qa import evaluate_storyboard_space, merge_spatial_assessment
from .scene_review import (
    panel_review_required, parse_scene_views, scene_judge_prompt,
    scene_view_blocks, validate_scene_repair_scope,
)
from .prop_review import prop_panel_review_required, parse_prop_views, prop_judge_prompt, validate_prop_repair_scope
from .image_contract import (
    STORYBOARD_REFERENCE_AUTHORITY, SHOT_TEXT_VISIBILITY_GUIDANCE,
    ground_storyboard_review, storyboard_judge_prompt,
)
from .asset_policy import (
    PROP_SIX_VIEW_LAYOUT, PROP_TEXT_REVIEW_RULE, SCENE_FOUR_VIEW_LAYOUT, SCENE_EMPTY_SCOPE, SCENE_TEXT_RULE,
    prop_view_repair_text,
    PROP_PROJECTION_RULE,
)


def parallel_workers(config: dict[str, Any], stage: str, item_count: int) -> int:
    if item_count <= 1:
        return 1
    parallel = config.get("parallel") if isinstance(config.get("parallel"), dict) else {}
    image_cfg = config.get("image") if isinstance(config.get("image"), dict) else {}
    candidates = [
        parallel.get(f"{stage}_workers"),
        parallel.get("image_workers") if stage in {"subjects", "props", "scenes", "storyboards"} else None,
        image_cfg.get("parallel_workers"),
        config.get(f"{stage}_parallel_workers"),
    ]
    for value in candidates:
        if value is None:
            continue
        try:
            return max(1, min(int(value), item_count))
        except (TypeError, ValueError):
            continue
    return 1


def image_evaluation_enabled(config: dict[str, Any]) -> bool:
    evaluation = config.get("evaluation")
    if isinstance(evaluation, dict):
        return bool(evaluation.get("enabled", True))
    return True


def semantic_evaluation_enabled(config: dict[str, Any]) -> bool:
    evaluation = config.get("evaluation") if isinstance(config.get("evaluation"), dict) else {}
    return bool(evaluation.get("semantic_enabled", False))


def _semantic_model_supports_temperature(model: str) -> bool:
    """Return false for reasoning endpoints that reject sampling controls."""
    normalized = str(model or "").strip().casefold()
    return re.search(
        r"(?:^|[/_-])(?:gpt-(?:5|6)(?:[._-]|$)|o[134](?:[._-]|$))",
        normalized,
    ) is None


def image_retry_limit(config: dict[str, Any]) -> int:
    from shortdrama_pipeline.core.retry_policy import retry_limit
    evaluation = config.get("evaluation") if isinstance(config.get("evaluation"), dict) else {}
    image_cfg = config.get("image") if isinstance(config.get("image"), dict) else {}
    for value in (evaluation.get("image_retry_attempts"), image_cfg.get("quality_retry_attempts")):
        if value is None:
            continue
        try:
            return retry_limit(value)
        except (TypeError, ValueError):
            continue
    return retry_limit()


def image_min_bytes(config: dict[str, Any]) -> int:
    evaluation = config.get("evaluation") if isinstance(config.get("evaluation"), dict) else {}
    try:
        return max(128, int(evaluation.get("image_min_bytes", 1024)))
    except (TypeError, ValueError):
        return 1024


def image_repair_instruction(evaluation: dict[str, Any]) -> str:
    semantic = evaluation.get("semantic") if isinstance(evaluation, dict) and isinstance(evaluation.get("semantic"), dict) else {}
    from .image_review import is_llm_review
    if is_llm_review(semantic):
        return str(semantic.get('repair_instruction') or (semantic.get('repair_plan') or {}).get('change') or '')
    plan = storyboard_repair_plan(evaluation) if semantic.get("status") == "fail" else None
    if plan and plan.get("requirement_ids"):
        # The merged, grounded scope supersedes individual judges' suggestions.
        # In particular, an identity-only "keep standing unchanged" instruction
        # must not freeze a world position rejected by the spatial review.
        if plan["mode"] == "input_conflict":
            return "质量重试指令：先修复原首帧与空间要求的输入矛盾，不要靠重画图片解决。"
        targets = "、".join(plan["target_ids"])
        if plan["mode"] == "reframe":
            return (f"质量重试指令：整帧修复：{targets}。按原首帧修复构图与站位等已判错内容，"
                    "允许调整错误机位和落点；保留未受影响的身份、服装及首帧时序。")
        return (f"质量重试指令：局部修复：{targets}。仅按原首帧修复目标的身份、状态或数量，"
                "保留无关画面，不新增姿态或事件。")
    repairs = semantic.get("repair_instructions")
    if isinstance(repairs, list):
        texts = [str(item.get("text") or "").strip() for item in repairs if isinstance(item, dict)]
        texts = list(dict.fromkeys(text for text in texts if text))[:2]
        if texts:
            # Keep the primary failure first, with a bounded slot for the
            # independent reference check. Never grow with retry count.
            return "质量重试指令：" + " ".join(_compact_repair_text(text, limit=70) for text in texts)
    hard_fail = _string_list(semantic.get("hard_fail")) if semantic else []
    repair = str(semantic.get("repair_instruction") or "").strip()
    if repair:
        return "质量重试指令：" + _compact_repair_text(repair)
    issues = evaluation.get("issues") if isinstance(evaluation, dict) else []
    if not issues and semantic:
        issues = semantic.get("issues") if isinstance(semantic.get("issues"), list) else []
    primary_issue = hard_fail[0] if hard_fail else (
        str(issues[0]) if isinstance(issues, list) and issues else str(issues or "")
    )
    return (
        "质量重试指令：重新生成清晰完整的视觉图像，只修复首要失败项："
        f"{_compact_repair_text(primary_issue or '画面与原始目标不一致', limit=100)}"
    )


def storyboard_repair_plan(evaluation: dict[str, Any]) -> dict[str, Any] | None:
    """Read a bounded local plan without guessing regions or rewriting facts."""
    semantic = evaluation.get("semantic") or {}
    raw = semantic.get("repair_plan")
    from .image_review import is_llm_review
    if is_llm_review(semantic):
        return raw if isinstance(raw, dict) else None
    if not isinstance(raw, dict) or raw.get("mode") not in {"local", "reframe", "input_conflict"}:
        return None
    ids = raw.get("target_ids")
    if (not isinstance(ids, list) or len(ids) > 4
            or any(not isinstance(sid, str) or not sid.strip() or len(sid) > 80 for sid in ids)):
        return None
    result = {"mode": raw["mode"], "target_ids": list(dict.fromkeys(ids))}
    for key, limit in (("region", 24), ("change", 80), ("keep", 40)):
        text = raw.get(key)
        if not isinstance(text, str) or len(text) > limit or (key == "change" and not text.strip()):
            return None
        result[key] = text.strip()
    requirement_ids = raw.get("requirement_ids")
    if requirement_ids is not None:
        if not isinstance(requirement_ids, list) or any(
                not isinstance(key, str) or not key.strip() or len(key) > 160 for key in requirement_ids):
            return None
        result["requirement_ids"] = list(dict.fromkeys(requirement_ids))
    return result


def _compact_repair_text(value: Any, *, limit: int = 140) -> str:
    text = " ".join(str(value or "").split()).strip()
    if len(text) <= limit:
        return text.rstrip("。；; ") + "。"
    # A soft size target must never remove a trailing negation, side or
    # ownership word. Finish the clause crossing the target instead of
    # turning a truncated fragment into an apparently complete instruction.
    # Commas and semicolons may introduce an essential contrast ("not ...")
    # and therefore are not safe endpoints either.
    boundary = re.search(r"[。！？!?]|\.(?=\s|$)", text[max(0, limit - 1):])
    end = max(0, limit - 1) + boundary.end() if boundary else len(text)
    return text[:end].rstrip("，,；;。 .") + "。"


def evaluate_image_asset(path: Path, *, kind: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    issues: list[str] = []
    warnings: list[str] = []
    result: dict[str, Any] = {
        "kind": kind,
        "path": str(path),
        "created_at": time.time(),
        "status": "pass",
        "issues": issues,
        "warnings": warnings,
    }
    if not path.exists():
        issues.append("file_missing")
    elif not path.is_file():
        issues.append("not_a_file")
    else:
        size = path.stat().st_size
        result["bytes"] = size
        if size == 0:
            issues.append('empty_image_file')
        suffix = path.suffix.lower()
        if suffix == ".json":
            issues.append("json_written_instead_of_image")
        elif suffix in {".png", ".jpg", ".jpeg", ".webp"}:
            _inspect_bitmap(path, result, issues, warnings)
        elif suffix == ".svg":
            _inspect_svg(path, result, issues, warnings)
        else:
            warnings.append(f"unknown_image_extension:{suffix or '<none>'}")
    result["status"] = "fail" if issues else "pass"
    return result


def evaluate_intro_native_captions(
    frames: list[Path], *, config: dict[str, Any], opening_frame: Path | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check clean animation before adding narration captions; never judge the title card."""
    if opening_frame is not None:
        from shortdrama_pipeline.media.video_identity_review import evaluate_video_frames
        return evaluate_video_frames(frames, opening_frame=opening_frame,
            metadata=metadata or {}, config=config, check_captions=True)
    evaluation = config.get("evaluation") or {}
    if not semantic_evaluation_enabled(config):
        return {"status": "skipped", "reason": "semantic_evaluation_disabled"}
    api_key = os.environ.get(str(evaluation.get("semantic_api_key_env") or
                                evaluation.get("api_key_env") or "SHORTDRAMA_PROVIDER_API_KEY"), "")
    if not api_key:
        raise RuntimeError("intro caption check requires the configured vision API key")
    content = [{"type": "text", "text": (
        "这些是尚未添加字幕的片头动画采样帧，不含封面标题卡。只检查模型擅自生成的叠加文字："
        "对白字幕、动作说明、翻译、乱码字幕、悬浮聊天气泡或画外通知条属于 unwanted_caption。"
        "真实附着在物件或屏幕上的文字属于场景内容，允许保留；只报实际清楚可见的字，不猜模糊纹理。"
        '返回 JSON：{"unwanted_caption":false,"evidence":"若有字幕，抄录可见文字并注明第几帧，否则空串"}。'
    )}] + [{"type": "image_url", "image_url": {"url": _image_data_url(path, evaluation)}}
          for path in frames]
    from shortdrama_pipeline.core.retry_policy import attempt_limit
    for attempt in range(attempt_limit()):
        # An invalid reviewer answer rechecks the same frames within budget. It is not
        # evidence that a new video should be drawn.
        data, error, _status = _post_semantic_judge_json(
            {"model": evaluation.get("semantic_model") or evaluation.get("model") or "openai/openai/gpt-6.1-sol",
             "messages": [{"role": "user", "content": content}], "max_tokens": 512 * (attempt + 1),
             "response_format": {"type": "json_object"}},
            endpoint=str(evaluation.get("semantic_endpoint") or ""), api_key=api_key,
            timeout_seconds=60, max_retries=0,
        )
        try:
            parsed = _parse_json_object(_extract_response_text(data)) if data is not None else {}
        except (ValueError, TypeError):
            parsed = {}
        if (type(parsed.get('unwanted_caption')) is bool
                and (not parsed['unwanted_caption'] or isinstance(parsed.get('evidence'), str)
                     and bool(parsed['evidence'].strip()))):
            return {"status": "fail" if parsed["unwanted_caption"] else "pass",
                    "issues": ['unexpected_native_overlay'] if parsed['unwanted_caption'] else [],
                    "evidence": str(parsed.get("evidence") or "")[:400],
                    "sampled_frames": len(frames), 'judge_attempts': attempt + 1}
    raise RuntimeError(f"intro caption check returned no valid verdict: {type(error).__name__}")


def evaluate_cover_title_text(
    path: Path,
    *,
    expected_title: str,
    expected_action: str = "",
    expected_supporting_fact: str = "",
    expected_emphasis: str = "",
    expected_lines: list[str] | None = None,
    config: dict[str, Any],
    metadata: dict[str, Any] | None = None,
    reference_images: list[Path] | None = None,
    reference_manifest: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Covers use the same LLM-authored review, not a separate fixed rubric."""
    from .image_review import cover_review_metadata
    evaluation = config.get('evaluation') or {}
    if not semantic_evaluation_enabled(config) or not evaluation.get('cover_text_qa_enabled', True):
        return {'status': 'skipped', 'reason': 'cover_review_disabled', 'issues': []}, []
    inputs = cover_review_metadata(metadata or {}, title=expected_title, action=expected_action,
        supporting_fact=expected_supporting_fact, emphasis=expected_emphasis, lines=expected_lines)
    report, usage = evaluate_image_semantics(path, prompt=expected_action, kind='cover',
        metadata=inputs, config=config, reference_images=reference_images, reference_manifest=reference_manifest)
    return {**(report or {}), 'expected_title': expected_title, 'expected_action': expected_action,
            'expected_supporting_fact': expected_supporting_fact}, usage




def evaluate_image_semantics(
    path: Path,
    *,
    prompt: str,
    kind: str,
    metadata: dict[str, Any],
    config: dict[str, Any],
    reference_images: list[Path] | None = None,
    reference_manifest: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """All live semantic checks use the frozen LLM-authored acceptance plan."""
    from .image_review import evaluate_llm_image_review
    return evaluate_llm_image_review(path, prompt=prompt, kind=kind, metadata=metadata,
        config=config, reference_images=reference_images, reference_manifest=reference_manifest)



def _semantic_asset_layout_instruction(kind: str, metadata: dict[str, Any]) -> str:
    kind_text = str(kind or "").strip().lower()
    layout = str(metadata.get("reference_layout") or "").strip().lower()
    subject_form = str(metadata.get("subject_form") or "").strip().lower()
    if kind_text.startswith(("subject", "character")) and subject_form == "nonphysical_presence":
        return (
            "待评估的是无实体主体的参考资产。按生成描述中的可见载体审查，可以是屏幕界面、文字响应、"
            "声音可视化或抽象信号。显示器、手机、终端、扬声器等设备只是系统出现的载体；只要与描述"
            "相符，不得把设备外壳、支架、正侧背视图判成系统被错误实体化，也不得把载体多视图判成"
            "资产类型错误。不得要求人脸、人体、服装或人物正侧背视图。若描述本身要求界面或必要文字，"
            "不得因出现这些元素判失败。重点检查载体是否合理、身份是否稳定、是否凭空增加了拟人角色，"
            "以及成图是否清晰可用于后续分镜参考；不要额外强制一种新的版式。"
        )
    if kind_text.startswith(("subject", "character")) and layout == "character_turnaround_board":
        return (
            "待评估的是单张角色四视图设定板。多视图布局是强制要求：必须同时包含正面面部特写、"
            "完整全身正面、完整全身左侧面和完整全身背面，并验证四个视图身份一致。"
        )
    if kind_text.startswith(("subject", "character")) and layout == "ensemble_reference_board":
        return (
            "待评估的是单张群体角色阵容设定板。必须在一个连续的白底画面中展示描述要求的多人正面全身阵容，"
            "成员身份和服装制式一致但具有自然个体差异；不得把同一个人复制成多视图。"
        )
    if kind_text.startswith("prop") and layout == "prop_six_view_board":
        return "待评估的是同一道具的六视图设定板。" + PROP_SIX_VIEW_LAYOUT
    if kind_text.startswith("scene") and layout == "scene_four_view_board":
        constraints = (metadata.get('asset_generation_contract') or {}).get('constraints') or {}
        return "待评估的是同一空场景的四视图。" + str(constraints.get('layout') or SCENE_FOUR_VIEW_LAYOUT)
    if kind_text.startswith(("subject", "character")):
        return (
            "待评估的是主体参考图。请按干净、单视角、可用于身份一致性的角色/主体参考图评估；"
            "不要把多格设定表当作合格。"
        )
    return "待评估生成图。"


def _semantic_judge_prompt(
    *,
    prompt: str,
    kind: str,
    metadata: dict[str, Any],
    threshold: float,
    reference_records: list[dict[str, Any]],
    check_references: bool,
    reference_identity_external: bool = False,
    spatial_external: bool = False,
    external_reference_ids: set[str] | None = None,
) -> str:
    if str(kind).lower().startswith('scene') and panel_review_required(metadata):
        return scene_judge_prompt(metadata, reference_records, threshold)
    if str(kind).lower().startswith('prop') and prop_panel_review_required(metadata):
        references = [{**{key: row.get(key) for key in ('kind', 'name', 'required', 'reference_role')
                          if row.get(key) is not None}, 'id': _reference_id(row)} for row in reference_records]
        return prop_judge_prompt(metadata, references, threshold)
    if str(kind).lower() in {"storyboard", "storyboards", "shot"} and (
            metadata.get("generation_contract") or {}).get("opening_frame"):
        return storyboard_judge_prompt(metadata, reference_records, threshold,
                                      reference_identity_external=reference_identity_external,
                                      spatial_external=spatial_external,
                                      external_reference_ids=external_reference_ids)
    compact_prompt = _compact_generation_prompt_for_judge(prompt, limit=1400)
    asset_contract = metadata.get("asset_generation_contract") or {}
    prop_board = str(metadata.get("reference_layout") or "") == "prop_six_view_board" and str(kind).startswith("prop")
    scene_board = str(metadata.get("reference_layout") or "") == "scene_four_view_board" and str(kind).startswith("scene")
    if prop_board and asset_contract.get("appearance") and not metadata.get("user_instruction"):
        # Review every immutable candidate against the same original brief.
        # An edit delta is not the new design, pose, layout or style contract.
        compact_prompt = "\n".join(str(value) for value in [
            asset_contract["appearance"],
            "画风：" + str(asset_contract.get("visual_style") or ""),
            *(asset_contract.get("constraints") or {}).values(),
        ] if value)
    compact_metadata = _compact_semantic_metadata(metadata)
    contract_text = _semantic_generation_contract_text(compact_metadata.get("generation_contract"))
    metadata_text = json.dumps(
        {key: value for key, value in compact_metadata.items() if key != "generation_contract"},
        ensure_ascii=False,
    )
    required_text = "\n".join(
        f"- {_reference_id(record)}"
        for record in reference_records
        if bool(record.get("required"))
    ) or "- <none>"
    context_text = "\n".join(
        f"- {_reference_id(record)}"
        for record in reference_records
        if not bool(record.get("required"))
    ) or "- <none>"
    reference_text = "\n".join(
        f"- 图 {index}: {_compact_reference_record_label(record, index)}"
        for index, record in enumerate(reference_records, start=1)
    ) or "- <none>"
    kind_text = str(kind or "").strip().lower()
    reference_layout = str(metadata.get("reference_layout") or "").strip().lower()
    subject_form = str(metadata.get("subject_form") or "").strip().lower()
    kind_rules = ""
    if kind_text.startswith(("subject", "character")):
        if subject_form == "nonphysical_presence":
            kind_rules = (
                "这是无实体主体参考资产。以主体描述中的实际可见载体为准，可以是屏幕界面、文字响应、"
                "声音可视化或抽象信号。显示器、手机、终端、扬声器等物理设备是允许的呈现载体，不是"
                "该系统获得了实体身体；当描述提到电脑屏幕或其他设备时，设备外壳、支架以及载体的"
                "正侧背视图均可作为合格设定板，不得据此填写资产类型错误或 hard_fail。不得要求人脸、"
                "人体、服装、面部特写或人物正侧背视图；如果描述要求必要界面或文字，不得套用普通角色"
                "的禁 UI/禁文字规则。重点核验载体合理性、稳定识别特征和画面可用性。只有凭空生成人物、"
                "动物或拟人机器人身体，载体与描述不符、身份不稳定、画面损坏或无法作为后续参考时才"
                "判失败。不要额外强制 2×2 状态板或其他新布局。"
            )
        elif reference_layout == "character_turnaround_board":
            kind_rules = (
                "这是角色四视图设定板，不是单视角参考图。必须在同一张横向白底设定板中同时看到："
                "正面面部特写、完整全身正面、完整全身左侧面、完整全身背面；视图可用细线分隔。"
                "缺少任一规定视图、只有单个人物、全身被裁切、四个视图身份/服装/比例不一致、"
                "加入剧情环境或额外人物，都必须把 type_layout 设为 critical=true 并判失败。"
                "多视图布局本身是本类型的正确结果，不得把它当作拼贴硬失败。"
            )
        elif reference_layout == "ensemble_reference_board":
            kind_rules = (
                "这是群体角色阵容设定板。必须在单张横向白底连续画面中展示描述要求的多人正面全身阵容，"
                "人数与群体类型匹配，所有成员头脚完整、服装制式和时代一致，并有自然的面貌或体型差异。"
                "只有一个人物、把同一人物复制成多角度、分格四视图、人数明显错误、出现剧情环境、裁切成员，"
                "都必须把 type_layout 设为 critical=true 并判失败。群体成员本身不是额外人物错误。"
            )
        else:
            kind_rules = (
                "主体参考图应是干净、独立、单视角的身份参考图，背景应为简洁棚拍背景。"
                "如果是剧情场景、拼贴、多格设定表、UI、带文字/标签、环境复杂、出现额外人物、资产类型错误、"
                "没有主主体、主体被裁切、空白或损坏，必须判失败。"
                "正面参考图需要可用面部，除非主体明确不是人或无脸。侧面/背面参考图从轮廓、身形、发型、服装/材质、颜色和独特标记判断身份，不要求正脸。"
            )
        kind_rules += (
            "如果附带了同一主体的母参考图，必须把它视为硬性身份来源：年龄、身体比例、发型结构、"
            "服装款式、上下装类型、配饰和主色不得重新设计；只能改变观察角度。"
        )
    elif kind_text.startswith("prop"):
        if reference_layout == "prop_six_view_board":
            kind_rules = (
                "这是道具六视图设定板。" + PROP_SIX_VIEW_LAYOUT + PROP_PROJECTION_RULE
                + "缺少视图、只有单物体单角度、六格物件的身份、主要结构或材质明显不同、"
                "出现人物或剧情环境，必须把 type_layout 设为 critical=true 并判失败。"
                "多格布局是本类型的正确结果。按描述中的同一展示状态核对，不要求软物变成刚体。"
                "未指定的微小构造差异只扣分或记warning，不将某格自行补出的细节升级为硬要求；"
                "明确要求的主要结构、功能、开口、开合状态或身份标记错误仍须critical并失败。"
                "critical或hard_fail须指出身份、主要结构、关键状态或参考可用性的实质损害；"
                "仅需警告的问题只写warnings，不放issues或critical，不在多项重复扣分。"
                "尺寸关系、颜色和标记位置以原要求或外部参考为准；未给尺寸时不默认哪面应更窄。"
                "标记应固定在同一物理部位，不要求看不到该部位的视图也画出标记。"
                "先核对六格的固定摆放，再核对各机位完整投影，不把自然遮挡误判成裁切。"
                "裁切须指出轮廓实际触及哪条格线或画布边界；端面平直但轮廓闭合且边外有留白，不是越界裁切。"
                "未触边却疑似缺结构时按具体结构差异核验，不能以猜测的原物长度判裁切。"
                "俯仰中自然可见的内面不是姿态错误；不得仅因露出内面要求封死孔洞或删掉投影。"
                "修改须覆盖全部关键问题：能保留其余格位时asset_repair_scope=local，可同时改多格；"
                "整体摆放、画风或所有格位都需改时用all_views，不锁住错误视图；合格用none。"
                "失败时asset_view_corrections逐格填写panel与change：上排左中右是top_left、top_middle、top_right，"
                "下排左中右是bottom_left、bottom_middle、bottom_right。change写该格改后能看到的轮廓或结构。"
                "change用具体编辑动作说明格内哪处删、补或移及改后的可见形状，不只复述视图名；全部change合计不超过180字。"
                "整体画风等同一修改才用单条all_views，不与单格混用；合格填空数组。"
                "画风修改须点明线条、明暗或纹理改成什么可见画法，不只说改为某风格或去掉渲染感。"
            )
        else:
            kind_rules = (
                "道具参考图是干净、独立的单物件参考图，背景为纯白或浅灰，保持指定画风，不要求摄影质感。"
                "如果出现周围的手/人物、剧情环境、复杂背景、无关额外道具、拼贴/多格布局、画外文字/标签、物体类型错误、"
                "物体被裁切、核心轮廓缺失、材质/颜色错误或独特标记缺失，必须判失败。"
            )
        kind_rules += PROP_TEXT_REVIEW_RULE
    elif kind_text.startswith("scene") and reference_layout == "scene_four_view_board":
        kind_rules = (
            _semantic_asset_layout_instruction(kind, metadata)
            + SCENE_EMPTY_SCOPE + SCENE_TEXT_RULE
            + "缺少视角、四格不是同一空间、建筑结构/光源/尺度漂移、"
            "只有单张场景或出现人物，必须把 type_layout 设为 critical=true 并判失败。"
            "只按生成描述和外部参考核对布局、固定陈设、材质与光线，不臆定未指定的方位、距离或附加设施。"
            "剧情道具的预留区域应连续、可用；正常固定设施不是独立剧情道具，不因类别相似就要求移除。"
            "文字按上述规则验收，不将明确要求的物内文字或标记当作画外说明。"
            "失败时用asset_repair_scope区分修改范围：能保留其余合格格位的结构或细节错误用local；"
            "整张画风、视图布局或空间都需重画才用all_views；合格用none。"
            "asset_view_corrections逐格写panel与change：上排左右为top_left、top_right，"
            "下排左右为bottom_left、bottom_right。change写该格改后应看到什么，合计不超过180字；"
            "整体同一修改用单条all_views，不与单格混用；合格填空数组。"
        )
    elif kind_text.startswith(("storyboard", "shot")):
        kind_rules = (
            "分镜图是进入 H3 之前的无字幕首帧；中英字幕会在视频后处理阶段统一烧录。"
            "不得因没有字幕或对白文字判失败；已有字幕、气泡或无关UI才是污染。"
            "只验 opening_frame 的第0秒：入场、开合、破损、持有关系或明确形态与开场相反，按 opening_state_mismatch 失败；"
            "不提前要求后续动作结果。旧项目未声明的状态不猜测。"
            "身份按 subject_visibility_contracts 的实际可见范围核对：允许侧背、过肩、手部局部与遮挡，不强求未规定的正脸或全身。"
            "support_*_ids也只验应入画局部；不得以裁切掩盖可见的身份或道具矛盾。"
            "形态只按 visual_treatment_en；叙事身份本身不授权发光、透明或新实体。登记主体之外的可辨认人形/动物，含背景或反射，均为硬失败；"
            "环境活力用设施和非人形抽象背景，不增员。"
            "原型外形按参考图，当前状态及穿戴/手持/放置关系按首帧，不能新增物件或换持有人。"
            "核心手、道具、接触点和动作归属正确时，景别略宽或多露身体只记 warning；核心事件不可读才失败。"
            "世界站位、可达距离、动作或道具结构若无法同时满足，repair_plan.mode=input_conflict，明确矛盾，不要求画不可能的姿势或擅改故事。"
        )
        contract = compact_metadata.get("generation_contract")
        if isinstance(contract, dict) and contract.get("spatial_layout"):
            kind_rules += (
                "spatial_layout 给出固定世界站位。只验第0秒，不提前画出移动终点或尚未入场者；"
                "明确换边、换位或堵死通道须按 spatial_layout_mismatch 失败，局部画外不猜测矛盾。"
            )
        risk_profile = contract.get("risk_profile") if isinstance(contract, dict) else {}
        if isinstance(risk_profile, dict) and "text_ui_risk" in risk_profile:
            kind_rules += (
                "涉及手机、屏幕、纸张、票据、信件或其他文字载体时，用载体状态、非文字化标记、构图、"
                "人物动作和反应核验剧情事件；不得要求生成精确可读长文本、精确字词或数字，"
                "也不得仅因没有可读 UI 文案判失败，纸面文案同理。若载体、目标区域和人物反应均已正确，只是具体字词不可读或被"
                "抽象色块/强调线替代，只能记 warning；只有载体缺失、状态相反、指向错误或动作因果无法"
                "成立时才能因核心事件缺失判失败。"
            )
    reference_rules = ""
    if check_references:
        reference_rules = (
            "required ID 是硬性检查项。把所有 required ID 原样写入 reference_consistency.expected_ids。"
            "只有生成图在本镜既定可见范围内保留了对应参考身份时才算 matched：主体按可见性合同核对实际入画的脸/轮廓/"
            "服装/标记/角色动作，不得把‘可核对’擅自扩大成必须露脸或必须看到完整身体；道具看形状/材质/颜色/比例/标记；"
            "场景看布局/材质/光线。"
            "任何 required ID 缺失、错误、互换或含糊，都必须 status=fail。"
            "如果生成契约有 embedded_reference_ids，这些 ID 只能出现在指定屏幕、照片、投影或反射载体内部；画成现实空间实体就是失败。"
            "如果生成契约有 physical_reference_ids，除非 prompt 明说不是现实实体，否则应出现在现实空间。"
            "context-only ID 只是可选连续性线索，不能因为它没出现而判失败。若 ID 一致性失败，repair_instruction 必须点名需要修复的精确 ID。"
        )
    medium_rules = (
        "按原要求和参考图核对可见的整体轮廓线、着色与纹理，不推测实拍或建模工艺。"
        "物件材质与画法分开核对；参考图只比较共通画法，不要求不同材质复制同样笔触。原设定的反光、透明和局部渐变可用于插画。"
        "不另加未指定的描线、明暗分区或笔触要求；画法基本一致但强弱有别时扣分或记warnings。"
        "真正整体写实且缺少指定画法时仍须失败；明确画法冲突须在style_quality标critical=true，并在hard_fail写具体证据。非关键取景差异只记warnings。"
    )
    asset_scope_field = ('\n  "asset_repair_scope": "none|local|all_views",'
                         '\n  "asset_view_corrections": [],') if prop_board or scene_board else ''
    return f"""请评估这张短剧流水线生成图。只返回紧凑 JSON。

类型：{kind}
元数据：{metadata_text}
参考图：
{reference_text}
必须匹配的 ID：
{required_text}
上下文 ID：
{context_text}
生成契约：
{contract_text}
生成 prompt：
{compact_prompt}

请先逐项填写 rubric，再给结论。各 reason 最多24字，通过项只简述依据，失败项定位矛盾；不要重复复述要求或凭整体观感给总分。

rubric 维度：
- image_integrity，满分 10：不是空白、损坏、纯文字、UI 截图、水印或模型错误占位。
- type_layout，满分 15：符合当前类型的布局要求，例如主体/道具应是干净参考图，场景应是地点图，分镜应是剧情画面。
- prompt_fidelity，满分 20：画面内容、事件、动作、主体/道具/场景、构图与生成 prompt 一致。
- reference_consistency，满分 25：所有 required ID 必须可核对且匹配；无 required ID 时按上下文连续性和身份稳定性评分。
- view_framing，满分 15：视角、取景、完整性、正/侧/背面要求、分镜镜头语言符合要求。
- style_quality，满分 15：清晰、可用、视觉风格一致，没有严重裁切、畸变、低质渲染或不合适文字。

hard_fail 是硬失败列表，只在出现不能靠高总分抵消的问题时填写，例如：空白/损坏、资产类型错误、required ID 缺失/错误/互换、参考 ID 画错物理/嵌入位置、主体/道具核心被裁切、分镜缺失核心事件、违反生成要求的文字/UI/水印。
{kind_rules}
{reference_rules}
{medium_rules}

{{
  "rubric": {{
    "image_integrity": {{"score": 0, "max_score": 10, "critical": false, "reason": ""}},
    "type_layout": {{"score": 0, "max_score": 15, "critical": false, "reason": ""}},
    "prompt_fidelity": {{"score": 0, "max_score": 20, "critical": false, "reason": ""}},
    "reference_consistency": {{"score": 0, "max_score": 25, "critical": false, "reason": ""}},
    "view_framing": {{"score": 0, "max_score": 15, "critical": false, "reason": ""}},
    "style_quality": {{"score": 0, "max_score": 15, "critical": false, "reason": ""}}
  }},
  "hard_fail": [],
  "score": 0.0,
  "status": "pass|fail",
  "issues": [],
  "warnings": [],
  "reference_consistency": {{
    "status": "pass|fail|not_applicable",
    "expected_ids": [],
    "matched_ids": [],
    "missing_or_wrong_ids": [],
    "swapped_or_confused_ids": [],
    "reason": ""
  }},
  "view_assessment": {{
    "status": "pass|warning|fail|not_applicable",
    "noncritical_view_issue": false,
    "requires_frontal_face": false,
    "front_face_focus": {{
      "front_face_visible": false,
      "eyes_nose_mouth_visible": false,
      "opaque_artifact_on_front_face": false,
      "reason": ""
    }},
    "reason": ""
  }},
  "reason": "",
  "repair_instruction": "",{asset_scope_field}
  "repair_plan": null
}}
score 必须等于 rubric 各项 score 之和除以 max_score 之和，范围 0 到 1。只有当 score >= {threshold:.2f}、hard_fail 为空、没有 critical=true 的 rubric 项、且所有 required ID 都匹配时，才能使用 status="pass"。reason 和 repair_instruction 请写中文。repair_instruction 用1—2句、120字以内点明可执行目标，优先解决 hard_fail。只去文字或污点时，明确“只擦除某处的字或图案”，不删承载它的视图、人物或物件。整幅重绘时以原设定为准，写可独立执行的要求，不依赖旧图某格；其他局部修改指明具体格位。以原要求和可见依据为准，不臆定尺寸、方向或附着面。用名称不写内部ID，不复述完整设定或通用规则，不新增限制。
仅分镜失败时填写 repair_plan={{"mode":"local|reframe|input_conflict","target_ids":[],"region":"≤24字","change":"≤80字","keep":"≤40字"}}，repair_instruction留空。local适合一个局部错误；需要换机位或修正多处错误时用reframe整帧修正；输入本身矛盾才用input_conflict。change按当前图写可执行的视觉修改，点明部位、落点或结构如何改变，不仅重述目标；身体左右以人物自身为准，不按画面左右。keep只保留不受修改影响的内容，不锁住待修属性。修正须恢复既定身份、世界站位、关键状态和动作时序，不改台词或增员增物。target_ids用required_reference_ids中最多4个subject:/prop:/scene:编号；合格或非分镜时repair_plan为null。"""


def _semantic_judge_failure_result(
    *,
    kind: str,
    reference_records: list[dict[str, Any]],
    check_references: bool,
    last_error: Exception | None,
    last_status: int | None,
    fail_on_error: bool = False,
) -> dict[str, Any]:
    reason = f"语义评测失败：{type(last_error).__name__ if last_error else 'unknown'}"
    warning = str(last_error)[:500] if last_error else "语义评测失败"
    required_ids = sorted(_required_reference_ids(reference_records))
    context_ids = sorted(_context_reference_ids(reference_records))
    reference_consistency = {}
    if check_references:
        reference_consistency = {
            "status": "not_evaluated",
            "expected_ids": required_ids,
            "context_ids": context_ids,
            "matched_ids": [],
            "missing_or_wrong_ids": [],
            "swapped_or_confused_ids": [],
            "reason": "语义评测没有返回可解析结论，未能验证参考一致性。",
        }
    status = "fail" if fail_on_error else "skipped"
    issues = ["semantic_judge_no_verdict"] if fail_on_error else []
    warnings = [warning, "semantic_judge_no_verdict"]
    return {
        "status": status,
        "score": 0.0,
        "reason": reason,
        "last_status": last_status,
        "issues": issues,
        "warnings": warnings,
        "rubric": {},
        "hard_fail": [],
        "reference_consistency": reference_consistency,
        "view_assessment": {},
        # A missing verdict says nothing about image quality. Do not invent
        # redraw advice when the evaluator, rather than the drawing, failed.
        "repair_instruction": "",
    }


def _pairwise_reference_kinds(evaluation: dict[str, Any]) -> set[str]:
    configured = evaluation.get('semantic_pairwise_reference_kinds')
    return ({str(value).strip() for value in configured
             if str(value).strip() in {'scene', 'subject', 'prop'}}
            if isinstance(configured, list) else {'subject'})


def _evaluate_pairwise_storyboard_references(
    path: Path,
    *,
    reference_records: list[dict[str, Any]],
    config: dict[str, Any],
    endpoint: str,
    model: str,
    api_key: str,
    timeout_seconds: int,
    max_retries: int,
    metadata: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    evaluation = config.get("evaluation") if isinstance(config.get("evaluation"), dict) else {}
    threshold = _bounded_float(
        evaluation.get("semantic_pairwise_pass_score", evaluation.get("semantic_pass_score")),
        default=0.76,
        minimum=0.0,
        maximum=1.0,
    )
    max_tokens = _bounded_int(
        evaluation.get("semantic_pairwise_max_tokens"),
        default=1800,
        minimum=128,
        maximum=2400,
    )
    pairwise_kinds = _pairwise_reference_kinds(evaluation)
    required_records = [
        record
        for record in reference_records
        if bool(record.get("required"))
        and str(record.get("kind") or "") in pairwise_kinds
    ]
    expected_ids = [_reference_id(record) for record in required_records]
    if not required_records:
        return {
            "status": "pass",
            "score": 1.0,
            "issues": [],
            "warnings": ["pairwise_reference_judge_no_required_ids"],
            "reference_consistency": {
                "status": "not_applicable",
                "expected_ids": [],
                "matched_ids": [],
                "missing_or_wrong_ids": [],
                "swapped_or_confused_ids": [],
                "reason": "这个分镜没有必需的场景/主体/道具参考 ID。",
                "pairwise_checks": [],
            },
            "view_assessment": {},
            "reason": "没有必需参考 ID。",
            "repair_instruction": "",
        }, []

    def evaluate_record(index_record: tuple[int, dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        index, record = index_record
        ref_id = _reference_id(record)
        ref_path = Path(str(record.get("path") or ""))
        if not ref_path.exists():
            return {
                "id": ref_id,
                "kind": str(record.get("kind") or ""),
                "status": "fail",
                "score": 0.0,
                "matched": False,
                "issues": ["reference_image_missing"],
                "reason": "参考图文件不存在。",
            }, []
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是严格的视觉 ID 一致性评测员。只返回紧凑 JSON，不要包含 Markdown。"
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": _pairwise_reference_judge_prompt(
                                record,
                                threshold=threshold,
                                metadata=metadata,
                            ),
                        },
                        {"type": "text", "text": f"参考图：{_compact_reference_record_label(record, index)}"},
                        {"type": "image_url", "image_url": {"url": _image_data_url(ref_path, evaluation)}},
                        {"type": "text", "text": "生成的分镜图："},
                        {"type": "image_url", "image_url": {"url": _image_data_url(path, evaluation)}},
                    ],
                },
            ],
            "max_tokens": max_tokens,
        }
        if _semantic_model_supports_temperature(model):
            payload["temperature"] = float(evaluation.get("semantic_temperature", 0.0))
        if bool(evaluation.get("semantic_response_format_json", True)):
            payload["response_format"] = {"type": "json_object"}
        data, last_error, last_status = _post_semantic_judge_json(
            payload,
            endpoint=endpoint,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )
        usage_calls_for_record: list[dict[str, Any]] = []
        if data is None:
            check = {
                "id": ref_id,
                "kind": str(record.get("kind") or ""),
                "status": "fail",
                "score": 0.0,
                "matched": False,
                "issues": ["pairwise_judge_no_verdict"],
                "reason": f"逐对参考评测失败：{type(last_error).__name__ if last_error else 'unknown'}",
                "last_status": last_status,
            }
        else:
            usage = api_usage_from_response(
                data,
                stage=f"judge:storyboard_reference:{ref_id}",
                provider="image_semantic_pairwise_judge",
                model=model,
                metadata={**metadata, "id": ref_id, "kind": "storyboard_reference"},
            )
            if usage:
                usage_calls_for_record.append(usage)
            try:
                check = _parse_pairwise_reference_response(data, record=record, threshold=threshold)
            except Exception as error:
                from shortdrama_pipeline.core.retry_policy import request_attempts
                # One compact retry on the same two images. Format and
                # transport failures share the budget; there is no third call.
                compact_content = list(payload["messages"][1]["content"])
                compact_content[0] = {
                    "type": "text",
                    "text": _pairwise_compact_reference_judge_prompt(
                        record,
                        threshold=threshold,
                        metadata=metadata,
                    ),
                }
                compact_payload = {
                    **payload,
                    "max_tokens": 700,
                    "messages": [
                        payload["messages"][0],
                        {
                            **payload["messages"][1],
                            "content": compact_content,
                        },
                    ],
                }
                compact_data, compact_error, compact_status = (
                    _post_semantic_judge_json(compact_payload, endpoint=endpoint,
                        api_key=api_key, timeout_seconds=timeout_seconds, max_retries=0)
                    if request_attempts(data) < 2 else
                    (None, error, _semantic_response_last_status(data))
                )
                if compact_data is not None:
                    compact_usage = api_usage_from_response(
                        compact_data,
                        stage=f"judge:storyboard_reference:{ref_id}",
                        provider="image_semantic_pairwise_judge_compact_retry",
                        model=model,
                        metadata={
                            **metadata,
                            "id": ref_id,
                            "kind": "storyboard_reference",
                            "compact_retry": True,
                        },
                    )
                    if compact_usage:
                        usage_calls_for_record.append(compact_usage)
                    try:
                        check = _parse_pairwise_reference_response(
                            compact_data,
                            record=record,
                            threshold=threshold,
                        )
                        return check, usage_calls_for_record
                    except Exception as compact_parse_error:
                        error = compact_parse_error
                        data = compact_data
                elif compact_error is not None:
                    error = compact_error
                check = {
                    "id": ref_id,
                    "kind": str(record.get("kind") or ""),
                    "name": str(record.get("name") or "")[:120],
                    "status": "fail",
                    "score": 0.0,
                    "matched": False,
                    "issues": ["pairwise_judge_no_verdict"],
                    "reason": (
                        f"逐对参考评测失败：{type(error).__name__}"
                        + _semantic_response_diagnostic_suffix(data)
                    ),
                    "last_status": compact_status or _semantic_response_last_status(data),
                    "repair_instruction": "",
                }
        return check, usage_calls_for_record

    try:
        pairwise_workers = max(
            1,
            min(
                int(evaluation.get("semantic_pairwise_workers") or 4),
                len(required_records),
                8,
            ),
        )
    except (TypeError, ValueError):
        pairwise_workers = min(4, len(required_records))
    indexed_records = list(enumerate(required_records, start=1))
    if pairwise_workers > 1:
        with ThreadPoolExecutor(
            max_workers=pairwise_workers,
            thread_name_prefix="storyboard-pairwise-qa",
        ) as executor:
            outcomes = list(executor.map(evaluate_record, indexed_records))
    else:
        outcomes = [evaluate_record(item) for item in indexed_records]

    checks: list[dict[str, Any]] = []
    usage_calls: list[dict[str, Any]] = []
    matched_ids: list[str] = []
    missing_or_wrong_ids: list[str] = []
    unverified_ids: list[str] = []
    warnings: list[str] = []
    for check, record_usage_calls in outcomes:
        checks.append(check)
        usage_calls.extend(record_usage_calls)
        ref_id = str(check.get("id") or "")
        if check.get("status") == "pass":
            matched_ids.append(ref_id)
        elif 'pairwise_judge_no_verdict' in (check.get('issues') or []):
            unverified_ids.append(ref_id)
        else:
            missing_or_wrong_ids.append(ref_id)

    status = "fail" if missing_or_wrong_ids else "unverified" if unverified_ids else "pass"
    score_values = [float(check.get("score") or 0.0) for check in checks]
    score = min(score_values) if score_values else 1.0
    issues = [f"reference_id_mismatch:{item}" for item in missing_or_wrong_ids]
    issues += [f'pairwise_judge_no_verdict:{item}' for item in unverified_ids]
    if missing_or_wrong_ids:
        reason = "一个或多个必需参考 ID 没有在分镜图中保持一致。"
        # Preserve the judge's concrete visual corrections.  Returning only
        # the failed IDs made every retry reuse an effectively identical
        # prompt, even when the pairwise judge had already identified the
        # exact silhouette, color, proportion, or marker that drifted.
        detailed_repairs = [
            str(check.get("repair_instruction") or "").strip()
            for check in checks
            if check.get("status") == "fail"
            and str(check.get("repair_instruction") or "").strip()
        ]
        repair = " ".join(dict.fromkeys(detailed_repairs))
        if not repair:
            repair = (
                "重新生成分镜图，让这些必需参考 ID 与对应参考图一致："
                + "，".join(missing_or_wrong_ids)
                + "。"
            )
    elif unverified_ids:
        reason = '部分人物身份检查未返回有效结论，不能据此判定图片错误。'
        repair = ''
    else:
        reason = "逐对图像检查确认所有必需参考 ID 都已保持一致。"
        repair = ""
    return {
        "status": status,
        "score": round(score, 4),
        "issues": issues,
        "warnings": warnings,
        "reference_consistency": {
            "status": status,
            "expected_ids": expected_ids,
            "matched_ids": matched_ids,
            "missing_or_wrong_ids": missing_or_wrong_ids,
            "unverified_ids": unverified_ids,
            "swapped_or_confused_ids": [],
            "reason": reason,
            "pairwise_checks": checks,
        },
        "view_assessment": {},
        "reason": reason,
        "repair_instruction": repair[:1200],
        "pairwise_reference_checks": checks,
    }, usage_calls


def _pairwise_reference_judge_prompt(
    record: dict[str, Any],
    *,
    threshold: float,
    metadata: dict[str, Any] | None = None,
) -> str:
    kind = str(record.get("kind") or "reference").strip()
    ref_id = _reference_id(record)
    name = _short_text(record.get("name"), 80)
    view = _short_text(record.get("view"), 40)
    reference_layout = str(record.get("reference_layout") or "").strip().lower()
    subject_form = str(record.get("subject_form") or "").strip().lower()
    if kind == "subject" and (
        reference_layout == "ensemble_reference_board" or subject_form == "ensemble"
    ):
        rule = (
            "问题：分镜图是否保持了同一个群体 ID？"
            "群体参考图用于锚定群体类型、时代、年龄层组合、服装体系、整体规模感和剧情职能，"
            "不代表每名背景成员都是需要逐脸追踪的独立角色。"
            "不得要求分镜逐人复刻参考阵容的脸型、精确人数、成员顺序或站位；"
            "当镜头合同是中远景、背景人群、车窗内人群、局部入镜、遮挡或虚焦时，"
            "只要能看出同类群体存在，且服装、年代、规模感与剧情职能不冲突，就应判匹配。"
            "只有群体完全缺失、变成错误群体类型/时代、主要服装体系明显冲突，"
            "或镜头明确要求群体为前景主体却无法辨认时才判失败。"
        )
    elif kind == "subject":
        rule = (
            "问题：分镜图是否保持了同一个角色 ID？"
            "按既定视角核对可见的脸型、额头与下巴轮廓、眉眼、鼻口、年龄和发际线；正面可见时核对眼距，不强求自然侧脸同时显示双眼。不可见不等于不一致。"
            "仅仅发型相似或穿着同色衣服绝不足以判为同一角色。"
            "如果下方镜头可见性合同明确要求背身、局部入镜、被遮挡或只露出身体的一部分，不得仅因面部不可见判失败；"
            "此时只用实际可见的轮廓/身形、发型、服装/材质、颜色和独特标记判断，不以站位或朝向判换人。"
            "人物可见性提示仅用于选择可比较部位，不追加露脸要求。"
            "明显改变脸宽、下巴、眼睛比例、年龄、发际线或种族外观必须判失败。"
            "如果角色缺失、变成另一个人或过于含糊，判失败。"
            "当前穿脱、形态及持物变化服从本镜状态，不要求恢复参考图旧穿戴；不评价状态是否正确。"
        )
    elif kind == "prop":
        rule = (
            "问题：分镜图是否保持了同一个道具 ID？"
            "用固定材质、配色、独特标记及本镜状态下可见的形态判断，不要求复制参考姿态或状态。"
            "如果道具缺失、变成不同物体/变体或过于含糊，判失败。"
            "开合、折叠、穿戴或剧情损坏会改变轮廓和投影，不能仅因此判换物；当前状态是否正确由总图检查负责。"
            "陪衬道具按既定裁切核对可见身份，不要求全貌。"
            "必须核对待检图中此ID的全部现实实例，不能找到一处匹配就忽略另一处同款。"
            "角色参考中穿戴/携带的同一登记道具不是获准新增的另一件；已明确另有独立ID者除外。"
            'observed_instances是位置字符串数组，如["桌面"]，不用对象或count字段；多个实例必须失败，看不清填null，载体内影像不另计。'
            + STORYBOARD_REFERENCE_AUTHORITY
            + SHOT_TEXT_VISIBILITY_GUIDANCE
        )
    elif kind == "scene":
        rule = (
            "问题：分镜图是否保持了同一个场景/地点 ID？"
            "用空间布局、地点类型、材质、光线、氛围和关键环境细节判断。"
            "如果地点缺失、错误或过于含糊，判失败。"
        )
    else:
        rule = "问题：分镜图是否保持了同一个视觉 ID？如果缺失、错误或含糊，判失败。"
    visibility_contract = _pairwise_visibility_contract(metadata, ref_id=ref_id) if kind == "subject" else ""
    rendering_contract = _pairwise_rendering_contract(metadata, ref_id=ref_id) if kind == "subject" else ""
    current_contract = _pairwise_current_identity_context(metadata, ref_id=ref_id)
    return f"""请只比较两张图，评估一个分镜参考 ID 的一致性。
参考 ID：{ref_id}
参考类型：{kind}
参考名称：{name or "<none>"}
参考视角：{view or "<unspecified>"}
可见部位提示（不是画面位置或姿态条件）：{visibility_contract or "未明确；按实际可见区域评估"}
{rendering_contract}
{current_contract}
{rule}
只判可见身份是否一致；构图、世界站位、瞬时姿态、动作时序与状态正确性由其他检查负责，不作为身份失败依据。
请先逐项填写 rubric，再给结论。不要凭整体观感直接给总分。
rubric 维度：
- reference_visible，满分 30：参考 ID 对应的角色/道具/场景是否在分镜图中可见或可明确定位。
- identity_cues，满分 45：关键身份线索是否一致，包括轮廓、发型、未变服饰/材质、颜色、形状、比例和标记；场景ID才查地点特征。
- conflict_check，满分 25：是否存在明显冲突，例如变成另一个 ID、缺失、互换、错误变体或过于含糊。
hard_fail 只在参考 ID 缺失、错误、互换或完全无法核对时填写。
只返回 JSON：
{{"observed_instances":null,"rubric":{{"reference_visible":{{"score":0,"max_score":30,"critical":false,"reason":""}},"identity_cues":{{"score":0,"max_score":45,"critical":false,"reason":""}},"conflict_check":{{"score":0,"max_score":25,"critical":false,"reason":""}}}},"hard_fail":[],"status":"pass|fail","matched":true,"score":0.0,"issues":[],"reason":"","repair_instruction":""}}
score 必须等于 rubric 各项 score 之和除以 max_score 之和。只有 score >= {threshold:.2f}、matched 为 true、hard_fail 为空且没有 critical=true 的 rubric 项时才能 pass。reason 和 repair_instruction 请写中文。repair_instruction用80字以内只写可见身份差异应改成什么，不复述保留项，不评价姿态、站位或剧情；通过时留空。"""


def _pairwise_compact_reference_judge_prompt(
    record: dict[str, Any],
    *,
    threshold: float,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Ask only for the decision fields after verbose JSON was truncated."""

    ref_id = _reference_id(record)
    kind = str(record.get("kind") or "reference").strip()
    visibility = (
        _pairwise_visibility_contract(metadata, ref_id=ref_id)
        if kind == "subject"
        else ""
    )
    rendering = _pairwise_rendering_contract(metadata, ref_id=ref_id) if kind == "subject" else ""
    current = _pairwise_current_identity_context(metadata, ref_id=ref_id)
    return f"""只比较参考图与分镜图中的 {ref_id}，返回极简 JSON。
可见部位提示（不约束画面位置或姿态）：{visibility or "未明确；按实际可见区域核对"}
{rendering}
{current}
当前开合、穿戴、折叠及剧情变化不等于身份改变；不要求复制参考图旧状态。只查身份，状态正确性由总图检查负责。
{SHOT_TEXT_VISIBILITY_GUIDANCE}
道具ID的observed_instances用位置字符串数组，如["桌面"]，不用对象或count字段；列出全部现实实例，多个实例必须失败，看不清填null。人物/场景ID填null。
若合同只要求手、前臂、后脑、肩背、背影、过肩前景或其他局部，不得因脸或完整身体未入画失败；
只核对实际可见身份线索；明确身份冲突、ID互换或主体缺失才失败。构图、站位、瞬时姿态、动作归属和时序由其他检查负责，不作为身份失败依据。
只返回：{{"observed_instances":null,"status":"pass|fail","matched":true,"score":0.0,"hard_fail":[],"issues":[],"reason":"不超过80字","repair_instruction":""}}
只有 score >= {threshold:.2f}、matched=true 且 hard_fail 为空才能 pass。失败时repair_instruction用80字以内只写身份差异的具体修正，不复述保留项，不评价姿态、站位或剧情。"""


def _pairwise_current_identity_context(metadata: dict[str, Any] | None, *, ref_id: str) -> str:
    """Only the identity and time-zero information needed for this one ID."""
    contract = (metadata or {}).get('generation_contract') or {}
    opening = contract.get('opening_frame') or {}
    anchor = (contract.get('identity_anchors') or {}).get(ref_id) or {}
    local = {'declared_identity': anchor.get('anchors') or ''}
    kind, _, item_id = ref_id.partition(':')
    if kind == 'prop':
        local['current_state'] = (opening.get('prop_states') or {}).get(item_id) or ''
        local['current_action'] = contract.get('action_context') or ''
        local['supporting'] = item_id in ((opening.get('composition') or {}).get('support_prop_ids') or [])
        local['other_registered_prop_identities'] = {
            rid: item['anchors'] for rid,item in (contract.get('identity_anchors') or {}).items()
            if rid != ref_id and rid.startswith('prop:') and isinstance(item,dict) and item.get('anchors')}
    elif kind == 'subject':
        local['opening'] = opening.get('description') or ''
        local['current_state'] = (opening.get('subject_states') or {}).get(item_id) or ''
        local['prop_states'] = opening.get('prop_states') or {}
    else:
        return ''
    return ('本镜身份上下文=' + json.dumps(local, ensure_ascii=False, separators=(',', ':'))
            + '。固定身份按策划锚点与参考核对；明确的穿脱、形态或道具状态变化不要求回到参考图旧状态。')


def _pairwise_rendering_contract(metadata: dict[str, Any] | None, *, ref_id: str) -> str:
    """Keep identity repairs from undoing authored, shot-specific rendering."""
    data = metadata or {}
    opening = (data.get("generation_contract") or {}).get("opening_frame") or {}
    forms = opening.get("subject_forms") or {}
    form = forms.get(ref_id.removeprefix("subject:")) or {}
    treatment = str(form.get("visual_treatment_en") or "").strip()
    if not treatment:
        return ""
    return (f"本镜固定形态：{treatment}\n"
            "参考图只锁身份；既定透明度/光效不是身份错误。修复仅针对可见身份线索，不改形态、姿态或站位。")


def _pairwise_visibility_contract(metadata: dict[str, Any] | None, *, ref_id: str) -> str:
    data = metadata if isinstance(metadata, dict) else {}
    generation_contract = (
        data.get("generation_contract")
        if isinstance(data.get("generation_contract"), dict)
        else {}
    )
    subject_contracts = (
        generation_contract.get("subject_visibility_contracts")
        if isinstance(generation_contract.get("subject_visibility_contracts"), dict)
        else {}
    )
    exact = str(subject_contracts.get(ref_id) or "").strip()
    if exact:
        return f"{ref_id}；{_short_text(exact, 520)}"
    return ref_id


def _parse_pairwise_reference_response(
    data: dict[str, Any],
    *,
    record: dict[str, Any],
    threshold: float,
) -> dict[str, Any]:
    ref_id = _reference_id(record)
    parsed = _parse_json_object(_extract_response_text(data))
    if not isinstance(parsed.get('matched'), bool):
        # Missing/truncated QA is not visual evidence of a different actor.
        # Raise into the existing same-image schema retry, not image redraw.
        raise ValueError('reference review requires an explicit boolean matched verdict')
    rubric = _clean_rubric(parsed.get("rubric"))
    rubric_score = _score_from_rubric(rubric)
    if rubric_score is None and (type(parsed.get('score')) not in (int, float)
                                 or not math.isfinite(parsed['score'])):
        raise ValueError('reference review requires a finite score or scored rubric')
    score = rubric_score
    if score is None:
        score = _bounded_float(parsed.get("score"), default=0.0, minimum=0.0, maximum=1.0)
    matched = _boolish(parsed.get("matched"))
    status = str(parsed.get("status") or "").strip().lower()
    issues = _string_list(parsed.get("issues"))
    hard_fail = _string_list(parsed.get("hard_fail"))
    instances = parsed.get('observed_instances')
    if record.get('kind') == 'prop' and instances is not None:
        if not isinstance(instances,list) or any(not isinstance(p,str) or not p.strip() for p in instances):
            raise ValueError('prop observed_instances must be null or actual instance locations')
        if len(instances) > 1:
            matched = False
            status = 'fail'
            hard_fail = list(dict.fromkeys([*hard_fail,'registered_prop_has_multiple_instances']))
            issues.append('registered_prop_has_multiple_instances')
    forced_fail_issues = [f"hard_fail:{item}" for item in hard_fail[:8]]
    forced_fail_issues.extend(_rubric_critical_issues(rubric)[:8])
    if forced_fail_issues:
        status = "fail"
        for item in forced_fail_issues:
            if item not in issues:
                issues.append(item)
    if status not in {"pass", "fail"}:
        status = "pass" if matched and score >= threshold and not issues else "fail"
    elif status == "fail" and matched and score >= threshold and not issues and not forced_fail_issues:
        status = "pass"
    if not matched:
        status = "fail"
        if not issues:
            issues.append("reference_id_not_matched")
    if score < threshold and status == "pass":
        status = "fail"
        issues.append(f"pairwise_score_below_threshold:{score:.2f}")
    repair = str(parsed.get("repair_instruction") or "").strip()[:500]
    if status == "fail" and not repair:
        repair = f"重新生成分镜图，让 {ref_id} 与对应参考图一致。"
    if status != "fail":
        repair = ""
    return {
        "id": ref_id,
        "kind": str(record.get("kind") or ""),
        "name": str(record.get("name") or "")[:120],
        "status": status,
        "score": score,
        "matched": matched,
        "issues": issues,
        "rubric": rubric,
        "hard_fail": hard_fail,
        "reason": str(parsed.get("reason") or "").strip()[:300],
        "repair_instruction": repair,
        "observed_instances": instances if record.get('kind') == 'prop' else None,
    }


def _strong_base_reference_verdict(base: dict[str, Any]) -> bool:
    if base.get('reference_identity_delegated'):
        return False
    if str(base.get("status") or "").strip().lower() != "pass":
        return False
    if _bounded_float(base.get("score"), default=0.0, minimum=0.0, maximum=1.0) < 0.82:
        return False
    if _string_list(base.get("issues")) or _string_list(base.get("hard_fail")):
        return False
    reference = base.get("reference_consistency") if isinstance(base.get("reference_consistency"), dict) else {}
    if str(reference.get("status") or "").strip().lower() != "pass":
        return False
    rubric = base.get("rubric") if isinstance(base.get("rubric"), dict) else {}
    identity = rubric.get("reference_consistency") if isinstance(rubric.get("reference_consistency"), dict) else {}
    maximum = _bounded_float(identity.get("max_score"), default=0.0, minimum=0.0, maximum=1000.0)
    score = _bounded_float(identity.get("score"), default=0.0, minimum=0.0, maximum=maximum or 1000.0)
    return maximum > 0 and score / maximum >= 0.88 and not _boolish(identity.get("critical"))


def _pairwise_boolean_only_contradiction(pairwise: dict[str, Any]) -> bool:
    """Recognize a high-confidence rubric that contradicts only its own boolean.

    Vision judges occasionally return ``matched=false`` even though every
    scored rubric says that the visible identity agrees with the reference,
    assigns a score in the mid 0.9s, and reports no hard conflict.  Treating
    that malformed boolean as an identity failure can redraw an otherwise
    excellent multi-character frame six times and abort the whole movie.

    This is deliberately much narrower than relaxing identity QA: every
    failed check must be >= 0.92, have no hard/critical finding, and have no
    issue beyond the mechanically-added ``reference_id_not_matched`` marker.
    A real mismatch, swap, missing subject, or low-confidence verdict still
    fails normally.
    """
    checks = pairwise.get("pairwise_reference_checks")
    if not isinstance(checks, list):
        return False
    failed_checks = [
        check
        for check in checks
        if isinstance(check, dict)
        and str(check.get("status") or "").strip().lower() == "fail"
    ]
    if not failed_checks:
        return False
    for check in failed_checks:
        if _bounded_float(
            check.get("score"), default=0.0, minimum=0.0, maximum=1.0
        ) < 0.92:
            return False
        if _string_list(check.get("hard_fail")):
            return False
        issues = set(_string_list(check.get("issues")))
        if issues - {"reference_id_not_matched"}:
            return False
        rubric = check.get("rubric") if isinstance(check.get("rubric"), dict) else {}
        if _rubric_critical_issues(rubric):
            return False
        for field, minimum_ratio in (
            ("reference_visible", 0.90),
            ("identity_cues", 0.88),
            ("conflict_check", 0.90),
        ):
            item = rubric.get(field) if isinstance(rubric.get(field), dict) else {}
            maximum = _bounded_float(
                item.get("max_score"), default=0.0, minimum=0.0, maximum=1000.0
            )
            score = _bounded_float(
                item.get("score"),
                default=0.0,
                minimum=0.0,
                maximum=maximum or 1000.0,
            )
            if maximum <= 0 or score / maximum < minimum_ratio:
                return False
    return True


def _merge_reference_repair_targets(merged: dict[str, Any], base: dict[str, Any], pairwise: dict[str, Any]) -> None:
    """A failed identity check must not disappear from an otherwise local edit.

    Use registered IDs and completed rubric verdicts, never parse repair prose
    into new requirements. An unresolved input conflict still takes precedence.
    """
    plan = storyboard_repair_plan({'semantic': base})
    if plan and plan['mode'] == 'input_conflict':
        return
    if base.get('status') == 'fail' and not plan:
        # There is no bounded plan for the holistic failure. A tiny identity
        # edit must not replace the existing full-frame retry fallback.
        return
    expected = set(_string_list((pairwise.get('reference_consistency') or {}).get('expected_ids')))
    failed = list(dict.fromkeys(check.get('id') for check in pairwise.get('pairwise_reference_checks') or []
        if isinstance(check, dict) and check.get('status') == 'fail'
        and check.get('id') in expected and (check.get('rubric') or len(check.get('observed_instances') or []) > 1)))
    if not failed:
        return
    # The pairwise judge already described the visible identity correction.
    # Preserve it as a grounded finding consumed by the edit renderer, rather
    # than reducing it to a generic instruction to match the reference again.
    findings = list(merged.get('findings') or [])
    for check in pairwise.get('pairwise_reference_checks') or []:
        if not isinstance(check, dict) or check.get('id') not in failed:
            continue
        correction = check.get('repair_instruction')
        if not isinstance(correction, str) or not 0 < len(correction.strip()) <= 120:
            continue  # Keep the legacy reference-image fallback, never truncate a change.
        requirement = 'reference.' + check['id']
        findings = [finding for finding in findings if not (
            isinstance(finding, dict) and finding.get('requirement_id') == requirement)]
        findings.append({'requirement_id': requirement, 'severity': 'critical',
            'observed': '；'.join(_string_list(check.get('issues'))[:2])[:40],
            'reason': str(check.get('reason') or '可见身份与参考不匹配')[:60],
            'correction': correction.strip()})
    merged['findings'] = findings
    if plan is None:
        plan = {'mode': 'local', 'target_ids': [], 'region': '参考资产',
                'change': '按原要求恢复不匹配参考身份', 'keep': '保留其余正确内容', 'requirement_ids': []}
    targets = list(dict.fromkeys([*plan['target_ids'], *failed]))
    if len(targets) > 4:
        # Never silently drop a diagnosed target just to fit a local-edit cap.
        merged['repair_plan'] = None
        merged['repair_fallback'] = 'full_frame_too_many_failed_targets'
        return
    plan['target_ids'] = targets
    if 'requirement_ids' in plan:
        plan['requirement_ids'] = list(dict.fromkeys([
            *plan['requirement_ids'], *(f'reference.{ref_id}' for ref_id in failed)]))
        if any(isinstance(check,dict) and len(check.get('observed_instances') or []) > 1
               for check in pairwise.get('pairwise_reference_checks') or []):
            plan['requirement_ids'] = list(dict.fromkeys([*plan['requirement_ids'],'image.layout']))
    merged['repair_plan'] = plan


def _merge_pairwise_reference_semantics(base: dict[str, Any], pairwise: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(pairwise, dict):
        return base
    if pairwise.get('status') == 'unverified':
        merged = {**base, 'pairwise_reference_checks': pairwise.get('pairwise_reference_checks') or []}
        merged['warnings'] = [*(base.get('warnings') or []), *(pairwise.get('issues') or [])]
        if base.get('status') != 'fail':
            merged.update(status='unverified', reference_consistency=pairwise.get('reference_consistency') or {},
                          reason=pairwise.get('reason') or '')
        return merged
    if pairwise.get("status") == "fail":
        merged = dict(base)
        # A direct comparison is useful, but it occasionally contradicts a
        # near-perfect holistic identity verdict. Keep one repair attempt for
        # that disagreement, then let the retry controller stop drawing cards
        # indefinitely if the same disagreement repeats.
        strong_base = _strong_base_reference_verdict(base)
        if strong_base and _pairwise_boolean_only_contradiction(pairwise):
            merged["pairwise_only_disagreement"] = True
            merged["pairwise_boolean_contradiction_ignored"] = True
            merged["base_judge_score"] = _bounded_float(
                base.get("score"), default=0.0, minimum=0.0, maximum=1.0
            )
            merged["warnings"] = _string_list(base.get("warnings")) + [
                "pairwise_matched_boolean_contradicted_its_high_confidence_rubric"
            ]
            merged["pairwise_reference_checks"] = (
                pairwise.get("pairwise_reference_checks") or []
            )
            return merged
        if strong_base:
            merged["pairwise_only_disagreement"] = True
            merged["base_judge_score"] = _bounded_float(
                base.get("score"), default=0.0, minimum=0.0, maximum=1.0
            )
        merged["status"] = "fail"
        merged["score"] = min(
            _bounded_float(base.get("score"), default=0.0, minimum=0.0, maximum=1.0),
            _bounded_float(pairwise.get("score"), default=0.0, minimum=0.0, maximum=1.0),
        )
        merged["issues"] = _string_list(base.get("issues")) + _string_list(pairwise.get("issues"))
        merged["warnings"] = _string_list(base.get("warnings")) + _string_list(pairwise.get("warnings"))
        merged["reference_consistency"] = pairwise.get("reference_consistency") or {}
        merged["pairwise_reference_checks"] = pairwise.get("pairwise_reference_checks") or []
        merged["hard_fail"] = list(dict.fromkeys(
            _string_list(base.get("hard_fail")) + _string_list(pairwise.get("hard_fail"))))
        repairs = []
        for source, verdict in (("overall", base), ("reference", pairwise)):
            if verdict.get("status") != "fail":
                continue
            text = str(verdict.get("repair_instruction") or "").strip()
            if not text:
                failures = _string_list(verdict.get("hard_fail")) or _string_list(verdict.get("issues"))
                text = "修复：" + failures[0] if failures else ""
            if text and text not in [item["text"] for item in repairs]:
                repairs.append({"source": source, "text": text})
        merged["repair_instructions"] = repairs
        merged["reason"] = str(base.get("reason") or pairwise.get("reason") or "")[:500]
        merged["repair_instruction"] = " ".join(item["text"] for item in repairs)[:1200]
        _merge_reference_repair_targets(merged, base, pairwise)
        return merged
    merged = dict(base)
    merged["reference_consistency"] = pairwise.get("reference_consistency") or {}
    merged["pairwise_reference_checks"] = pairwise.get("pairwise_reference_checks") or []
    return merged


def _post_semantic_judge_json(
    payload: dict[str, Any],
    *,
    endpoint: str,
    api_key: str,
    timeout_seconds: int,
    max_retries: int,
) -> tuple[dict[str, Any] | None, Exception | None, int | None]:
    from shortdrama_pipeline.core.retry_policy import retry_limit
    max_retries = retry_limit(max_retries)
    started_at = time.monotonic()
    last_error: Exception | None = None
    last_status: int | None = None
    for attempt in range(max_retries + 1):
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                data = json.loads(response.read().decode("utf-8"))
                if isinstance(data, dict):
                    data["_shortdrama_request_metrics"] = {
                        "latency_ms": int((time.monotonic() - started_at) * 1000),
                        "attempts": attempt + 1,
                        "retry_count": attempt,
                        "timeout_seconds": timeout_seconds,
                        "endpoint": endpoint,
                        "last_status": getattr(response, "status", None),
                        "last_error_type": type(last_error).__name__ if last_error else "",
                    }
                    return data, last_error, last_status
                last_error = ValueError("语义评测返回的 JSON 不是对象")
        except urllib.error.HTTPError as error:
            last_status = int(error.code)
            detail = _read_http_error_body(error).replace(api_key, '[REDACTED]') if api_key else _read_http_error_body(error)
            last_error = RuntimeError(f"语义评测 HTTP {error.code}: {detail[:6000]}")
            if error.code not in {429, 500, 502, 503, 504} or attempt >= max_retries:
                break
            time.sleep(min(2**attempt, 8))
        except Exception as error:
            last_error = error
            if attempt >= max_retries:
                break
            time.sleep(min(2**attempt, 8))
    return None, last_error, last_status


def _usage_calls(*values: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for value in values:
        if isinstance(value, list):
            calls.extend(item for item in value if isinstance(item, dict))
        elif isinstance(value, dict):
            calls.append(value)
    return calls


def _semantic_response_last_status(data: dict[str, Any]) -> int | None:
    metrics = data.get("_shortdrama_request_metrics") if isinstance(data, dict) else None
    if not isinstance(metrics, dict):
        return None
    try:
        return int(metrics.get("last_status"))
    except (TypeError, ValueError):
        return None


def _semantic_response_diagnostic_suffix(data: dict[str, Any]) -> str:
    if not isinstance(data, dict):
        return ""
    parts: list[str] = []
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        finish_reason = str(choices[0].get("finish_reason") or "").strip()
        if finish_reason:
            parts.append(f"finish_reason={finish_reason}")
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    completion_tokens = usage.get("completion_tokens")
    if completion_tokens is not None:
        parts.append(f"completion_tokens={completion_tokens}")
    details = usage.get("completion_tokens_details") if isinstance(usage.get("completion_tokens_details"), dict) else {}
    reasoning_tokens = details.get("reasoning_tokens")
    if reasoning_tokens is not None:
        parts.append(f"reasoning_tokens={reasoning_tokens}")
    if not parts:
        return ""
    return " (" + ", ".join(str(part) for part in parts) + ")"




def _parse_semantic_judge_response(
    data: dict[str, Any],
    *,
    threshold: float,
    soft_pass_score: float = 0.60,
    kind: str = "",
    require_reference_consistency: bool = False,
    hard_reference_ids: set[str] | None = None,
    context_reference_ids: set[str] | None = None,
    metadata: dict[str, Any] | None = None,
    spatial_external: bool = False,
    reference_identity_external: bool = False,
    external_reference_ids: set[str] | None = None,
) -> dict[str, Any]:
    text = _extract_response_text(data)
    parsed = _parse_json_object(text)
    if metadata and kind.lower() in {"storyboard", "storyboards", "shot"} and (
            metadata.get("generation_contract") or {}).get("opening_frame"):
        parsed = ground_storyboard_review(parsed, metadata, spatial_external=spatial_external,
            reference_identity_external=reference_identity_external, external_reference_ids=external_reference_ids,
            require_prop_state_checks=True)
        if parsed.get('repair_plan') is not None and storyboard_repair_plan({'semantic': parsed}) is None:
            raise ValueError('Invalid bounded repair_plan fields; use the requested mode, exact target IDs and field lengths')
    rubric = _clean_rubric(parsed.get("rubric"))
    rubric_score = _score_from_rubric(rubric)
    score = rubric_score
    if score is None:
        score = _bounded_float(parsed.get("score"), default=0.0, minimum=0.0, maximum=1.0)
    status = str(parsed.get("status") or "").strip().lower()
    issues = _string_list(parsed.get("issues"))
    warnings = _string_list(parsed.get("warnings"))
    hard_fail = _string_list(parsed.get("hard_fail"))
    scene_views = None
    if kind.lower().startswith('scene') and panel_review_required(metadata or {}):
        scene_views = parse_scene_views(parsed.get('scene_views'))
        for view in scene_views:
            if scene_view_blocks(view):
                hard_fail.append('scene_view_mismatch:' + view['panel'] + ':' + view['observation'])
    prop_views = None
    if kind.lower().startswith('prop') and prop_panel_review_required(metadata or {}):
        prop_views = parse_prop_views(parsed.get('prop_views'))
        for view in prop_views:
            if view['blocking_issue']:
                hard_fail.append('prop_view_mismatch:' + view['panel'] + ':' + view['observation'])
    rubric_critical_issues = _rubric_critical_issues(rubric)
    reference_consistency = parsed.get("reference_consistency") if isinstance(parsed.get("reference_consistency"), dict) else {}
    view_assessment = parsed.get("view_assessment") if isinstance(parsed.get("view_assessment"), dict) else {}
    raw_repair_instruction = str(parsed.get("repair_instruction") or "").strip()[:1200]
    hard_ids = {str(item).strip() for item in (hard_reference_ids or set()) if str(item).strip()}
    context_ids = {str(item).strip() for item in (context_reference_ids or set()) if str(item).strip()}
    hard_reference_problems: list[str] = []
    context_reference_problems: list[str] = []
    if require_reference_consistency:
        ref_status = str(reference_consistency.get("status") or "").strip().lower()
        if not reference_consistency:
            status = "fail"
            issues.append("reference_consistency_missing")
        missing = _string_list(reference_consistency.get("missing_or_wrong_ids")) if reference_consistency else []
        swapped = _string_list(reference_consistency.get("swapped_or_confused_ids")) if reference_consistency else []
        for item in missing[:8]:
            if _reference_issue_matches_any(item, hard_ids):
                hard_reference_problems.append(f"reference_missing_or_wrong:{item}")
            else:
                context_reference_problems.append(f"reference_missing_or_wrong:{item}")
        for item in swapped[:8]:
            if _reference_issue_matches_any(item, hard_ids):
                hard_reference_problems.append(f"reference_swapped_or_confused:{item}")
            else:
                context_reference_problems.append(f"reference_swapped_or_confused:{item}")
        if hard_reference_problems:
            status = "fail"
            issues.append("required_reference_id_mismatch")
            issues.extend(hard_reference_problems[:8])
        elif ref_status == "fail":
            warnings.append("context_reference_not_fully_matched")
        warnings.extend(context_reference_problems[:8])
        issues = _demote_context_only_issues(issues, warnings, context_ids=context_ids, hard_ids=hard_ids)
        if not hard_reference_problems:
            issues = _demote_generic_reference_issues(issues, warnings)
    forced_fail_issues = [f"hard_fail:{item}" for item in hard_fail[:8]]
    forced_fail_issues.extend(rubric_critical_issues[:8])
    if forced_fail_issues:
        status = "fail"
        for item in forced_fail_issues:
            if item not in issues:
                issues.append(item)
    if (
        status == "pass"
        and score < threshold
        and raw_repair_instruction
        and not str(kind or "").strip().lower().startswith(("subject", "character"))
    ):
        status = "fail"
        issues.append("semantic_repair_instruction_present_below_threshold")
    if status not in {"pass", "fail"}:
        status = "pass" if score >= threshold and not issues else "fail"
    if score < threshold and status == "pass":
        if score >= soft_pass_score and not issues:
            warnings.append(f"semantic_soft_pass_below_threshold:{score:.2f}")
        else:
            status = "fail"
            issues.append(f"semantic_score_below_threshold:{score:.2f}")
    if status == "fail" and score >= soft_pass_score and not issues:
        status = "pass"
        warnings.append(f"semantic_soft_pass:{score:.2f}")
    repair_instruction = raw_repair_instruction
    repair_instruction = _reference_repair_instruction(repair_instruction, hard_reference_problems)
    if status != "fail":
        repair_instruction = ""
    asset_scope = None
    asset_view_corrections = None
    board_layout = (metadata or {}).get('reference_layout')
    if ((board_layout == 'prop_six_view_board' and kind.startswith('prop'))
            or (board_layout == 'scene_four_view_board' and kind.startswith('scene'))):
        asset_scope = parsed.get("asset_repair_scope") if status == "fail" else "none"
        presentation = (((metadata or {}).get("asset_generation_contract") or {}).get("constraints") or {}).get("presentation")
        if status == "fail" and (presentation or board_layout == 'scene_four_view_board' or prop_views is not None) and asset_scope not in {"local", "all_views"}:
            raise ValueError("Failed reference-board QA must give asset_repair_scope=local or all_views")
        if status == 'fail':
            asset_view_corrections = parsed.get('asset_view_corrections')
            prop_view_repair_text(asset_view_corrections, reference_layout=board_layout)
            if (board_layout == 'scene_four_view_board' or prop_views is not None) and not asset_view_corrections:
                raise ValueError('Failed reference-board QA must identify the affected panels')
            if scene_views is not None:
                validate_scene_repair_scope(scene_views, asset_scope, asset_view_corrections)
            if prop_views is not None:
                validate_prop_repair_scope(prop_views, asset_scope, asset_view_corrections)
    return {
        "status": status,
        "score": score,
        "issues": issues,
        "warnings": warnings,
        "rubric": rubric,
        "hard_fail": hard_fail,
        "reference_consistency": _clean_reference_consistency(reference_consistency),
        "view_assessment": _clean_view_assessment(view_assessment),
        "reason": str(parsed.get("reason") or "").strip()[:500],
        "repair_instruction": repair_instruction,
        "asset_repair_scope": asset_scope,
        "asset_view_corrections": asset_view_corrections,
        "scene_views": scene_views,
        "prop_views": prop_views,
        "repair_plan": (storyboard_repair_plan({"semantic": parsed})
                        if status == "fail" and kind.lower().startswith(("storyboard", "shot")) else None),
        "findings": parsed.get("findings", []),
        "entity_observations": parsed.get("entity_observations", []),
        "prop_state_checks": parsed.get("prop_state_checks", []),
    }




def _semantic_reference_records(
    paths: list[Path],
    manifest: list[dict[str, Any]],
    *,
    metadata: dict[str, Any],
    kind: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    manifest_by_path = {
        str(Path(str(item.get("path") or "")).resolve()): item
        for item in manifest
        if isinstance(item, dict) and item.get("path")
    }
    required_ids = _metadata_reference_id_set(metadata, "required_reference_ids")
    if not required_ids and str(kind or "").startswith("storyboard"):
        scene_id = str(metadata.get("scene_id") or "").strip()
        if scene_id:
            required_ids.add(f"scene:{scene_id}")
        subjects = metadata.get("subjects") if isinstance(metadata.get("subjects"), list) else []
        if subjects:
            first_subject = str(subjects[0] or "").strip()
            if first_subject:
                required_ids.add(f"subject:{first_subject}")
    context_ids = _metadata_reference_id_set(metadata, "context_reference_ids")
    for path in paths[:10]:
        resolved = Path(path).resolve()
        item = manifest_by_path.get(str(resolved), {})
        kind = str(item.get("kind") or _reference_kind_from_path(resolved)).strip()
        reference_id = str(item.get("id") or resolved.stem).strip()
        full_id = f"{kind}:{reference_id}" if kind and reference_id else reference_id
        required = full_id in required_ids
        records.append(
            {
                "kind": kind,
                "id": reference_id,
                "name": str(item.get("name") or "").strip()[:120],
                "role": str(item.get("role") or "").strip()[:200],
                **({"reference_role": item["reference_role"]} if item.get("reference_role") else {}),
                "path": str(resolved),
                "exists": resolved.exists(),
                "required": required,
                "requirement": "required_visible" if required else "context_only",
                "context": full_id in context_ids or not required,
                **({
                    "spatial_anchor": True,
                    "anchor_positions": item.get("anchor_positions") or {},
                    "anchor_stations": item.get("anchor_stations") or {},
                } if item.get("spatial_anchor") else {}),
            }
        )
    return records


def _metadata_reference_id_set(metadata: dict[str, Any], key: str) -> set[str]:
    value = metadata.get(key) if isinstance(metadata, dict) else None
    if not isinstance(value, list):
        return set()
    return {str(item or "").strip() for item in value if str(item or "").strip()}


def _reference_id(record: dict[str, Any]) -> str:
    kind = str(record.get("kind") or "reference")
    reference_id = str(record.get("id") or "").strip()
    return f"{kind}:{reference_id}" if reference_id else kind


def _required_reference_ids(records: list[dict[str, Any]]) -> set[str]:
    return {_reference_id(record) for record in records if bool(record.get("required"))}


def _context_reference_ids(records: list[dict[str, Any]]) -> set[str]:
    return {_reference_id(record) for record in records if not bool(record.get("required"))}


def _reference_kind_from_path(path: Path) -> str:
    parent = path.parent.name.lower()
    if parent == "subjects":
        return "subject"
    if parent == "props":
        return "prop"
    if parent == "scenes":
        return "scene"
    if parent == "storyboard":
        return "storyboard"
    return parent or "reference"


def _reference_record_label(record: dict[str, Any], index: int) -> str:
    kind = str(record.get("kind") or "reference")
    reference_id = str(record.get("id") or f"ref_{index}")
    name = str(record.get("name") or "")
    role = str(record.get("role") or "")
    parts = [f"kind={kind}", f"id={reference_id}"]
    parts.append(f"requirement={str(record.get('requirement') or 'context_only')}")
    view = str(record.get("view") or "").strip()
    if view:
        parts.append(f"view={view}")
    if name:
        parts.append(f"name={name}")
    if role:
        parts.append(f"role={role}")
    return "; ".join(parts)


def _compact_reference_record_label(record: dict[str, Any], index: int) -> str:
    requirement = "required" if bool(record.get("required")) else "context"
    parts = [_reference_id(record), requirement]
    view = _short_text(record.get("view"), 30)
    if view:
        parts.append(f"view={view}")
    name = _short_text(record.get("name"), 60)
    if name:
        parts.append(f"name={name}")
    return "; ".join(parts)


def _semantic_generation_contract_text(value: Any) -> str:
    if not isinstance(value, dict) or not value:
        return "- <none>"
    lines: list[str] = []
    if isinstance(value.get("opening_frame"), dict):
        lines.append("- opening_frame (time zero, not the later video event): "
                     + json.dumps(value["opening_frame"], ensure_ascii=False))
    if value.get("spatial_layout"):
        lines.append("- spatial_layout: " + json.dumps(value["spatial_layout"], ensure_ascii=False))
    for key in ("required_reference_ids", "physical_reference_ids", "embedded_reference_ids", "context_reference_ids"):
        values = _string_list(value.get(key))
        lines.append(f"- {key}: {', '.join(values) if values else '<none>'}")
    visibility_contracts = (
        value.get("subject_visibility_contracts")
        if isinstance(value.get("subject_visibility_contracts"), dict)
        else {}
    )
    if visibility_contracts:
        lines.append("- subject_visibility_contracts:")
        lines.extend(
            f"  - {ref_id}: {_short_text(contract, 260)}"
            for ref_id, contract in list(visibility_contracts.items())[:8]
        )
    risks = value.get("risk_profile") if isinstance(value.get("risk_profile"), dict) else {}
    if risks:
        for key, item in risks.items():
            if isinstance(item, dict):
                level = str(item.get("level") or "").strip()
                reason = str(item.get("reason") or "").strip()
                lines.append(f"- risk:{key}={level}" + (f" ({reason})" if reason else ""))
    criteria = _string_list(value.get("acceptance_criteria"))
    if criteria:
        lines.append("- acceptance_criteria:")
        lines.extend(f"  - {item}" for item in criteria[:8])
    return "\n".join(lines)


def _compact_semantic_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    for key in (
        "kind",
        "id",
        "name",
        "shot_id",
        "shot_title",
        "scene_id",
        "subjects",
        "props",
        "reference_layout",
        "included_views",
    ):
        value = metadata.get(key)
        if value in (None, ""):
            continue
        if isinstance(value, list):
            compact[key] = [_short_text(item, 60) for item in value[:8] if _short_text(item, 60)]
        else:
            compact[key] = _short_text(value, 140)
    contract = metadata.get("generation_contract") if isinstance(metadata.get("generation_contract"), dict) else {}
    if contract:
        compact["generation_contract"] = {
            "opening_frame": contract.get("opening_frame"),
            "spatial_layout": contract.get("spatial_layout"),
            "required_reference_ids": _string_list(contract.get("required_reference_ids"))[:12],
            "physical_reference_ids": _string_list(contract.get("physical_reference_ids"))[:12],
            "embedded_reference_ids": _string_list(contract.get("embedded_reference_ids"))[:12],
            "speaking_subject_ids": _string_list(contract.get("speaking_subject_ids"))[:12],
            "context_reference_ids": _string_list(contract.get("context_reference_ids"))[:12],
            "subject_visibility_contracts": {
                str(ref_id): _short_text(value, 320)
                for ref_id, value in list(
                    (
                        contract.get("subject_visibility_contracts")
                        if isinstance(contract.get("subject_visibility_contracts"), dict)
                        else {}
                    ).items()
                )[:8]
                if str(ref_id).strip() and str(value or "").strip()
            },
            "risk_profile": _compact_contract_risks(contract.get("risk_profile")),
            "acceptance_criteria": [_short_text(item, 160) for item in _string_list(contract.get("acceptance_criteria"))[:8]],
        }
    return compact


def opening_state_is_invalid(evaluation: dict[str, Any] | None) -> bool:
    """Keep explicit temporal/spatial contradictions recorded as failed QA."""
    evaluation = evaluation or {}
    from .image_review import is_llm_review
    if is_llm_review(evaluation.get('semantic')):
        return False  # The LLM's typed decision already covers its own checks.
    from shortdrama_pipeline.planning.spatial_input_repair import input_conflict_reported
    if input_conflict_reported(evaluation):
        return True
    semantic = evaluation.get("semantic") or {}
    issues = json.dumps(
        [evaluation.get("issues", []), semantic.get("issues", []), semantic.get("hard_fail", [])],
        ensure_ascii=False,
    )
    return any(code in issues for code in ("opening_state_mismatch", "spatial_layout_mismatch"))


def image_qa_has_no_verdict(evaluation: dict[str, Any]) -> bool:
    """Technical QA failures alone are not evidence that an image needs edits.

    Match diagnostic codes, never story words. A grounded visual failure from
    any completed check still permits the ordinary bounded image-retry policy.
    """
    semantic = evaluation.get('semantic') or {}
    from .image_review import is_llm_review
    if is_llm_review(semantic):
        return semantic.get('decision') == 'unverified'
    technical = {'semantic_judge_no_verdict', 'pairwise_judge_no_verdict', 'spatial_assessment_missing'}
    if (semantic.get('repair_plan') or {}).get('mode') == 'input_conflict':
        return False
    unresolved = set()
    has_error = (semantic.get('spatial_assessment') or {}).get('status') == 'error'
    for check in semantic.get('pairwise_reference_checks') or []:
        if 'pairwise_judge_no_verdict' in (check.get('issues') or []):
            unresolved.add(check.get('id'))
            has_error = True
        elif check.get('status') == 'fail':
            return False
    if any(row.get('severity') in {'critical', 'input_conflict'}
           for row in semantic.get('findings') or []):
        return False
    if (semantic.get('spatial_assessment') or {}).get('status') in {'fail', 'input_conflict'}:
        return False
    if any(row.get('critical') for row in (semantic.get('rubric') or {}).values() if isinstance(row, dict)):
        return False
    for value in [*(evaluation.get('issues') or []), *(semantic.get('issues') or []),
                  *(semantic.get('hard_fail') or [])]:
        code, _, detail = str(value).removeprefix('semantic:').partition(':')
        if code in technical:
            has_error = True
        elif code in {'reference_id_mismatch', 'required_reference_id_mismatch'} and detail in unresolved:
            continue
        else:
            return False
    return has_error or any(value in technical for value in semantic.get('warnings') or [])


def required_storyboard_identity_failure(evaluation: dict[str, Any], metadata: dict[str, Any] | None = None) -> bool:
    semantic = evaluation.get('semantic') or {}
    from .image_review import is_llm_review
    if is_llm_review(semantic):
        return False  # No Python-selected identity sub-check or extra budget.
    if semantic.get('pairwise_only_disagreement') and int(evaluation.get('attempt') or 1) >= 2:
        return False
    unknown_ids = {check.get('id') for check in semantic.get('pairwise_reference_checks') or []
                   if 'pairwise_judge_no_verdict' in (check.get('issues') or [])}
    reference = semantic.get('reference_consistency') or {}
    failed_subjects = {value for key in ('missing_or_wrong_ids', 'swapped_or_confused_ids')
                       for value in reference.get(key) or []
                       if value.startswith('subject:') and value not in unknown_ids}
    contract = (metadata or {}).get('generation_contract') or {}
    speaking = {value if value.startswith('subject:') else f'subject:{value}'
                for value in contract.get('speaking_subject_ids') or []}
    if speaking:
        return bool(failed_subjects & speaking)
    if ((metadata or {}).get('visual_directive') or {}).get('interaction_focus') is True:
        return False
    if failed_subjects:
        return True
    # Compatibility with saved evaluations using diagnostic codes instead of
    # structured reference IDs. No story/prose classifier is involved.
    return any(str(value).removeprefix('semantic:').startswith('required_reference_id_mismatch:subject:')
               and str(value).removeprefix('semantic:').partition(':')[2] not in unknown_ids
               for value in evaluation.get('issues') or [])


def image_candidate_quality_rank(evaluation: dict[str, Any], metadata: dict[str, Any] | None = None) -> tuple[int, int, int, float]:
    """Select the best readable saved candidate, without changing its QA result."""
    semantic = evaluation.get('semantic') or {}
    from .image_review import is_llm_review
    if is_llm_review(semantic):
        # The frozen LLM checklist is shared by all attempts. Compare its typed
        # verdicts, not story keywords or a second, Python-authored checklist.
        checks = semantic.get('checks') or []
        blocking = sum(row.get('severity') == 'blocking' for row in checks)
        warnings = sum(row.get('severity') == 'warning' for row in checks)
        return (int(evaluation.get('status') == 'pass'), 1, -blocking, -float(warnings))
    try:
        score = max(0.0, min(1.0, float(semantic.get('score') or 0.0)))
    except (TypeError, ValueError):
        score = 0.0
    critical_count = sum(row.get('severity') == 'critical' for row in semantic.get('findings') or [])
    hard = opening_state_is_invalid(evaluation) or bool(semantic.get('hard_fail')) or any(
        str(value).removeprefix('semantic:').startswith(('hard_fail:', 'rubric_critical:'))
        for value in [*(semantic.get('issues') or []), *(evaluation.get('issues') or [])])
    return (int(evaluation.get('status') == 'pass'),
            int(not required_storyboard_identity_failure(evaluation, metadata)),
            -max(critical_count, int(hard and not image_qa_has_no_verdict(evaluation))), score)


def image_warning_candidate_usable(evaluation: dict[str, Any], metadata: dict[str, Any] | None = None,
                                   *, allow_failed_checks: bool = False) -> bool:
    """Identify evaluated candidates eligible for the requested fallback policy.

    The caller must also verify that the file passed local decoding checks.
    Best-effort delivery retains failed visual checks as warnings, not QA passes.
    Missing verdicts and contradictory inputs retain their separate error policy.
    Read only typed verdict fields and diagnostic codes, never story prose.
    """
    semantic = evaluation.get('semantic') or {}
    from .image_review import is_llm_review
    if allow_failed_checks:
        from shortdrama_pipeline.planning.spatial_input_repair import input_conflict_reported
        if (evaluation.get('status') not in {'pass', 'fail'}
                or input_conflict_reported(evaluation) or image_qa_has_no_verdict(evaluation)):
            return False
        if is_llm_review(semantic):
            return semantic.get('decision') in {'accept', 'repair'} and bool(semantic.get('checks'))
        return evaluation.get('status') == 'pass' or semantic.get('status') in {'pass', 'fail'}
    if is_llm_review(semantic):
        return evaluation.get('status') == 'pass' and semantic.get('decision') == 'accept'
    if evaluation.get('status') not in {'pass', 'fail'} or image_qa_has_no_verdict(evaluation):
        return False
    if (semantic.get('spatial_assessment') or {}).get('status') in {'fail', 'input_conflict', 'error'}:
        return False
    for verdict in (evaluation, semantic):
        if verdict.get('hard_fail') or any(row.get('critical') is True
                for row in (verdict.get('rubric') or {}).values() if isinstance(row, dict)):
            return False
        if any(row.get('severity') in {'critical', 'input_conflict'} for row in verdict.get('findings') or []):
            return False
        reference = verdict.get('reference_consistency') or {}
        if any(reference.get(key) for key in ('missing_or_wrong_ids', 'swapped_or_confused_ids')):
            return False
    rank = image_candidate_quality_rank(evaluation, metadata)
    return bool(rank[1] and rank[2] == 0)


def _compact_contract_risks(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    compact: dict[str, Any] = {}
    for key, item in list(value.items())[:8]:
        if not isinstance(item, dict):
            continue
        compact[str(key)] = {
            "level": _short_text(item.get("level"), 24),
            "reason": _short_text(item.get("reason"), 160),
        }
    return compact


def _compact_generation_prompt_for_judge(prompt: str, *, limit: int) -> str:
    text = str(prompt or "")
    for marker in (
        "\nReference_Context:",
        "\nReference context:",
        "\nReference_Bindings:",
        "\nReference bindings:",
        "\nReference image binding",
        "\n参考图绑定：",
    ):
        if marker in text:
            text = text.split(marker, 1)[0]
            break
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _short_text(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _reference_issue_matches_any(text: str, ids: set[str]) -> bool:
    lowered = str(text or "").lower()
    for reference_id in ids:
        candidate = str(reference_id or "").strip().lower()
        if not candidate:
            continue
        short = candidate.split(":", 1)[1] if ":" in candidate else candidate
        if candidate in lowered or (short and short in lowered):
            return True
    return False


def _reference_repair_instruction(current: str, hard_reference_problems: list[str]) -> str:
    # The judge's localized correction must survive the downstream prompt
    # budget. Prepending a full identity rubric used to truncate the actual
    # action/state repair. Reference IDs are also bound by the retry renderer.
    if str(current or "").strip():
        return str(current).strip()[:1200]
    ids = _reference_problem_ids(hard_reference_problems)
    if not ids:
        return current
    return "按各自参考图修复这些资产的身份、外形或位置错误：" + "、".join(ids) + "。其余正确内容保持不变。"


def _reference_problem_ids(problems: list[str]) -> list[str]:
    values: list[str] = []
    for problem in problems:
        text = str(problem or "")
        for match in re.finditer(r"\b(?:subject|prop|scene):[A-Za-z0-9_]+(?:[.-][A-Za-z0-9_]+)*", text):
            value = match.group(0)
            if value not in values:
                values.append(value)
    return values


def _demote_context_only_issues(
    issues: list[str],
    warnings: list[str],
    *,
    context_ids: set[str],
    hard_ids: set[str],
) -> list[str]:
    kept: list[str] = []
    for issue in issues:
        if (
            context_ids
            and _reference_issue_matches_any(issue, context_ids)
            and not _reference_issue_matches_any(issue, hard_ids)
        ):
            warnings.append(f"context_only:{issue}")
        else:
            kept.append(issue)
    return kept


def _demote_generic_reference_issues(issues: list[str], warnings: list[str]) -> list[str]:
    kept: list[str] = []
    for issue in issues:
        lowered = str(issue or "").lower()
        if lowered in {"reference_id_mismatch", "reference_consistency_missing"}:
            warnings.append(issue)
            continue
        kept.append(issue)
    return kept




def _clean_rubric(value: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(value, dict):
        return {}
    cleaned: dict[str, dict[str, Any]] = {}
    for key, item in value.items():
        criterion = str(key or "").strip()[:80]
        if not criterion or not isinstance(item, dict):
            continue
        max_score = _bounded_float(
            item.get("max_score", item.get("max")),
            default=1.0,
            minimum=0.0,
            maximum=1000.0,
        )
        if max_score <= 0:
            continue
        score = _bounded_float(item.get("score"), default=0.0, minimum=0.0, maximum=max_score)
        cleaned[criterion] = {
            "score": round(score, 4),
            "max_score": round(max_score, 4),
            "critical": _boolish(item.get("critical")),
            "status": str(item.get("status") or "").strip()[:40],
            "reason": str(item.get("reason") or "").strip()[:500],
            "issues": _string_list(item.get("issues"))[:8],
        }
    return cleaned


def _score_from_rubric(rubric: dict[str, dict[str, Any]]) -> float | None:
    if not isinstance(rubric, dict) or not rubric:
        return None
    total_score = 0.0
    total_max = 0.0
    for item in rubric.values():
        if not isinstance(item, dict):
            continue
        max_score = _bounded_float(item.get("max_score"), default=0.0, minimum=0.0, maximum=1000.0)
        if max_score <= 0:
            continue
        score = _bounded_float(item.get("score"), default=0.0, minimum=0.0, maximum=max_score)
        total_score += score
        total_max += max_score
    if total_max <= 0:
        return None
    return round(total_score / total_max, 4)


def _rubric_critical_issues(rubric: dict[str, dict[str, Any]]) -> list[str]:
    if not isinstance(rubric, dict):
        return []
    issues: list[str] = []
    for key, item in rubric.items():
        if not isinstance(item, dict) or not _boolish(item.get("critical")):
            continue
        reason = str(item.get("reason") or "").strip()
        if reason:
            issues.append(f"rubric_critical:{key}:{reason[:160]}")
        else:
            issues.append(f"rubric_critical:{key}")
    return issues


def _rubric_retry_hint(value: Any) -> str:
    rubric = _clean_rubric(value)
    if not rubric:
        return ""
    rows: list[tuple[float, str]] = []
    for key, item in rubric.items():
        max_score = _bounded_float(item.get("max_score"), default=0.0, minimum=0.0, maximum=1000.0)
        if max_score <= 0:
            continue
        score = _bounded_float(item.get("score"), default=0.0, minimum=0.0, maximum=max_score)
        ratio = score / max_score
        critical = _boolish(item.get("critical"))
        if ratio >= 0.80 and not critical:
            continue
        reason = str(item.get("reason") or "").strip()
        label = f"{key} {score:g}/{max_score:g}"
        if critical:
            label += " critical"
        if reason:
            label += f": {reason[:120]}"
        rows.append((ratio, label))
    rows.sort(key=lambda pair: pair[0])
    return "；".join(label for _, label in rows[:4])


def _clean_reference_consistency(value: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return {
        "status": str(value.get("status") or "").strip()[:40],
        "expected_ids": _string_list(value.get("expected_ids"))[:20],
        "matched_ids": _string_list(value.get("matched_ids"))[:20],
        "missing_or_wrong_ids": _string_list(value.get("missing_or_wrong_ids"))[:20],
        "swapped_or_confused_ids": _string_list(value.get("swapped_or_confused_ids"))[:20],
        "reason": str(value.get("reason") or "").strip()[:500],
    }


def _clean_view_assessment(value: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    panel_visibility = value.get("face_visibility_by_panel") if isinstance(value.get("face_visibility_by_panel"), dict) else {}
    front_face_focus = value.get("front_face_focus") if isinstance(value.get("front_face_focus"), dict) else {}
    return {
        "status": str(value.get("status") or "").strip()[:40],
        "noncritical_view_issue": _boolish(value.get("noncritical_view_issue")),
        "requires_frontal_face": _boolish(value.get("requires_frontal_face")),
        "front_face_focus": {
            "used_panel": str(front_face_focus.get("used_panel") or "").strip()[:80],
            "front_face_visible": _boolish(front_face_focus.get("front_face_visible")),
            "eyes_nose_mouth_visible": _boolish(front_face_focus.get("eyes_nose_mouth_visible")),
            "opaque_artifact_on_front_face": _boolish(front_face_focus.get("opaque_artifact_on_front_face")),
            "reason": str(front_face_focus.get("reason") or "").strip()[:500],
        },
        "face_visibility_by_panel": {
            "portrait_or_closeup": str(panel_visibility.get("portrait_or_closeup") or "").strip()[:80],
            "front_full_body": str(panel_visibility.get("front_full_body") or "").strip()[:80],
            "side_or_45_degree": str(panel_visibility.get("side_or_45_degree") or "").strip()[:80],
            "back_view": str(panel_visibility.get("back_view") or "").strip()[:80],
        },
        "reason": str(value.get("reason") or "").strip()[:500],
    }


def _boolish(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value or "").strip().lower()
    return text in {"1", "true", "yes", "y", "pass", "warning"}


def _extract_response_text(data: dict[str, Any]) -> str:
    if isinstance(data.get("output_text"), str):
        return str(data["output_text"])
    if isinstance(data.get("text"), str):
        return str(data["text"])
    choices = data.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if isinstance(message, dict):
                text = _content_text(message.get("content"))
                if text:
                    return text
            text = _content_text(choice.get("text") or choice.get("content"))
            if text:
                return text
    output = data.get("output")
    if isinstance(output, list):
        parts = [_content_text(item.get("content") if isinstance(item, dict) else item) for item in output]
        text = "\n".join(part for part in parts if part)
        if text:
            return text
    raise ValueError("语义评测返回内容没有文本")


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("text", "content", "value", "output_text", "json"):
            text = _content_text(value.get(key))
            if text:
                return text
    if isinstance(value, list):
        return "\n".join(part for item in value if (part := _content_text(item)))
    return ""


def _parse_json_object(text: str) -> dict[str, Any]:
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end <= start:
            raise
        value = json.loads(raw[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("语义评测 JSON 必须是对象")
    return value


def _image_data_url(path: Path, evaluation: dict[str, Any] | None = None) -> str:
    try:
        from PIL import Image

        cfg = evaluation or {}
        min_side = _bounded_int(
            cfg.get("semantic_image_min_side"),
            default=512,
            minimum=256,
            maximum=512,
        )
        max_side = _bounded_int(
            cfg.get("semantic_image_max_side"),
            default=1536,
            minimum=min_side,
            maximum=4096,
        )
        quality = _bounded_int(cfg.get("semantic_image_jpeg_quality"), default=92, minimum=60, maximum=100)
        image_format = str(cfg.get("semantic_image_format") or "jpeg").strip().lower()
        with Image.open(path) as image:
            if cfg.get('semantic_image_show_bounds'):
                from PIL import ImageOps
                padding, border = max(12, max_side // 48), 3
                image.thumbnail((max_side - 2 * (padding + border),) * 2)
                image = ImageOps.expand(image.convert('RGB'), border=border, fill=(96, 104, 116))
                image = ImageOps.expand(image, border=padding, fill='white')
            else:
                image.thumbnail((max_side, max_side))
            buffer = io.BytesIO()
            if image_format == "png":
                image.save(buffer, format="PNG")
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                return f"data:image/png;base64,{encoded}"
            image = image.convert("RGB")
            image.save(buffer, format="JPEG", quality=quality)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        suffix = path.suffix.lower()
        mime = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }.get(suffix, "application/octet-stream")
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"


def _subject_front_face_focus_data_url(path: Path, evaluation: dict[str, Any] | None = None) -> str:
    try:
        from PIL import Image

        cfg = evaluation or {}
        max_side = _bounded_int(cfg.get("semantic_image_max_side"), default=1536, minimum=512, maximum=4096)
        crop_ratio = _bounded_float(
            cfg.get("semantic_subject_front_focus_crop_ratio"),
            default=0.42,
            minimum=0.25,
            maximum=0.65,
        )
        image_format = str(cfg.get("semantic_image_format") or "jpeg").strip().lower()
        quality = _bounded_int(cfg.get("semantic_image_jpeg_quality"), default=92, minimum=60, maximum=100)
        with Image.open(path) as image:
            width, height = image.size
            crop_width = max(1, int(width * crop_ratio))
            crop_height = max(1, int(height * 0.78))
            crop = image.crop((0, 0, crop_width, crop_height))
            crop.thumbnail((max_side, max_side))
            buffer = io.BytesIO()
            if image_format == "png":
                crop.save(buffer, format="PNG")
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                return f"data:image/png;base64,{encoded}"
            crop = crop.convert("RGB")
            crop.save(buffer, format="JPEG", quality=quality)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        return _image_data_url(path, evaluation)


def _read_http_error_body(error: urllib.error.HTTPError) -> str:
    try:
        return error.read().decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def _bounded_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(minimum, min(maximum, number))


def _bounded_float(value: Any, *, default: float, minimum: float, maximum: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return max(minimum, min(maximum, number))


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip()[:240] for item in value if str(item).strip()]


def _inspect_bitmap(path: Path, result: dict[str, Any], issues: list[str], warnings: list[str]) -> None:
    try:
        from PIL import Image

        with Image.open(path) as image:
            width, height = image.size
            result["width"] = width
            result["height"] = height
            result["aspect_ratio"] = round(width / height, 4) if height else 0
            if width <= 0 or height <= 0:
                issues.append("invalid_bitmap_size")
            image.verify()
    except Exception as error:
        issues.append(f"bitmap_decode_failed:{type(error).__name__}")


def _inspect_svg(path: Path, result: dict[str, Any], issues: list[str], warnings: list[str]) -> None:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        issues.append(f"svg_read_failed:{type(error).__name__}")
        return
    result["chars"] = len(text)
    try:
        from xml.etree.ElementTree import fromstring
        if fromstring(text).tag.rsplit('}', 1)[-1] != 'svg':
            issues.append('svg_tag_missing')
    except Exception as error:
        issues.append(f'svg_decode_failed:{type(error).__name__}')


def append_evaluation(run_dir: Path, evaluation: dict[str, Any]) -> None:
    ensure_dir(run_dir)
    path = run_dir / "evaluations.json"
    data: dict[str, Any] = {"evaluations": []}
    if path.exists():
        try:
            loaded = read_json(path)
            if isinstance(loaded, dict) and isinstance(loaded.get("evaluations"), list):
                data = loaded
        except Exception:
            data = {"evaluations": []}
    evaluations = [item for item in data.get("evaluations", []) if isinstance(item, dict)]
    evaluations.append(_jsonable(evaluation))
    data["evaluations"] = evaluations[-2000:]
    write_json(path, data)


def evaluation_summary(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "evaluations.json"
    if not path.exists():
        return {"evaluations": [], "summary": {"pass": 0, "fail": 0, "warning": 0, "retry": 0}}
    try:
        data = read_json(path)
    except Exception:
        return {"evaluations": [], "summary": {"pass": 0, "fail": 0, "warning": 0, "retry": 0}}
    rows = [item for item in data.get("evaluations", []) if isinstance(item, dict)] if isinstance(data, dict) else []
    summary = {"pass": 0, "fail": 0, "warning": 0, "retry": 0}
    for row in rows:
        status = str(row.get("status") or "")
        if status == "pass":
            summary["pass"] += 1
        elif status == "fail":
            summary["fail"] += 1
        if row.get("warnings"):
            summary["warning"] += 1
        if row.get("retry_attempt"):
            summary["retry"] += 1
    return {"evaluations": rows[-200:], "summary": summary}


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value, ensure_ascii=False, default=str)
        return value
    except TypeError:
        return json.loads(json.dumps(value, ensure_ascii=False, default=str))
