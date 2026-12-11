"""Review generated frames against the accepted opening and planned handoff."""
from __future__ import annotations

import json
import os
from concurrent.futures import CancelledError
from pathlib import Path
import tempfile
from typing import Any

from shortdrama_pipeline.core.io_utils import ensure_dir, write_json
from shortdrama_pipeline.core.retry_policy import attempt_limit
from shortdrama_pipeline.core.usage import append_run_usage_calls, api_usage_from_response


def review_facts(metadata: dict[str, Any]) -> dict[str, Any]:
    """Only local cast and action facts, not the complete plan or off-screen cast."""
    opening = (metadata.get("visual_directive") or {}).get("opening_frame") or {}
    facts = {
        "cast": [{"id": item.get("id"), "name": item.get("name")}
                 for item in metadata.get("reference_bindings", [])
                 if item.get("kind") == "subject"],
        "action": (metadata.get("i2v_direction_en") or {}).get("event")
                  or metadata.get("description") or "",
        "camera": (metadata.get("i2v_direction_en") or {}).get("camera")
                  or metadata.get("camera") or (opening.get("composition") or {}).get("framing") or "",
        "opening": {key: opening[key] for key in
                    ("description", "subject_ids", "absent_subject_ids") if key in opening},
    }
    if metadata.get("ending_continuity"):
        facts["expected_ending"] = metadata["ending_continuity"]
    return facts


def evaluate_video_frames(
    frames: list[Path], *, opening_frame: Path, metadata: dict[str, Any],
    config: dict[str, Any], check_captions: bool = False,
) -> dict[str, Any]:
    """Let the reviewer choose at most three consequential, shot-specific checks."""
    from shortdrama_pipeline.production.harness import (
        _post_semantic_judge_json, _image_data_url, _parse_json_object,
        _extract_response_text, semantic_evaluation_enabled,
    )

    evaluation = config.get("evaluation") or {}
    if not semantic_evaluation_enabled(config):
        return {"status": "skipped", "reason": "semantic_evaluation_disabled"}
    key_env = str(evaluation.get("semantic_api_key_env") or evaluation.get("api_key_env")
                  or "SHORTDRAMA_PROVIDER_API_KEY")
    api_key = os.environ.get(key_env, "")
    if not api_key:
        raise RuntimeError("Video identity review requires the configured vision API key")
    facts = review_facts(metadata)
    check_ending = bool(facts.get("expected_ending"))
    instruction = (
        "第一张是已确认的起始画面，其余是生成视频的时间顺序采样。"
        "根据起始画面和本镜动作，自定最多三项会影响观众理解的必要检查，再逐项给结论。"
        "重点核对人物身份、是否重复或凭空增员，以及人物与场景关系是否被无故重建；"
        "以实际可见证据为准，允许剧情要求的入画和正常动作；仅被提到的画外人物不是入画指令，"
        "镜头没有要求展开视野时，不为解释动作而补画人物。"
        "身份和空间检查关注清楚可见的变化，不评价表演、微小绘画差异或未知年龄性别。"
    )
    if check_ending:
        instruction += (
            "最后一张是片段的实际尾帧。对照 expected_ending 核对尾帧可见的持物、位置和状态，"
            "在 checks 中用一项 scope 为 ending 汇总结论。尾帧清楚违反剧本，即使动作在镜内自然，也判 fail。"
            "same_as_opening 时参照首帧中的物体与固定地标。略过未列出的视线、姿势和轻微透视变化。"
            "所有相关状态都在画外或证据不足时填 not_visible。"
        )
    else:
        instruction += "按本镜的身份和空间连续性判断，正常动作的完成度不计分。"
    if check_captions:
        instruction += "这些画面尚未烧字幕：清楚可见的画外字幕或悬浮文字需报告，物内文字允许。"
    instruction += (
        '只返回JSON：{"status":"pass或fail","score":0到100,'
        '"checks":[{"item":"本镜必要检查","status":"pass或fail","evidence":"可见依据"}],'
        '"correction":"失败时给一句具体修改要求，100字内；通过为空",'
        '"unwanted_caption":false}。证据不足不要猜测。'
    )
    content = [{"type": "text", "text": instruction + "\n本镜事实：" +
                json.dumps(facts, ensure_ascii=False)},
               {"type": "text", "text": "已确认的起始画面"},
               {"type": "image_url", "image_url": {"url": _image_data_url(opening_frame, evaluation)}}]
    for index, path in enumerate(frames):
        content.extend([{"type": "text", "text": f"视频采样 {index + 1}"},
                        {"type": "image_url", "image_url": {"url": _image_data_url(path, evaluation)}}])
    model = evaluation.get("semantic_model") or evaluation.get("model") or "openai/openai/gpt-6.1-sol"
    payload = {"model": model, "messages": [{"role": "user", "content": content}],
               "max_tokens": 1600, "response_format": {"type": "json_object"}}
    if evaluation.get("semantic_reasoning_effort"):
        payload["reasoning_effort"] = evaluation["semantic_reasoning_effort"]
    usages = []
    for attempt in range(attempt_limit()):
        cancel = config.get("_cancel_check")
        if callable(cancel):
            cancel()
        data, error, _ = _post_semantic_judge_json(
            payload,
            endpoint=str(evaluation.get("semantic_endpoint") or ""), api_key=api_key,
            timeout_seconds=float(evaluation.get("semantic_timeout_seconds") or 60), max_retries=0,
        )
        if data:
            usage = api_usage_from_response(data, stage="judge:video_identity",
                provider="image_semantic_judge", model=str(model),
                metadata={"shot_id": metadata.get("shot_id"), "attempt": attempt + 1})
            if usage:
                usages.append(usage)
        try:
            verdict = _parse_json_object(_extract_response_text(data)) if data else {}
            checks = verdict.get("checks")
            status = verdict.get("status")
            score = verdict.get("score")
            if (status not in {"pass", "fail"} or not isinstance(checks, list)
                    or not 1 <= len(checks) <= 3 or type(score) not in {int, float}
                    or not 0 <= score <= 100 or type(verdict.get("unwanted_caption")) is not bool
                    or not isinstance(verdict.get("correction"), str)):
                raise ValueError("Invalid video review")
            if any(not isinstance(row, dict)
                   or (row.get("status") not in {"pass", "fail"}
                       and not (check_ending and row.get("scope") == "ending" and row.get("status") == "not_visible"))
                   or not isinstance(row.get("item"), str) or not row["item"].strip()
                   or not isinstance(row.get("evidence"), str) or not row["evidence"].strip()
                   for row in checks):
                raise ValueError("Missing review evidence")
            ending_checks = [row for row in checks if row.get("scope") == "ending"] if check_ending else []
            if check_ending and len(ending_checks) != 1:
                raise ValueError("Missing the planned ending check")
            failed = [row for row in checks if row["status"] == "fail"]
            if ((status == "pass" and (failed or check_captions and verdict["unwanted_caption"]))
                    or (status == "fail" and (not failed or not verdict["correction"].strip()))):
                raise ValueError("Inconsistent video review")
        except (ValueError, TypeError, KeyError):
            continue  # Recheck these frames, never regenerate video on malformed JSON.
        issues = list(dict.fromkeys("video_ending_continuity" if row in ending_checks else
                                    "video_identity_continuity" for row in failed))
        return {**verdict, "review_version": 2 if check_ending else 1, "sampled_frames": len(frames),
                "issues": issues,
                "evidence": "；".join(row["evidence"] for row in failed),
                "judge_attempts": attempt + 1, "api_usage": usages}
    return {"status": "unverified", "issues": ["video_identity_review_unavailable"],
            "judge_attempts": attempt_limit(), "api_usage": usages}


def review_clip_continuity(
    clip_path: Path, *, opening_frame: Path, run_dir: Path,
    metadata: dict[str, Any], config: dict[str, Any], attempt: int,
) -> dict[str, Any]:
    from shortdrama_pipeline.providers.local import (
        _ffmpeg_executable, _probe_video_duration, _run_command_batch, _srun_config,
    )

    folder = Path(tempfile.mkdtemp(prefix=f"attempt-{attempt:02d}-",
        dir=ensure_dir(run_dir / "qa/video_identity" / clip_path.stem)))
    duration = _probe_video_duration(clip_path)
    if duration <= 0:
        raise ValueError("Cannot sample an invalid video")
    frames = [folder / f"{index}.jpg" for index in range(3)]
    commands = [[_ffmpeg_executable(), "-hide_banner", "-nostdin", "-loglevel", "error",
                 "-threads", "1", "-ss", str(duration * fraction), "-i", str(clip_path),
                 "-frames:v", "1", "-vf", "scale=640:-2", "-threads", "1", str(frame)]
                for fraction, frame in zip((0, .5, .85), frames)]
    if metadata.get("ending_continuity"):
        commands[-1] = [
            _ffmpeg_executable(), "-hide_banner", "-nostdin", "-loglevel", "error",
            "-threads", "1", "-sseof", str(-min(.3, duration)), "-i", str(clip_path),
            "-map", "0:v:0", "-vf", "scale=640:-2", "-threads", "1", "-update", "1", str(frames[-1]),
        ]
    _run_command_batch(commands, script_path=folder / "sample.sh", parallel_workers=3,
                       srun=_srun_config(config.get("i2v") or {}))
    report = evaluate_video_frames(frames, opening_frame=opening_frame,
        metadata=metadata, config=config)
    usages = report.pop("api_usage", [])
    if usages:
        append_run_usage_calls(run_dir, usages)
    write_json(folder / "review.json", report)
    return report


class VideoContinuityReview:
    """Use the caller's existing generation budget and best-candidate policy."""

    def __init__(self, run_dir: Path, opening_frame: Path, *, metadata: dict[str, Any],
                 config: dict[str, Any]):
        from shortdrama_pipeline.production.harness import semantic_evaluation_enabled

        self.run_dir, self.opening_frame = run_dir, opening_frame
        self.metadata, self.config = metadata, config
        existing_silent_review = not metadata.get("subtitle_cues") and metadata.get("subject_ids")
        self.enabled = bool(metadata.get("native_dialogue") and semantic_evaluation_enabled(config)
                            and (existing_silent_review or metadata.get("review_ending_change")))
        self.max_attempts = attempt_limit() if self.enabled else 1
        self.retry_metadata: dict[str, Any] = {}
        self.candidates = None

    def check(self, result: Any, *, attempt: int, maximum: int) -> bool:
        if not self.enabled:
            return False
        cancel = self.config.get("_cancel_check")
        if callable(cancel):
            cancel()
        if self.candidates is None:
            from shortdrama_pipeline.production.dialogue_candidates import NativeDialogueCandidates
            self.candidates = NativeDialogueCandidates(self.run_dir, result.path,
                config=self.config.get("i2v") or {}, review_kind="identity")
        try:
            report = review_clip_continuity(result.path, opening_frame=self.opening_frame,
                run_dir=self.run_dir, metadata=self.metadata, config=self.config, attempt=attempt)
        except CancelledError:
            raise
        except Exception as error:
            report = {"status": "unverified", "accepted_with_warning": True,
                      "issues": ["video_identity_review_unavailable"], "error_type": type(error).__name__}
        if report.get("status") == "unverified":
            report["accepted_with_warning"] = True
        result.metadata["identity_qa"] = report
        write_json(Path(str(result.path) + ".identity-qa.json"), report)
        if report.get("status") != "fail":
            return False
        self.candidates.record(result, attempt=attempt, qa=report, transcript={}, cues=[])
        self.retry_metadata = {"evidence": report.get("evidence", "")[:200],
                               "correction": report.get("correction", "")[:100]}
        if attempt < maximum:
            print(f"[visual-retry] {result.path.stem}: {report.get('evidence', '')}", flush=True)
            return True
        selection = self.candidates.restore_best(result, attempts=attempt, allow_content_warning=True)
        if selection is None:
            raise RuntimeError("No decodable native video candidate after visual retries")
        return False
