"""Confirm ambiguous scale alarms without judging story content or performances."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

from shortdrama_pipeline.core.io_utils import ensure_dir, write_json


def confirm_scale_transition(
    clip_path: Path, report: dict[str, Any], *, run_dir: Path,
    config: dict[str, Any], duration_seconds: float, ffmpeg_binary: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Only a scale-only alarm needs visual confirmation; uncertainty still fails.

    A fitted motion-field slope is not itself a camera cut. Actor entry and
    perspective can change that slope during continuous camera movement.
    Preserve the exact candidate and inspect a short ordered frame sequence.
    Strong scene-change evidence and ordinary passing clips take no API call.
    """
    if (not report.get('abrupt_reframe') or report.get('failure_mode') != 'rapid_scale_step'
            or float(report.get('maximum_scene_score') or 0) >= float(report.get('threshold', .12))):
        return report, []
    from shortdrama_pipeline.production.harness import (
        _post_semantic_judge_json, _image_data_url, _parse_json_object,
        _extract_response_text, semantic_evaluation_enabled,
    )
    from shortdrama_pipeline.core.usage import api_usage_from_response
    from .clip_visual_qa import _resolve_ffmpeg, _run

    evaluation = config.get('evaluation') or {}
    endpoint = str(evaluation.get('semantic_endpoint') or '')
    model = str(evaluation.get('semantic_model') or evaluation.get('model') or '')
    key_env = str(evaluation.get('semantic_api_key_env') or evaluation.get('api_key_env')
                  or 'SHORTDRAMA_PROVIDER_API_KEY')
    api_key = os.environ.get(key_env, '')
    if not (evaluation.get('enabled', True) and semantic_evaluation_enabled(config)
            and endpoint and model and api_key):
        return {**report, 'transition_review': {'status': 'unavailable', 'reason': 'vision_not_configured'}}, []
    started = time.monotonic()
    result = dict(report)
    usages = []
    evidence_dir = Path(tempfile.mkdtemp(prefix='scale-', dir=ensure_dir(Path(run_dir) / 'qa' / 'camera_transitions')))
    review: dict[str, Any] = {'status': 'unavailable', 'evidence_dir': str(evidence_dir)}
    try:
        snapshot = evidence_dir / 'source.mp4'
        try:
            os.link(clip_path, snapshot)
        except OSError:
            shutil.copy2(clip_path, snapshot)
        center = float(report['transition_time_seconds'])
        ffmpeg = _resolve_ffmpeg(ffmpeg_binary)
        frames = []
        for index, offset in enumerate((-.25, -1/12, 0, 1/12, .25)):
            at = max(0, min(float(duration_seconds) - .01, center + offset))
            frame = evidence_dir / f'{index:02d}.png'
            decoded = _run([ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error',
                '-threads', '2', '-ss', str(at), '-i', str(snapshot), '-frames:v', '1',
                '-vf', 'scale=768:-2', '-threads', '2', str(frame)], timeout=30)
            if decoded.returncode or not frame.is_file():
                raise RuntimeError('transition frame extraction failed')
            frames.append((at, frame))
        content: list[dict[str, Any]] = [{'type': 'text', 'text': (
            '只判断相邻帧间是否发生突然切镜或尺度跳变，不评价人物、剧情、画质或表演。'
            '按时间顺序观察：平滑推拉/横移、透视变化和人物入画不算突跳。'
            '只有构图或尺度在相邻帧间突然改变且不能用连续运动解释，才判abrupt_change。'
            '连续运动判smooth_motion，证据不足判uncertain。'
            '只返回JSON：{"classification":"smooth_motion|abrupt_change|uncertain","evidence":"80字内可见依据"}。')}]
        for at, frame in frames:
            content.extend([{'type': 'text', 'text': f't={at:.3f}s'},
                {'type': 'image_url', 'image_url': {'url': _image_data_url(frame, evaluation)}}])
        payload = {'model': model, 'messages': [
            {'role': 'system', 'content': '独立检查相邻视频帧的镜头连续性，不把运动检测器的报警当结论。'},
            {'role': 'user', 'content': content}], 'max_tokens': 1200,
            'response_format': {'type': 'json_object'}}
        data, error, _ = _post_semantic_judge_json(payload, endpoint=endpoint, api_key=api_key,
            timeout_seconds=min(90, max(10, int(evaluation.get('semantic_timeout_seconds') or 60))), max_retries=0)
        if not data:
            raise RuntimeError(f'transition review unavailable: {type(error).__name__}')
        usage = api_usage_from_response(data, stage='judge:camera_continuity',
            provider='image_semantic_judge', model=model, metadata={'shot_id': report.get('shot_id')})
        if usage:
            usages.append(usage)
        verdict = _parse_json_object(_extract_response_text(data))
        classification = verdict.get('classification')
        evidence = verdict.get('evidence')
        if (classification not in {'smooth_motion', 'abrupt_change', 'uncertain'}
                or not isinstance(evidence, str) or not evidence.strip()):
            raise ValueError('invalid transition verdict')
        review.update(status=classification, evidence=evidence[:400])
        if classification == 'smooth_motion':
            result.update(status='pass', abrupt_reframe=False, failure_mode=None,
                          suspected_transition_time_seconds=center, transition_time_seconds=None)
    except Exception as error:
        review['error'] = f'{type(error).__name__}: {error}'[:400]
    review['processing_seconds'] = round(time.monotonic() - started, 3)
    result['transition_review'] = review
    write_json(evidence_dir / 'review.json', {'original_detector': report, 'result': result, 'usage': usages})
    if report.get('report_path'):
        target = Path(report['report_path']).resolve()
        if target.is_relative_to(Path(run_dir).resolve()):
            write_json(target, result)
    return result, usages
