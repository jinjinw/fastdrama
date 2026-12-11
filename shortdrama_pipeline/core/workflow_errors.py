"""Typed, bounded recovery signals; never infer repairability from prose."""
from typing import Any

from shortdrama_pipeline.core.retry_policy import ExhaustedOperation


class UserInputError(ValueError):
    """A safe user-facing input rejection, not an internal server failure."""

    def __init__(self, message: str, *, status: int = 400):
        super().__init__(message)
        self.http_status = status


class RecoverableWorkflowError(ValueError):
    def __init__(self, message: str, *, code: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.recovery_details = details or {}


class ProviderOutputBlockedError(RecoverableWorkflowError, ExhaustedOperation):
    """A provider decision is not malformed JSON or an output-length failure."""

    def __init__(self, *, response_id: str = '', source: str = 'completion'):
        super().__init__('Model service blocked the response; no format retry or batch split was performed.',
                         code='provider.output_blocked', details={
                             'response_id': response_id, 'source': source,
                             'next_action': 'Inspect the provider decision and request; do not treat it as truncated JSON.',
                         })
        self.public_message = '模型服务拦截了返回内容，当前任务已停止；这不是JSON格式错误或输出长度不足，未自动拆批重试。'


class RequestFidelityError(RecoverableWorkflowError):
    """A failed authored requirement is repairable, not a server crash."""

    def __init__(self, report: dict[str, Any]):
        import json
        super().__init__('Request fidelity gate failed: ' + json.dumps(report, ensure_ascii=False),
                         code='planning.request_fidelity_failed', details=report)
        self.public_message = '剧本未满足需求，已保留草稿和检查报告；可在当前项目修复或重新策划。'


class PlanningStageError(RecoverableWorkflowError):
    """Expose a stopped planning stage without leaking its prompt or response."""

    def __init__(self, stage: str, error: Exception | None, report: dict[str, Any]):
        cap, used = report.get('max_output_tokens'), report.get('output_tokens')
        incomplete = report.get('incomplete_details') or {}
        limited = (isinstance(cap, int) and isinstance(used, int) and used >= cap
                   or isinstance(incomplete, dict) and incomplete.get('reason') == 'max_output_tokens'
                   or report.get('finish_reason') == 'length')
        super().__init__(f'atomic planning stage {stage} failed: {error}',
            code='planning.output_limit' if limited else 'planning.stage_failed', details={
                'stage': stage, 'max_output_tokens': cap, 'output_tokens': used,
                'response_status': report.get('response_status'), 'error_type': type(error).__name__,
                'diagnosis': str(error)[:600], 'attempt': report.get('attempt'),
            })
        label = {'story_core': '故事梗概', 'story_script_authoring': '剧本创作'}.get(stage, stage)
        if stage.startswith('story_unit_repair_'):
            label = '剧本片段修复（场景/片段 ' + stage.removeprefix('story_unit_repair_').replace('_', '/') + '）'
        self.public_message = (f'{label}输出达到长度上限，结构化结果被截断；任务已停止，草稿和诊断已保存。'
            if limited else f'{label}未通过检查，任务已停止，草稿和诊断已保存。')
        self.retryable = False


class VoiceReferenceUnavailableError(RecoverableWorkflowError, ExhaustedOperation):
    """A missing verified voice is terminal, not permission to guess a voice."""

    def __init__(self, details: dict[str, Any]):
        super().__init__('无法准备经过验证的角色音色，任务已停止，未自动替换音色。'
                         '请检查音色服务，或配置明确的角色音色映射。',
                         code='audio.voice_reference_unavailable', details=details)
        self.retryable = False


class VoiceDesignBlockedError(RecoverableWorkflowError, ExhaustedOperation):
    """Preserve the provider's safety decision for a specific voice request."""

    origin_category = 'provider'

    def __init__(self, speaker: str, *, http_status: int):
        super().__init__(f'角色 {speaker} 的音色设计请求被 ElevenLabs 安全审核拦截。'
                         '请检查该角色的音色来源或对白安排。',
                         code='audio.voice_design_blocked', details={
                             'provider': 'elevenlabs', 'speaker': speaker,
                             'provider_status': 'blocked_generation', 'http_status': http_status,
                         })


class TranscriptReviewUnavailableError(RecoverableWorkflowError, ExhaustedOperation, RuntimeError):
    """An unavailable text adjudicator must not trigger another video render."""

    def __init__(self, *, attempts: int, error_type: str, diagnostic_path: str = ''):
        super().__init__(f'ASR text review unavailable after {attempts} attempt(s); '
                         f'no further video retry should run ({error_type})',
                         code='evaluation.dialogue_transcript_review_unavailable', details={
                             'attempts': attempts, 'error_type': error_type,
                             'diagnostic_path': diagnostic_path})
        self.public_message = '对白转写复核未返回有效结果，任务已停止；未因此重新生成视频，诊断已保存。'
        self.retryable = False


class ImageReviewUnavailableError(RecoverableWorkflowError, ExhaustedOperation):
    """A review protocol failure is not evidence that an image needs redrawing."""

    def __init__(self, stage: str, reason: str, *, diagnostic_path: str = '',
                 http_status: int | None = None, provider_error: str = ''):
        message = (f'图像质检接口返回 HTTP {http_status}，没有得到验收结论；任务已停止，未因此重画图片。'
                   if http_status is not None else
                   '图像验收标准或质检未返回有效结果，任务已停止；未因此重画图片。')
        super().__init__(message,
                         code='evaluation.image_review_unavailable', details={
                             'stage': stage, 'reason': reason, 'diagnostic_path': diagnostic_path,
                             **({'http_status': http_status, 'provider_error': provider_error}
                                if http_status is not None else {})})
        if http_status is not None:
            self.origin_category = 'provider'
        self.retryable = False


class ImageReviewInputConflictError(RecoverableWorkflowError, ExhaustedOperation):
    def __init__(self, reason: str):
        super().__init__('当前图片要求存在矛盾，已停止绘图：' + str(reason)[:300],
                         code='evaluation.image_requirements_conflict', details={'reason': reason})


class ImageReviewInconclusiveError(RecoverableWorkflowError, ExhaustedOperation):
    """A valid judge explicitly lacks evidence; the review service did respond."""

    def __init__(self, reason: str, *, checks: list[dict[str, Any]], diagnostic_path: str = ''):
        super().__init__('图片质检已返回，但关键项证据不足，任务已停止：' + reason[:300],
                         code='evaluation.image_review_inconclusive', details={
                             'reason': reason, 'checks': checks, 'diagnostic_path': diagnostic_path})
        self.retryable = False


class VoiceDesignQuotaError(RecoverableWorkflowError, ExhaustedOperation):
    """A confirmed external quota prevents new required character voices."""

    def __init__(self, used: int | None, maximum: int | None, speakers: list[str], *,
                 provider_status: str = '', http_status: int | None = None):
        count = f'（{used}/{maximum}）' if used is not None and maximum is not None else ''
        super().__init__(f'音色服务创建/编辑额度已耗尽{count}，'
                         '无法准备新的角色音色；当前任务已停止，未自动替换音色。'
                         '请恢复服务额度或配置明确的角色音色映射。',
                         code='audio.voice_design_quota_exhausted', details={
                             'provider': 'elevenlabs', 'used': used, 'limit': maximum,
                             'speakers': speakers,
                             **({'provider_status': provider_status} if provider_status else {}),
                             **({'http_status': http_status} if http_status is not None else {})})
        self.retryable = False


class ProductionStoppedError(RecoverableWorkflowError, ExhaustedOperation):
    """Stop sibling tasks without turning the original failure into cancellation."""

    def __init__(self, failure: dict[str, Any]):
        super().__init__(failure['message'], code=failure['code'],
                         details=failure.get('recovery') or {})
        self.origin_debug_id = str(failure.get('debug_id') or '')
        self.origin_category = str(failure.get('category') or 'validation')


class ProductionEnrichmentError(RecoverableWorkflowError, ExhaustedOperation):
    """Expose the exact stopped production field without another outer retry."""

    def __init__(self, error: Exception, *, batch: int, field: str, attempts: int):
        self.attempts = attempts
        label = {"intro": "片头规划", "subjects": "角色音色档案"}.get(field, "生产参数")
        super().__init__(f"production batch {batch}, field {field or 'batch'}: {error}",
                         code="planning.production_enrichment_failed", details={
                             "batch": batch, "field": field or "batch", "attempts": attempts,
                             "error_type": type(error).__name__, "retry_exhausted": True,
                         })
        self.public_message = f"{label}补全在第{batch}批尝试{attempts}次后仍未通过，生产已停止。"


class ImageQualityError(RecoverableWorkflowError, ExhaustedOperation, RuntimeError):
    """Preserve failed image diagnostics across background stage boundaries."""

    def __init__(self, message: str, metadata: dict[str, Any], evaluation: dict[str, Any]):
        semantic = evaluation.get('semantic') or {}
        self.attempts = int(evaluation.get('attempt') or 1)
        super().__init__(message, code='generation.image_quality_failed', details={
            'kind': metadata.get('kind'), 'id': metadata.get('id'),
            'attempts': self.attempts, 'retry_exhausted': True,
            'hard_fail': semantic.get('hard_fail', [])[:4],
            'repair_plan': semantic.get('repair_plan'),
            'repair_instruction': semantic.get('repair_instruction', ''),
        })


class ClipQualityError(RecoverableWorkflowError, ExhaustedOperation, RuntimeError):
    """A bounded native-video QA failure, not a completed or reusable shot."""

    def __init__(self, shot_id: str, attempts: int, report: dict[str, Any], *, report_path: str,
                 stage: str = 'dialogue'):
        if stage not in {'dialogue', 'camera'}:
            raise ValueError('Unknown native clip QA stage')
        self.attempts = attempts
        super().__init__(f'Native {stage} QA failed for {shot_id} after {attempts} attempts: '
                         + ', '.join(report.get('issues') or []),
            code=f'generation.{stage}_quality_failed', details={
                'kind': 'clip', 'id': shot_id, 'stage': stage, 'attempts': attempts, 'retry_exhausted': True,
                'issues': list(report.get('issues') or []), 'report_path': report_path,
                'rejected_video_path': report.get('rejected_video_path'),
                'expected_text': str(report.get('expected_text') or '')[:240],
                'actual_text': str(report.get('actual_text') or report.get('transcript_text') or '')[:240],
            })
        label = {'dialogue': '对白', 'camera': '画面连续性'}[stage]
        self.public_message = f'镜头{shot_id}的{label}在{attempts}次生成后仍未通过检查，生产已停止，失败视频和诊断已保存。'


class IntroQualityError(RecoverableWorkflowError, ExhaustedOperation, RuntimeError):
    """A failed intro segment must not restart the full production or become slides."""

    def __init__(self, segment_id: str, attempts: int, report: dict[str, Any], *, report_path: str):
        self.attempts = attempts
        unverified = report.get('status') == 'unverified'
        super().__init__(f'Intro segment {segment_id} stopped after {attempts} generation(s): '
                         + str(report.get('evidence') or report.get('reason') or report.get('status')),
            code='generation.intro_quality_failed', details={
                'kind': 'intro', 'id': segment_id, 'stage': 'caption_review' if unverified else 'native_overlay',
                'attempts': attempts, 'retry_exhausted': True, 'report_path': report_path,
                'issues': list(report.get('issues') or []),
                'evidence': str(report.get('evidence') or '')[:400],
                'rejected_video_path': report.get('rejected_video_path'),
            })
        self.public_message = (
            f'片头片段{segment_id}的画面检查未返回有效结论，生产已停止，视频和诊断已保存。' if unverified else
            f'片头片段{segment_id}在{attempts}次生成后仍有非预期画外文字，生产已停止，失败视频和诊断已保存。')
