"""Adjudicate substitution-only ASR alarms without judging or replacing audio."""
from __future__ import annotations

import copy
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import time
from typing import Any

from shortdrama_pipeline.core.io_utils import write_json
from shortdrama_pipeline.core.retry_policy import attempt_limit, retry_limit
from shortdrama_pipeline.core.usage import api_usage_from_response, append_run_usage_calls
from .dialogue_qa import _words


INSTRUCTION = (
    '你只复核原台词与ASR转写的用字差异，没有听到音频，不评价音色或表演。'
    '逐项判断差异是否仅为本句读音相同的转写用字差异（asr_spelling），'
    '还是实际内容变化（content_change），或证据不足（uncertain）。'
    '先比较本句实际读音，中文包括声调。读音相同而仅选字不同，归asr_spelling；'
    '不能仅凭字面意思、指代或姓名写法不同断言演员说错，因为你没有听到音频。'
    '读音不同且改变了数量、否定、身份或原意才归content_change；仅近音或读音不确定归uncertain。'
    '不把同义改写当作准确对白，不改原台词。'
    '只返回JSON：{"differences":[{"id":"给定编号","decision":"asr_spelling|content_change|uncertain",'
    '"evidence":"简短的读音及语境依据"}]}。覆盖全部编号，不改写原台词或转写。'
)


def review_asr_substitutions(report: dict[str, Any], *, config: dict[str, Any],
                             run_dir: Path | None, shot_id: str) -> dict[str, Any]:
    """Ordinary passes, insertions, omissions and other alarms need no LLM call.

    The verdict concerns transcription spelling, not verified spoken identity.
    Raw transcript, WER and original issues remain available for inspection.
    Uncertainty retains the alarm; service failure stops, rather than spending
    another video render to repair an unavailable text judge.
    """
    issues = set(report.get('issues') or [])
    if ('high_word_error_rate' not in issues or issues - {'high_word_error_rate', 'flat_audio_dynamics'}
            or report.get('insertions') != 0 or report.get('deletions') != 0
            or not report.get('substitutions')):
        return report
    evaluation = config.get('evaluation') or {}
    endpoint = str(evaluation.get('semantic_endpoint') or '')
    model = str(evaluation.get('semantic_model') or evaluation.get('model') or '')
    key_env = str(evaluation.get('semantic_api_key_env') or evaluation.get('api_key_env')
                  or 'SHORTDRAMA_PROVIDER_API_KEY')
    api_key = os.environ.get(key_env, '')
    if not endpoint or not model or not api_key or evaluation.get('enabled', True) is False:
        return {**report, 'asr_text_review': {'status': 'unavailable', 'reason': 'judge_not_configured'}}

    expected = _words(str(report['expected_text']))
    actual = _words(str(report['actual_text']))
    spans = [{'id': str(index), 'expected': ''.join(expected[i:j]),
              'transcribed': ''.join(actual[k:l])}
             for index, (tag, i, j, k, l) in enumerate(
                 SequenceMatcher(None, expected, actual, autojunk=False).get_opcodes()) if tag != 'equal']
    from shortdrama_pipeline.production.harness import (
        _post_semantic_judge_json, _parse_json_object, _extract_response_text,
    )
    payload = {'model': model, 'messages': [
        {'role': 'system', 'content': INSTRUCTION},
        {'role': 'user', 'content': json.dumps({
            'response_format': 'JSON',
            'expected_dialogue': report['expected_text'], 'asr_transcript': report['actual_text'],
            'differences': spans}, ensure_ascii=False)}],
        'max_tokens': 900, 'response_format': {'type': 'json_object'}}
    usages, attempts = [], []
    result = copy.deepcopy(report)
    started = time.monotonic()
    diagnostic = None
    if run_dir is not None:
        import uuid
        diagnostic = Path(run_dir) / 'qa/dialogue_transcripts' / f'{shot_id}-{uuid.uuid4().hex[:12]}.json'
    try:
        limit = attempt_limit(retry_limit(evaluation.get('semantic_max_retries')) + 1)
        error: Exception | None = None
        for attempt in range(limit):
            data, error, status = _post_semantic_judge_json(payload, endpoint=endpoint, api_key=api_key,
                timeout_seconds=min(90, max(10, int(evaluation.get('semantic_timeout_seconds') or 60))),
                max_retries=0)
            if data is None:
                attempts.append({'attempt': attempt + 1, 'http_status': status,
                                 'error_type': type(error).__name__,
                                 'error': str(error).replace(api_key, '[REDACTED]')[:1000]})
                if status is not None and status not in {408, 429, 500, 502, 503, 504, 507}:
                    break
                if attempt + 1 < limit:
                    time.sleep(min(2 ** attempt, 8))
                continue
            call = api_usage_from_response(data, stage='judge:dialogue_transcript',
                provider='llm_transcript_review', model=model, metadata={'shot_id': shot_id})
            if call:
                usages.append(call)
            try:
                verdict = _parse_json_object(_extract_response_text(data))
                rows = verdict.get('differences')
                ids = {span['id'] for span in spans}
                if (not isinstance(rows, list) or len(rows) != len(ids)
                        or {r.get('id') for r in rows if isinstance(r, dict)} != ids
                        or any(not isinstance(r, dict)
                               or r.get('decision') not in {'asr_spelling', 'content_change', 'uncertain'}
                               or not isinstance(r.get('evidence'), str) or not r['evidence'].strip()
                               for r in rows)):
                    raise ValueError('Expected one evidenced decision for every difference ID')
            except (ValueError, TypeError, KeyError) as failure:
                error = failure
                attempts.append({'attempt': attempt + 1, 'format_error': str(failure)[:180]})
                continue
            spelling_only = bool(rows) and all(r['decision'] == 'asr_spelling' for r in rows)
            result['asr_text_review'] = {
                'status': 'asr_spelling_only' if spelling_only else 'alarm_retained',
                'evidence_scope': 'text_only_not_audio_verified', 'differences': rows,
                'original_status': report['status'], 'original_issues': list(report['issues']),
                'processing_seconds': round(time.monotonic() - started, 3)}
            if spelling_only:
                result['issues'] = [issue for issue in report['issues'] if issue != 'high_word_error_rate']
                result['status'] = 'fail' if result['issues'] else 'pass'
                result['warnings'] = [*report.get('warnings', []), 'probable_asr_spelling_difference']
            return result
        from shortdrama_pipeline.core.workflow_errors import TranscriptReviewUnavailableError
        raise TranscriptReviewUnavailableError(attempts=len(attempts), error_type=type(error).__name__,
                                               diagnostic_path=str(diagnostic or ''))
    finally:
        if diagnostic is not None:
            write_json(diagnostic, {'source_report': report, 'result': result,
                                    'request': payload, 'attempts': attempts, 'usage': usages})
            if usages:
                append_run_usage_calls(Path(run_dir), usages, config)
