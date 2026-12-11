"""Read intro operation boundaries without mistaking queue time for work.

New productions have explicit client/QA timers. Older productions can expose
the same call sequence through prompt and check artifacts; those intervals
remain explicitly estimated and never overwrite the original timing records.
"""
from __future__ import annotations

import json
import math
from pathlib import Path


def request_submission_time(job: dict) -> float | None:
    start = job.get('started_at')
    if start is None:
        return None
    try:
        start = float(start)
        submitted = job.get('submitted_at')
        if submitted is None:
            wait = job.get('queue_wait_s')
            if wait is None or float(wait) < 0:
                return None
            submitted = start - float(wait)
        submitted = float(submitted)
        return submitted if math.isfinite(submitted) and math.isfinite(start) and submitted <= start else None
    except (ValueError, TypeError):
        return None


def _record(activity, start, end, *, estimated=False, source='', **details):
    return {'record_kind': 'intro_activity', 'activity': activity,
            'started_at': float(start), 'finished_at': float(end),
            'duration_seconds': max(0., float(end) - float(start)), 'status': 'complete',
            'work_performed': True, 'reused': False, 'estimated': estimated,
            'timing_source': source, 'details': details}


def _without_queues(start, end, queues):
    cursor = start
    for a, b in sorted(queues):
        a, b = max(start, a), min(end, b)
        if b <= cursor or b <= a:
            continue
        if a > cursor:
            yield cursor, a
        cursor = max(cursor, b)
    if cursor < end:
        yield cursor, end


def _request_id(job):
    return job.get('request_id') or job.get('id')


def _same_request(left, right):
    left_id, right_id = _request_id(left), _request_id(right)
    if left_id is not None or right_id is not None:
        return left_id is not None and left_id == right_id
    return (left.get('started_at') is not None
            and (left.get('started_at'), left.get('completed_at'))
            == (right.get('started_at'), right.get('completed_at')))


def load_intro_request_timing(run_dir: Path, jobs: list[dict], records: list[dict],
                            *, origin: float, finish: float) -> dict:
    activities, waits, errors = [], [], []
    calls = [row for row in records if row.get('activity') == 'video_request'
             and row.get('work_performed') is not False and not row.get('reused')]
    grouped = {}
    for job in jobs:
        if job.get('started_at') is None or job.get('completed_at') is None:
            continue
        start, end = float(job['started_at']), float(job['completed_at'])
        if not (origin <= start <= end <= finish):
            continue
        output = str(job.get('output_path') or job.get('generated_output_file') or '')
        if not output:
            continue
        raw = Path(output)
        artifact_raw = Path(job.get('_profile_artifact_path') or raw)
        if (not raw.resolve().is_relative_to(run_dir.resolve())
                or not artifact_raw.resolve().is_relative_to(run_dir.resolve())):
            errors.append({'output_path': output, 'error_type': 'OutputOutsideRun'})
            continue
        submitted = request_submission_time(job)
        queue = (max(origin, submitted), start) if submitted is not None else None
        if queue and queue[1] > queue[0]:
            waits.append({'start': queue[0], 'end': queue[1], 'reason': 'video_worker_queue',
                          'label': '等视频服务', 'source': 'request_submission_and_worker_start',
                          'output_path': output, 'request_id': _request_id(job)})
        call = next((row for row in calls
                     if str((row.get('details') or {}).get('output_path')) == output
                     and row['started_at'] <= start <= row['finished_at']), None)
        if call:
            # A provider call can contain sequential retries. Subtract all
            # of that call's queues together, but never another call's queue:
            # one intro beat may work while a sibling is still queued.
            key = (output, call['started_at'], call['finished_at'])
            group = grouped.setdefault(key, {'call': call, 'queues': []})
            if queue:
                group['queues'].append(queue)
            continue

        # Never associate the latest prompt/check files with an earlier retry.
        sidecar = artifact_raw.with_suffix(artifact_raw.suffix + '.job.json')
        try:
            current = json.loads(sidecar.read_text(encoding='utf-8'))
            if not _same_request(current, job):
                continue
            candidates = [artifact_raw.with_suffix(artifact_raw.suffix + suffix) for suffix in (
                '.director.prompt.txt', '.gpt-context-ir.request.json', '.context-ir.request.json')]
            before = submitted if submitted is not None else start
            sources = [path for path in candidates if path.is_file()
                       and origin <= path.stat().st_mtime <= before]
            call_start = min((path.stat().st_mtime for path in sources), default=start)
            call_end = max(end, sidecar.stat().st_mtime) if sidecar.stat().st_mtime <= finish else end
            check_path = artifact_raw.with_suffix(artifact_raw.suffix + '.native_caption_check.json')
            if check_path.is_file() and artifact_raw.is_file():
                check = json.loads(check_path.read_text(encoding='utf-8'))
                signature = check.get('signature') or []
                raw_stat = artifact_raw.stat()
                matches = any(len(item) >= 3 and str(item[0]) == str(raw)
                              and item[1] == raw_stat.st_size and item[2] == raw_stat.st_mtime_ns
                              for item in signature if isinstance(item, list))
                if matches and end <= check_path.stat().st_mtime <= finish:
                    call_end = max(call_end, check_path.stat().st_mtime)
                    sources.append(check_path)
            if not sources:
                continue
            for a, b in _without_queues(call_start, call_end, [queue] if queue else []):
                if b > a:
                    activities.append(_record('request_work', a, b, estimated=True,
                        source='legacy_client_prompt_and_check_artifact_bounds', output_path=output,
                        request_id=_request_id(job), evidence=[str(path) for path in sources]))
        except (OSError, ValueError, TypeError, KeyError) as error:
            errors.append({'output_path': output, 'error_type': type(error).__name__})
    for group in grouped.values():
        call = group['call']
        for a, b in _without_queues(call['started_at'], call['finished_at'], group['queues']):
            activities.append(_record('request_work', a, b, source='client_operation_timer',
                                      output_path=(call.get('details') or {}).get('output_path')))
    matched = {id(group['call']) for group in grouped.values()}
    for call in calls:
        if id(call) not in matched:
            errors.append({'output_path': (call.get('details') or {}).get('output_path'),
                           'error_type': 'ClientCallWithoutCompletedWorkerTiming',
                           'started_at': call['started_at'], 'finished_at': call['finished_at']})
    return {'activities': activities, 'waits': waits, 'errors': errors}


def intro_dependency_waits(events: list[dict], timings: list[dict], *, start: float,
                          end: float) -> list[dict]:
    accepted = {}
    for row in timings:
        if row.get('kind') == 'event:item_complete' and row.get('stage') == 'storyboard':
            if row.get('item_id') and row.get('finished_at') is not None:
                accepted.setdefault(str(row['item_id']), []).append(float(row['finished_at']))
    for event in events:
        if event.get('type') == 'item_complete' and event.get('stage') == 'storyboard':
            metadata = event.get('metadata') or {}
            identity = metadata.get('id') or metadata.get('shot_id')
            if identity and event.get('created_at') is not None:
                accepted.setdefault(str(identity), []).append(float(event['created_at']))
    waits = []
    for event in events:
        metadata = event.get('metadata') or {}
        anchor = metadata.get('anchor_shot_id')
        if (event.get('type') != 'parallel_started' or event.get('stage') != 'intro'
                or not anchor or event.get('created_at') is None):
            continue
        released = float(event['created_at'])
        if not start <= released <= end:
            continue
        completions = [value for value in accepted.get(str(anchor), []) if start <= value <= released]
        if completions:
            waits.append({'start': start, 'end': max(completions), 'reason': 'storyboard_dependency',
                          'label': '等分镜图', 'upstream_stage': 7, 'shot_id': str(anchor),
                          'source': 'accepted_storyboard_and_keyframe_release_events'})
    return waits


def _prompt_storyboard_candidate(request: Path) -> dict | None:
    paths = json.loads(request.read_text(encoding='utf-8')).get('image_paths') or []
    if not isinstance(paths, list) or not paths or not isinstance(paths[0], str):
        return None
    image = Path(paths[0])
    if image.parts[-4:-2] != ('image_attempts', 'storyboard'):
        return None
    prefix, _, attempt = image.stem.partition('_')
    if prefix == 'attempt' and attempt.isdecimal():
        return {'shot_id': image.parent.name, 'attempt': int(attempt)}
    return None


def prompt_compilation_intervals(jobs: list[dict], *, origin: float, finish: float,
                                 prefetch_dir: Path | None = None) -> list[dict]:
    """Recover body prompt work, including candidates discarded after image checks."""
    limits: dict[Path, float] = {}
    # These are the original requests. Promoted copies in the main clip
    # directory may point to the accepted image rather than its candidate.
    if prefetch_dir is not None:
        suffix = '.gpt-context-ir.cache.json'
        for cache in prefetch_dir.glob(f'*{suffix}'):
            limits[cache.with_name(cache.name.removesuffix(suffix))] = finish
    for job in jobs:
        output = job.get('output_path') or job.get('generated_output_file')
        if not output or job.get('started_at') is None:
            continue
        raw = Path(str(output))
        limit = request_submission_time(job)
        if limit is None:
            try:
                limit = float(job['started_at'])
            except (ValueError, TypeError):
                continue
        limits[raw] = max(limit, limits.get(raw, origin))

    intervals, seen = [], set()
    for raw, limit in limits.items():
        request = raw.with_suffix(raw.suffix + '.gpt-context-ir.request.json')
        cache = raw.with_suffix(raw.suffix + '.gpt-context-ir.cache.json')
        try:
            start = request.stat().st_mtime
            end = float(json.loads(cache.read_text(encoding='utf-8'))['created_at'])
            key = (start, end)
            if key not in seen and origin <= start <= end <= min(limit, finish):
                record = {'start': start, 'end': end, 'estimated': True,
                          'source': 'prompt_request_artifact_and_local_cache_timestamp',
                          'output_path': str(raw)}
                try:
                    candidate = _prompt_storyboard_candidate(request)
                except (OSError, ValueError, TypeError, AttributeError):
                    candidate = None
                if candidate is not None:
                    record['storyboard_candidate'] = candidate
                seen.add(key)
                intervals.append(record)
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return sorted(intervals, key=lambda row: row['start'])


def prompt_storyboard_waits(timings: list[dict], prompts: list[dict], jobs: list[dict], *,
                            origin: float, finish: float) -> list[dict]:
    """Attribute a prompt's input wait to its specific storyboard attempt."""
    item_starts: dict[tuple, float] = {}
    provider_calls: dict[tuple, list[dict]] = {}
    for timing in timings:
        if (timing.get('stage') != 'storyboard'
                or timing.get('started_at') is None or timing.get('finished_at') is None):
            continue
        if timing.get('kind') == 'event:item_complete':
            item_starts[timing.get('job_id'), timing.get('item_id')] = float(timing['started_at'])
        elif timing.get('activity') == 'provider':
            key = (timing.get('item_id'), timing.get('attempt'))
            provider_calls.setdefault(key, []).append(timing)
    for job in jobs:
        for event in job.get('events') or []:
            if event.get('stage') != 'storyboard' or event.get('type') != 'dependency_waiting':
                continue
            shot_id = (event.get('metadata') or {}).get('id')
            waiting_at = event.get('created_at')
            if shot_id and isinstance(waiting_at, (int, float)):
                key = (job.get('job_id'), shot_id)
                item_starts[key] = min(waiting_at, item_starts.get(key, waiting_at))

    waits = []
    for prompt in prompts:
        candidate = prompt.get('storyboard_candidate')
        if candidate is None:
            continue
        key = (candidate['shot_id'], candidate['attempt'])
        # File timestamps can be rounded to seconds, so include the matching
        # call if its reported finish is within that rounding window.
        call = max((value for value in provider_calls.get(key, [])
                    if float(value['finished_at']) <= prompt['start'] + 1),
                   key=lambda value: float(value['finished_at']), default=None)
        if call is None:
            continue
        start = float(call['started_at'])
        if candidate['attempt'] == 1:
            start = item_starts.get((call.get('job_id'), candidate['shot_id']), start)
        start, end = max(origin, start), min(finish, float(call['finished_at']))
        if end > start:
            waits.append({'start': start, 'end': end, 'reason': 'storyboard_candidate',
                          'label': '等分镜候选图', 'shot_id': candidate['shot_id'],
                          'source': 'storyboard_attempt_and_prompt_artifacts'})
    return waits
