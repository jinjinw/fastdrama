"""Independent timing records for intro work shared by CLI and frontend.

One atomic file per call avoids racing the application's shared timing log.
Recording failure must never replace a media result or its original exception.
"""
from __future__ import annotations

from functools import wraps
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import json
import math
import time
import uuid
import warnings

from shortdrama_pipeline.core.io_utils import write_json

_clock = time.time
_current_activity: ContextVar[dict | None] = ContextVar('intro_activity', default=None)


def mark_intro_activity_reused(activity: str | None = None) -> None:
    """Record a cache-only return without classifying it as production work."""
    record = _current_activity.get()
    if record is not None and (activity is None or record.get('activity') == activity):
        record.update(work_performed=False, reused=True)


@contextmanager
def intro_activity(run_dir, activity: str, *, details: dict | None = None):
    if run_dir is None:
        token = _current_activity.set(None)
        try:
            yield None
        finally:
            _current_activity.reset(token)
        return
    started = _clock()
    record = {'activity': activity, 'work_performed': True, 'reused': False}
    if details:
        record['details'] = dict(details)
    token = _current_activity.set(record)
    status, error_type = 'complete', None
    try:
        yield record
    except BaseException as error:
        status, error_type = 'failed', type(error).__name__
        raise
    finally:
        finished = _clock()
        _current_activity.reset(token)
        try:
            write_json(Path(run_dir) / 'intro' / 'activity' / f'{uuid.uuid4().hex}.json', {
                'record_kind': 'intro_activity', 'activity': activity,
                'started_at': started, 'finished_at': finished,
                'duration_seconds': max(0., finished - started),
                'status': status, 'error_type': error_type,
                **record,
                'timing_scope': 'operation_wall_including_provider_waits_not_cpu_utilization',
            })
        except Exception as error:
            try:
                warnings.warn(f'Intro timing was not recorded ({type(error).__name__}).',
                              RuntimeWarning, stacklevel=2)
            except Exception:
                # A warnings-as-errors policy must not replace a renderer's
                # successful result or its original exception.
                pass


def record_intro_activity(activity: str):
    def decorate(function):
        @wraps(function)
        def recorded(run_dir, *args, **kwargs):
            with intro_activity(run_dir, activity):
                return function(run_dir, *args, **kwargs)
        return recorded
    return decorate


def load_intro_activities(run_dir):
    records, errors = [], []
    for path in sorted((Path(run_dir) / 'intro' / 'activity').glob('*.json')):
        try:
            row = json.loads(path.read_text(encoding='utf-8'))
            assert row['record_kind'] == 'intro_activity'
            assert row['status'] in {'complete', 'failed'}
            start, end = float(row['started_at']), float(row['finished_at'])
            assert math.isfinite(start) and math.isfinite(end) and end >= start
            records.append({**row, 'started_at': start, 'finished_at': end})
        except (OSError, ValueError, TypeError, KeyError, AssertionError) as error:
            errors.append({'file': path.name, 'error_type': type(error).__name__})
    return records, errors
