"""Preserve local Dask attempts across interruptions under the calibration journal lock."""
from contextlib import contextmanager
from dataclasses import asdict
from math import isfinite
from time import monotonic

from ..supervised_pilot.execution import read_record, write_record


def check_reentry(output):
    path = output / 'calibration.json'
    if path.exists():
        rows = read_record(path)['results']
        if not rows or any(row['status'] != 'succeeded' or row['error'] is not None for row in rows):
            raise ValueError('Cannot overwrite a terminal calibration failure; use a separate recovery plan')


def sessions_for(journal, jobs):
    path = journal.directory / 'sessions.json'
    history = read_record(path) if path.exists() else []
    for index, entry in enumerate(history, 1):
        seconds = entry['elapsed_seconds']
        if (entry['session'] != index or type(seconds) not in (int, float) or not isfinite(seconds)
                or seconds < 0 or any(a['candidate_id'] not in jobs for a in entry['attempts'])):
            raise ValueError('Invalid calibration session history')
    return history


def check_attempt(history, index, key):
    if (type(index) is not int or not 1 <= index <= len(history)
            or not any(a['candidate_id'] == key and a['status'] == 'succeeded' and a['error'] is None
                       for a in history[index - 1]['attempts'])):
        raise ValueError('Missing successful calibration attempt')


@contextmanager
def record_session(journal, history):
    path = journal.directory / 'sessions.json'
    current = dict(session=len(history) + 1, elapsed_seconds=0., attempts=[])
    history.append(current)
    started = monotonic()

    def flush():
        current['elapsed_seconds'] = monotonic() - started
        write_record(path, history)

    def record(attempt):
        current['attempts'].append(asdict(attempt))
        flush()

    try:
        yield record
    finally:
        flush()


def include_sessions(receipt, history):
    receipt['sessions'] = [dict(session=s['session'], elapsed_seconds=s['elapsed_seconds']) for s in history]
    receipt['elapsed_seconds'] = sum(s['elapsed_seconds'] for s in history)
    receipt['attempts'].extend(dict(a, session=s['session']) for s in history for a in s['attempts'])
