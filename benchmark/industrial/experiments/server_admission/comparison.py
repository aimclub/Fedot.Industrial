"""Audit matched outputs before aggregating any scheduler timings."""

from statistics import median

import numpy as np

from .resources import LANES, MODES


def check_rows(reference, observed):
    if len(reference) != 3 or len(observed) != 3:
        raise ValueError('Expected exactly three model responses')
    discrepancy = 0.
    for expected, actual in zip(reference, observed, strict=True):
        if any(expected.get(k) != actual.get(k) for k in ('id', 'keys', 'classes')):
            raise ValueError('Different model, class order or score rows')
        labels = sorted(expected['metrics'])
        if labels != sorted(actual['metrics']):
            raise ValueError('Different metrics')
        for left, right in ((expected['values'], actual['values']),
                            ([expected['metrics'][k] for k in labels], [actual['metrics'][k] for k in labels])):
            baseline, result = np.asarray(left, float), np.asarray(right, float)
            if (not baseline.size or baseline.shape != result.shape or not np.isfinite(baseline).all()
                    or not np.allclose(result, baseline, atol=1e-6, rtol=1e-5, equal_nan=False)):
                raise ValueError(f"Different or invalid predictions/metrics: {expected['id']}")
            discrepancy = max(discrepancy, float(np.max(np.abs(baseline - result))))
    return discrepancy


def summarize(block, expected):
    if block.get('telemetry_timeouts', 0):
        raise ValueError('Interrupted telemetry: cannot compare this timing block')
    completed = block['completed']
    if (block['failure'] or len(completed) != len(expected) or any(row['exit_code'] for row in completed)
            or {row['job']: row['lane'] for row in completed} != expected):
        raise ValueError('Failed or missing job')
    by_lane = {}
    for lane in LANES:
        items = [row for row in completed if row['lane'] == lane]
        start, end = min(row['started'] for row in items), max(row['finished'] for row in items)
        # Exclude deliberate serialization between queues from the solo rate.
        duration = end - start if block['mode'] == 'serial' else end
        by_lane[lane] = dict(seconds=duration, reserved=sum(row['seconds'] for row in items),
                             completed=len(items), packets_hour=len(items) * 3600 / duration,
                             first_grant=start, last_release=end)
    return dict(seconds=block['seconds'], lanes=by_lane)


def compare(blocks):
    if len(blocks) != 3 or any(set(row) != set(MODES) for row in blocks):
        raise ValueError('Three complete rotations are required')
    results = {}
    for mode in MODES:
        times = [row[mode]['seconds'] for row in blocks]
        ratios = {lane: median(row[mode]['lanes'][lane]['packets_hour'] /
                               row['serial']['lanes'][lane]['packets_hour'] for row in blocks) for lane in LANES}
        balance = min(ratios.values()) / max(ratios.values())
        results[mode] = dict(seconds=times, median=median(times), rates_vs_solo=ratios,
                             balance=balance, balanced=balance >= .8)
    recommend = 'adaptive' if (results['adaptive']['balanced']
                               and results['adaptive']['median'] < results['static']['median']) else 'static'
    return dict(modes=results, recommended=recommend if results[recommend]['balanced'] else None)
