"""Repeat fixed-graph comparisons without conflating time and memory measurements."""

from statistics import median
import tracemalloc

import numpy as np


def paired_reports(evaluate, alternatives, repeats):
    if type(repeats) is not int or not 1 <= repeats <= 25:
        raise ValueError('Specify between 1 and 25 paired repeats')
    labels = tuple(alternatives)
    if len(labels) != len(set(labels)) or not {'copied', 'shared'} <= set(labels):
        raise ValueError('Expected distinct comparison arms including copied and shared')
    pairs = []
    for index in range(repeats):
        order = labels if index % 2 == 0 else labels[::-1]
        rows = evaluate(order)
        a, b = rows['copied'], rows['shared']
        equivalent = None
        if a.get('status') != 'failed' and b.get('status') != 'failed':
            equivalent = bool(a['keys'] == b['keys'] and np.array_equal(a['predictions'], b['predictions']))
        pairs.append(dict(index=index, order=order, equivalent=equivalent, results=rows))
    summary = {}
    for name in labels:
        rows = [pair['results'][name] for pair in pairs]
        times = [row['seconds'] for row in rows if row.get('status') != 'failed']
        summary[name] = dict(median_seconds=median(times) if times else None,
                             min_seconds=min(times, default=None), max_seconds=max(times, default=None))
        if len(times) != repeats:
            summary[name]['failed_repeats'] = repeats - len(times)
    return pairs, summary


def peak_python_bytes(evaluate, label):
    if tracemalloc.is_tracing():
        raise ValueError('Run the Python allocation probe without an existing memory trace')
    tracemalloc.start()
    try:
        evaluate((label,))
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
