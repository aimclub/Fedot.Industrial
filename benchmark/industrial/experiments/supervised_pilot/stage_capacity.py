"""Pair two and three Dask processes under one fixed accelerator admission budget."""

import argparse
from collections import Counter
from dataclasses import replace
from math import isfinite
from pathlib import Path

import numpy as np

from fedot_ind.core.optimizer.evaluation.dask_stages import AcceleratorBudget

from .data import read_development
from .execution import _folds, write_record
from .stage_comparison import _compare, _payloads, _run
from .staged import PilotAccelerator


def _queue(folds, classes, device, groups):
    return tuple((replace(task, candidate_id=f'{group:02d}-{task.candidate_id}'), job)
                 for group in range(groups)
                 for task, job in _payloads(folds, classes, device, seed=42 + group))


def _summary(run):
    rows = run['candidates']
    statuses = Counter(row['status'].value for row in rows)
    waits = [row['queue_seconds'] for row in run['stages'] if row['stage'] == 'classical']
    peaks = [(row['value'] or {}).get('peak_reserved_mib') for row in rows]
    seconds = run['seconds']
    return dict(workers=run['workers'], seconds=seconds,
                total_seconds=run['startup_seconds'] + seconds + run['shutdown_seconds'], statuses=dict(statuses),
                successful_per_minute=60 * statuses['succeeded'] / seconds if seconds > 0 else None,
                classical_queue_seconds=waits, classical_queue_p90=float(np.quantile(waits, .9)) if waits else None,
                gpu_peak_reserved_mib=max((p for p in peaks if p is not None), default=None))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', required=True, type=Path)
    parser.add_argument('--receipt-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--packet-repeats', type=int, default=3)
    parser.add_argument('--budget-repeats', type=int, default=2)
    parser.add_argument('--budget-seconds', type=float, default=90)
    args = parser.parse_args(argv)
    if (args.output.exists() or min(args.packet_repeats, args.budget_repeats) < 0
            or args.packet_repeats + args.budget_repeats == 0
            or not isfinite(args.budget_seconds) or args.budget_seconds <= 0):
        parser.error('Use a new report and request at least one pair')
    panel, receipt = read_development(args.development, args.receipt_sha256)
    classes = tuple(receipt['classes'])
    folds = _folds(panel, receipt)[:1]
    accelerator = PilotAccelerator(AcceleratorBudget(2, 16384), 8192)
    pairs = []
    for mode, repeats in (('packet', args.packet_repeats), ('budget', args.budget_repeats)):
        payloads = _queue(folds, classes, 'cuda:0', 1 if mode == 'packet' else 8)
        total = None if mode == 'packet' else args.budget_seconds
        for index in range(repeats):
            order = (2, 3) if index % 2 == 0 else (3, 2)
            runs = {}
            for workers in order:
                runs[workers] = _run(payloads, workers, 240, accelerator, total_timeout=total)
            parity = (_compare(runs[2], runs[3], regression=not classes, device='cuda:0')
                      if mode == 'packet' else None)
            pairs.append(dict(mode=mode, index=index, order=order, budget_seconds=total, parity=parity,
                              summaries=[_summary(runs[n]) for n in order], arms=[runs[n] for n in order]))
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_record(args.output, dict(dataset=panel.dataset, source=args.receipt_sha256, official_test_used=False,
                                           slots=2, reservation_mib=8192, pairs=pairs))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
