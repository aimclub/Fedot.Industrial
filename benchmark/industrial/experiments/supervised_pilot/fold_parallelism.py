"""Compare graph and outer-fold Dask scheduling on sealed FloodModeling2 TRAIN."""

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic

import numpy as np

from fedot_ind.core.optimizer.evaluation.contracts import ExecutionError, ExecutionResult, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_stages import AcceleratorBudget

from .data import read_development
from .execution import _folds, write_record
from .runtime import _evaluation_value
from .space import NEURAL
from .stage_capacity import _queue
from .stage_comparison import _compare, _run
from .staged import PilotAccelerator, execute_pilot_stages

WORKERS = 3
PACKET_SECONDS = 145
QUEUE_SECONDS = 90
GRAPH_SECONDS = 240


@dataclass(frozen=True)
class FoldDispatch:
    candidate_id: str
    work: tuple
    split: bool

    @property
    def task_ids(self):
        return tuple(task.candidate_id for task, _ in self.work)


def dispatch_folds(payloads):
    dispatches = []
    for ordinal, (task, job) in enumerate(payloads):
        if not job.folds or job.reuse_scope is not None or job.branch_cache is not None:
            raise ValueError('Fold pilot requires nonempty splits and no shared branch state')
        split = len(job.folds) > 1 and any(branch.head in NEURAL for branch in job.branches)
        work = (tuple((replace(task, candidate_id=f'unit-{ordinal}-{index}'), replace(job, folds=(fold,)))
                      for index, fold in enumerate(job.folds)) if split else
                ((replace(task, candidate_id=f'unit-{ordinal}'), job),))
        dispatches.append(FoldDispatch(task.candidate_id, work, split))
    return tuple(dispatches)


def assemble(dispatch, results, elapsed):
    rows = [results[key] for key in dispatch.task_ids]
    failures = [row for row in rows if row.status is not ExecutionStatus.SUCCEEDED]
    if failures:
        failure = next((row for row in failures if row.status is not ExecutionStatus.TIMED_OUT), failures[0])
        return replace(failure, candidate_id=dispatch.candidate_id, duration_seconds=elapsed)
    if not dispatch.split:
        return replace(rows[0], candidate_id=dispatch.candidate_id, duration_seconds=elapsed)

    scores = []
    for (_, job), row in zip(dispatch.work, rows, strict=True):
        folds = row.value['folds']
        if len(folds) != 1 or tuple(folds[0]['keys']) != tuple(job.folds[0].score.rows):
            return ExecutionResult(dispatch.candidate_id, ExecutionStatus.FAILED, elapsed,
                                   error=ExecutionError('FoldMismatch', 'Expected the planned fold and row order'))
        scores.extend(folds)
    value = _evaluation_value(scores, not dispatch.work[0][1].classes)
    peaks = [row.value['peak_reserved_mib'] for row in rows if row.value['peak_reserved_mib'] is not None]
    value['peak_reserved_mib'] = max(peaks, default=None)
    return ExecutionResult(dispatch.candidate_id, ExecutionStatus.SUCCEEDED, elapsed, value)


def execute_fold_pilot(plan, payloads, *, session, accelerator, on_attempt=None, on_stage=None, on_success=None):
    if plan.total_timeout_seconds is None or (plan.candidate_timeout_seconds is not None
                                              and plan.total_timeout_seconds > plan.candidate_timeout_seconds):
        raise ValueError('The pilot requires a shared deadline no longer than the graph deadline')
    if tuple(task for task, _ in payloads) != plan.tasks:
        raise ValueError('Fold dispatch tasks must match the logical plan')
    dispatches = dispatch_folds(payloads)
    work = tuple(part for dispatch in dispatches for part in dispatch.work)
    by_unit = {key: dispatch for dispatch in dispatches for key in dispatch.task_ids}
    started, accepted, joined = {}, {}, {}

    def record_stage(event):
        started.setdefault(event.candidate_id, monotonic() - event.execution_seconds)
        if on_stage is not None:
            on_stage(event)

    def elapsed(dispatch):
        now = monotonic()
        return now - min((started.get(key, now) for key in dispatch.task_ids), default=now)

    def receive(result):
        accepted[result.candidate_id] = result
        dispatch = by_unit[result.candidate_id]
        if all(key in accepted for key in dispatch.task_ids):
            combined = assemble(dispatch, accepted, elapsed(dispatch))
            joined[dispatch.candidate_id] = combined
            if on_success is not None and combined.status is ExecutionStatus.SUCCEEDED:
                on_success(combined)

    derived = replace(plan, tasks=tuple(task for task, _ in work))
    records = execute_pilot_stages(derived, work, session=session, accelerator=accelerator,
                                   on_attempt=on_attempt, on_stage=record_stage, on_success=receive)
    records = {record.candidate_id: record for record in records}
    return tuple(joined[dispatch.candidate_id] if dispatch.candidate_id in joined
                 else assemble(dispatch, records, elapsed(dispatch)) for dispatch in dispatches)


def occupancy(run, stop, slots):
    # Coordinator reservations, not GPU kernel utilisation.
    events = Counter({0.: 0, stop: 0})
    for event, end in zip(run['stages'], run['stage_end_seconds'], strict=True):
        if event['accelerator_mib']:
            start = min(stop, max(0., end - event['execution_seconds']))
            end = min(stop, end)
            events[start] += 1
            events[end] -= 1
    active = 0
    by_slot_count = [0.] * (slots + 1)
    full_until = 0.
    times = sorted(events)
    for start, end in zip(times, times[1:]):
        active += events[start]
        by_slot_count[active] += end - start
        if active == slots:
            full_until = end
    return dict(seconds_with_slots=by_slot_count, tail_below_full_seconds=stop - full_until)


def summary(run, budget, *, fixed):
    successes = {key: end for key, end in run['completed_seconds'].items() if end <= budget}
    stop = max(successes.values()) if fixed and len(successes) == len(run['candidates']) else budget
    return dict(completed_within_budget=len(successes), last_evaluation_seconds=max(successes.values(), default=None),
                statuses=dict(Counter(row['status'].value for row in run['candidates'])),
                **occupancy(run, stop, 2))


def compare(left, right):
    parity = _compare(left, right, regression=True, device='cuda:0')
    deltas = []
    for a, b in zip(left['candidates'], right['candidates'], strict=True):
        if (a['status'] is not ExecutionStatus.SUCCEEDED or b['status'] is not ExecutionStatus.SUCCEEDED
                or a['candidate_id'] != b['candidate_id']):
            continue
        pairs = tuple(zip(a['value']['folds'], b['value']['folds'], strict=True))
        if any(x['keys'] != y['keys'] for x, y in pairs):
            continue
        diffs = [np.max(np.abs(np.asarray(x['predictions']) - np.asarray(y['predictions']))) for x, y in pairs]
        deltas.append(dict(candidate_id=a['candidate_id'], max_absolute_prediction_delta=float(max(diffs)),
                           loss_delta=b['value']['loss'] - a['value']['loss']))
    losses_match = len(deltas) == len(left['candidates']) and all(
        np.isclose(a['value']['loss'], b['value']['loss'], atol=1e-6, rtol=1e-5)
        for a, b in zip(left['candidates'], right['candidates'], strict=True))
    return {**parity, 'equivalent': parity['equivalent'] and losses_match, 'losses_match': losses_match,
            'deltas': deltas}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', required=True, type=Path)
    parser.add_argument('--receipt-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Use a new report path')
    panel, receipt = read_development(args.development, args.receipt_sha256)
    if panel.dataset != 'FloodModeling2' or receipt['classes']:
        parser.error('The comparison requires sealed FloodModeling2 regression data')
    folds = _folds(panel, receipt)[:2]
    if len(folds) != 2:
        parser.error('The comparison requires two TRAIN folds')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    accelerator = PilotAccelerator(AcceleratorBudget(2, 16384), 8192)
    report = dict(dataset=panel.dataset, source=args.receipt_sha256, official_test_used=False,
                  folds=2, workers=WORKERS, slots=2, reservation_mib=8192, runs={})
    for mode, groups, budget in (('packet', 1, PACKET_SECONDS), ('queue', 8, QUEUE_SECONDS)):
        payloads = _queue(folds, (), 'cuda:0', groups)
        runs = {}
        report['runs'][mode] = runs
        for label in ('A1', 'B1', 'B2', 'A2'):
            split = label.startswith('B')
            executor = execute_fold_pilot if split else execute_pilot_stages
            run = _run(payloads, WORKERS, GRAPH_SECONDS, accelerator, total_timeout=budget,
                       staged_executor=executor, timeline=True)
            run['summary'] = summary(run, budget, fixed=mode == 'packet')
            if split:
                run['units'] = {key: dispatch.candidate_id for dispatch in dispatch_folds(payloads)
                                for key in dispatch.task_ids}
            runs[label] = run
            write_record(args.output, report)
        if mode == 'packet':
            report['comparisons'] = {f'{a}/{b}': compare(runs[a], runs[b])
                                     for a, b in (('A1', 'A2'), ('B1', 'B2'), ('A1', 'B1'), ('A2', 'B2'))}
            write_record(args.output, report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
