"""Compare whole-graph and staged Dask evaluation on the same TRAIN folds."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from benchmark.industrial.experiments.supervised_pilot.data import Panel, canonical_bytes, digest, read_development
from benchmark.industrial.experiments.supervised_pilot.execution import _folds, write_record
from benchmark.industrial.experiments.supervised_pilot.runtime import Job, ValidationFold, evaluate
from benchmark.industrial.experiments.supervised_pilot.space import NEURAL, Branch, Graph
from benchmark.industrial.experiments.supervised_pilot.staged import PilotAccelerator, execute_pilot_stages
from benchmark.industrial.experiments.supervised_pilot.training import TrainingHyperparameters, training_policy
from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_config import DaskEvaluationPlan, DaskExecutionConfig
from fedot_ind.core.optimizer.evaluation.dask_executor import DaskEvaluationSession, execute_dask_plan
from fedot_ind.core.optimizer.evaluation.dask_stages import AcceleratorBudget


def _whole(payload):
    task, job = payload
    if job.device == 'cpu' or not job.graph.requires_cuda:
        return evaluate(task, job)
    with torch.cuda.device(job.device):
        torch.cuda.reset_peak_memory_stats()
        try:
            result = evaluate(task, job)
            torch.cuda.synchronize()
            return {**result, 'peak_reserved_mib': torch.cuda.max_memory_reserved() / 1024**2}
        finally:
            torch.cuda.empty_cache()


def _synthetic():
    features = np.random.default_rng(42).standard_normal((64, 1, 96))
    panel = Panel('synthetic', np.arange(len(features)), features, np.array(['a', 'b'] * 32))
    fold = ValidationFold(panel.take(tuple(range(48))), panel.take(tuple(range(48, 64))), tuple(range(32, 48)))
    return (fold,), ('a', 'b')


def _payloads(folds, classes, device, seed):
    image, raw, head = (('cnn2d_classifier', 'tsc_inception', 'logreg') if classes
                        else ('cnn2d_regressor', 'tser_inception', 'pilot_ridge'))
    classical = Branch(('recurrence_rqa', head))
    graphs = (Graph.of((classical, Branch(('recurrence_image', image)))),
              Graph.of((classical, Branch((raw,)))),
              Graph.of((Branch(('quantile_extractor_torch', head)),)))
    policy = training_policy()
    recipe = TrainingHyperparameters(policy.learning_rates[0], policy.batches[1])
    return tuple((EvaluationTask(graph.key, seed), Job(graph, folds, classes,
                                                       {name: recipe for name in (image, raw)}, device))
                 for graph in graphs)


def _run(payloads, workers, timeout, accelerator=None, *, total_timeout=None,
         staged_executor=execute_pilot_stages, timeline=False):
    plan = DaskEvaluationPlan(tuple(task for task, _ in payloads), workers, timeout,
                              timeout * len(payloads) if total_timeout is None else total_timeout)
    attempts, stages, stage_ends, completed = [], [], [], {}
    with DaskEvaluationSession(workers, DaskExecutionConfig()) as session:
        started = monotonic()

        def finish(result):
            completed[result.candidate_id] = monotonic() - started

        def stage_event(event):
            stage_ends.append(monotonic() - started)
            stages.append(event)

        if accelerator is None:
            results = execute_dask_plan(plan, payloads, _whole, session=session, on_attempt=attempts.append,
                                        on_success=finish if timeline else None)
        else:
            results = staged_executor(plan, payloads, session=session, accelerator=accelerator,
                                      on_attempt=attempts.append, on_stage=stage_event if timeline else stages.append,
                                      on_success=finish if timeline else None)
        elapsed = monotonic() - started
        closing = monotonic()
    return dict(seconds=elapsed, workers=workers, startup_seconds=session.startup_seconds,
                shutdown_seconds=monotonic() - closing,
                candidates=[dict(graph=asdict(job.graph), **asdict(result))
                            for (_, job), result in zip(payloads, results, strict=True)],
                attempts=[asdict(item) for item in attempts], stages=[asdict(item) for item in stages],
                **(dict(completed_seconds=completed, stage_end_seconds=stage_ends) if timeline else {}))


def _compare(reference, staged, *, regression, device):
    field = 'predictions' if regression else 'probabilities'
    flags = []
    for left, right in zip(reference['candidates'], staged['candidates'], strict=True):
        if left['status'] != ExecutionStatus.SUCCEEDED or right['status'] != ExecutionStatus.SUCCEEDED:
            flags.append(False)
            continue
        left_folds, right_folds = left['value']['folds'], right['value']['folds']
        expected_heads = sum(branch['operations'][-1] in NEURAL for branch in right['graph']['branches'])
        flags.append(left['candidate_id'] == right['candidate_id'] and len(left_folds) == len(right_folds) and all(
            old['keys'] == new['keys'] and np.allclose(old[field], new[field], atol=1e-6, rtol=1e-5)
            and (regression or old['labels'] == new['labels'])
            and len(old['training']) == len(new['training']) == expected_heads
            and all(row['device'] == device for row in new['training'])
            and all(row['device'] == device for row in old['training'])
            for old, new in zip(left_folds, right_folds)))

    def winner(record):
        rows = record['candidates']
        if any(row['status'] != ExecutionStatus.SUCCEEDED for row in rows):
            return None
        return min(rows, key=lambda row: (row['value']['loss'], row['candidate_id']))['candidate_id']

    reference_winner, staged_winner = winner(reference), winner(staged)
    return dict(equivalent=all(flags) and reference_winner == staged_winner, predictions_match=flags,
                reference_winner=reference_winner, staged_winner=staged_winner)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--synthetic', action='store_true')
    source.add_argument('--development', type=Path)
    parser.add_argument('--receipt-sha256')
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), required=True)
    parser.add_argument('--workers', type=int, required=True)
    parser.add_argument('--budget', type=int, nargs=3, metavar=('SLOTS', 'MEMORY_MIB', 'STAGE_MIB'), required=True)
    parser.add_argument('--timeout', type=float, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists() or bool(args.development) != bool(args.receipt_sha256):
        parser.error('Use a new output file and provide a receipt only for the sealed development input')
    slots, memory, stage_mib = args.budget
    if slots != args.workers:
        parser.error(f'Accelerator slots ({slots}) must equal the worker count ({args.workers}) for this comparison')
    try:
        accelerator = PilotAccelerator(AcceleratorBudget(slots, memory), stage_mib)
    except ValueError as error:
        parser.error(str(error))
    if slots * stage_mib > memory:
        parser.error(f'{slots} slots x {stage_mib} MiB per stage exceeds the {memory} MiB accelerator budget')
    if args.synthetic:
        folds, classes = _synthetic()
    else:
        panel, description = read_development(args.development, args.receipt_sha256)
        folds, classes = _folds(panel, description)[:1], tuple(description['classes'])
    payloads = _payloads(folds, classes, args.device, args.seed)
    reference = _run(payloads, args.workers, args.timeout)
    staged = _run(payloads, args.workers, args.timeout, accelerator)
    comparison = _compare(reference, staged, regression=not classes, device=args.device)
    config = dict(timeout=args.timeout, budget=args.budget, workers=args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_record(args.output, dict(official_test_used=False, seed=args.seed, device=args.device,
                                   source=args.receipt_sha256 or 'synthetic', policy=asdict(training_policy()),
                                   config=config, config_sha256=digest(canonical_bytes(config)),
                                   reference=reference, staged=staged, **comparison))
    return 0 if comparison['equivalent'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
