"""Evaluate recurrence, CWT and their combination on sealed classification TRAIN."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask
from fedot_ind.core.optimizer.evaluation.dask_config import DaskExecutionConfig
from fedot_ind.core.optimizer.evaluation.dask_executor import DaskEvaluationSession
from fedot_ind.core.optimizer.evaluation.dask_stages import AcceleratorBudget

from .data import read_development
from .execution import _folds, search, write_record
from .protocol import tsc_protocol
from .runtime import Job
from .space import CWT_CNN, FUSIONS, RECURRENCE_CNN, Branch, Graph
from .stage_comparison import _run
from .staged import PilotAccelerator
from .training import TrainingHyperparameters, training_policy


def comparison_jobs(folds, classes, *, seed, recipe):
    recurrence, cwt = Branch(RECURRENCE_CNN), Branch(CWT_CNN)
    comparisons = dict(recurrence=Graph.of((recurrence,)), cwt=Graph.of((cwt,)),
                       **{method: Graph.of((recurrence, cwt), method) for method in FUSIONS})
    return tuple((EvaluationTask(label, seed), Job(graph, folds if label in ('recurrence', 'cwt', 'mean') else folds[:1],
                                                    classes, {'cnn2d_classifier': recipe}, 'cuda:0'))
                 for label, graph in comparisons.items())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', required=True, type=Path)
    parser.add_argument('--receipt-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--evolve', action='store_true', help='Run one structural generation instead of fixed controls')
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    panel, receipt = read_development(args.development, args.receipt_sha256)
    classes = tuple(receipt['classes'])
    if not classes:
        raise ValueError('The expanded graph pilot requires classification')
    policy = training_policy()
    recipe = TrainingHyperparameters(policy.learning_rates[0], policy.batches[1])
    accelerator = PilotAccelerator(AcceleratorBudget(2, 16384), 8192)
    if args.evolve:
        args.output.mkdir(parents=True)
        decision = dict(development_sha256=args.receipt_sha256, recipes={
            name: asdict(recipe) for name in ('cnn2d_classifier', 'tsc_inception', 'tsc_resnet')})
        budget = replace(tsc_protocol().search, generations=1, tuning_generations=())
        with DaskEvaluationSession(3, DaskExecutionConfig()) as session:
            row = search(session, args.development, args.output, budget, args.seed, args.receipt_sha256, decision,
                         expanded=True, accelerator=accelerator)
        return 0 if row['status'] == 'complete' else 2
    folds = _folds(panel, receipt)
    jobs = comparison_jobs(folds, classes, seed=args.seed, recipe=recipe)
    results = _run(jobs, 3, 240, accelerator, total_timeout=450)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_record(args.output, dict(dataset=panel.dataset, seed=args.seed, development_sha256=args.receipt_sha256,
                                   official_test_used=False, recipe=asdict(recipe), **results))
    return 0 if all(row['status'].value == 'succeeded' for row in results['candidates']) else 2


if __name__ == '__main__':
    raise SystemExit(main())
