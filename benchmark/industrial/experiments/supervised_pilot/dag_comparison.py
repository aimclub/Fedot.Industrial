"""Compare shared and copied RQA nodes on one sealed TRAIN fold."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import balanced_accuracy_score, log_loss

from .dag import parse_dag, shared_comparison_graph
from .dag_mutations import add_feature_path
from .dag_repeats import paired_reports, peak_python_bytes
from .dag_runtime import evaluate_dag
from .data import read_development
from .execution import _folds, write_record
from .regression import score_regression
from .training import LabelCodec


def _labels(structural):
    return ('copied', 'shared', 'scaled', 'bypass') if structural else ('copied', 'shared')


def _evaluate_arm(graph, fold, classes, seed):
    started = perf_counter()
    result = evaluate_dag(graph, fold, classes, seed)
    duration = perf_counter() - started
    prediction = result.prediction
    if tuple(prediction.rows) != tuple(fold.score.rows):
        raise ValueError('DAG predictions must follow the score object order')
    if classes:
        target = LabelCodec(classes).encode(fold.score.target)
        p = prediction.data
        metrics = dict(balanced_accuracy=float(balanced_accuracy_score(target, p.argmax(axis=1))),
                       log_loss=float(log_loss(target, p, labels=np.arange(len(classes)))))
    else:
        metrics = score_regression(fold.score, prediction.rows, prediction.data)
    return dict(status='succeeded', graph=graph.record(), seconds=duration, keys=prediction.rows,
                predictions=prediction.data.tolist(), visits=result.visits, metrics=metrics)


def _matrices(fold, classes, seed, structural, *, order=None):
    labels = _labels(structural)
    rows = {}
    for label in labels if order is None else order:
        if label not in labels:
            raise KeyError(label)
        record = None
        started = perf_counter()
        try:
            graph = shared_comparison_graph(regression=not classes, shared=label != 'copied')
            if label in ('scaled', 'bypass'):
                graph = add_feature_path(graph, 'a', bypass=label == 'bypass')
            record = graph.record()
            rows[label] = _evaluate_arm(parse_dag(record), fold, classes, seed)
        except Exception as error:
            rows[label] = dict(status='failed', graph=record, seconds=perf_counter() - started,
                               error_type=type(error).__name__, message=str(error))
    return rows


def _memory_report(evaluate, label):
    failure = None

    def probe(order):
        nonlocal failure
        row = evaluate(order)[label]
        if row['status'] == 'failed':
            failure = row

    try:
        peak = peak_python_bytes(probe, label)
    except Exception as error:
        failure = dict(status='failed', error_type=type(error).__name__, message=str(error))
    if failure is not None:
        return dict(peak_python_bytes=None, memory_failure=failure)
    return dict(peak_python_bytes=peak)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', type=Path, required=True)
    parser.add_argument('--receipt-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--structural', action='store_true')
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--measure-python-memory', action='store_true')
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    panel, receipt = read_development(args.development, args.receipt_sha256)
    classes = tuple(receipt['classes'])
    folds = _folds(panel, receipt)
    if not 0 <= args.fold < len(folds):
        parser.error('Choose an existing TRAIN fold by its zero-based index')
    fold = folds[args.fold]

    def evaluate(order):
        return _matrices(fold, classes, args.seed, args.structural, order=order)

    labels = _labels(args.structural)
    pairs, summary = paired_reports(evaluate, labels, args.repeats)
    if args.measure_python_memory:
        for label in labels:
            summary[label].update(_memory_report(evaluate, label))
    complete = all('failed_repeats' not in row and 'memory_failure' not in row for row in summary.values())
    # A mismatch is conclusive; a missing control cannot establish equivalence.
    outcomes = [pair['equivalent'] for pair in pairs]
    equivalent = None if None in outcomes and False not in outcomes else all(outcomes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_record(args.output, dict(dataset=panel.dataset, seed=args.seed, development_sha256=args.receipt_sha256,
                                   fold=args.fold, official_test_used=False, equivalent=equivalent, complete=complete,
                                   results=pairs[0]['results'], repeats=pairs, summary=summary))
    return 0 if complete and equivalent else 2


if __name__ == '__main__':
    raise SystemExit(main())
