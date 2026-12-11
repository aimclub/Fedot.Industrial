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


def _matrices(fold, classes, seed, structural, *, order=None):
    shared = shared_comparison_graph(regression=not classes)
    comparisons = {'copied': shared_comparison_graph(regression=not classes, shared=False), 'shared': shared}
    if structural:
        comparisons['scaled'] = add_feature_path(shared, 'a', bypass=False)
        comparisons['bypass'] = add_feature_path(shared, 'a', bypass=True)
    rows = {}
    for label in comparisons if order is None else order:
        graph = parse_dag(comparisons[label].record())
        started = perf_counter()
        result = evaluate_dag(graph, fold, classes, seed)
        duration = perf_counter() - started
        if classes:
            target = LabelCodec(classes).encode(fold.score.target)
            p = result.prediction.data
            metrics = dict(balanced_accuracy=float(balanced_accuracy_score(target, p.argmax(axis=1))),
                           log_loss=float(log_loss(target, p, labels=np.arange(len(classes)))))
        else:
            metrics = score_regression(fold.score, result.prediction.rows, result.prediction.data)
        rows[label] = dict(graph=graph.record(), seconds=duration, keys=result.prediction.rows,
                           predictions=result.prediction.data.tolist(), visits=result.visits, metrics=metrics)
    return rows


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

    labels = ('copied', 'shared', 'scaled', 'bypass') if args.structural else ('copied', 'shared')
    pairs, summary = paired_reports(evaluate, labels, args.repeats)
    if args.measure_python_memory:
        for label in labels:
            summary[label]['peak_python_bytes'] = peak_python_bytes(evaluate, label)
    equivalent = all(pair['equivalent'] for pair in pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_record(args.output, dict(dataset=panel.dataset, seed=args.seed, development_sha256=args.receipt_sha256,
                                   fold=args.fold, official_test_used=False, equivalent=equivalent,
                                   results=pairs[0]['results'], repeats=pairs, summary=summary))
    return 0 if equivalent else 2


if __name__ == '__main__':
    raise SystemExit(main())
