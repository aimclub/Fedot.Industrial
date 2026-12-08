"""Compare shared and copied RQA nodes on one sealed TRAIN fold."""

import argparse
from pathlib import Path
from time import perf_counter

from .dag import parse_dag, shared_comparison_graph
from .dag_repeats import paired_reports, peak_python_bytes
from .dag_runtime import evaluate_dag
from .data import read_development
from .execution import _folds, write_record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', type=Path, required=True)
    parser.add_argument('--receipt-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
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
        rows = {}
        for label in order:
            graph = shared_comparison_graph(regression=not classes, shared=label == 'shared')
            # Time the restored graph, not the preparatory serialization.
            restored = parse_dag(graph.record())
            started = perf_counter()
            result = evaluate_dag(restored, fold, classes, args.seed)
            rows[label] = dict(graph=restored.record(), seconds=perf_counter() - started, keys=result.prediction.rows,
                               predictions=result.prediction.data.tolist(), visits=result.visits)
        return rows

    labels = ('copied', 'shared')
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
