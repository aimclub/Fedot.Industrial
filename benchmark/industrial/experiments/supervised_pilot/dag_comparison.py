"""Compare shared and copied RQA nodes on one sealed TRAIN fold."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .dag import shared_comparison_graph
from .dag_runtime import evaluate_dag
from .data import read_development
from .execution import _folds, write_record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', type=Path, required=True)
    parser.add_argument('--receipt-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    panel, receipt = read_development(args.development, args.receipt_sha256)
    classes = tuple(receipt['classes'])
    fold = _folds(panel, receipt)[0]
    rows = {}
    for label, share in (('copied', False), ('shared', True)):
        graph = shared_comparison_graph(regression=not classes, shared=share)
        started = perf_counter()
        result = evaluate_dag(graph, fold, classes, args.seed)
        rows[label] = dict(graph=graph.record(), seconds=perf_counter() - started, keys=result.prediction.rows,
                           predictions=result.prediction.data.tolist(), visits=result.visits)
    a, b = rows['copied'], rows['shared']
    equivalent = bool(a['keys'] == b['keys'] and np.array_equal(a['predictions'], b['predictions']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_record(args.output, dict(dataset=panel.dataset, seed=args.seed, development_sha256=args.receipt_sha256,
                                   official_test_used=False, equivalent=equivalent, results=rows))
    return 0 if equivalent else 2


if __name__ == '__main__':
    raise SystemExit(main())
