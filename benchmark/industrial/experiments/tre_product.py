"""Use the same SPD block bank for exact and tangent-space nearest neighbours."""

import argparse
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from fedot_ind.core.operation.transformation.representation.manifold.multi_view import _blocks, _views_from_config
from fedot_ind.core.operation.transformation.representation.manifold.torch_tangent_space import (
    log_map_riemann, matrix_invsqrt, matrix_log, mean_logeuclid, symmetrize, upper,
)

from .supervised_pilot.data import read_development
from .supervised_pilot.execution import _folds, write_record
from .supervised_pilot.regression import score_regression
from .tre_temporal import compare_cases


_FLOOR = 1e-10


@dataclass(frozen=True)
class WeightedBlocks:
    matrices: tuple[torch.Tensor, ...]
    weights: tuple[float, ...]

    def __post_init__(self):
        if (not self.matrices or len(self.matrices) != len(self.weights)
                or any(not np.isfinite(weight) or weight <= 0 for weight in self.weights)):
            raise ValueError('Every SPD block requires a positive finite weight')
        first = self.matrices[0]
        if any(block.ndim != 3 or not all(block.shape) or block.shape[-1] != block.shape[-2]
               or len(block) != len(first) or block.dtype != first.dtype or block.device != first.device
               or not torch.is_floating_point(block) or not bool(torch.isfinite(block).all())
               for block in self.matrices):
            raise ValueError('Incompatible SPD blocks within the panel')


def block_panel(features, views):
    x = torch.as_tensor(features, dtype=torch.float64)
    if x.ndim != 3 or not all(x.shape) or x.shape[-1] < 2 or not torch.isfinite(x).all():
        raise ValueError('Expected finite (objects, channels, time) data')
    matrices, weights = [], []
    for view in _views_from_config(views):
        blocks = _blocks(view.shrinkage.transform(view.builder.transform_spd(x)))
        for matrix in blocks:
            identity = torch.eye(matrix.shape[-1], dtype=matrix.dtype, device=matrix.device)
            matrices.append(symmetrize(matrix) + _FLOOR * identity)
            weights.append(view.weight / len(blocks))
    return WeightedBlocks(tuple(matrices), tuple(weights))


def _validate_pair(training, testing, chunk):
    if type(chunk) is not int or chunk < 1:
        raise ValueError('Pair batches need a positive chunk size')
    if training.weights != testing.weights or any(
        x.shape[1:] != y.shape[1:] or x.dtype != y.dtype or x.device != y.device
        for x, y in zip(training.matrices, testing.matrices, strict=True)
    ):
        raise ValueError('Both sets must use the same SPD blocks and weights')


def _nearest(count, references, chunk, device, dtype, squares):
    indices, distances = [], []
    for start in range(0, count, chunk):
        size = min(chunk, count - start)
        best = torch.full((size,), float('inf'), dtype=dtype, device=device)
        index = torch.zeros(size, dtype=torch.long, device=device)
        for other in range(0, references, chunk):
            distance, position = squares(slice(start, start + chunk), slice(other, other + chunk)).min(dim=1)
            better = distance < best
            best, index = torch.where(better, distance, best), torch.where(better, position + other, index)
        distances.append(best.sqrt())
        indices.append(index)
    return torch.cat(indices), torch.cat(distances)


def _difference_squares(left, right):
    return (left[:, None] - right[None, :]).flatten(start_dim=2).square().sum(dim=-1)


def nearest_blocks(training, testing, *, metric, chunk=32):
    _validate_pair(training, testing, chunk)
    train, test = training.matrices, testing.matrices
    floor = dict(eigenvalue_floor=_FLOOR)
    if metric == 'log_product':
        train, test = (tuple(matrix_log(value, **floor) for value in bank) for bank in (train, test))
    elif metric in ('log_tangent', 'airm_tangent'):
        left, right = [], []
        for w, x, y in zip(training.weights, train, test, strict=True):
            ref = mean_logeuclid(x, **floor)
            project = (lambda z: matrix_log(z, **floor) - matrix_log(ref, **floor)) if metric == 'log_tangent' else (
                lambda z: log_map_riemann(z, ref, **floor))
            left.append(sqrt(w) * upper(project(x)))
            right.append(sqrt(w) * upper(project(y)))
        train, test = (torch.cat(left, dim=1),), (torch.cat(right, dim=1),)
    elif metric == 'airm_product':
        train = tuple(matrix_invsqrt(value, **floor) for value in train)
    else:
        raise ValueError('Unknown comparison metric')

    def squares(a, b):
        if metric.endswith('tangent'):
            return _difference_squares(test[0][a], train[0][b])
        parts = []
        for weight, x, y in zip(training.weights, train, test, strict=True):
            if metric == 'airm_product':
                inv = x[b][None, :]
                white = symmetrize(inv @ y[a][:, None] @ inv)
                # The Frobenius norm of the matrix logarithm needs only eigenvalues.
                value = torch.linalg.eigvalsh(white).clamp_min(_FLOOR).log().square().sum(dim=-1)
            else:
                value = _difference_squares(y[a], x[b])
            parts.append(weight * value)
        return sum(parts)

    return _nearest(len(test[0]), len(train[0]), chunk, train[0].device, train[0].dtype, squares)


def compare_fold(fold, classes, views):
    started = perf_counter()
    fit, score = block_panel(fold.fit.features, views), block_panel(fold.score.features, views)
    preparation = perf_counter() - started
    variants = {}
    for metric in ('log_product', 'log_tangent', 'airm_product', 'airm_tangent'):
        started = perf_counter()
        neighbors, distances = nearest_blocks(fit, score, metric=metric)
        duration = perf_counter() - started
        prediction = fold.fit.target[neighbors.numpy()]
        metrics = (dict(accuracy=float(accuracy_score(fold.score.target, prediction)),
                        balanced_accuracy=float(balanced_accuracy_score(fold.score.target, prediction))) if classes
                   else score_regression(fold.score, fold.score.rows, prediction))
        variants[metric] = dict(metrics=metrics, seconds=duration, neighbor_keys=fold.fit.rows[neighbors].tolist(),
                                distances=distances.tolist())
    return dict(preparation_seconds=preparation, weights=fit.weights, keys=fold.score.rows.tolist(), **variants)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', required=True, type=Path)
    parser.add_argument('--receipt-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    panel, receipt = read_development(args.development, args.receipt_sha256)
    views = {name: defs for name, defs, _ in compare_cases()}
    fold = _folds(panel, receipt)[0]
    classes = tuple(receipt['classes'])
    results = {name: compare_fold(fold, classes, views[name]) for name in ('full_covariance', 'delay_cospectra')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_record(args.output, dict(dataset=panel.dataset, official_test_used=False, classes=classes,
                                   development_sha256=args.receipt_sha256, results=results))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
