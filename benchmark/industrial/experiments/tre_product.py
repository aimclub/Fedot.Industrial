"""Use the same SPD block bank for exact and tangent-space nearest neighbours."""

import argparse
from dataclasses import dataclass
import json
from math import sqrt
from numbers import Real
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from fedot_ind.core.operation.transformation.representation.manifold.multi_view import _blocks, _views_from_config
from fedot_ind.core.operation.transformation.representation.manifold.torch_tangent_space import (
    matrix_exp, symmetrize, upper,
)

from .supervised_pilot.data import read_development
from .supervised_pilot.execution import _folds, write_record
from .supervised_pilot.regression import score_regression
from .tre_temporal import TemporalCase, aligned_views, compare_cases, target_interval


_FLOOR = 1e-10
PRODUCT_METRICS = ('log_product', 'log_tangent', 'airm_product', 'airm_tangent')


@dataclass(frozen=True)
class BlockKey:
    view: str
    index: int
    definition: str = ''

    def __post_init__(self):
        if not isinstance(self.view, str) or not self.view.strip() or type(self.index) is not int or self.index < 0:
            raise ValueError('SPD block identity requires a named view and nonnegative block index')


@dataclass(frozen=True)
class WeightedBlocks:
    matrices: tuple[torch.Tensor, ...]
    weights: tuple[float, ...]
    keys: tuple[BlockKey, ...]

    def __post_init__(self):
        if (not self.matrices or not len(self.matrices) == len(self.weights) == len(self.keys)
                or any(not isinstance(weight, Real) or isinstance(weight, bool)
                       or not np.isfinite(weight) or weight <= 0 for weight in self.weights)
                or any(not isinstance(key, BlockKey) for key in self.keys) or len(set(self.keys)) != len(self.keys)):
            raise ValueError('Every SPD block requires a unique key and a positive finite weight')
        first = self.matrices[0]
        if any(block.ndim != 3 or not all(block.shape) or block.shape[-1] != block.shape[-2]
               or len(block) != len(first) or block.dtype != first.dtype or block.device != first.device
               or not torch.is_floating_point(block) or not bool(torch.isfinite(block).all())
               for block in self.matrices):
            raise ValueError('Incompatible SPD blocks within the panel')
        for matrix in self.matrices:
            if (not torch.allclose(matrix, matrix.transpose(-1, -2), rtol=1e-8, atol=1e-10)
                    or bool(torch.linalg.cholesky_ex(matrix, check_errors=False).info.any())):
                raise ValueError('Every block must be symmetric and positive definite after regularization')


def block_panel(features, views):
    return _build_panel(views, (features,) * len(views))


def aligned_block_panel(features, case: TemporalCase):
    views, inputs = zip(*aligned_views(features, case))
    alignment = (*target_interval(features.shape[-1], case), case.repeat_channels)
    return _build_panel(views, inputs, alignment=alignment)


def _build_panel(views, inputs, *, alignment=None):
    matrices, weights, keys = [], [], []
    for spec, view, features in zip(views, _views_from_config(views), inputs, strict=True):
        x = torch.as_tensor(features)
        if (x.ndim != 3 or not all(x.shape) or x.shape[-1] < 2 or x.is_complex()
                or x.dtype == torch.bool or not torch.isfinite(x).all()):
            raise ValueError('Expected finite real (objects, channels, time) data')
        x = x.to(dtype=torch.float64)
        blocks = _blocks(view.shrinkage.transform(view.builder.transform_spd(x)))
        definition = json.dumps((spec['builder'], spec.get('params', {}), spec.get('shrinkage', .1), alignment),
                                sort_keys=True, allow_nan=False)
        for index, matrix in enumerate(blocks):
            identity = torch.eye(matrix.shape[-1], dtype=matrix.dtype, device=matrix.device)
            matrices.append(symmetrize(matrix) + _FLOOR * identity)
            weights.append(view.weight / len(blocks))
            keys.append(BlockKey(spec['name'], index, definition))
    return WeightedBlocks(tuple(matrices), tuple(weights), tuple(keys))


def _validate_pair(training, testing, chunk):
    if type(chunk) is not int or chunk < 1:
        raise ValueError('Pair batches need a positive chunk size')
    if training.keys != testing.keys or training.weights != testing.weights or any(
        x.shape[1:] != y.shape[1:] or x.dtype != y.dtype or x.device != y.device
        for x, y in zip(training.matrices, testing.matrices, strict=True)
    ):
        raise ValueError('Both sets must use the same ordered SPD block identities, dimensions and weights')


def _nearest(count, references, chunk, device, dtype, pair_distances):
    indices, distances = [], []
    for start in range(0, count, chunk):
        size = min(chunk, count - start)
        best = torch.full((size,), float('inf'), dtype=dtype, device=device)
        index = torch.zeros(size, dtype=torch.long, device=device)
        for other in range(0, references, chunk):
            values = pair_distances(slice(start, start + chunk), slice(other, other + chunk))
            if not bool(torch.isfinite(values).all()):
                raise ValueError('Non-finite weighted SPD distance')
            distance, position = values.min(dim=1)
            better = distance < best
            best, index = torch.where(better, distance, best), torch.where(better, position + other, index)
        distances.append(best)
        indices.append(index)
    return torch.cat(indices), torch.cat(distances)


def _scalar_distance(x, y):
    # All four metrics reduce to |log(x/y)|. Avoid cancellation near a match.
    x, y = x[None, :, 0, 0], y[:, None, 0, 0]
    ratio = (x - y).abs() / torch.minimum(x, y)
    return torch.where(torch.isfinite(ratio), ratio.log1p(), (x.log() - y.log()).abs())


def _coordinate_distance(x, y):
    return torch.linalg.vector_norm((y[:, None] - x[None, :]).flatten(start_dim=2), dim=-1)


def _spd_log(matrix):
    values, axes = torch.linalg.eigh(symmetrize(matrix))
    if not bool((torch.isfinite(values) & (values > 0)).all()):
        raise ValueError('Could not resolve a positive SPD spectrum')
    return symmetrize((axes * values.log().unsqueeze(-2)) @ axes.transpose(-1, -2))


def _airm_coordinates(matrix, inverse_root):
    # The left singular vectors diagonalize the whitened matrix without
    # explicitly squaring its factor and losing small relative eigenvalues.
    factor = inverse_root @ torch.linalg.cholesky(matrix)
    if not bool(torch.isfinite(factor).all()):
        raise ValueError('Non-finite whitened SPD factor')
    axes, singular, _ = torch.linalg.svd(factor)
    return upper(symmetrize((axes * _relative_logs(singular).unsqueeze(-2)) @ axes.transpose(-1, -2)))


def _relative_logs(singular):
    if not bool((torch.isfinite(singular) & (singular > 0)).all()):
        raise ValueError('Could not resolve a positive relative spectrum in the AIRM distance')
    return 2. * singular.log()


def _airm_distance(reference_factors, score_factors):
    ratio = torch.linalg.solve_triangular(reference_factors, score_factors, upper=False)
    if not bool(torch.isfinite(ratio).all()):
        raise ValueError('Non-finite relative Cholesky factors in the AIRM distance')
    # The generalized eigenvalues are squared singular values of this ratio.
    return torch.linalg.vector_norm(_relative_logs(torch.linalg.svdvals(ratio)), dim=-1)


def _prepare_block(x, y, metric):
    if x.shape[-1] == 1:
        return x, y, _scalar_distance
    if metric == 'airm_product':
        return (torch.linalg.cholesky(x), torch.linalg.cholesky(y),
                lambda a, b: _airm_distance(a[None, :], b[:, None]))
    if metric == 'airm_tangent':
        inverse_root = matrix_exp(-.5 * _spd_log(x).mean(dim=0))
        return _airm_coordinates(x, inverse_root), _airm_coordinates(y, inverse_root), _coordinate_distance
    # The common log-Euclidean origin cancels before rounding the difference.
    left, right = _spd_log(x), _spd_log(y)
    if metric == 'log_tangent':
        left, right = upper(left), upper(right)
    return left, right, _coordinate_distance


def nearest_blocks(training, testing, *, metric, chunk=32):
    _validate_pair(training, testing, chunk)
    train, test = training.matrices, testing.matrices
    if metric not in PRODUCT_METRICS:
        raise ValueError('Unknown comparison metric')
    blocks = [_prepare_block(x, y, metric) for x, y in zip(train, test, strict=True)]

    def distances(a, b):
        total = None
        for weight, (x, y, distance) in zip(training.weights, blocks, strict=True):
            part = sqrt(weight) * distance(x[b], y[a])
            total = part if total is None else torch.hypot(total, part)
        return total

    return _nearest(len(test[0]), len(train[0]), chunk, train[0].device, train[0].dtype, distances)


def compare_fold(fold, classes, case: TemporalCase):
    started = perf_counter()
    if fold.fit.features.shape[1:] != fold.score.features.shape[1:]:
        raise ValueError('Comparison requires matching channel and time axes on both sides')
    fit = aligned_block_panel(fold.fit.features, case)
    score = aligned_block_panel(fold.score.features, case)
    preparation = perf_counter() - started
    variants = {}
    for metric in PRODUCT_METRICS:
        started = perf_counter()
        neighbors, distances = nearest_blocks(fit, score, metric=metric)
        duration = perf_counter() - started
        prediction = fold.fit.target[neighbors.numpy()]
        metrics = (dict(accuracy=float(accuracy_score(fold.score.target, prediction)),
                        balanced_accuracy=float(balanced_accuracy_score(fold.score.target, prediction))) if classes
                   else score_regression(fold.score, fold.score.rows, prediction))
        variants[metric] = dict(metrics=metrics, seconds=duration, neighbor_keys=fold.fit.rows[neighbors].tolist(),
                                distances=distances.tolist())
    start, stop = target_interval(fold.fit.features.shape[-1], case)
    blocks = [dict(view=key.view, index=key.index, definition=key.definition, dimension=mat.shape[-1])
              for key, mat in zip(fit.keys, fit.matrices, strict=True)]
    return dict(preparation_seconds=preparation, weights=fit.weights, keys=fold.score.rows.tolist(),
                target_start=start, target_stop=stop, blocks=blocks, **variants)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', required=True, type=Path)
    parser.add_argument('--receipt-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    panel, receipt = read_development(args.development, args.receipt_sha256)
    cases = {case.name: case for case in compare_cases()}
    fold = _folds(panel, receipt)[0]
    classes = tuple(receipt['classes'])
    results = {name: compare_fold(fold, classes, cases[name]) for name in ('matched_covariance', 'delay_cospectra')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_record(args.output, dict(protocol='tre_product@3', dataset=panel.dataset, official_test_used=False,
                                   classes=classes,
                                   development_sha256=args.receipt_sha256, results=results))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
