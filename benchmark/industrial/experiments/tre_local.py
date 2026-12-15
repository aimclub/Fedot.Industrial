"""Separate tangent-chart distortion from the effect of clustering and ensembling."""

import argparse
from math import sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import softmax
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fedot_ind.core.operation.transformation.representation.manifold.torch_tangent_space import matrix_exp, upper

from .supervised_pilot.data import read_development
from .supervised_pilot.execution import _folds, write_record
from .supervised_pilot.regression import score_regression
from .supervised_pilot.training import LabelCodec
from .tre_product import _airm_coordinates, _airm_distance, _spd_log, aligned_block_panel
from .tre_temporal import compare_cases, target_interval


def _coordinates(bank, inverse_roots=None):
    features = []
    for i, (matrix, weight) in enumerate(zip(bank.matrices, bank.weights, strict=True)):
        coords = upper(_spd_log(matrix)) if inverse_roots is None else _airm_coordinates(matrix, inverse_roots[i])
        features.append(sqrt(weight) * coords)
    return torch.cat(features, dim=1).numpy()


def _inverse_roots(bank, mask):
    return tuple(matrix_exp(-.5 * _spd_log(block[mask]).mean(dim=0)) for block in bank.matrices)


def _gate(train, score, *, k, seed):
    if k < 2 or len(train) < k or len(np.unique(train, axis=0)) < k:
        return np.zeros(len(train), dtype=int), np.ones((len(score), 1)), np.zeros((len(score), 1))
    cluster = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(train)
    train_distances = cluster.transform(train)
    positive = train_distances[train_distances > 0]
    scale = float(np.median(positive)**2) if len(positive) else 1.
    score_distances = cluster.transform(score)**2
    logits = -(score_distances - score_distances.min(axis=1, keepdims=True)) / max(scale, 1e-12)
    return cluster.labels_, softmax(logits, axis=1), score_distances


def _model(x, y, classification):
    model = LogisticRegression(C=1., max_iter=500) if classification else Ridge(alpha=1.)
    return make_pipeline(StandardScaler(), model).fit(x, y)


def _predict(model, x, classification):
    return model.predict_proba(x) if classification else model.predict(x).reshape(-1)


def _metrics(fold, classes, data):
    if not classes:
        return score_regression(fold.score, fold.score.rows, data)
    y = LabelCodec(classes).encode(fold.score.target)
    return dict(accuracy=float(accuracy_score(y, data.argmax(axis=1))),
                balanced_accuracy=float(balanced_accuracy_score(y, data.argmax(axis=1))),
                log_loss=float(log_loss(y, data, labels=np.arange(len(classes)))))


def _errors(exact, global_distance, local_distance):
    denominator = float(exact.sum())
    return dict(pairs=int(np.count_nonzero(exact)), total_pairs=len(exact), zero_denominator=denominator == 0.,
                distance_sum=denominator,
                global_error=float(np.abs(global_distance - exact).sum() / denominator) if denominator else None,
                local_error=float(np.abs(local_distance - exact).sum() / denominator) if denominator else None)


def _distortion(bank, global_coords, local_coords, mode_distances):
    count = min(16, len(global_coords))
    left, right = np.triu_indices(count, k=1)
    exact = np.zeros(len(left))
    for weight, matrix in zip(bank.weights, bank.matrices, strict=True):
        factors = torch.linalg.cholesky(matrix[:count])
        a, b = factors[left], factors[right]
        # Average reciprocal evaluations so swapping the pair cannot affect rounding.
        distance = .5 * (_airm_distance(a, b) + _airm_distance(b, a))
        distance[(matrix[left] == matrix[right]).all(dim=(-2, -1))] = 0.
        exact = np.hypot(exact, sqrt(weight) * distance.numpy())
    global_distance = np.linalg.norm(global_coords[left] - global_coords[right], axis=1)
    selected = (mode_distances[left] + mode_distances[right]).argmin(axis=1)
    coords = np.stack(local_coords)
    local_distance = np.linalg.norm(coords[selected, left] - coords[selected, right], axis=1)
    modes = mode_distances.argmin(axis=1)
    same = modes[left] == modes[right]
    return dict(**_errors(exact, global_distance, local_distance),
                within=_errors(exact[same], global_distance[same], local_distance[same]),
                between=_errors(exact[~same], global_distance[~same], local_distance[~same]))


def compare_charts(fold, classes, *, seed=42, test_local=True):
    if fold.fit.features.shape[1:] != fold.score.features.shape[1:]:
        raise ValueError('Local charts require matching channel and time axes')
    case = next(case for case in compare_cases() if case.name == 'delay_cospectra')
    fit = aligned_block_panel(fold.fit.features, case)
    score = aligned_block_panel(fold.score.features, case)
    y = LabelCodec(classes).encode(fold.fit.target) if classes else fold.fit.target
    prefix = np.ones(len(y), dtype=bool)
    global_ref = _inverse_roots(fit, prefix)
    x, z = _coordinates(fit, global_ref), _coordinates(score, global_ref)
    global_model = _model(x, y, bool(classes))
    base = _predict(global_model, z, bool(classes))
    variants = {'global': base}
    widths = dict.fromkeys(('global', 'global_ensemble'), x.shape[1])
    if classes and test_local:
        class_refs = tuple(_inverse_roots(fit, y == index) for index in range(len(classes)))
        cx = np.stack([_coordinates(fit, ref) for ref in class_refs], axis=1)
        cz = np.stack([_coordinates(score, ref) for ref in class_refs], axis=1)
        # Each chart norm is the weighted AIRM distance to that TRAIN class centre.
        for name, train, test in (
            ('class_charts', cx.reshape(len(x), -1), cz.reshape(len(z), -1)),
            ('global_centroid_distances', np.column_stack((x, np.linalg.norm(cx, axis=2))),
             np.column_stack((z, np.linalg.norm(cz, axis=2)))),
        ):
            variants[name] = _predict(_model(train, y, True), test, True)
            widths[name] = train.shape[1]

    labels, weights, distances = _gate(_coordinates(fit), _coordinates(score), k=2, seed=seed)
    global_routes, local_routes, projections, counts = [], [], [], []
    for index in range(weights.shape[1]):
        mask = labels == index
        too_small = int(mask.sum()) < 8 or (bool(classes) and len(np.unique(y[mask])) < len(classes))
        counts.append(dict(objects=int(mask.sum()), fallback=too_small))
        if too_small:
            global_routes.append(base)
            if test_local:
                local_routes.append(base)
                projections.append(z)
            continue
        global_routes.append(_predict(_model(x[mask], y[mask], bool(classes)), z, bool(classes)))
        if not test_local:
            continue
        ref = _inverse_roots(fit, mask)
        local_x, local_z = _coordinates(fit, ref)[mask], _coordinates(score, ref)
        local_routes.append(_predict(_model(local_x, y[mask], bool(classes)), local_z, bool(classes)))
        projections.append(local_z)
    variants['global_ensemble'] = np.einsum('nk,kn...->n...', weights, np.stack(global_routes))
    if test_local:
        variants['local_ensemble'] = np.einsum('nk,kn...->n...', weights, np.stack(local_routes))
        widths['local_ensemble'] = x.shape[1]
    return dict(
        metrics={key: _metrics(fold, classes, value) for key, value in variants.items()},
        feature_widths=widths, target_interval=target_interval(fold.fit.features.shape[-1], case),
        keys=fold.score.rows.tolist(), gates=weights.tolist(), clusters=counts,
        distortion=_distortion(score, z, projections, distances) if test_local else None,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', required=True, type=Path)
    parser.add_argument('--receipt-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--fold', type=int)
    selection.add_argument('--shared-regimes', action='store_true',
                           help='Only compare shared-anchor models over all folds')
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    panel, receipt = read_development(args.development, args.receipt_sha256)
    started = perf_counter()
    classes, folds = tuple(receipt['classes']), _folds(panel, receipt)
    if args.shared_regimes:
        rows = [dict(fold=i, seed=seed, **compare_charts(fold, classes, seed=seed, test_local=False))
                for i, fold in enumerate(folds) for seed in (42, 123)]
        result = dict(protocol='shared_spd_regimes@1', rows=rows)
    else:
        index = 0 if args.fold is None else args.fold
        if not 0 <= index < len(folds):
            parser.error('Choose an existing TRAIN fold by its zero-based index')
        result = dict(protocol='tre_local@3', fold=index, seed=42, **compare_charts(folds[index], classes))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_record(args.output, dict(dataset=panel.dataset, official_test_used=False,
                                   development_sha256=args.receipt_sha256, seconds=perf_counter() - started, **result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
