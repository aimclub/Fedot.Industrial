"""Separate tangent-chart distortion from the effect of clustering and ensembling."""

import argparse
from itertools import combinations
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

from fedot_ind.core.operation.transformation.representation.manifold.torch_tangent_space import (
    log_map_riemann, matrix_invsqrt, matrix_log, mean_logeuclid, symmetrize, upper,
)

from .supervised_pilot.data import read_development
from .supervised_pilot.execution import _folds, write_record
from .supervised_pilot.regression import score_regression
from .supervised_pilot.training import LabelCodec
from .tre_product import _FLOOR, block_panel
from .tre_temporal import compare_cases


def _coordinates(bank, refs=None):
    features = []
    for i, (matrix, weight) in enumerate(zip(bank.matrices, bank.weights, strict=True)):
        log = (matrix_log(matrix, eigenvalue_floor=_FLOOR) if refs is None else
               log_map_riemann(matrix, refs[i], eigenvalue_floor=_FLOOR))
        features.append(sqrt(weight) * upper(log))
    return torch.cat(features, dim=1).numpy()


def _references(bank, mask):
    return tuple(mean_logeuclid(block[mask], eigenvalue_floor=_FLOOR) for block in bank.matrices)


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


def _distortion(bank, global_coords, local_coords, mode_distances):
    pairs = tuple(combinations(range(min(16, len(global_coords))), 2))
    if not pairs:
        return dict(pairs=0, global_error=None, local_error=None)
    left, right = np.array(pairs).T
    exact_sq = np.zeros(len(pairs))
    for weight, matrix in zip(bank.weights, bank.matrices, strict=True):
        inv = matrix_invsqrt(matrix[left], eigenvalue_floor=_FLOOR)
        whitened = symmetrize(inv @ matrix[right] @ inv)
        eigenvalues = torch.linalg.eigvalsh(whitened).clamp_min(_FLOOR)
        exact_sq += weight * eigenvalues.log().square().sum(dim=-1).numpy()
    exact = np.sqrt(exact_sq)
    global_distance = np.linalg.norm(global_coords[left] - global_coords[right], axis=1)
    selected = (mode_distances[left] + mode_distances[right]).argmin(axis=1)
    coords = np.stack(local_coords)
    local_distance = np.linalg.norm(coords[selected, left] - coords[selected, right], axis=1)
    positive = exact > 1e-9
    if not positive.any():
        return dict(pairs=0, global_error=None, local_error=None)
    return dict(pairs=int(positive.sum()),
                global_error=float(np.mean(np.abs(global_distance[positive] / exact[positive] - 1))),
                local_error=float(np.mean(np.abs(local_distance[positive] / exact[positive] - 1))))


def compare_charts(fold, classes, *, seed=42, test_local=True):
    views = compare_cases()[-1][1]
    fit, score = block_panel(fold.fit.features, views), block_panel(fold.score.features, views)
    y = LabelCodec(classes).encode(fold.fit.target) if classes else fold.fit.target
    prefix = np.ones(len(y), dtype=bool)
    global_ref = _references(fit, prefix)
    x, z = _coordinates(fit, global_ref), _coordinates(score, global_ref)
    global_model = _model(x, y, bool(classes))
    base = _predict(global_model, z, bool(classes))
    variants = {'global': base}
    if classes and test_local:
        class_refs = tuple(_references(fit, y == index) for index in range(len(classes)))
        cx = np.concatenate(tuple(_coordinates(fit, ref) for ref in class_refs), axis=1)
        cz = np.concatenate(tuple(_coordinates(score, ref) for ref in class_refs), axis=1)
        variants['class_charts'] = _predict(_model(cx, y, True), cz, True)

    labels, weights, distances = _gate(_coordinates(fit), _coordinates(score), k=2, seed=seed)
    global_routes, local_routes, projections, counts = [], [], [], []
    for index in range(weights.shape[1]):
        mask = labels == index
        too_small = int(mask.sum()) < 8 or (bool(classes) and len(np.unique(y[mask])) < len(classes))
        counts.append(dict(objects=int(mask.sum()), fallback=too_small))
        if too_small:
            global_routes.append(base)
            local_routes.append(base)
            projections.append(z)
            continue
        global_routes.append(_predict(_model(x[mask], y[mask], bool(classes)), z, bool(classes)))
        if not test_local:
            continue
        ref = _references(fit, mask)
        local_x, local_z = _coordinates(fit, ref)[mask], _coordinates(score, ref)
        local_routes.append(_predict(_model(local_x, y[mask], bool(classes)), local_z, bool(classes)))
        projections.append(local_z)
    variants['global_ensemble'] = np.einsum('nk,kn...->n...', weights, np.stack(global_routes))
    if test_local:
        variants['local_ensemble'] = np.einsum('nk,kn...->n...', weights, np.stack(local_routes))
    return dict(
        metrics={key: _metrics(fold, classes, value) for key, value in variants.items()},
        keys=fold.score.rows.tolist(), gates=weights.tolist(), clusters=counts,
        distortion=_distortion(score, z, projections, distances) if test_local else None,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', required=True, type=Path)
    parser.add_argument('--receipt-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--shared-regimes', action='store_true',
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
        result = dict(seed=42, **compare_charts(folds[0], classes))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_record(args.output, dict(dataset=panel.dataset, official_test_used=False,
                                   development_sha256=args.receipt_sha256, seconds=perf_counter() - started, **result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
