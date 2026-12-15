"""Controlled temporal SPD comparisons on sealed development folds."""

import argparse
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fedot_ind.core.operation.transformation.representation.manifold.multi_view import MultiViewRiemannFeatures

from .supervised_pilot.data import read_development
from .supervised_pilot.execution import _folds, write_record
from .supervised_pilot.regression import score_regression
from .supervised_pilot.training import LabelCodec


_SPECTRAL_WINDOW = 16
_SPECTRAL_OVERLAP = .75


@dataclass(frozen=True)
class TemporalCase:
    name: str
    views: tuple[dict, ...]
    target_start: int
    repeat_channels: int = 1
    match_spectral_windows: bool = True


def compare_cases():
    raw = dict(name='covariance', builder='covariance', params=dict(estimator='cov'))
    delay = dict(name='lag1', builder='delay_covariance', params=dict(lags=[0, 1], estimator='cov'))
    spectral = dict(name='spectral', builder='cospectra',
                    params=dict(window=_SPECTRAL_WINDOW, overlap=_SPECTRAL_OVERLAP))
    return (
        TemporalCase('full_covariance', (raw,), 0, match_spectral_windows=False),
        TemporalCase('matched_covariance', (raw,), 1),
        TemporalCase('matched_duplicate_covariance', (raw,), 1, repeat_channels=2),
        TemporalCase('delay_covariance', (delay,), 1),
        TemporalCase('cospectra', (spectral,), 1),
        TemporalCase('delay_cospectra', (delay, spectral), 1),
    )


def target_interval(n_times: int, case: TemporalCase) -> tuple[int, int]:
    """Return the common half-open interval covered by complete spectral windows."""
    start = case.target_start
    length = n_times - start
    if length < 2:
        raise ValueError('The common comparison interval must contain at least two time samples')
    if case.match_spectral_windows:
        if length < _SPECTRAL_WINDOW:
            raise ValueError('The common comparison interval must fit at least one full spectral window')
        step = int((1. - _SPECTRAL_OVERLAP) * _SPECTRAL_WINDOW)
        length -= (length - _SPECTRAL_WINDOW) % step
    return start, start + length


def aligned_views(features, case: TemporalCase):
    """Keep the common interval, supplying an earlier prefix only to lag builders."""
    if features.ndim != 3:
        raise ValueError('Expected (objects, channels, time) data')
    target_start, target_stop = target_interval(features.shape[-1], case)
    for view in case.views:
        lags = view['params']['lags'] if view['builder'] == 'delay_covariance' else (0,)
        start = target_start - max(lags)
        if start < 0:
            raise ValueError('The common comparison interval does not leave enough lag history')
        view_input = features[..., start:target_stop]
        if case.repeat_channels > 1:
            view_input = np.concatenate((view_input,) * case.repeat_channels, axis=1)
        yield view, view_input


def score_table(x, z, fold, classes):
    if classes:
        codec = LabelCodec(classes)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=500))
        model.fit(x, codec.encode(fold.fit.target))
        p = model.predict_proba(z)
        labels = codec.encode(fold.score.target)
        prediction = p.argmax(axis=1)
        return dict(accuracy=float(accuracy_score(labels, prediction)),
                    balanced_accuracy=float(balanced_accuracy_score(labels, prediction)),
                    log_loss=float(log_loss(labels, p, labels=np.arange(len(classes))))), p
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.))
    model.fit(x, fold.fit.target)
    prediction = model.predict(z).reshape(-1)
    return score_regression(fold.score, fold.score.rows, prediction), prediction


def evaluate_case(fold, classes, case: TemporalCase):
    started = perf_counter()
    if fold.fit.features.shape[1:] != fold.score.features.shape[1:]:
        raise ValueError('Comparison requires matching channel and time axes on both sides')
    fit, score = [], []
    for (view, train_features), (_, score_features) in zip(
            aligned_views(fold.fit.features, case), aligned_views(fold.score.features, case), strict=True):
        # A log-Euclidean mean is separable across views; the inputs need not share their history prefix.
        estimator = MultiViewRiemannFeatures(dict(views=(view,), tangent_metric='logeuclid',
                                                  centroid_params=dict(eigenvalue_floor=1e-10)))
        fit.append(estimator.fit_transform(train_features).cpu().numpy())
        score.append(estimator.transform(score_features).cpu().numpy())
    x, z = np.concatenate(fit, axis=1), np.concatenate(score, axis=1)
    metrics, prediction = score_table(x, z, fold, classes)
    _, target_stop = target_interval(fold.fit.features.shape[-1], case)
    return dict(status='succeeded', metrics=metrics, seconds=perf_counter() - started,
                feature_columns=x.shape[1], feature_bytes=x.nbytes + z.nbytes, keys=fold.score.rows.tolist(),
                target_stop=target_stop, predictions=prediction.tolist())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', required=True, type=Path)
    parser.add_argument('--receipt-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    panel, receipt = read_development(args.development, args.receipt_sha256)
    classes = tuple(receipt['classes'])
    folds = _folds(panel, receipt)
    report, failures = {}, 0
    for case in compare_cases():
        rows = []
        for fold in folds:
            try:
                row = evaluate_case(fold, classes, case)
            except (ValueError, RuntimeError) as error:
                failures += 1
                row = dict(status='failed', reason=f'{type(error).__name__}: {error}', keys=fold.score.rows.tolist())
            rows.append(row)
        report[case.name] = dict(views=case.views, target_start=case.target_start,
                                 repeat_channels=case.repeat_channels, folds=rows)
    paired_coverage = []
    for left, right in combinations(report, 2):
        complete = sum(a['status'] == b['status'] == 'succeeded' and a['keys'] == b['keys']
                       for a, b in zip(report[left]['folds'], report[right]['folds'], strict=True))
        paired_coverage.append(dict(left=left, right=right, complete=complete, incomplete=len(folds) - complete))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_record(args.output, dict(protocol='tre_temporal@3', dataset=panel.dataset, official_test_used=False,
                                   development=args.receipt_sha256, paired_coverage=paired_coverage,
                                   classes=classes, folds=len(folds), failures=failures, results=report))
    return 0 if not failures else 2


if __name__ == '__main__':
    raise SystemExit(main())
