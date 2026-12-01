"""Controlled temporal SPD comparisons on sealed development folds."""

import argparse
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


def compare_cases():
    raw = dict(name='covariance', builder='covariance', params=dict(estimator='cov'))
    delay = dict(name='lag1', builder='delay_covariance', params=dict(lags=[0, 1], estimator='cov'))
    spectral = dict(name='spectral', builder='cospectra', params=dict(window=16))
    return (
        ('full_covariance', (raw,), 0), ('matched_covariance', (raw,), 1),
        ('delay_covariance', (delay,), 0), ('cospectra', (spectral,), 0), ('delay_cospectra', (delay, spectral), 0),
    )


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


def evaluate_case(fold, classes, views, trim):
    started = perf_counter()
    estimator = MultiViewRiemannFeatures(dict(views=views, tangent_metric='logeuclid',
                                              centroid_params=dict(eigenvalue_floor=1e-10)))
    x = estimator.fit_transform(fold.fit.features[..., trim:]).cpu().numpy()
    z = estimator.transform(fold.score.features[..., trim:]).cpu().numpy()
    metrics, prediction = score_table(x, z, fold, classes)
    return dict(status='succeeded', metrics=metrics, seconds=perf_counter() - started,
                feature_columns=x.shape[1], feature_bytes=x.nbytes + z.nbytes, keys=fold.score.rows.tolist(),
                predictions=prediction.tolist())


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
    for label, views, trim in compare_cases():
        rows = []
        for fold in folds:
            try:
                row = evaluate_case(fold, classes, views, trim)
            except (ValueError, RuntimeError) as error:
                failures += 1
                row = dict(status='failed', reason=f'{type(error).__name__}: {error}', keys=fold.score.rows.tolist())
            rows.append(row)
        report[label] = dict(views=views, trimmed_samples=trim, folds=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_record(args.output, dict(dataset=panel.dataset, official_test_used=False, development=args.receipt_sha256,
                                   classes=classes, folds=len(folds), failures=failures, results=report))
    return 0 if not failures else 2


if __name__ == '__main__':
    raise SystemExit(main())
