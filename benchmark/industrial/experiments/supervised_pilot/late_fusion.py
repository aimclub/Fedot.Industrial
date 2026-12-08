"""Fit prediction combiners using only out-of-fold branch predictions."""

from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, mean_absolute_error


@dataclass(frozen=True)
class BranchView:
    branch: str
    classes: tuple[str, ...]
    fitted: tuple[int, ...]
    predicted: tuple[int, ...]
    values: np.ndarray

    def __post_init__(self):
        if (not self.branch or not self.fitted or not self.predicted or len(set(self.fitted)) != len(self.fitted)
                or len(set(self.predicted)) != len(self.predicted) or not set(self.fitted).isdisjoint(self.predicted)
                or len(set(self.classes)) != len(self.classes)):
            raise ValueError('Branch predictions require unique, disjoint fit and score object keys and classes')
        expected = (len(self.predicted), len(self.classes)) if self.classes else (len(self.predicted),)
        values = np.array(self.values, dtype=float, copy=True)
        if values.shape != expected or not np.isfinite(values).all():
            raise ValueError('Invalid branch prediction shape or value')
        if self.classes and (np.any(values < 0) or not np.allclose(values.sum(axis=1), 1, atol=1e-6)):
            raise ValueError('Expected normalized class probabilities')
        values.setflags(write=False)
        object.__setattr__(self, 'values', values)


def _assemble(fold, branches, classes):
    if not 2 <= len(branches) <= 3 or len(set(branches)) != len(branches):
        raise ValueError('A fusion comparison requires two or three distinct branches')
    if tuple(item.branch for item in fold) != branches or any(item.classes != classes for item in fold):
        raise ValueError('Branch identities, order or class order differs')
    first = fold[0]
    if any((item.fitted, item.predicted) != (first.fitted, first.predicted) for item in fold[1:]):
        raise ValueError('Branch fit or prediction object order differs')
    return first, np.stack([item.values for item in fold], axis=1)


def _stack(folds, assessment, *, development, holdout, classes):
    if not folds or not assessment:
        raise ValueError('At least one development fold and an assessment table are required')
    branches = tuple(item.branch for item in assessment)
    test, test_values = _assemble(assessment, branches, classes)
    if (development.dataset != holdout.dataset or test.fitted != tuple(development.rows)
            or test.predicted != tuple(holdout.rows)):
        raise ValueError('Assessment requires full development fitting and the exact held-out object order')
    allowed = set(development.rows)
    seen, keys, values = set(), [], []
    for fold in folds:
        first, matrix = _assemble(fold, branches, classes)
        if (not set(first.fitted).issubset(allowed) or not set(first.predicted).issubset(allowed)
                or not seen.isdisjoint(first.predicted)):
            raise ValueError('Each fusion training row must have exactly one development prediction')
        seen.update(first.predicted)
        keys.extend(first.predicted)
        values.append(matrix)
    return branches, tuple(keys), np.concatenate(values), test_values


def _weights(count):
    return (np.asarray(parts) / 4 for parts in product(range(5), repeat=count) if sum(parts) == 4)


def _rmse(target, prediction):
    return float(np.sqrt(np.mean(np.square(target - prediction))))


def _class_metrics(target, probabilities, classes):
    labels = probabilities.argmax(axis=1)
    return dict(accuracy=float(accuracy_score(target, labels)),
                balanced_accuracy=float(balanced_accuracy_score(target, labels)),
                log_loss=float(log_loss(target, probabilities, labels=np.arange(len(classes)))))


def _class_targets(panel, classes):
    order = {label: index for index, label in enumerate(classes)}
    try:
        return np.array([order[label] for label in panel.target])
    except KeyError as error:
        raise ValueError('A label is absent from the frozen class order') from error


def evaluate_fusion(folds, assessment, *, development, holdout, classes):
    """Compare combiners and controls on identical branch predictions and TRAIN roles."""
    branches, keys, train, score = _stack(folds, assessment, development=development, holdout=holdout,
                                          classes=classes)
    if development.target.shape != development.rows.shape or holdout.target.shape != holdout.rows.shape:
        raise ValueError('Fusion requires one target per object')
    fit_panel = development.take(keys)
    if classes:
        train_y, score_y = _class_targets(fit_panel, classes), _class_targets(holdout, classes)
        if set(train_y) != set(range(len(classes))):
            raise ValueError('Out-of-fold predictions must cover every class')
    else:
        train_y, score_y = fit_panel.target.astype(float), holdout.target.astype(float)
        if not np.isfinite(train_y).all() or not np.isfinite(score_y).all():
            raise ValueError('Regression targets must be finite')

    def prepare(outcome):
        if classes:
            return _class_metrics(score_y, outcome, classes)
        return dict(rmse=_rmse(score_y, outcome), mae=float(mean_absolute_error(score_y, outcome)))

    def run(method, predict):
        started = perf_counter()
        prediction, params = predict()
        duration = perf_counter() - started
        return dict(method=method, selected_params=params, seconds=duration, metrics=prepare(prediction),
                    predictions=prediction.tolist())

    def tuning_loss(prediction):
        if classes:
            return float(log_loss(train_y, prediction, labels=np.arange(len(classes))))
        return _rmse(train_y, prediction)

    def weighted():
        def rank(weights):
            loss = tuning_loss(np.einsum('nb...,b->n...', train, weights))
            return loss, np.linalg.norm(weights - 1 / len(branches))

        weights = min(_weights(len(branches)), key=rank)
        return np.einsum('nb...,b->n...', score, weights), dict(weights=weights.tolist())

    def best_single():
        losses = [tuning_loss(train[:, index]) for index in range(len(branches))]
        index = int(np.argmin(losses))
        return score[:, index], dict(branch=branches[index], metric='log_loss' if classes else 'rmse',
                                     oof_loss=losses[index])

    def fitted():
        model = LogisticRegression(C=1., max_iter=500) if classes else Ridge(alpha=1.)
        model.fit(train.reshape(len(train), -1), train_y)
        x = score.reshape(len(score), -1)
        return (model.predict_proba(x), dict(C=1.)) if classes else (model.predict(x), dict(alpha=1.))

    results = [run('mean', lambda: (score.mean(axis=1), {})), run('weighted_mean', weighted)]
    if classes:
        results.append(run('log_pool', lambda: (softmax(np.log(np.maximum(score, 1e-12)).mean(axis=1), axis=1),
                                                dict(probability_floor=1e-12))))
    results.append(run('logistic' if classes else 'ridge', fitted))
    results.append(run('best_single', best_single))
    baselines = {row['method']: row['metrics'] for row in (results[0], results[-1])}
    for row in results:
        row['metric_deltas'] = {
            name: {metric: value - control[metric] for metric, value in row['metrics'].items()}
            for name, control in baselines.items()
        }
    return dict(classes=classes, tuning_keys=keys, assessment_keys=tuple(map(int, holdout.rows)), methods=results)
