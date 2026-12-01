from dataclasses import replace

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.late_fusion import BranchView, evaluate_fusion


def _case(regression):
    rows = np.arange(12)
    target = rows.astype(float) if regression else np.array(['b', 'a'] * 6)
    panel = Panel('Synthetic', rows, rows[:, None, None], target)
    development, assessment = panel.take(tuple(range(8))), panel.take(tuple(range(8, 12)))
    classes = () if regression else ('b', 'a')

    def views(fit, score):
        labels = target[list(score)]
        if regression:
            strong, weak = labels, np.full(len(score), 3.)
        else:
            strong = np.array([[.9, .1] if label == 'b' else [.1, .9] for label in labels])
            weak = 1 - strong
        return (BranchView('strong', classes, fit, score, strong),
                BranchView('weak', classes, fit, score, weak))

    folds = (views((0, 1, 2, 3), (4, 5, 6, 7)), views((4, 5, 6, 7), (0, 1, 2, 3)))
    return folds, views(tuple(range(8)), tuple(range(8, 12))), dict(development=development, holdout=assessment)


@pytest.mark.parametrize(('regression', 'metric'), [(False, 'log_loss'), (True, 'rmse')])
def test_weighted_fusion_uses_consistent_order_and_improves_over_the_mean(regression, metric):
    folds, assessment, arguments = _case(regression)
    report = evaluate_fusion(folds, assessment, **arguments)
    methods = {row['method']: row for row in report['methods']}
    assert report['tuning_keys'] == (4, 5, 6, 7, 0, 1, 2, 3)
    assert methods['weighted_mean']['selected_params']['weights'] == [1, 0]
    assert methods['weighted_mean']['metrics'][metric] < methods['mean']['metrics'][metric]
    fitted = methods['ridge' if regression else 'logistic']['predictions']
    if not regression:
        np.testing.assert_array_equal(np.argmax(fitted, axis=1), [0, 1, 0, 1])
        assert methods['log_pool']['metrics'][metric] == pytest.approx(methods['mean']['metrics'][metric])
    else:
        assert fitted[-1] > fitted[0]


@pytest.mark.parametrize(('corruption', 'message'), [
    ('rows', 'object order'), ('classes', 'class order'), ('branches', 'identities'), ('repeated', 'exactly one'),
    ('holdout', 'development prediction'),
])
def test_rejects_misalignment_or_leakage(corruption, message):
    folds, assessment, arguments = _case(False)
    if corruption == 'rows':
        assessment = (assessment[0], replace(assessment[1], predicted=tuple(reversed(assessment[1].predicted))))
    if corruption == 'classes':
        assessment = (assessment[0], replace(assessment[1], classes=tuple(reversed(assessment[1].classes))))
    if corruption == 'branches':
        folds = (folds[0][::-1], folds[1])
    if corruption == 'repeated':
        folds = (folds[0], folds[0])
    if corruption == 'holdout':
        folds = (*folds, assessment)
    with pytest.raises(ValueError, match=message):
        evaluate_fusion(folds, assessment, **arguments)


def test_rejects_in_sample_predictions_even_when_all_arrays_align():
    with pytest.raises(ValueError, match='disjoint'):
        BranchView('branch', ('a', 'b'), (1, 2), (2, 3), np.array([[.4, .6], [.3, .7]]))
