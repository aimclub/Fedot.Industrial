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
    return folds, views(tuple(range(8)), tuple(range(8, 12))), dict(
        development=development, holdout=assessment, classes=classes)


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


@pytest.mark.parametrize('regression', [False, True])
def test_best_single_tracks_inner_winner_even_when_holdout_prefers_other_branch(regression):
    folds, assessment, arguments = _case(regression)
    strong, weak = assessment
    controls = (replace(strong, values=weak.values), replace(weak, values=strong.values))
    report = evaluate_fusion(folds, controls, **arguments)
    methods = {row['method']: row for row in report['methods']}
    expected_methods = {'mean', 'weighted_mean', 'best_single'}
    assert set(methods) == expected_methods | ({'ridge'} if regression else {'log_pool', 'logistic'})
    assert report['classes'] == arguments['classes']
    assert report['assessment_keys'] == (8, 9, 10, 11)
    best = methods['best_single']
    mean = methods['mean']
    assert best['selected_params']['branch'] == 'strong'
    assert best['selected_params']['metric'] == ('rmse' if regression else 'log_loss')
    assert best['selected_params']['oof_loss'] == pytest.approx(0 if regression else -np.log(.9))
    np.testing.assert_array_equal(best['predictions'], weak.values)
    np.testing.assert_array_equal(mean['predictions'], (strong.values + weak.values) / 2)
    if regression:
        assert best['metrics'] == pytest.approx(dict(rmse=np.sqrt(43.5), mae=6.5))
        assert mean['metrics'] == pytest.approx(dict(rmse=np.sqrt(43.5) / 2, mae=3.25))
    else:
        assert best['metrics'] == pytest.approx(dict(accuracy=0., balanced_accuracy=0., log_loss=-np.log(.1)))
        assert mean['metrics'] == pytest.approx(dict(accuracy=.5, balanced_accuracy=.5, log_loss=-np.log(.5)))
    for row in methods.values():
        assert set(row['metrics']) == set(mean['metrics'])
    assert best['metric_deltas']['mean'] == pytest.approx(
        {name: best['metrics'][name] - value for name, value in mean['metrics'].items()})


def test_best_single_tie_preserves_branch_order():
    folds, assessment, arguments = _case(False)
    tied = tuple((first, replace(second, values=first.values)) for first, second in folds)
    report = evaluate_fusion(tied, assessment, **arguments)
    assert report['methods'][-1]['selected_params']['branch'] == 'strong'


@pytest.mark.parametrize('regression', [False, True])
def test_best_single_uses_protocol_loss_instead_of_secondary_metric(regression):
    folds, assessment, arguments = _case(regression)
    alternatives = []
    for strong, weak in folds:
        if regression:
            # The first branch wins on RMSE, the second on MAE.
            first = strong.values + 1
            second = strong.values + np.array([3., 0., 0., 0.])
            expected = 'strong'
        else:
            # The first branch wins on balanced accuracy, the second on log loss.
            first = np.where(strong.values > .5, .51, .49)
            second = np.where(strong.values > .5, .99, .01)
            second[0] = [.1, .9]
            expected = 'weak'
        alternatives.append((replace(strong, values=first), replace(weak, values=second)))
    report = evaluate_fusion(tuple(alternatives), assessment, **arguments)
    assert report['methods'][-1]['selected_params']['branch'] == expected


@pytest.mark.parametrize(('corruption', 'message'), [
    ('rows', 'object order'), ('classes', 'class order'), ('branches', 'identities'), ('repeated', 'exactly one'),
    ('holdout', 'development prediction'), ('frozen_classes', 'class order'), ('missing_class', 'class order'),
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
    if corruption in ('frozen_classes', 'missing_class'):
        def relabel(views):
            if corruption == 'frozen_classes':
                return tuple(replace(view, classes=view.classes[::-1], values=view.values[:, ::-1]) for view in views)
            return tuple(replace(view, classes=view.classes[:1], values=np.ones((len(view.predicted), 1)))
                         for view in views)

        folds, assessment = tuple(map(relabel, folds)), relabel(assessment)
    with pytest.raises(ValueError, match=message):
        evaluate_fusion(folds, assessment, **arguments)


def test_rejects_in_sample_predictions_even_when_all_arrays_align():
    with pytest.raises(ValueError, match='disjoint'):
        BranchView('branch', ('a', 'b'), (1, 2), (2, 3), np.array([[.4, .6], [.3, .7]]))
