"""The error on a constant W window cannot be hidden by averaging windows."""
import numpy as np

from benchmark.industrial.experiments.paper_series.hourly_selection import fit_ensemble, rank_history


def test_zero_variance_on_one_weight_window_demands_identity():
    truth = np.vstack((np.zeros(48), np.arange(48.)))
    base = truth + 1
    other = base.copy()
    other[0, 0] += 1e-8
    fit = fit_ensemble({'z': other, 'a': base}, truth)
    assert fit['groups'] == {'a': ['a'], 'z': ['z']}
    assert fit['policies']['U-S'] == {'a': .5, 'z': .5}
    same = fit_ensemble({'z': base.copy(), 'a': base}, truth)
    assert same['policies']['U-S'] == {'a': 1.}


def test_rank_uses_suffix_and_breaks_ties_by_uid_not_input_order():
    # The earliest loss flips K5 but cannot affect K2 or K4.
    rows = {'z': [0., 1., 1., 1., 1.], 'a': [9., 1., 1., 1., 1.]}
    ranking = rank_history(rows)
    assert ranking['K2-M']['winner'] == ranking['K4-R']['winner'] == 'a'
    assert ranking['K5-M']['winner'] == 'z'
