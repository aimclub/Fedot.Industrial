from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest

from benchmark.industrial.experiments.paper_series.hourly_selection import (
    combine, fit_ensemble, freeze_arms, rank_history,
)
from benchmark.industrial.protocols.paper_m4_hourly import ARM_IDS, GATE, RANK_RULES, calendar, gate_inputs


@pytest.mark.parametrize('name', GATE)
def test_admission_boundaries(name):
    asset, t, early, late = gate_inputs(name, 'a' * 64)
    assert asset.path == f'{name}/forecast-train.npy'
    assert early.screening == t.calibration and early.assessment == (t.selection[0],)
    assert late.screening == t.weights and late.assessment == (t.validation[0],)
    assert t.validation[-1] + 48 == GATE[name][0]
    assert t.calibration[0] - 96 - 72 + 1 in (5, 265)
    with pytest.raises(ValueError):
        replace(t, validation=t.weights)


def test_no_unapproved_series_or_alternative_cadence():
    with pytest.raises(ValueError):
        gate_inputs('H408', 'a' * 64)
    with pytest.raises(ValueError):
        calendar(900)


def test_nested_suffixes_and_risk():
    ranked = rank_history({'b': [2, 2, 2, 2, 2], 'a': [12, 0, 0, 1, 3]})
    assert {k: v['winner'] for k, v in ranked.items()} == {
        'K2-M': 'a', 'K2-R': 'b', 'K4-M': 'a', 'K4-R': 'a', 'K5-M': 'b', 'K5-R': 'b'}
    assert ranked['K2-R']['scores']['a'] == 2.5
    with pytest.raises(ValueError):
        rank_history({'z': [np.nan] * 5})


def test_one_prediction_and_zero_error_do_not_invent_new_weights():
    y = np.arange(96.).reshape(2, 48)
    fit = fit_ensemble({'x': y}, y)
    assert all(w == {'x': 1.} for w in fit['policies'].values())
    fit = fit_ensemble({'a': y, 'b': y}, y)
    assert fit['policies']['W-0'] == {'a': .5, 'b': .5}
    assert fit['policies']['W-S'] == {'a': 1.}
    assert fit['groups'] == {'a': ['a', 'b']}


def test_simplex_reduces_error_and_does_not_depend_on_column_order():
    y = np.arange(96.).reshape(2, 48)
    a, b = y + 3, y - 1
    first = fit_ensemble({'a': a, 'b': b}, y)
    assert first == fit_ensemble({'b': b, 'a': a}, y)
    assert first['policies']['W-0']['a'] == pytest.approx(.25, abs=1e-6)


def test_complete_linkage_and_mass_conservation():
    y = np.arange(96.).reshape(2, 48)
    branches = {'a': y + 10, 'b': y + 10.5, 'c': y + 11}
    for keys in permutations(branches):
        fit = fit_ensemble({k: branches[k] for k in keys}, y)
        assert fit['groups'] == {'a': ['a', 'b'], 'c': ['c']}
        assert fit['policies']['U-D'] == {'a': .5, 'c': .5}
        assert fit['policies']['U-S'] == {'a': 2 / 3, 'c': 1 / 3}
        for weights in fit['policies'].values():
            if weights is not None:
                assert sum(weights.values()) == pytest.approx(1)


def test_both_criteria_on_each_window():
    y = np.arange(96.).reshape(2, 48)
    for truth, a, b in [(y, y, y + .001), (y, y + 10, y + 10 + np.array([[.1], [1.]])),
                        (y * 0, y * 0 + 1, y * 0 + 1.05)]:
        fit = fit_ensemble({'a': a, 'b': b}, truth)
        assert not fit['pairs'][0]['eligible']
    with pytest.raises(ValueError):
        fit_ensemble({'a': y[:, :-1]}, y)


def test_arms_are_frozen_by_uid_and_require_the_exact_branches():
    y = np.zeros((2, 48))
    fit = fit_ensemble({'left': y + 2, 'right': y + 2}, y)
    arms = freeze_arms(dict.fromkeys(RANK_RULES, 'a'), {'a': fit}, 'b', ['late'])
    assert tuple(arms) == ARM_IDS and len(arms) == 37
    weights = arms['K5-R-W-S']['weights']
    assert combine(weights, {'right': y[0], 'left': y[0] + 2}).tolist() == [2] * 48
    with pytest.raises(ValueError):
        combine(weights, {'right': y[0]})
    with pytest.raises(ValueError):
        combine({'left': .7}, {'left': y[0]})
