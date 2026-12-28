from dataclasses import asdict
import json

import numpy as np
import pytest

from benchmark.industrial.experiments.paper_series import forecast
from benchmark.industrial.protocols.paper_forecast_recipes import ARCHITECTURES, Plan, Recipe
from benchmark.industrial.protocols.paper_m4_series import check_search_graph


def inputs():
    plan = Plan('Q1', 'a' * 64, 'b' * 64, 100, 8, 4, 24, 42, 'cuda:0', (76, 84), (92,), 900)
    recipes = {name: dict(learning_rate=.001, batch_size=32) for name in ARCHITECTURES}
    rows = [dict(family=name, recipe=asdict(Recipe(1000, 32)), origin=t, forecast=[3.] * 8)
            for name in recipes for t in plan.screening]
    return plan, dict(recipe=recipes, screening=rows)


def test_paper_search_never_uses_assessment_or_havok(tmp_path):
    plan, report = inputs()
    x = np.random.default_rng(42).standard_normal(100)
    results = []
    for mode in ('original', 'changed'):
        output = tmp_path / mode
        output.mkdir()
        results.append(forecast.evolve(x, plan, report, output))
        x[92:] = 1e6
        keys = set()
        for i in range(9):
            row = json.loads((output / f'generation-{i:02d}.json').read_text())
            assert len(row['candidates']) == (8 if i else 10)
            assert set(row['carried']) <= keys
            for candidate in row['candidates']:
                check_search_graph(candidate['graph'])
                assert candidate['uid'] not in keys
                assert set(candidate['parents']) <= keys
                assert [f['origin'] for f in candidate['folds']] == [76, 84]
                if i in (4, 8):
                    assert candidate['operator'] == 'refine'
                keys.add(candidate['uid'])
        assert len(keys) == 74 and (output / 'opt_history.json').is_file()
    assert results[0] == results[1]


def test_missing_neural_prediction_not_refit_or_replaced(tmp_path):
    plan, report = inputs()
    report['screening'].pop()
    with pytest.raises(ValueError, match='Incomplete selected'):
        forecast.evolve(np.ones(100), plan, report, tmp_path)


def test_forecast_does_not_consume_the_label():
    x = np.arange(100, dtype=float)
    plan, _ = inputs()
    branches = (forecast.Branch('ridge', ('center', 'raw')), forecast.Branch('seasonal'))
    before = forecast.evaluate(branches, {}, x, plan, 76)
    x[76:] = np.nan
    np.testing.assert_array_equal(before, forecast.evaluate(branches, {}, x, plan, 76))
