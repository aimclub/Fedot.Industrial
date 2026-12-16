from types import SimpleNamespace

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import runtime
from benchmark.industrial.experiments.supervised_pilot.dag import DagNode
from benchmark.industrial.experiments.supervised_pilot.dag_runtime import _head
from benchmark.industrial.experiments.supervised_pilot.head_params import head_params
from benchmark.industrial.experiments.supervised_pilot.space import Branch


@pytest.fixture
def branch_params(monkeypatch):
    from fedot.core.pipelines.pipeline_builder import PipelineBuilder

    captured = {}

    def record_node(_builder, operation, params):
        captured[operation] = params

    monkeypatch.setattr(PipelineBuilder, 'add_node', record_node)
    monkeypatch.setattr(runtime, 'build_pilot_pipeline', lambda builder, regression: captured)
    fold = SimpleNamespace(fit=SimpleNamespace(features=np.empty((2, 1, 8))))

    def build(operation, index, seed, settings):
        branch = Branch(('recurrence_rqa', operation), index)
        codec = None if branch.regression else object()
        return runtime._branch_pipeline(branch, fold, codec, {}, seed, 'cpu', node_settings={1: settings})[operation]

    return build


@pytest.mark.parametrize('operation, model, name, grid', [
    ('logreg', 'LogisticRegression', 'C', (1., .1, 10., 100.)),
    ('pilot_ridge', 'Ridge', 'alpha', (1., .1, 10., 100.)),
    ('pilot_rf', 'RandomForestClassifier', 'n_estimators', (100, 32, 64, 128)),
    ('pilot_regression_forest', 'RandomForestRegressor', 'n_estimators', (100, 32, 64, 128)),
])
@pytest.mark.parametrize('index', range(4))
def test_effective_head_settings(branch_params, operation, model, name, grid, index):
    node = DagNode('head', operation, ('features',), index)
    overrides = {'C': (*grid, .25), 'alpha': (999,), 'n_estimators': (*grid, 16)}
    for settings in [{}, *({name: value} for value in overrides[name])]:
        seed = 0 if not settings else 123
        expected = {name: grid[index] if name == 'alpha' else settings.get(name, grid[index])}
        if name == 'n_estimators':
            expected['random_state'] = seed
        assert branch_params(operation, index, seed, settings) == expected
        estimator = _head(node, seed, settings)
        assert type(estimator).__name__ == model
        assert {k: estimator.get_params()[k] for k in expected} == expected
        if name == 'n_estimators':
            assert estimator.n_jobs == 1
        elif name == 'C':
            assert estimator.max_iter == 1000


def test_direct_seed_override_is_branch_only(branch_params):
    settings = {'random_state': 7}
    assert branch_params('pilot_rf', 0, 42, settings)['random_state'] == 7
    assert _head(DagNode('head', 'pilot_rf', ('features',)), 42, settings).random_state == 42


def test_non_head_operation_is_not_interpreted_as_a_forest():
    with pytest.raises(ValueError, match='Unsupported classical head'):
        head_params('feature_scale', 0, 42)


@pytest.mark.parametrize('operation', ['pilot_rf', 'pilot_regression_forest'])
def test_missing_seed_preserves_evaluation_task_default(branch_params, operation):
    node = DagNode('head', operation, ('features',))
    assert branch_params(operation, 0, None, {})['random_state'] is None
    assert _head(node, None).random_state is None


@pytest.mark.parametrize('index', [-1, 4, True, 1., '1'])
def test_invalid_index_cannot_select_a_default(index):
    with pytest.raises(ValueError):
        Branch(('recurrence_rqa', 'logreg'), index)
    with pytest.raises(ValueError):
        DagNode('head', 'logreg', ('features',), index)
    with pytest.raises(ValueError):
        head_params('logreg', index, 42, {'C': 1.})


@pytest.mark.parametrize('operation, settings, seed', [
    ('logreg', {'C': value}, 42) for value in (True, '1', 0, -1, np.nan, np.inf)
] + [
    ('pilot_rf', {'n_estimators': value}, 42) for value in (True, '1', 0, -1, 1.)
] + [
    ('pilot_regression_forest', {}, seed) for seed in (True, -1, 2**32, 1.)
])
def test_invalid_numeric_settings(branch_params, operation, settings, seed):
    with pytest.raises(ValueError):
        branch_params(operation, 0, seed, settings)
    with pytest.raises(ValueError):
        _head(DagNode('head', operation, ('features',)), seed, settings)
