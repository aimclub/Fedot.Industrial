"""Coverage and training boundaries without running an optimizer or a dataset loader."""
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from benchmark.industrial.experiments.evolution_parallelism import quantile_profile as profile
from benchmark.industrial.experiments.evolution_parallelism.data import SearchData
from fedot_ind.core.operation.transformation.torch_backend.statistical import cpu_windows


def pilot():
    return profile.SearchConfig('regression', 'sequential', workers=1, seed=7, generations=1,
                                budget_seconds=profile.load_training_protocol()['pilot_seconds'], pilot=True)


@pytest.mark.parametrize('bad', [{'backend': 'dask'}, {'backend': 'process'}, {'workers': 2},
                                 {'pilot': False, 'generations': 15}, {'native_threads': 2}, {'protocol': 'time'},
                                 {'generations': 2}, {'task': 'ts_forecasting'}])
def test_rejects_an_unmatched_comparison(tmp_path, bad):
    with pytest.raises(ValueError, match='sequential'):
        profile.run_trial(replace(pilot(), **bad), tmp_path / 'unused', accelerated=True)
    assert not (tmp_path / 'unused').exists()


@pytest.mark.parametrize('accelerated', [False, True])
def test_interrupted_search_preserves_zero_hits_and_closes_scope(monkeypatch, tmp_path, accelerated):
    import torch
    root = tmp_path / 'profile'
    monkeypatch.setattr(torch, 'get_num_threads', lambda: 1)
    monkeypatch.setattr(torch, 'get_num_interop_threads', lambda: 1)

    def fail(config, destination, *, study, before_refit):
        before_refit(1, config.generations)
        assert study.accelerated == accelerated
        assert (cpu_windows.active_counts() is not None) == accelerated
        raise RuntimeError('interrupted')

    monkeypatch.setattr(profile, 'run_search', fail)
    with pytest.raises(RuntimeError, match='interrupted'):
        profile.run_trial(pilot(), root, accelerated=accelerated)
    totals = json.loads((root / 'quantile_totals.json').read_text('utf8'))
    assert totals['status'] == 'interrupted'
    if accelerated:
        assert totals['counts']['fast_cascades'] == totals['counts']['fast_windows'] == 0
    else:
        assert totals['counts'] is None
    assert cpu_windows.active_counts() is None
    with pytest.raises(FileExistsError):
        profile.run_trial(pilot(), root, accelerated=accelerated)


def test_train_holdout_is_absent_during_search_and_bound_to_selection(monkeypatch, tmp_path):
    study = profile.QuantileTrainingStudy('fixed', 'regression', pilot=True, accelerated=True)
    source = dict(official_test_used=False, outer_used_for_search=False,
                  outer_role='control_holdout_inside_official_train', train_sha256='input')
    full = SearchData((), object(), object(), source)
    monkeypatch.setattr(profile.StagedTrainingStudy, 'load_data', lambda self: full)
    data = study.load_data()
    assert data.test is None
    with pytest.raises(ValueError, match='fixed'):
        study.evaluate_selected(None, data, tmp_path)
    (tmp_path / 'selected_graph.json').write_text('{}')
    from fedot_ind.core.optimizer.evaluation import preparation
    monkeypatch.setattr(preparation, 'pipeline_configuration', lambda winner, task: {'graph': 'winner'})
    with pytest.raises(ValueError, match='saved winner'):
        study.evaluate_selected(None, data, tmp_path)
    (tmp_path / 'selected_graph.json').write_text('{"graph":"winner"}')
    monkeypatch.setattr(profile.MutationStudy, 'evaluate_selected', lambda self, winner, data, root: data.test)
    with cpu_windows.quantile_cpu() as counts:
        counts.declined['parent'] += 2
        assert study.evaluate_selected(None, data, tmp_path) is full.test
        counts.declined['parent'] += 1
        snapshot = json.loads((tmp_path / 'quantile_search_counts.json').read_text('utf8'))
        assert snapshot['declined'] == {'parent': 2}
    with pytest.raises(ValueError, match='changed'):
        study.evaluate_selected(None, replace(data, source={}), tmp_path)


def test_regression_uses_the_graph_adapter_only_on_request():
    from fedot.core.pipelines.adapters import PipelineAdapter
    from fedot_ind.integration.fedot.quantile_adapter import QuantilePipelineAdapter
    stock = profile.QuantileTrainingStudy('fixed', 'regression', pilot=True)
    params = SimpleNamespace(adapter=PipelineAdapter())
    assert type(stock.configure_environment(params).adapter) is PipelineAdapter
    current = replace(stock, accelerated=True).configure_environment(params)
    assert type(current.adapter) is QuantilePipelineAdapter


def test_guard_sets_search_and_process_deadlines(monkeypatch):
    def guarded(command, **kwargs):
        assert command[-5:] == ['regression', 'stock', 'folder with spaces', '--seed', '18']
        assert kwargs == dict(native_threads=1, timeout_seconds=1200, search_seconds=150)
        assert '_worker' in command[2]
        return 3

    monkeypatch.setattr(profile.sys, 'argv', ['trial', 'regression', 'stock', 'folder with spaces', '--seed', '18'])
    monkeypatch.setattr(profile, 'run_guarded', guarded)
    assert profile.main() == 3


def test_incomplete_generation_keeps_holdout_closed(monkeypatch, tmp_path):
    import torch

    def stop(config, destination, *, study, before_refit):
        before_refit(0, config.generations)
        pytest.fail('A partial search must not reach refit')

    monkeypatch.setattr(torch, 'get_num_threads', lambda: 1)
    monkeypatch.setattr(torch, 'get_num_interop_threads', lambda: 1)
    monkeypatch.setattr(profile, 'run_search', stop)
    root = tmp_path / 'short'
    with pytest.raises(profile.IncompleteSearch):
        profile.run_trial(pilot(), root, accelerated=True)
    assert json.loads((root / 'quantile_totals.json').read_text('utf8'))['status'] == 'incomplete'
    assert cpu_windows.active_counts() is None


def test_rejects_forecasting_before_loading_any_values(monkeypatch):
    study = profile.QuantileTrainingStudy('fixed', 'ts_forecasting', pilot=True)
    monkeypatch.setattr(profile.StagedTrainingStudy, 'load_data', lambda self: pytest.fail('loader called'))
    with pytest.raises(ValueError, match='separate TRAIN'):
        study.load_data()


def test_native_cascade_through_the_regression_profile():
    """Positive control for admission, independent of the graph distribution of a search."""
    import numpy as np
    import torch

    from fedot.core.data.tensor_data import TensorData
    from fedot.core.pipelines.adapters import PipelineAdapter
    from fedot.core.pipelines.pipeline_builder import PipelineBuilder
    from fedot.core.repository.dataset_types import DataTypesEnum
    from fedot.core.repository.tasks import Task, TaskTypesEnum
    from fedot_ind.core.operation.transformation.torch_backend.statistical.cascade_statistics import backend
    from fedot_ind.integration.fedot.extensions import industrial_extension_scope

    if backend() is None:
        pytest.skip('Requires the optional x64 backend and single-threaded CPU profile')
    q = 'quantile_extractor_torch'
    params = dict(task_type='regression', window_size=10, stride=1,
                  add_global_features=True, use_sliding_window=True, use_cache=False)
    features = torch.randn(5, 24, 144, generator=torch.Generator().manual_seed(307))
    study = profile.QuantileTrainingStudy('fixed', 'regression', pilot=True)

    def evaluate(current):
        data = TensorData(features=features.clone(), target=torch.arange(5, dtype=torch.float32),
                          idx=np.arange(5), task=Task(TaskTypesEnum.regression), data_type=DataTypesEnum.multi_ts)
        graph = PipelineBuilder().add_node(q, params=params).add_node(q, params=params).build()
        adapter = current.configure_environment(SimpleNamespace(adapter=PipelineAdapter())).adapter
        return adapter.restore(adapter.adapt(graph)).root_node.fit(data).features

    with industrial_extension_scope():
        reference = evaluate(study)
        with cpu_windows.quantile_cpu() as counts:
            actual = evaluate(replace(study, accelerated=True))
    assert counts.fast_cascades == counts.cascade_calls == 1
    assert actual.shape == reference.shape == (5, 232921)
    assert torch.equal(actual.view(torch.int32), reference.view(torch.int32))
