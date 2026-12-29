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
                                 {'pilot': False, 'generations': 15}, {'native_threads': 2}, {'protocol': 'time'}])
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

    def fail(config, destination, *, study):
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
