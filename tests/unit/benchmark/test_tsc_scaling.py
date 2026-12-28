from contextlib import nullcontext
from dataclasses import asdict
from unittest.mock import Mock

import numpy as np
import pytest

from benchmark.industrial.experiments.paper_series import campaign, supervised
from benchmark.industrial.experiments.paper_series.gpu_profile import TscExecution
from benchmark.industrial.experiments.supervised_pilot import tsc_v3_search as search
from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.tsc_space_v3 import TscGraph, feature_component


@pytest.mark.parametrize('size,batch', [(1, 16), (1023, 16), (1024, 32), (2048, 64),
                                        (4095, 64), (4096, 128), (8192, 256), (99999, 256)])
def test_smallest_inner_fit_controls_batch(size, batch):
    for fold in [dict(epoch_fit=range(size)), dict(fit=range(size + 20), epoch_validation=range(20))]:
        folds = [dict(epoch_fit=range(100000)), fold]
        assert {r.batch_size for r in search.tsc_recipes(folds, True).values()} == {batch}
        assert {r.batch_size for r in search.tsc_recipes(folds).values()} == {16}


@pytest.mark.parametrize('slots', [1, 2, 3])
def test_paper_profile_reaches_dask_and_all_heads(tmp_path, monkeypatch, slots):
    profile = TscExecution(slots, True)
    panel = Panel('Synthetic', np.arange(2400), np.ones((2400, 1, 32)), np.tile(['a', 'b'], 1200))
    inner = [dict(fit=list(range(2300)), epoch_validation=list(range(2200, 2300)),
                  score=list(range(2300, 2400)))]
    meta = dict(classes=['a', 'b'], train_sha256='train', inner=inner)
    graph = TscGraph.of((feature_component('recurrence_rqa', 'logreg'),))
    monkeypatch.setattr(search, 'read_development', lambda *_: (panel, meta))
    monkeypatch.setattr(search, 'runtime_revision', lambda: 'runtime')
    monkeypatch.setattr(search, 'DaskEvaluationSession', lambda *a, **k: nullcontext('workers'))
    monkeypatch.setattr(search, 'run_search', lambda *a, binding, batch, **k: (binding, batch((graph,), None)))
    worker = Mock()
    monkeypatch.setattr(search, 'execute_pilot_stages', worker)
    entry = dict(dataset='Synthetic', method='evolution', development='pin')
    binding, _ = supervised.tsc_search(tmp_path, entry, tmp_path, 42, profile=profile)
    plan, jobs = worker.call_args.args
    accelerator = worker.call_args.kwargs['accelerator']
    assert plan.max_workers == 3
    assert accelerator.budget.admits(accelerator.stage_mib, [accelerator.stage_mib] * (slots - 1))
    assert not accelerator.budget.admits(accelerator.stage_mib, [accelerator.stage_mib] * slots)
    assert binding['accelerator'] == asdict(profile.admission())
    assert binding['batch_policy'] == search.ADAPTIVE_BATCH_POLICY
    assert len(jobs[0][1].recipes) == 3
    assert all(asdict(v) == binding['recipes'][k] == dict(batch_size=64, learning_rate=.001)
               for k, v in jobs[0][1].recipes.items())


def test_legacy_and_conflicting_admission():
    plan = dict(profile=dict(tsc=asdict(supervised.ADMISSION)))
    assert campaign.tsc_profile(plan) == TscExecution(1, False)
    plan['profile']['tsc_execution'] = asdict(TscExecution(2, True))
    with pytest.raises(ValueError, match='reservation'):
        campaign.tsc_profile(plan)


@pytest.mark.parametrize('corrupt', ['recipes', 'accelerator', 'batch_policy'])
def test_frozen_recipe_must_follow_pinned_train(tmp_path, monkeypatch, corrupt):
    dev = tmp_path / 'Synthetic' / 'development'
    dev.mkdir(parents=True)
    inner = [dict(epoch_fit=list(range(2048)))]
    pin = campaign.save(dev / 'receipt.json', dict(inner=inner))
    entry = dict(dataset='Synthetic', method='evolution', development=pin)
    profile = TscExecution(2, True)
    row = dict(accelerator=asdict(profile.admission()), fit_profile=supervised.ORDERED_WINDOWS,
               generations=supervised.EVOLUTION_GENERATIONS, worker_memory=supervised.WORKER_MEMORY,
               batch_policy=search.ADAPTIVE_BATCH_POLICY,
               recipes={k: asdict(v) for k, v in search.tsc_recipes(inner, True).items()})
    row[corrupt] = None
    monkeypatch.setattr(supervised.execution, 'read_record', lambda *_: row)
    monkeypatch.setattr(supervised.official, 'freeze_plan', lambda seal, read, rev: read(None, 42))
    with pytest.raises(ValueError, match='profile'):
        supervised.freeze_tsc(dict(datasets=[entry]), 'Synthetic', tmp_path, 'run', profile=profile, directory=tmp_path)
