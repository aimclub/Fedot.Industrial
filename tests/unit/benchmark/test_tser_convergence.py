from dataclasses import asdict
from io import StringIO
import json
from types import SimpleNamespace

import numpy as np
import pytest

from benchmark.industrial.experiments.paper_series import tser_convergence as experiment
from benchmark.industrial.experiments.paper_series.tser_convergence_worker import EpochLog
from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.protocols import paper_tser


def entries(family):
    return {t.key: dict(trial=asdict(t), rmse=1.)
            for grid in experiment.GRIDS for t in experiment.cases(family, grid)}


@pytest.mark.parametrize('family', experiment.ORDER)
def test_complete_inner_grid_and_independent_choices(family):
    rows = entries(family)
    assert len(rows) == 36
    assert {row['trial']['split'] for row in rows.values()} == {'inner0', 'inner1', 'inner2'}
    for row in rows.values():
        trial = row['trial']
        if trial['batch_size'] == 64:
            row['rmse'] = 0. if trial['split'] == 'inner0' else 2.
        if trial['batch_size'] == 32 and trial['learning_rate'] == .003:
            row['rmse'] = .8
    decision = experiment.select(family, rows)
    assert decision['small']['batch_size'] == 32
    assert decision['small']['learning_rate'] == .003
    assert decision['large']['batch_size'] == 128
    assert decision['large']['learning_rate'] == .001


@pytest.mark.parametrize('mistake', ['missing', 'mixed', 'invalid', 'holdout'])
def test_unfit_grid_cannot_produce_a_decision(mistake):
    family = 'tser_resnet'
    rows = entries(family)
    key = next(iter(rows))
    if mistake == 'missing':
        rows.pop(key)
    elif mistake == 'mixed':
        rows[key]['trial']['family'] = 'tser_inception'
    elif mistake == 'holdout':
        rows[key]['trial']['split'] = 'assessment'
    else:
        rows[key]['rmse'] = float('nan')
    with pytest.raises(ValueError):
        experiment.select(family, rows)


def test_train_holdout_disjoint_and_release_checked(monkeypatch, tmp_path):
    panel = Panel(experiment.DATASET, np.arange(6), np.zeros((6, 3, 24)), np.arange(6.))
    dev = panel.take([0, 1, 3, 5])
    meta = dict(final_epoch_fit=[0, 1, 3], final_epoch_validation=[5])
    roles = dict(epoch_fit=dev.rows.tolist(), epoch_validation=[2, 4])
    monkeypatch.setattr(experiment, 'read', lambda *_: {'tser': {experiment.DATASET: dict(receipt={}, sha256='')}})
    monkeypatch.setattr(paper_tser, 'load_train', lambda *_: panel)
    fold = experiment._assessment(tmp_path, tmp_path, dev, meta, roles)
    assert fold.score.rows.tolist() == [2, 4]
    assert set(fold.fit.rows) == set(fold.epoch_fit) | set(fold.epoch_validation)
    with pytest.raises(ValueError):
        experiment._assessment(tmp_path, tmp_path, dev, meta, dict(roles, epoch_validation=[0, 2]))
    panel.target[0] += 1
    with pytest.raises(ValueError):
        experiment._assessment(tmp_path, tmp_path, dev, meta, roles)


def test_curve_records_rmse_without_changing_training_progress():
    progress = SimpleNamespace(losses=[SimpleNamespace(train=9., validation=4.)], best_epoch=3, completed_epochs=4)
    session = SimpleNamespace(run=lambda *, until_epoch: progress)
    optimizer = SimpleNamespace(param_groups=[dict(lr=.003)])
    stream = StringIO()
    assert EpochLog(session, optimizer, 'selection', stream).run(until_epoch=4) is progress
    entry = json.loads(stream.getvalue())
    assert (entry['epoch'], entry['best'], entry['train_rmse'], entry['validation_rmse']) == (4, 3, 3., 2.)


def test_failed_stage_stops_comparison():
    with pytest.raises(RuntimeError, match='Failed stage'):
        experiment._check_stage(SimpleNamespace(status='timed_out'))


def test_missing_gpu_sample_never_means_admission(monkeypatch, tmp_path):
    from benchmark.industrial.experiments.server_admission import resources

    def observe(_):
        sample = next(samples)
        if sample is None:
            raise experiment.TimeoutExpired('nvidia-smi', 5)
        return resources.Capacity(sample, 110., 78., 72)

    samples = iter((None, 32000, 34000))
    waits = []
    monkeypatch.setattr(experiment, 'sleep', waits.append)
    monkeypatch.setattr(resources, 'observe', observe)
    assert experiment.wait_capacity(tmp_path)['free_mib'] == 34000
    assert waits == [60, 60]
