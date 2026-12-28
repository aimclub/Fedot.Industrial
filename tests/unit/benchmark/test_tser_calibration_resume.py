"""The previous TRAIN grid, not a list of positions, defines the remaining work."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from benchmark.industrial.experiments.paper_series import calibration, campaign, supervised
from benchmark.industrial.experiments.paper_series.budget import series_budget, tser_budget
from benchmark.industrial.experiments.paper_series.locks import save
from benchmark.industrial.experiments.supervised_pilot import execution, staged
from benchmark.industrial.experiments.supervised_pilot.training import TrainingHyperparameters
from fedot_ind.core.optimizer.evaluation.contracts import ExecutionResult, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_stages import StageAttempt


def fixture_grid():
    fit = SimpleNamespace(rows=np.array([0, 1]))
    score = SimpleNamespace(rows=np.array([2, 3]), target=np.array([1., 3.]))
    fold = SimpleNamespace(score=score, fit=fit, epoch_validation=(1,))
    jobs = {k: SimpleNamespace(device='cuda:0', folds=[fold], recipes={'cnn': TrainingHyperparameters(lr, 8)})
            for k, lr in [('old', .001), ('new', .003)]}
    trace = dict(device='cuda:0', fit_profile='ordered', route='refit', optimizer_steps=4,
                 fit_rows=[0, 1], epoch_validation=[1], selected_epoch=1, searched_epochs=2)
    scored = dict(keys=[2, 3], predictions=[2., 2.], rmse=1., training=[trace])
    old = dict(candidate_id='old', status='succeeded', error=None, value=dict(folds=[scored], loss=1.))
    retry = dict(candidate_id='new', status='timed_out', value=None,
                 error=dict(message='Total evaluation deadline reached'))
    previous = dict(development_sha256='train', aliases=['a'], results=[old, retry],
                    stages=[dict(candidate_id=k) for k in jobs], attempts=[])
    spec = dict(seed=42, fit_profile='ordered', reuse=['old'], retry=['new'])
    return jobs, previous, spec


@pytest.mark.parametrize('budget,limit', [(series_budget(), 720), (tser_budget(calibration=True), None)])
def test_recover_only_missing_and_keep_clock_and_prior_winner(tmp_path, monkeypatch, budget, limit):
    jobs, previous, spec = fixture_grid()
    spec['sha256'] = save(tmp_path / 'prior-calibration.json', previous)
    monkeypatch.setattr(execution, 'calibration_jobs', lambda *args, **kwargs: (jobs, ['a']))

    def submit(plan, payloads, **kwargs):
        assert plan.total_timeout_seconds is None and plan.candidate_timeout_seconds == limit
        assert plan.exclude_accelerator_queue
        assert [task.candidate_id for task in plan.tasks] == ['new']
        kwargs['on_stage'](StageAttempt('new', 'neural', 1, 'w', ExecutionStatus.SUCCEEDED, 900., 2., 8192))
        return [ExecutionResult('new', ExecutionStatus.SUCCEEDED, 902., value=dict(loss=2.))]

    monkeypatch.setattr(staged, 'execute_pilot_stages', submit)
    decision = calibration.calibrate_tser(SimpleNamespace(max_workers=1), None, tmp_path, budget, 42,
                                          'train', accelerator=SimpleNamespace(fit_profile='ordered'), prior=spec)
    assert decision['recipes']['cnn']['learning_rate'] == .001
    receipt = execution.read_record(tmp_path / 'calibration.json')
    assert receipt['results'][0] == previous['results'][0]
    assert [s['candidate_id'] for s in receipt['stages']] == ['old', 'new']
    timing = json.loads((tmp_path / 'calibration-timing.jsonl').read_text())
    assert timing['queue_seconds'] == 900. and timing['execution_seconds'] == 2.


@pytest.mark.parametrize('bad', ['order', 'train', 'grid', 'seed', 'retry', 'device', 'prediction', 'epoch', 'loss'])
def test_incompatible_grid_is_rejected_before_submission(bad):
    jobs, previous, spec = fixture_grid()
    row = previous['results'][0]['value']
    fold = row['folds'][0]
    if bad == 'order':
        previous['results'].reverse()
    elif bad == 'train':
        previous['development_sha256'] = 'another'
    elif bad == 'grid':
        previous['aliases'] = []
    elif bad == 'seed':
        spec['seed'] = 123
    elif bad == 'retry':
        spec['retry'].append('old')
    elif bad == 'device':
        fold['training'][0]['device'] = 'cpu'
    elif bad == 'prediction':
        fold['predictions'][0] += 1.
    elif bad == 'epoch':
        fold['training'][0]['epoch_validation'] = [0]
    else:
        row['loss'] = 0.
    with pytest.raises(ValueError):
        calibration.verified_successes(previous, spec, jobs, ['a'], 'train', 42, 'ordered')


def test_neither_tser_process_has_a_deadline(tmp_path, monkeypatch):
    run = Mock()
    monkeypatch.setattr(campaign.subprocess, 'run', run)
    monkeypatch.setattr(supervised, 'prepare_tser', lambda *a: {'split': 'one'})
    monkeypatch.setattr(supervised, 'freeze_tser', lambda *a: None)
    plan = dict(tser={'test': {}}, splits={'test': 'one'}, chronology={},
                profile=dict(tser_calibration=dict(process_seconds=None), tser_search=dict(process_seconds=None)))
    campaign.tser_search(tmp_path, 'pin', 'test', tmp_path, plan)
    assert [(c.args[0][-4], c.kwargs['timeout']) for c in run.call_args_list] == [
        ('calibrate', None), ('search', None)]
