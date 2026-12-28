"""Operator interruptions never impersonate a deadline or authorize scoring."""
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from benchmark.industrial.experiments.paper_series import calibration, campaign, supervised, tsc_recovery
from benchmark.industrial.experiments.paper_series.budget import tser_budget
from benchmark.industrial.experiments.paper_series.gpu_profile import TscExecution
from benchmark.industrial.experiments.paper_series.locks import save
from benchmark.industrial.experiments.paper_series.operator_stop import checkpoint_inventory
from benchmark.industrial.experiments.paper_series.tser_scaling import TserExecution
from benchmark.industrial.experiments.supervised_pilot import execution, tsc_v3_search as search
from benchmark.industrial.experiments.supervised_pilot.search_journal import SearchJournal
from benchmark.industrial.experiments.supervised_pilot.training import TrainingHyperparameters
from fedot_ind.core.optimizer.evaluation.contracts import ExecutionResult, ExecutionStatus


def grid():
    fold = SimpleNamespace(fit=SimpleNamespace(dataset='Example', rows=np.array([0, 1])),
                           score=SimpleNamespace(rows=np.array([2, 3]), target=np.array([1., 3.])),
                           epoch_validation=(1,))
    return {key: SimpleNamespace(device='cuda:0', folds=[fold], recipes={'cnn': TrainingHyperparameters(lr, 8)})
            for key, lr in [('a', .001), ('b', .003)]}


def success(key):
    trace = dict(device='cuda:0', fit_profile=supervised.ORDERED_WINDOWS, route='refit',
                 optimizer_steps=4, selected_epoch=1, searched_epochs=2, fit_rows=(0, 1), epoch_validation=(1,))
    fold = dict(keys=[2, 3], predictions=[2., 2.], rmse=1., training=[trace])
    return ExecutionResult(key, ExecutionStatus.SUCCEEDED, 3., dict(folds=[fold], loss=1.))


def test_interrupted_calibration_only_submits_pending_even_after_second_stop(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(execution, 'calibration_jobs', lambda *a, **k: (grid(), ['alias']))

    def submit(plan, payloads, **options):
        seen.append([t.candidate_id for t in plan.tasks])
        key = seen[-1][0]
        options['on_success'](success(key))
        raise KeyboardInterrupt

    monkeypatch.setattr(supervised.staged, 'execute_pilot_stages', submit)

    def call(runtime='a' * 64, role='roles', development='train', profile=TserExecution()):
        return calibration.calibrate_tser(SimpleNamespace(max_workers=2), None, tmp_path,
                                          tser_budget(calibration=True), 42, development, runtime=runtime,
                                          role_pin=role, accelerator=profile.accelerator(), profile=profile)

    with pytest.raises(KeyboardInterrupt):
        call()
    assert not (tmp_path / 'recipes.json').exists()
    for change in (dict(runtime='b' * 64), dict(role='other'), dict(development='other'),
                   dict(profile=TserExecution(2))):
        with pytest.raises(ValueError, match='incompatible'):
            call(**change)
    with pytest.raises(KeyboardInterrupt):
        call()
    assert call()['recipes']['cnn']['learning_rate'] == .001
    assert seen == [['a', 'b'], ['b']]
    assert execution.read_record(tmp_path / 'calibration.json')['resumed'] == ['a', 'b']


def origin():
    return dict(runtime='b' * 64, seed=42, plan_sha256='a' * 64)


def stop():
    return dict(**origin(), dataset='Example', official_test_used=False, status='interrupted_by_operator')


@pytest.mark.parametrize('bad', [None, 'roles', 'runtime', 'grid', 'outstanding', 'duplicate', 'fold',
                                 'profile', 'status', 'sha', 'official'])
def test_manual_snapshot_requires_separate_proof(tmp_path, bad):
    (tmp_path / 'prior').mkdir()
    first = asdict(success('a'))
    record = dict(**stop(), schema='operator-stop.v1', roles_sha256='roles', development_sha256='train',
                  fit_profile=supervised.ORDERED_WINDOWS, order=['a', 'b'], reuse=['a'], outstanding=['b'],
                  aliases=[], results=[first], stages=[])
    if bad == 'duplicate':
        record['results'].append(first)
    elif bad == 'fold':
        first['value']['folds'][0]['predictions'][0] = 9.
    elif bad == 'status':
        first['status'] = 'timed_out'
    elif bad == 'official':
        record['official_test_used'] = True
    elif bad:
        record.update({'roles': dict(roles_sha256='other'), 'runtime': dict(runtime='c' * 64),
                       'grid': dict(order=['b', 'a']), 'outstanding': dict(outstanding=[]),
                       'profile': dict(tser_execution=dict(slots=3)), 'sha': {}}[bad])
    pin = save(tmp_path / 'prior' / 'stop.json', record)
    source = dict(**origin(), sha256=pin if bad != 'sha' else '0' * 64)
    args = (tmp_path, source, grid(), [], 'train', 42, TserExecution(), 'roles')
    if bad:
        with pytest.raises(ValueError):
            calibration.operator_successes(*args)
    else:
        kept, _ = calibration.operator_successes(*args)
        assert list(kept) == ['a']


@pytest.mark.parametrize('bad', [None, 'batch', 'order', 'probabilities', 'inventory', 'gap'])
def test_tsc_replays_a_pinned_partial_generation_into_a_different_journal(tmp_path, bad):
    space = search.TscSpace(1, 46)
    profile = search.search_profile(space, 42, dict(dataset='Example', classes=('a', 'b'), batch=16), 30)
    folder = tmp_path / 'prior'
    journal = SearchJournal(folder / 'checkpoint', origin()['runtime'])
    graphs = tuple(p.graph for p in search._proposals(space, 0, 42, (), {}, set()))
    keys = [g.key for g in graphs]
    probs = [[0., 1.], [0., 1.]] if bad == 'probabilities' else [[1., 0.], [0., 1.]]
    saved = dict(probabilities=probs, balanced_accuracy=1., labels=['a', 'b'], keys=[0, 1])
    with journal.session(profile):
        packet = journal.generation(0, graphs[::-1] if bad == 'order' else graphs)
        packet.record(ExecutionResult(keys[0], ExecutionStatus.SUCCEEDED, 2., dict(folds=[saved], loss=0.)))
    pins, checksum = checkpoint_inventory(journal.directory)
    record = dict(**stop(), verified=[dict(index=0, candidates=10, saved=1)],
                  generation_0_missing=[] if bad == 'gap' else keys[1:], binding_sha256=pins['search-binding.json'],
                  reuse=1, remaining_within_seed=249)
    source = dict(**origin(), sha256=save(folder / 'stop.json', record),
                  checkpoint_sha256=checksum if bad != 'inventory' else '0' * 64)
    if bad == 'batch':
        profile['batch'] = 64
    folds = [SimpleNamespace(score=SimpleNamespace(rows=np.arange(2), target=np.array(['a', 'b'])))]
    prefix = tsc_recovery.TscPrefix(folder, source)
    dest = SearchJournal(tmp_path / 'restored', 'c' * 64)
    if bad:
        with pytest.raises(ValueError):
            prefix.restore(dest, profile, folds)
    else:
        prefix.restore(dest, profile, folds)
        prefix.restore(dest, profile, folds)
        checkpoint = dest.generation(0, graphs)
        assert [k for k in keys if checkpoint.load(k) is None] == keys[1:]
        assert checkpoint_inventory(journal.directory)[1] == checksum


@pytest.mark.parametrize('marker', [None, 'freeze', 'terminal', 'score-start', 'score', 'timeout'])
def test_train_resume_cannot_score_or_reopen_terminal_output(tmp_path, monkeypatch, marker):
    output = tmp_path / 'tsc' / 'Example'
    output.mkdir(parents=True)
    save(output / 'train-request.json', dict(plan='p', lane='tsc', dataset='Example', runtime='r'))
    if marker:
        save(output / (marker + '.json'), {})
    plan = dict(runtime='r', inputs={'ucr': str(tmp_path)}, ucr=dict(datasets=[dict(dataset='Example')]),
                tsc=dict(jobs=[dict(dataset='Example', seed=42)]),
                profile=dict(tsc=asdict(TscExecution().admission())))
    score = Mock(side_effect=AssertionError)
    monkeypatch.setattr(campaign.subprocess, 'run', score)
    search_mock = Mock()
    monkeypatch.setattr(supervised, 'tsc_search', search_mock)
    monkeypatch.setattr(supervised, 'freeze_tsc', lambda *a, **k: dict(dataset='Example'))
    args = (tmp_path, 'p', plan, 'tsc', 'Example', output, True)
    if marker:
        with pytest.raises(ValueError, match='terminal'):
            campaign.supervised_item(*args)
        search_mock.assert_not_called()
    else:
        campaign.supervised_item(*args)
        assert (output / 'freeze.json').is_file()
        search_mock.assert_called_once()
    score.assert_not_called()


def test_calibration_seal_binds_both_results_and_train_split(tmp_path):
    for stem in ('calibration', 'recipes'):
        save(tmp_path / (stem + '.json'), {})
    save(tmp_path / 'calibration-seal.json', campaign.calibration_seal(tmp_path, 'plan', 'role'))
    campaign.check_calibration(tmp_path, 'plan', 'role')
    with pytest.raises(ValueError):
        campaign.check_calibration(tmp_path, 'plan', 'another')
    execution.write_record(tmp_path / 'recipes.json', dict(changed=True))
    with pytest.raises(ValueError):
        campaign.check_calibration(tmp_path, 'plan', 'role')


def test_resume_at_search_skips_completed_grid_and_protects_roles(tmp_path, monkeypatch):
    roles = dict(split='s')
    role_pin = save(tmp_path / 'roles.json', roles)
    save(tmp_path / 'roles-pin.json', dict(plan='p', dataset='Example', sha256=role_pin))
    for stem in ('calibration', 'recipes'):
        save(tmp_path / (stem + '.json'), {})
    save(tmp_path / 'calibration-seal.json', campaign.calibration_seal(tmp_path, 'p', role_pin))
    run = Mock()
    monkeypatch.setattr(campaign.subprocess, 'run', run)
    monkeypatch.setattr(supervised, 'freeze_tser', lambda *args: 'frozen')
    plan = dict(splits={'Example': 's'}, profile=dict(tser_search=asdict(tser_budget())))
    assert campaign.tser_search(tmp_path, 'p', 'Example', tmp_path, plan) == 'frozen'
    assert [call.args[0][-4] for call in run.call_args_list] == ['search']
    execution.write_record(tmp_path / 'roles.json', dict(split='s', changed=True))
    with pytest.raises(ValueError, match='Changed campaign'):
        campaign.tser_search(tmp_path, 'p', 'Example', tmp_path, plan)
    run.assert_called_once()
