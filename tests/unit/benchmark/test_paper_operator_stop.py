"""Operator interruptions never impersonate a deadline or authorize scoring."""
from contextlib import nullcontext
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from benchmark.industrial.experiments.paper_series import calibration, campaign, supervised, tsc_recovery
from benchmark.industrial.experiments.paper_series.budget import tser_budget
from benchmark.industrial.experiments.paper_series.gpu_profile import TscExecution
from benchmark.industrial.experiments.paper_series.graph_deadlines import GraphLimitPolicy
from benchmark.industrial.experiments.paper_series.locks import save
from benchmark.industrial.experiments.paper_series.operator_stop import checkpoint_inventory, operator_source
from benchmark.industrial.experiments.paper_series.tser_scaling import TserExecution
from benchmark.industrial.experiments.supervised_pilot import execution, tsc_v3_search as search
from benchmark.industrial.experiments.supervised_pilot.search_journal import SearchJournal
from benchmark.industrial.experiments.supervised_pilot.training import TrainingHyperparameters
from fedot_ind.core.optimizer.evaluation.contracts import ExecutionError, ExecutionResult, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_executor import DaskAttempt
from fedot_ind.core.optimizer.evaluation.dask_stages import StageAttempt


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


@pytest.mark.parametrize('lose_history', [False, True])
def test_interrupted_calibration_only_submits_pending_even_after_second_stop(tmp_path, monkeypatch, lose_history):
    seen = []
    monkeypatch.setattr(execution, 'calibration_jobs', lambda *a, **k: (grid(), ['alias']))

    def submit(plan, payloads, **options):
        seen.append([t.candidate_id for t in plan.tasks])
        key = seen[-1][0]
        options['on_attempt'](DaskAttempt(key, 1, 'w', ExecutionStatus.SUCCEEDED))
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
    if lose_history:
        execution.write_record(tmp_path / 'calibration-checkpoint' / 'sessions.json', [])
        with pytest.raises(ValueError, match='Missing successful calibration attempt'):
            call()
        assert seen == [['a', 'b']]
        return
    for change in (dict(runtime='b' * 64), dict(role='other'), dict(development='other'),
                   dict(profile=TserExecution(2))):
        with pytest.raises(ValueError, match='incompatible'):
            call(**change)
    with pytest.raises(KeyboardInterrupt):
        call()
    assert call()['recipes']['cnn']['learning_rate'] == .001
    assert seen == [['a', 'b'], ['b']]
    receipt = execution.read_record(tmp_path / 'calibration.json')
    assert receipt['resumed'] == ['a', 'b']
    assert [(a['session'], a['candidate_id']) for a in receipt['attempts']] == [(1, 'a'), (2, 'b')]
    assert len(receipt['sessions']) == 2
    assert receipt['elapsed_seconds'] == sum(s['elapsed_seconds'] for s in receipt['sessions'])


def test_terminal_calibration_failure_preserves_evidence_and_blocks_resubmission(tmp_path, monkeypatch):
    monkeypatch.setattr(execution, 'calibration_jobs', lambda *a, **k: (grid(), []))
    error = ExecutionError('LostWorker', 'worker disconnected')
    failure = ExecutionResult('b', ExecutionStatus.WORKER_FAILED, 1., error=error)

    def submit(plan, payloads, **options):
        options['on_attempt'](DaskAttempt('a', 1, 'w', ExecutionStatus.SUCCEEDED))
        options['on_success'](success('a'))
        options['on_attempt'](DaskAttempt('b', 1, 'w', failure.status, error))
        return [success('a'), failure]

    def call():
        return calibration.calibrate_tser(SimpleNamespace(max_workers=1), None, tmp_path,
                                          tser_budget(calibration=True), 42, 'train', runtime='a' * 64,
                                          role_pin='roles', accelerator=TserExecution().accelerator())

    monkeypatch.setattr(supervised.staged, 'execute_pilot_stages', submit)
    with pytest.raises(RuntimeError, match='Incomplete'):
        call()
    path = tmp_path / 'calibration.json'
    original = path.read_bytes()
    assert execution.read_record(path)['attempts'][-1]['error'] == asdict(error)
    forbidden = Mock(side_effect=AssertionError)
    monkeypatch.setattr(supervised.staged, 'execute_pilot_stages', forbidden)
    monkeypatch.setattr(campaign.subprocess, 'run', forbidden)
    pin = save(tmp_path / 'roles.json', dict(split='s'))
    save(tmp_path / 'roles-pin.json', dict(plan='p', dataset='Example', sha256=pin))
    with pytest.raises(ValueError, match='terminal calibration'):
        call()
    with pytest.raises(ValueError, match='terminal calibration'):
        campaign.tser_search(tmp_path, 'p', 'Example', tmp_path, dict(splits={'Example': 's'}))
    forbidden.assert_not_called()
    assert path.read_bytes() == original
    assert not (tmp_path / 'recipes.json').exists()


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


@pytest.mark.parametrize('saved,adaptive,admitted', [
    ([], True, False),
    (['prepare'], True, False),
    (['neural'], True, False),
    (['prepare', 'neural', 'neural'], True, False),
    (['prepare', 'neural'], True, True),
    ([], False, True),
])
def test_tser_import_checks_stage_times_before_remaining_work(tmp_path, monkeypatch, saved, adaptive, admitted):
    from benchmark.industrial.experiments.paper_series import worker_cache

    def stage(key, name):
        return StageAttempt(key, name, 1, 'w', ExecutionStatus.SUCCEEDED, 900., 2., 0)

    def submit(plan, payloads, **options):
        assert [task.candidate_id for task in plan.tasks] == ['b']
        for name in ('prepare', 'neural'):
            options['on_stage'](stage('b', name))
        options['on_attempt'](DaskAttempt('b', 1, 'w', ExecutionStatus.SUCCEEDED))
        options['on_success'](success('b'))
        return [success('b')]

    dispatch = Mock(side_effect=submit)
    monkeypatch.setattr(worker_cache, 'worker_caches', lambda: nullcontext(None))
    monkeypatch.setattr(worker_cache, 'verify_indexes', lambda *_: None)
    monkeypatch.setattr(supervised, 'DaskEvaluationSession', lambda *_: nullcontext(SimpleNamespace(max_workers=1)))
    monkeypatch.setattr(supervised.staged, 'execute_pilot_stages', dispatch)
    monkeypatch.setattr(execution, 'calibration_jobs', lambda *a, **k: (grid(), []))
    (tmp_path / 'prior').mkdir()
    record = dict(**stop(), schema='operator-stop.v1', roles_sha256='roles', development_sha256='train',
                  fit_profile=supervised.ORDERED_WINDOWS, order=['a', 'b'], reuse=['a'], outstanding=['b'],
                  aliases=[], results=[asdict(success('a'))], stages=[asdict(stage('a', s)) for s in saved])
    source = dict(**origin(), sha256=save(tmp_path / 'prior' / 'stop.json', record))

    def calibrate():
        return supervised.tser_stage(tmp_path, dict(development='train'), 'calibrate', runtime='a' * 64,
                                     source=source, role_pin='roles',
                                     limit_policy=GraphLimitPolicy() if adaptive else None)

    if admitted:
        assert calibrate()['recipes']['cnn']['learning_rate'] == .001
        dispatch.assert_called_once()
    else:
        with pytest.raises(ValueError, match='timing'):
            calibrate()
        dispatch.assert_not_called()
        assert not (tmp_path / 'calibration.json').exists()
        assert not (tmp_path / 'recipes.json').exists()


@pytest.mark.parametrize('interrupted', [True, False])
def test_missing_local_stage_time_blocks_resume_or_recipe_publication(tmp_path, monkeypatch, interrupted):
    def submit(plan, payloads, **options):
        for key in grid():
            options['on_attempt'](DaskAttempt(key, 1, 'w', ExecutionStatus.SUCCEEDED))
            options['on_success'](success(key))
            if interrupted:
                raise KeyboardInterrupt
        return [success(key) for key in grid()]

    def calibrate():
        return calibration.calibrate_tser(SimpleNamespace(max_workers=1), None, tmp_path,
                                          tser_budget(calibration=True), 42, 'train', runtime='a' * 64,
                                          role_pin='roles', accelerator=TserExecution().accelerator(),
                                          require_stage_times=True)

    dispatch = Mock(side_effect=submit)
    monkeypatch.setattr(execution, 'calibration_jobs', lambda *a, **k: (grid(), []))
    monkeypatch.setattr(supervised.staged, 'execute_pilot_stages', dispatch)
    if interrupted:
        with pytest.raises(KeyboardInterrupt):
            calibrate()
    with pytest.raises(ValueError, match='Missing stage timing'):
        calibrate()
    dispatch.assert_called_once()
    assert not (tmp_path / 'recipes.json').exists()


@pytest.mark.parametrize('seed', [42, 123])
@pytest.mark.parametrize('bad', [None, 'batch', 'order', 'probabilities', 'inventory', 'gap', 'seed'])
def test_tsc_replays_a_pinned_partial_generation_into_a_different_journal(tmp_path, bad, seed):
    space = search.TscSpace(1, 46)
    profile = search.search_profile(space, seed, dict(dataset='Example', classes=('a', 'b'), batch=16), 30)
    folder = tmp_path / 'prior'
    journal = SearchJournal(folder / 'checkpoint', origin()['runtime'])
    graphs = tuple(p.graph for p in search._proposals(space, 0, seed, (), {}, set()))
    keys = [g.key for g in graphs]
    probs = [[0., 1.], [0., 1.]] if bad == 'probabilities' else [[1., 0.], [0., 1.]]
    saved = dict(probabilities=probs, balanced_accuracy=1., labels=['a', 'b'], keys=[0, 1])
    with journal.session(profile):
        packet = journal.generation(0, graphs[::-1] if bad == 'order' else graphs)
        packet.record(ExecutionResult(keys[0], ExecutionStatus.SUCCEEDED, 2., dict(folds=[saved], loss=0.)))
    pins, checksum = checkpoint_inventory(journal.directory)
    other_seed = 123 if seed == 42 else 42
    record = dict(stop(), seed=other_seed if bad == 'seed' else seed, verified=[dict(index=0, candidates=10, saved=1)],
                  generation_0_missing=[] if bad == 'gap' else keys[1:], binding_sha256=pins['search-binding.json'],
                  reuse=1, remaining_within_seed=249)
    source = dict(origin(), seed=seed, sha256=save(folder / 'stop.json', record),
                  checkpoint_sha256=checksum if bad != 'inventory' else '0' * 64)
    plan = dict(seed=42, inputs=dict(operator_resume=dict(tsc={'Example': source})),
                tsc=dict(jobs=[dict(dataset='Example', seed=s) for s in (42, 123)]))
    assert operator_source(plan, 'tsc', 'Example') == source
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


@pytest.mark.parametrize('seed', [42, 123, 111, True, 123.0])
def test_tsc_rejects_seed_not_scheduled_for_this_dataset(seed):
    source = dict(origin(), seed=seed, sha256='d' * 64, checkpoint_sha256='e' * 64)
    plan = dict(seed=42, inputs=dict(operator_resume=dict(tsc={'Example': source})),
                tsc=dict(jobs=[dict(dataset='Other', seed=42), dict(dataset='Other', seed=123)]))
    with pytest.raises(ValueError, match='snapshot'):
        operator_source(plan, 'tsc', 'Example')


def test_tsc_recovery_binds_only_second_seed_and_preserves_completed_first(tmp_path, monkeypatch):
    output = tmp_path / 'tsc' / 'Example'
    (output / 'prior').mkdir(parents=True)
    pin = save(output / 'prior' / 'stop.json', dict(stop(), seed=123))
    source = dict(origin(), seed=123, sha256=pin, checkpoint_sha256='e' * 64)
    plan = dict(runtime='c' * 64, inputs=dict(ucr=str(tmp_path), operator_resume=dict(tsc={'Example': source})),
                seed=42, ucr=dict(datasets=[dict(dataset='Example')]),
                tsc=dict(jobs=[dict(dataset='Example', seed=s) for s in (42, 123)]),
                profile=dict(tsc=asdict(TscExecution().admission())))
    space = search.TscSpace(1, 46)
    save(output / 'train-request.json', dict(plan='p', lane='tsc', dataset='Example', runtime=plan['runtime']))
    binding = dict(dataset='Example', classes=['a', 'b'], batch=16)
    first = output / '42' / 'search.json'
    first.parent.mkdir()
    saved = dict(search.search_profile(space, 42, binding, 30), runtime_sha256=plan['runtime'], status='complete')
    save(first, saved)
    original = first.read_bytes()
    seen = []

    def replay(directory, entry, folder, seed, *, profile, source):
        seen.append((seed, source))
        if seed == 42:
            journal = SearchJournal(folder / '42' / 'checkpoint', plan['runtime'])
            search.run_search(space, folder / '42', journal, seed=seed, binding=binding, budget=30,
                              batch=Mock(side_effect=AssertionError))

    monkeypatch.setattr(supervised, 'tsc_search', replay)
    monkeypatch.setattr(supervised, 'freeze_tsc', lambda *a, **k: dict(dataset='Example'))
    campaign.supervised_item(tmp_path, 'p', plan, 'tsc', 'Example', output, True)
    assert seen == [(42, None), (123, source)]
    assert first.read_bytes() == original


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
