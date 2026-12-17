from copy import deepcopy
from dataclasses import asdict, replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import paper_dask_execution as runner
from benchmark.industrial.experiments.supervised_pilot import paper_dask_replay as replay
from benchmark.industrial.experiments.supervised_pilot.dag import DagNode, SupervisedDag
from benchmark.industrial.experiments.supervised_pilot.dag_runtime import _compile_dags
from benchmark.industrial.experiments.supervised_pilot.data import Panel, _write_role, canonical_bytes, digest
from benchmark.industrial.experiments.supervised_pilot.runtime import ValidationFold
from benchmark.industrial.experiments.supervised_pilot.staged import PilotAccelerator
from benchmark.industrial.experiments.supervised_pilot.tsc_space_v3 import TscGraph, feature_component
from benchmark.industrial.experiments.supervised_pilot.tsc_work_cache import fold_key, work_key
from fedot_ind.core.optimizer.evaluation.contracts import ExecutionError, ExecutionResult, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_config import DaskExecutionConfig
from fedot_ind.core.optimizer.evaluation.dask_executor import DaskAttempt
from fedot_ind.core.optimizer.evaluation.dask_stages import AcceleratorBudget, StageAttempt
from fedot_ind.core.optimizer.evaluation.executors import CancellationToken


def _plan(**kwargs):
    base = dict(dataset='Synthetic', packets=(('a' * 64, 'b' * 64), ('b' * 64,)), hardware='CPU synthetic',
                seed=42, workers=2, repeats=4, device='cpu', packet_seconds=20., throughput_seconds=8.)
    pins = ('train', 'development', 'split', 'runtime', 'settings', 'recipes', 'hints')
    base.update({f'{name}_sha256': '0' * 64 for name in pins})
    return replay.Plan(**{**base, **kwargs})


def _value():
    return dict(loss=.2, folds=[dict(keys=[1, 0], labels=['x', 'y'], probabilities=[[.8, .2], [.1, .9]],
                                     accuracy=1., balanced_accuracy=1., f1_macro=1., log_loss=.15)])


def _trial(plan, arm, *, per_packet=6.):
    return dict(
        plan_sha256=plan.key, arm=arm, hardware=plan.hardware, temperature='cold',
        repetition=0, order_index=plan.order(0).index(arm), classes=('x', 'y'),
        cleanup_confirmed=True, priming_succeeded=True,
        packets=[dict(seconds=per_packet, dag_visits=4 if arm == 'nodes' else 6,
                      reuse=dict(reused=int(arm == 'cache')), dispatch=dict(short_batches=int(arm == 'cpu_packing')),
                      results=[dict(candidate_id=key, status='succeeded', error=None, value=_value())
                               for key in packet]) for packet in plan.packets],
    )


def test_order_rotates_and_arms_isolate_the_three_interventions():
    plan = _plan()
    assert set(plan.order(i)[0] for i in range(4)) == set(replay.ARMS)
    assert asdict(replay.ARMS['baseline']) == dict(nodes=False, cache=False, pack_cpu=False)
    assert asdict(replay.ARMS['nodes']) == dict(nodes=True, cache=False, pack_cpu=False)
    assert asdict(replay.ARMS['cache']) == dict(nodes=False, cache=True, pack_cpu=False)
    assert asdict(replay.ARMS['cpu_packing']) == dict(nodes=False, cache=False, pack_cpu=True)
    with pytest.raises(ValueError, match='complete four-arm'):
        replace(plan, repeats=5)
    with pytest.raises(ValueError, match='unique frozen'):
        replace(plan, packets=(plan.packets[0], ('a' * 64, 'a' * 64)))


@pytest.mark.parametrize('arm', ['nodes', 'cache', 'cpu_packing'])
def test_complete_pairs_use_the_same_budget_and_do_not_drop_candidates(arm):
    plan = _plan()
    result = replay.compare_pair(plan, plan.key, _trial(plan, 'baseline'), _trial(plan, arm, per_packet=3.))
    assert result['compatible'] and result['intervention_observed']
    assert result['baseline_minus_arm_seconds'] == 6.
    assert result['candidates_by_time_budget'] == {'baseline': 2, 'arm': 3}


@pytest.mark.parametrize(('change', 'reason'), [
    ('probabilities', 'probabilities_differ'), ('labels', 'object_order_or_labels_differ'),
    ('keys', 'object_order_or_labels_differ'), ('log_loss', 'metrics_differ'), ('loss', 'loss_differs'),
    ('cancelled', 'terminal_status_differs'), ('timeout', 'unsuccessful_candidate'),
])
def test_numerical_or_terminal_mismatch_cannot_be_counted_as_speedup(change, reason):
    plan = _plan()
    baseline, arm = _trial(plan, 'baseline'), _trial(plan, 'cache', per_packet=3.)
    candidate = arm['packets'][0]['results'][0]
    if change in ('cancelled', 'timeout'):
        candidate.update(status='cancelled' if change == 'cancelled' else 'timed_out',
                         error=dict(error_type='SyntheticStop', message='preserve details'), value=None)
        if change == 'timeout':
            baseline['packets'][0]['results'][0] = deepcopy(candidate)
    elif change == 'loss':
        candidate['value']['loss'] += .001
    else:
        fold = candidate['value']['folds'][0]
        fold[change] = list(reversed(fold[change])) if change != 'log_loss' else .6
    summary = replay.compare_pair(plan, plan.key, baseline, arm)
    assert summary['differences'][0]['reason'] == reason
    if change in ('cancelled', 'timeout'):
        assert summary['differences'][0]['arm_error']['message'] == 'preserve details'
    assert summary['baseline_minus_arm_seconds'] is None and summary['candidates_by_time_budget'] is None


def test_equivalence_tolerance_is_pinned_and_raw_inactive_or_unconfirmed_pairs_do_not_claim_speed():
    plan = _plan(probability_atol=1e-7)
    baseline, arm = _trial(plan, 'baseline'), _trial(plan, 'cache')
    arm['packets'][0]['results'][0]['value']['folds'][0]['probabilities'][0][0] += 1e-8
    assert replay.compare_pair(plan, plan.key, baseline, arm)['compatible']
    for packet in arm['packets']:
        packet['reuse']['reused'] = 0
    assert replay.compare_pair(plan, plan.key, baseline, arm)['baseline_minus_arm_seconds'] is None
    arm['cleanup_confirmed'] = False
    assert not replay.compare_pair(plan, plan.key, baseline, arm)['compatible']
    arm['packets'][0]['results'].reverse()
    with pytest.raises(ValueError, match='candidate order'):
        replay.compare_pair(plan, plan.key, baseline, arm)


@pytest.mark.parametrize(('field', 'value', 'reason'), [
    ('probabilities', [], 'probabilities_differ'),
    ('probabilities', [[.9, .9], [.2, .8]], 'invalid_probabilities'),
    ('keys', [1, 1], 'invalid_score_manifest'),
])
def test_identical_damaged_receipts_do_not_pass_equivalence(field, value, reason):
    plan = _plan()
    baseline, arm = _trial(plan, 'baseline'), _trial(plan, 'cache')
    for receipt in (baseline, arm):
        receipt['packets'][0]['results'][0]['value']['folds'][0][field] = value
    result = replay.compare_pair(plan, plan.key, baseline, arm)
    assert result['differences'][0]['reason'] == reason
    assert not result['compatible'] and result['baseline_minus_arm_seconds'] is None


def test_no_interning_control_changes_only_equivalent_steps_not_root_order():
    logreg = feature_component('recurrence_rqa', 'logreg')
    forest = feature_component('recurrence_rqa', 'pilot_rf')
    independent, order = _compile_dags((logreg, forest), ({}, {}), reuse=False)
    shared, shared_order = _compile_dags((logreg, forest), ({}, {}), reuse=True)
    assert len(independent) == 6 and len(shared) == 4
    assert [independent[index].node.operation for index in order] == [
        shared[index].node.operation for index in shared_order] == ['logreg', 'pilot_rf']
    diamond = SupervisedDag((DagNode('input', 'input'), DagNode('x', 'recurrence_rqa', ('input',)),
                             DagNode('a', 'logreg', ('x',)), DagNode('b', 'pilot_rf', ('x',)),
                             DagNode('mean', 'pilot_probability_mean', ('a', 'b'))), 'mean')
    assert len(_compile_dags((diamond,), ({},), reuse=False)[0]) == len(diamond.nodes)


def test_cache_misses_on_window_dtype_class_parameter_seed_and_device():
    a, b = np.arange(4), np.arange(4, 8)
    fit = Panel('Synthetic', a, np.ones((4, 1, 8)), np.array(['x', 'y'] * 2))
    score = Panel('Synthetic', b, np.ones((4, 1, 8)), np.array(['x', 'y'] * 2))
    fold = ValidationFold(fit, score, ())
    kwargs = dict(device='cpu', classes=('x', 'y'), settings=lambda _: {'C': .1})
    part = feature_component('recurrence_rqa', 'logreg')
    expected = work_key(fold_key(fold), 42, SimpleNamespace(job=SimpleNamespace(**kwargs), part=part))
    fakes = (dict(classes=('y', 'x')), dict(device='cuda:0'), dict(settings=lambda _: {'C': 1.}))
    for changed in fakes:
        member = SimpleNamespace(job=SimpleNamespace(**{**kwargs, **changed}), part=part)
        assert expected != work_key(fold_key(fold), 42, member)
    member = SimpleNamespace(job=SimpleNamespace(**kwargs), part=part)
    assert expected != work_key(fold_key(fold), 123, member)
    assert expected != work_key(fold_key(replace(fold, score=score.take(b[::-1]))), 42, member)
    assert expected != work_key(fold_key(replace(fold, fit=replace(fit, features=fit.features.astype('float32')))),
                                42, member)


@pytest.fixture
def prepared(monkeypatch, tmp_path):
    graphs = tuple(TscGraph.of((feature_component('recurrence_rqa', head),)) for head in ('logreg', 'pilot_rf'))
    packets = (graphs, graphs[::-1])
    hints = ({'component-0000': .3}, {'component-0000': .4})
    config, accelerator = DaskExecutionConfig(), PilotAccelerator(AcceleratorBudget(2, 1024), 512)
    ids = list(range(8))
    panel = Panel('Synthetic', np.array(ids), np.ones((8, 1, 8)), np.array(['x', 'y'] * 4))
    folds = [dict(fit=ids[:4], score=ids[4:], epoch_validation=ids[2:4], epoch_fit=ids[:2])]
    path = tmp_path / 'development'
    receipt = _write_role(path, panel, dict(role='development', development=ids, classes=['x', 'y'], inner=folds,
                                            train_sha256='0' * 64, split_sha256='0' * 64))
    plan = _plan(packets=tuple(tuple(graph.key for graph in packet) for packet in packets),
                 development_sha256=digest(canonical_bytes(receipt)),
                 **runner.input_pins(config, accelerator, {}, hints))
    monkeypatch.setattr(runner, 'runtime_revision', lambda: '0' * 64)
    return plan, path, packets, config, accelerator, hints


def test_warm_sessions_are_owned_borrowed_packets_are_not_closed_and_attempts_keep_errors(monkeypatch, prepared):
    plan, path, packets, config, accelerator, hints = prepared
    sessions, dispatches = [], []

    class FakeSession:
        def __init__(self, workers, settings):
            assert workers == plan.workers and settings == config
            self.cancellation = CancellationToken()
            self.closed, self.startup_seconds, self.cleanup_seconds = False, .5, .2
            self.shutdown_report = SimpleNamespace(confirmed=True)
            sessions.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

    def fake_execute(bound, work, **options):
        assert not options['session'].closed
        assert options['cancellation'] is options['session'].cancellation
        assert bound.total_timeout_seconds == plan.packet_seconds
        assert not options['prioritize_measured']
        dispatches.append((options['reuse_dag_nodes'], options['cache'], options['packing'].value))
        options['on_attempt'](DaskAttempt('component-0000', 1, 'worker', ExecutionStatus.WORKER_FAILED,
                                          ExecutionError('WorkerLost', 'first attempt lost')))
        options['on_stage'](StageAttempt('component-0000', 'neural', 2, 'worker', ExecutionStatus.SUCCEEDED,
                                         .25, .5, 128))
        return tuple(ExecutionResult(task.candidate_id, ExecutionStatus.SUCCEEDED, .2, _value())
                     for task in bound.tasks)

    monkeypatch.setattr(runner, 'DaskEvaluationSession', FakeSession)
    monkeypatch.setattr(runner, 'execute_tsc_work', fake_execute)
    warm = runner.run_on_development(plan, plan.key, path, packets, {}, config, accelerator, hints,
                                     arm='cache', temperature='warm', repetition=0)
    cold = runner.run_on_development(plan, plan.key, path, packets, {}, config, accelerator, hints,
                                     arm='nodes', temperature='cold', repetition=0)
    assert len(warm['priming']) == len(warm['packets']) == 2
    assert cold['priming'] == [] and len(cold['packets']) == 2
    assert len({id(row[1]) for row in dispatches[:4]}) == 1 and dispatches[0][1] is not None
    assert all(row == (True, None, 'disabled') for row in dispatches[4:])
    assert len(sessions) == 2 and all(session.closed for session in sessions)
    assert warm['packets'][0]['attempts'][0]['error']['error_type'] == 'WorkerLost'
    assert warm['packets'][0]['gpu_stage_queue_seconds'] == .25
    json.dumps(warm, allow_nan=False)


def test_cancelled_packet_never_invokes_executor_and_bad_pins_never_start_session(monkeypatch, prepared):
    plan, path, packets, config, accelerator, hints = prepared

    def forbidden(*args, **kwargs):
        pytest.fail('No Dask execution is allowed for inadmissible work')

    monkeypatch.setattr(runner, 'execute_tsc_work', forbidden)
    monkeypatch.setattr(runner, 'DaskEvaluationSession', forbidden)
    with pytest.raises(ValueError, match='timing hints'):
        runner.run_on_development(plan, plan.key, path, packets, {}, config, accelerator, ({}, {}),
                                  arm='baseline', temperature='cold', repetition=0)
    work, _ = runner._prepare(plan, path, packets, {}, config, accelerator, hints)
    session = SimpleNamespace(cancellation=CancellationToken())
    session.cancellation.cancel()
    receipt = runner._packet(plan, work[0], session=session, accelerator=accelerator,
                             arm=replay.ARMS['baseline'], hints={}, cache=None)
    assert all(row['status'] is ExecutionStatus.CANCELLED for row in receipt['results'])
    assert receipt['results'][0]['error']['error_type'] == 'Cancelled'
