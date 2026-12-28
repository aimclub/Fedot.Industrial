from collections import OrderedDict
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cloudpickle
import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import runtime, stage_comparison, staged, training
from benchmark.industrial.experiments.supervised_pilot.data import Panel, canonical_bytes, digest
from benchmark.industrial.experiments.supervised_pilot.runtime import Job, ValidationFold, evaluate
from benchmark.industrial.experiments.supervised_pilot.space import Branch, Graph
from benchmark.industrial.experiments.supervised_pilot.staged import finish_candidate, fit_heads, prepare_candidate
from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_config import DaskEvaluationPlan, DaskExecutionConfig
from fedot_ind.core.optimizer.evaluation.dask_executor import DaskEvaluationSession, execute_dask_plan
from fedot_ind.core.optimizer.evaluation.dask_stages import (
    AcceleratorBudget, DaskStages, EvaluationStage, LocalStageInput, PendingStage, next_ready,
)


@pytest.mark.parametrize(('head', 'regression'), [('cnn2d_classifier', False), ('cnn2d_regressor', True)])
def test_staged_recurrence_predictions_match_fedot_without_score_targets(head, regression, monkeypatch):
    profile = replace(training.training_policy(), min_epochs=1, max_epochs=1, width=4, depth=1)
    monkeypatch.setattr(training, 'training_policy', lambda: profile)
    x = np.random.default_rng(42).normal(size=(16, 1, 96))
    y = x.mean(axis=(1, 2)) if regression else np.array(['a', 'b'] * 8)
    panel = Panel('Synthetic', np.arange(len(y)), x, y)
    fold = ValidationFold(panel.take(tuple(range(12))), panel.take((12, 13, 14, 15)), (8, 9, 10, 11))
    graph = Graph.of((Branch(('recurrence_image', head)),
                      Branch(('recurrence_rqa', 'pilot_ridge' if regression else 'logreg'))))
    job = Job(graph, (fold,), () if regression else ('a', 'b'),
              {head: training.TrainingHyperparameters(0.001, 8)}, 'cpu')
    task = EvaluationTask('mixed', 42)
    before = training.torch.get_num_threads()
    training.torch.set_num_threads(1)
    try:
        legacy = evaluate(task, job)
        training._TRAINED.clear()
        prepared = prepare_candidate(staged._worker_payload((task, job)))
        receipt = fit_heads(prepared)
        actual = finish_candidate(job, receipt)
    finally:
        training.torch.set_num_threads(before)
        training._TRAINED.clear()
    assert actual['folds'][0]['keys'] == legacy['folds'][0]['keys']
    key = 'predictions' if regression else 'probabilities'
    np.testing.assert_allclose(actual['folds'][0][key], legacy['folds'][0][key], atol=1e-7)
    assert actual['loss'] == pytest.approx(legacy['loss'], abs=1e-7)


def test_staged_recurrence_uses_fedot_numeric_source_conversion_for_both_roles():
    from fedot import create_data

    fit = (2**30 + np.arange(16, dtype=np.float64)).reshape(1, 1, -1)
    score = (2**30 + np.arange(16, dtype=np.float64)[::-1]).reshape(1, 1, -1)
    panels = (Panel('Synthetic', np.array([4]), fit, np.array(['a'])),
              Panel('Synthetic', np.array([9]), score, np.array(['b'])))
    fold = ValidationFold(*panels, (4,))
    branch = Branch(('recurrence_image', 'cnn2d_classifier'))
    job = Job(Graph.of((branch,)), (fold,), ('a', 'b'),
              {branch.head: training.TrainingHyperparameters(0.001, 8)}, 'cpu')
    head = staged._prepare_head(branch, fold, training.LabelCodec(job.classes), job, 42)
    transform = staged.RecurrenceTransform(True, 1, 16)
    for array, observed in ((fit, head.fit), (score, head.score)):
        tensor = create_data(array, task='classification', data_type='ts', use_cache=False).features
        expected = transform.transform(np.asarray(tensor))
        assert not np.array_equal(transform.transform(array), expected)
        np.testing.assert_array_equal(observed, expected)


def _comparison_record():
    fold = dict(keys=[8], labels=['a'], probabilities=[[.5000001, .4999999]], training=[])
    row = dict(candidate_id='same', status=ExecutionStatus.SUCCEEDED, graph={'branches': []},
               value={'folds': [fold], 'loss': 0.})
    return {'candidates': [row]}


def test_nearly_equal_probabilities_do_not_hide_a_different_predicted_class():
    original = _comparison_record()
    changed = deepcopy(original)
    changed['candidates'][0]['value']['folds'][0].update(labels=['b'], probabilities=[[.4999999, .5000001]])
    result = stage_comparison._compare(original, changed, regression=False, device='cpu')
    assert result['reference_winner'] == result['staged_winner']
    assert result['predictions_match'] == [False]
    assert result['equivalent'] is False


def test_paired_cli_checks_memory_before_running_and_records_configuration(tmp_path, monkeypatch, capsys):
    output = tmp_path / 'report.json'
    args = ['--synthetic', '--device', 'cuda:0', '--workers', '2', '--timeout', '17', '--output', str(output)]
    calls = Mock(side_effect=lambda *args: _comparison_record())
    monkeypatch.setattr(stage_comparison, '_run', calls)
    with pytest.raises(SystemExit) as exc:
        stage_comparison.main([*args, '--budget', '2', '250', '128'])
    assert exc.value.code == 2 and '2 slots x 128 MiB' in capsys.readouterr().err
    calls.assert_not_called()
    assert not output.exists()

    assert stage_comparison.main([*args, '--budget', '2', '256', '128']) == 0
    record = json.loads(output.read_text(encoding='utf-8'))
    assert record['config'] == {'timeout': 17., 'workers': 2, 'budget': [2, 256, 128]}
    assert record['config_sha256'] == digest(canonical_bytes(record['config']))
    assert calls.call_count == 2
    assert calls.call_args_list[1].args[3] == staged.PilotAccelerator(AcceleratorBudget(2, 256), 128)


class _CoordinatorTargets(np.ndarray):
    def __reduce_ex__(self, protocol):
        raise AssertionError('Evaluation targets must not be serialized')


@pytest.mark.parametrize(('device', 'mixed'), [('cpu', True), ('cuda:0', True), ('cpu', False)])
def test_staged_worker_submission_excludes_targets_and_preserves_receipt(device, mixed, monkeypatch):
    pytest.importorskip('distributed')
    from fedot_ind.core.optimizer.evaluation import dask_bootstrap

    task = EvaluationTask('candidate', 42)
    keys = [51, 7, 32]
    features = np.array([3., 1., 2.]).reshape(3, 1, 1)
    fit = Panel('Synthetic', np.array([4, 8, 2]), features, np.array([6., 2., 4.]))
    score = Panel('Synthetic', np.array(keys), features, np.array([4., 1., 1.]).view(_CoordinatorTargets))
    classical, neural = Branch(('recurrence_rqa', 'pilot_ridge')), Branch(('tser_inception',))
    graph = Graph.of((classical, neural) if mixed else (classical,))
    job = Job(graph, (ValidationFold(fit, score, (8,), (4, 2)),), (),
              {neural.head: training.TrainingHyperparameters(0.001, 8)}, device, 'test receipt')
    monkeypatch.setattr(runtime, '_CLASSICAL_PREDICTIONS', OrderedDict())
    monkeypatch.setattr(runtime, '_branch_predictions',
                        lambda branch, fold, *args: (fold.score.features[:, 0, 0].copy(), None))
    peak = 42. if device != 'cpu' else None
    trace = {'device': device, 'optimizer_steps': 1, 'route': 'fresh'}

    def simulated_neural(prepared, *, reservation_mib, deterministic_cuda, fit_profile):
        assert fit_profile == 'native'
        assert reservation_mib == (0 if device == 'cpu' else 64)
        assert deterministic_cuda is False
        if mixed:
            head, = (item for item in prepared.folds[0][0] if isinstance(item, staged.PreparedHead))
            assert head.target.tolist() == [6., 2., 4.]
            assert head.params['fit_rows'] == [4, 8, 2] and head.params['epoch_validation'] == [8]
            assert head.params['device'] == device
        return staged.StagedReceipt(tuple(
            tuple(tuple((item.score[:, 0, 0], trace, False) if isinstance(item, staged.PreparedHead) else item
                        for item in fold) for fold in group) for group in prepared.folds), peak)

    monkeypatch.setattr(staged, 'fit_heads', simulated_neural)
    cleanup = Mock()
    monkeypatch.setattr(staged, '_release_cuda_cache', cleanup)
    monkeypatch.setattr(dask_bootstrap, 'get_worker', lambda: SimpleNamespace(_industrial_evaluation_manifest='test'))
    submitted = []

    def submit(function, *args, **kwargs):
        task_arg, payload, evaluator, digest, path = cloudpickle.loads(cloudpickle.dumps(args))
        submitted.append(payload)
        if isinstance(payload, LocalStageInput):
            assert payload.path(Path(path).parent).is_file()
        options = {key: kwargs[key] for key in ('cleanup', 'defer_output') if key in kwargs}
        function(task_arg, payload, evaluator, digest, path, **options)
        return Mock(status='finished')

    session = DaskEvaluationSession(1, DaskExecutionConfig())
    session.digest = 'test'
    session.client = SimpleNamespace(submit=submit)
    session.worker_addresses = {'worker'}
    monkeypatch.setattr(session, 'available_workers', lambda busy: [] if busy else ['worker'])
    accelerator = staged.PilotAccelerator(AcceleratorBudget(1, 128), 64)
    plan = DaskEvaluationPlan((task,))
    stages = []

    result, = staged.execute_pilot_stages(plan, ((task, job),), session=session,
                                          accelerator=accelerator, on_stage=stages.append)

    assert result.status is ExecutionStatus.SUCCEEDED, result.error
    worker_fold, = submitted[0][1].folds
    assert not hasattr(worker_fold.score, 'target')
    assert worker_fold.score.rows.tolist() == keys
    assert worker_fold.fit.target.tolist() == [6., 2., 4.]
    assert worker_fold.epoch_validation == (8,)
    assert worker_fold.epoch_fit == (4, 2)
    value = result.value
    assert value['folds'][0]['keys'] == keys
    assert value['folds'][0]['predictions'] == [3., 1., 2.]
    assert value['loss'] == pytest.approx(np.sqrt(2 / 3))
    assert value['minirocket_reuse'] == {} and value['classical_prediction_reuse'] == 0
    assert value['folds'][0]['training'] == ([trace] if mixed else [])
    if mixed:
        assert submitted[1] == LocalStageInput(0)
        assert value['peak_reserved_mib'] == peak
        assert [(s.stage, s.accelerator_mib) for s in stages] == [
            ('prepare', 0), ('neural', 0 if device == 'cpu' else 64)]
    else:
        assert len(submitted) == 1
        assert 'peak_reserved_mib' not in value
        assert [(s.stage, s.accelerator_mib) for s in stages] == [('classical', 0)]
        assert evaluate(task, job) == {**value, 'classical_prediction_reuse': 1}
    if device == 'cpu':
        cleanup.assert_not_called()
    else:
        cleanup.assert_called_once_with(device)


def _plus_two(value):
    return value + 2


def _double(value):
    return value * 2


def _raise_failure(_value):
    raise ValueError('stage failed on purpose')


def _assemble(original, value):
    if original == 4:
        raise ValueError('incomplete prediction')
    return value


def test_gpu_waiting_does_not_block_cpu_and_respects_both_limits():
    cpu = EvaluationStage('prepare', _plus_two)
    gpu = EvaluationStage('neural', _double, 800)
    pending = (PendingStage(EvaluationTask('resume'), 1, (cpu, gpu), 0, index=1),
               PendingStage(EvaluationTask('other'), 2, (cpu,), 1))
    gpu_tasks = {'resume'}
    assert next_ready(pending, (800,), AcceleratorBudget(1, 1600), {'resume'}, 4, gpu_tasks=gpu_tasks) == 1
    assert next_ready(pending, (800,), AcceleratorBudget(2, 1500), {'resume'}, 4, gpu_tasks=gpu_tasks) == 1
    assert next_ready(pending, (), AcceleratorBudget(1, 1600), {'resume'}, 4, gpu_tasks=gpu_tasks) == 0
    with pytest.raises(ValueError, match='cannot fit'):
        DaskStages(((gpu,),), AcceleratorBudget(1, 700))


def test_full_gpu_backlog_leaves_room_for_classical_candidates():
    cpu = EvaluationStage('prepare', _plus_two)
    gpu = EvaluationStage('neural', _double, 800)
    pending = tuple(PendingStage(EvaluationTask(uid), 0, (cpu, gpu), 0, index=1)
                    for uid in ('ready-1', 'ready-2', 'ready-3')) + (
        PendingStage(EvaluationTask('new-gpu'), 0, (cpu, gpu), 0),
        PendingStage(EvaluationTask('classical'), 0, (cpu,), 0),
    )
    started = {'active', 'ready-1', 'ready-2', 'ready-3'}
    gpu_tasks = {*started, 'new-gpu'}
    assert next_ready(pending, (800,), AcceleratorBudget(1, 800), started, 4, gpu_tasks=gpu_tasks) == 4
    assert next_ready(pending, (), AcceleratorBudget(1, 800), started, 4, gpu_tasks=gpu_tasks) == 0


def test_staged_executor_reports_one_result_and_releases_capacity_after_failure():
    pytest.importorskip('distributed')
    tasks = (EvaluationTask('good'), EvaluationTask('fails'), EvaluationTask('next'), EvaluationTask('bad-output'))
    plan = DaskEvaluationPlan(tasks, max_workers=2, total_timeout_seconds=60, candidate_timeout_seconds=25)
    cpu = EvaluationStage('prepare', _plus_two)
    gpu = EvaluationStage('neural', _double, 800)
    failed = EvaluationStage('neural', _raise_failure, 800)
    stages = DaskStages(((cpu, gpu), (cpu, failed), (cpu, gpu), (cpu, gpu)), AcceleratorBudget(1, 800), _assemble)
    attempts, receipts, successes = [], [], []
    results = execute_dask_plan(plan, (1, 2, 3, 4), _double, stages=stages,
                                on_attempt=attempts.append, on_stage=receipts.append, on_success=successes.append)
    assert [r.candidate_id for r in results] == [t.candidate_id for t in tasks]
    assert [r.status for r in results] == [ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED,
                                           ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED], [r.error for r in results]
    assert [r.value for r in results] == [6, None, 10, None]
    assert len(attempts) == 4 and len(receipts) == 8
    assert {item.candidate_id: item.value for item in successes} == {'good': 6, 'next': 10}
    assert next(item for item in attempts if item.candidate_id == 'bad-output').status is ExecutionStatus.FAILED
    assert all(r.accelerator_mib == (0 if r.stage == 'prepare' else 800) for r in receipts)
