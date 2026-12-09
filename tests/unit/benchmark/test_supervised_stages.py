from collections import OrderedDict
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import cloudpickle
import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import runtime, staged, training
from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.runtime import Job, ValidationFold, evaluate
from benchmark.industrial.experiments.supervised_pilot.space import Branch, Graph
from benchmark.industrial.experiments.supervised_pilot.staged import finish_candidate, fit_heads, prepare_candidate
from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_config import DaskEvaluationPlan, DaskExecutionConfig
from fedot_ind.core.optimizer.evaluation.dask_executor import DaskEvaluationSession, execute_dask_plan
from fedot_ind.core.optimizer.evaluation.dask_stages import (
    AcceleratorBudget, DaskStages, EvaluationStage, PendingStage, next_ready,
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
    job = Job(graph, (ValidationFold(fit, score, (8,)),), (),
              {neural.head: training.TrainingHyperparameters(0.001, 8)}, device, 'test receipt')
    monkeypatch.setattr(runtime, '_CLASSICAL_PREDICTIONS', OrderedDict())
    monkeypatch.setattr(runtime, '_branch_predictions',
                        lambda branch, fold, *args: (fold.score.features[:, 0, 0].copy(), None))
    peak = 42. if device != 'cpu' else None
    trace = {'device': device, 'optimizer_steps': 1, 'route': 'fresh'}

    def simulated_neural(prepared, *, reservation_mib):
        assert reservation_mib == (0 if device == 'cpu' else 64)
        return staged.StagedReceipt(tuple(
            tuple((item.score[:, 0, 0], trace, False) if isinstance(item, staged.PreparedHead) else item
                  for item in fold) for fold in prepared.folds), peak)

    monkeypatch.setattr(staged, 'fit_heads', simulated_neural)
    monkeypatch.setattr(dask_bootstrap, 'get_worker', lambda: SimpleNamespace(_industrial_evaluation_manifest='test'))
    submitted = []

    def submit(function, *args, **kwargs):
        task_arg, payload, evaluator, digest, path = cloudpickle.loads(cloudpickle.dumps(args))
        submitted.append(payload)
        function(task_arg, payload, evaluator, digest, path)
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
    value = result.value
    assert value['folds'][0]['keys'] == keys
    assert value['folds'][0]['predictions'] == [3., 1., 2.]
    assert value['loss'] == pytest.approx(np.sqrt(2 / 3))
    assert value['minirocket_reuse'] == {} and value['classical_prediction_reuse'] == 0
    assert value['folds'][0]['training'] == ([trace] if mixed else [])
    if mixed:
        prepared = submitted[1]
        head, = (item for item in prepared.folds[0] if isinstance(item, staged.PreparedHead))
        assert head.target.tolist() == [6., 2., 4.]
        assert head.params['fit_rows'] == [4, 8, 2] and head.params['epoch_validation'] == [8]
        assert head.params['device'] == device
        assert value['peak_reserved_mib'] == peak
        assert [(s.stage, s.accelerator_mib) for s in stages] == [
            ('prepare', 0), ('neural', 0 if device == 'cpu' else 64)]
    else:
        assert len(submitted) == 1
        assert 'peak_reserved_mib' not in value
        assert [(s.stage, s.accelerator_mib) for s in stages] == [('classical', 0)]
        assert evaluate(task, job) == {**value, 'classical_prediction_reuse': 1}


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
    assert next_ready(pending, (800,), AcceleratorBudget(1, 1600), {'resume'}, 4) == 1
    assert next_ready(pending, (800,), AcceleratorBudget(2, 1500), {'resume'}, 4) == 1
    assert next_ready(pending, (), AcceleratorBudget(1, 1600), {'resume'}, 4) == 0
    with pytest.raises(ValueError, match='cannot fit'):
        DaskStages(((gpu,),), AcceleratorBudget(1, 700))


def test_staged_executor_reports_one_result_and_releases_capacity_after_failure():
    pytest.importorskip('distributed')
    tasks = (EvaluationTask('good'), EvaluationTask('fails'), EvaluationTask('next'), EvaluationTask('bad-output'))
    plan = DaskEvaluationPlan(tasks, max_workers=2, total_timeout_seconds=60, candidate_timeout_seconds=25)
    cpu = EvaluationStage('prepare', _plus_two)
    gpu = EvaluationStage('neural', _double, 800)
    failed = EvaluationStage('neural', _raise_failure, 800)
    stages = DaskStages(((cpu, gpu), (cpu, failed), (cpu, gpu), (cpu, gpu)), AcceleratorBudget(1, 800), _assemble)
    attempts, receipts = [], []
    results = execute_dask_plan(plan, (1, 2, 3, 4), _double, stages=stages,
                                on_attempt=attempts.append, on_stage=receipts.append)
    assert [r.candidate_id for r in results] == [t.candidate_id for t in tasks]
    assert [r.status for r in results] == [ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED,
                                           ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED], [r.error for r in results]
    assert [r.value for r in results] == [6, None, 10, None]
    assert len(attempts) == 4 and len(receipts) == 8
    assert next(item for item in attempts if item.candidate_id == 'bad-output').status is ExecutionStatus.FAILED
    assert all(r.accelerator_mib == (0 if r.stage == 'prepare' else 800) for r in receipts)
