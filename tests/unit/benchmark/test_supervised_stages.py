from dataclasses import replace

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import training
from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.runtime import Job, ValidationFold, evaluate
from benchmark.industrial.experiments.supervised_pilot.space import Branch, Graph
from benchmark.industrial.experiments.supervised_pilot.staged import finish_candidate, fit_heads, prepare_candidate
from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_config import DaskEvaluationPlan
from fedot_ind.core.optimizer.evaluation.dask_executor import execute_dask_plan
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
        prepared = prepare_candidate((task, job))
        receipt = fit_heads(prepared)
        actual = finish_candidate(job, receipt)
    finally:
        training.torch.set_num_threads(before)
        training._TRAINED.clear()
    assert actual['folds'][0]['keys'] == legacy['folds'][0]['keys']
    key = 'predictions' if regression else 'probabilities'
    np.testing.assert_allclose(actual['folds'][0][key], legacy['folds'][0][key], atol=1e-7)
    assert actual['loss'] == pytest.approx(legacy['loss'], abs=1e-7)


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
