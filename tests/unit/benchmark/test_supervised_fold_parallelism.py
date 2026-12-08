from dataclasses import replace

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import fold_parallelism as pilot
from benchmark.industrial.experiments.supervised_pilot import training
from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.runtime import ValidationFold
from benchmark.industrial.experiments.supervised_pilot.stage_comparison import _payloads
from benchmark.industrial.experiments.supervised_pilot.staged import finish_candidate, fit_heads, prepare_candidate
from fedot_ind.core.optimizer.evaluation.contracts import ExecutionError, ExecutionResult, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_config import DaskEvaluationPlan


def _jobs():
    x = np.random.default_rng(42).standard_normal((30, 1, 96))
    panel = Panel('synthetic', np.arange(len(x)), x, x.mean(axis=(1, 2)))
    folds = tuple(ValidationFold(panel.take(tuple(range(offset, offset + 16))),
                                 panel.take(tuple(range(offset + 16, offset + 22))),
                                 tuple(range(offset + 12, offset + 16))) for offset in (0, 8))
    return _payloads(folds, (), 'cpu', 42)


def _exec(work):
    task, job = work
    result = finish_candidate(job, fit_heads(prepare_candidate(work)), seed=task.seed)
    return ExecutionResult(task.candidate_id, ExecutionStatus.SUCCEEDED, 0., result)


def _plan(jobs):
    return DaskEvaluationPlan(tuple(task for task, _ in jobs), 3, 240, 145)


def test_dispatch_preserves_fit_score_keys_seed_and_classical_unit():
    payloads = _jobs()
    dispatches = pilot.dispatch_folds(payloads)
    assert [len(row.work) for row in dispatches] == [2, 2, 1]
    assert len({key for row in dispatches for key in row.task_ids}) == 5
    for (task, job), row in zip(payloads, dispatches, strict=True):
        assert row.candidate_id == task.candidate_id
        assert all(child.seed == task.seed and part.graph is job.graph and part.recipes is job.recipes
                   for child, part in row.work)
        assert all(a is b for a, b in zip((fold for _, part in row.work for fold in part.folds),
                                          job.folds, strict=True))


def test_fold_adapter_matches_whole_regression_despite_reverse_arrival(monkeypatch):
    policy = replace(training.training_policy(), min_epochs=1, max_epochs=1, width=4, depth=1)
    monkeypatch.setattr(training, 'training_policy', lambda: policy)
    payloads = _jobs()[:1]

    def run(_plan, work, *, on_success, **_):
        rows = tuple(_exec(part) for part in reversed(work))
        for row in rows:
            on_success(row)
        return rows

    monkeypatch.setattr(pilot, 'execute_pilot_stages', run)
    before = training.torch.get_num_threads()
    training.torch.set_num_threads(1)
    accepted = []
    try:
        expected = _exec(payloads[0])
        training._TRAINED.clear()
        actual, = pilot.execute_fold_pilot(_plan(payloads), payloads, session=None, accelerator=None,
                                           on_success=accepted.append)
    finally:
        training._TRAINED.clear()
        training.torch.set_num_threads(before)
    assert accepted == [actual]
    assert actual.candidate_id == expected.candidate_id
    assert actual.value['loss'] == pytest.approx(expected.value['loss'], abs=1e-8)
    for a, b in zip(actual.value['folds'], expected.value['folds'], strict=True):
        assert a['keys'] == b['keys']
        np.testing.assert_allclose(a['predictions'], b['predictions'], atol=1e-8, rtol=0.)


@pytest.mark.parametrize('bad_status', [ExecutionStatus.TIMED_OUT, ExecutionStatus.FAILED])
def test_partial_evaluation_never_reports_success(monkeypatch, bad_status):
    payloads = _jobs()[:1]

    def run(_plan, work, *, on_success, **_):
        good = ExecutionResult(work[0][0].candidate_id, ExecutionStatus.SUCCEEDED, 1., {})
        bad = ExecutionResult(work[1][0].candidate_id, bad_status, 3., error=ExecutionError('Failure', 'unit failed'))
        on_success(good)
        return good, bad

    monkeypatch.setattr(pilot, 'execute_pilot_stages', run)
    accepted = []
    result, = pilot.execute_fold_pilot(_plan(payloads), payloads, session=None, accelerator=None,
                                       on_success=accepted.append)
    assert result.candidate_id == payloads[0][0].candidate_id
    assert result.status is bad_status and result.value is None and not accepted


def test_join_rejects_receipt_from_another_fold():
    row, = pilot.dispatch_folds(_jobs()[:1])
    keys = row.work[0][1].folds[0].score.rows.tolist()
    records = {key: ExecutionResult(key, ExecutionStatus.SUCCEEDED, 0., {'folds': [{'keys': keys}]})
               for key in row.task_ids}
    result = pilot.assemble(row, records, 5.)
    assert result.status is ExecutionStatus.FAILED and result.error.error_type == 'FoldMismatch'


def test_fold_adapter_rejects_a_longer_batch_deadline_than_a_graph():
    jobs = _jobs()
    with pytest.raises(ValueError, match='shared deadline'):
        pilot.execute_fold_pilot(replace(_plan(jobs), total_timeout_seconds=241), jobs,
                                 session=None, accelerator=None)


def test_deadline_counts_only_complete_graphs_and_clips_slot_occupancy():
    run = dict(stages=[dict(accelerator_mib=8192, execution_seconds=8.),
                       dict(accelerator_mib=8192, execution_seconds=5.),
                       dict(accelerator_mib=0, execution_seconds=2.)],
               stage_end_seconds=[10., 8., 7.],
               completed_seconds={'ready': 6., 'late': 10.1},
               candidates=[dict(status=ExecutionStatus.SUCCEEDED), dict(status=ExecutionStatus.SUCCEEDED),
                           dict(status=ExecutionStatus.TIMED_OUT)])
    result = pilot.summary(run, 9., fixed=False)
    assert result['completed_within_budget'] == 1
    assert result['last_evaluation_seconds'] == 6.
    assert result['seconds_with_slots'] == [2., 2., 5.]
    assert result['tail_below_full_seconds'] == 1.
