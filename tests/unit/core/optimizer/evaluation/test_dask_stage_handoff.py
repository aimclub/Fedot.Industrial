from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from weakref import ref

import cloudpickle
import pytest

from fedot_ind.core.optimizer.evaluation import dask_executor
from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_config import DaskEvaluationPlan, DaskExecutionConfig
from fedot_ind.core.optimizer.evaluation.dask_stages import AcceleratorBudget, DaskStages, EvaluationStage, LocalStageInput
from fedot_ind.core.optimizer.evaluation.executors import CancellationToken


class WorkerLost(RuntimeError):
    pass


class _FitState:
    pass


@pytest.fixture
def worker(monkeypatch):
    pytest.importorskip('distributed')
    from fedot_ind.core.optimizer.evaluation import dask_bootstrap

    monkeypatch.setattr(dask_bootstrap, 'get_worker',
                        lambda: SimpleNamespace(_industrial_evaluation_manifest='test-digest'))
    return dask_bootstrap.evaluate_on_worker


def _session(monkeypatch, submit, retries=0):
    session = dask_executor.DaskEvaluationSession(1, DaskExecutionConfig(retries=retries))
    session.digest = 'test-digest'
    session.client = SimpleNamespace(submit=submit)
    session.worker_addresses = {'worker-1'}
    monkeypatch.setattr(session, 'available_workers', lambda busy: [] if busy else ['worker-1'])
    return session


def _options(kwargs):
    return {key: kwargs[key] for key in ('defer_output', 'cleanup') if key in kwargs}


def _chain(cleanup=None):
    prepare = EvaluationStage('prepare', lambda value: value + 1)
    fit = EvaluationStage('gpu', lambda value: value * 2, accelerator_mib=128, cleanup=cleanup)
    return DaskStages(((prepare, fit),), AcceleratorBudget(1, 128))


def test_prepared_value_stays_on_disk_through_retry_and_is_removed_on_success(worker, monkeypatch):
    paths = []
    attempts = []

    def submit(function, task, payload, evaluate, digest, path, **kwargs):
        if isinstance(payload, LocalStageInput):
            paths.append(payload.path(Path(path).parent))
            assert paths[-1].is_file()
            if len(paths) == 1:
                future = Mock(status='error')
                future.exception.return_value = WorkerLost('simulated scheduler failure')
                return future
        function(task, payload, evaluate, digest, path, **_options(kwargs))
        return Mock(status='finished')

    def record(attempt):
        attempts.append(attempt)
        assert paths[-1].exists() is (attempt.status is ExecutionStatus.WORKER_FAILED)

    task = EvaluationTask('candidate')
    result, = dask_executor.execute_dask_plan(DaskEvaluationPlan((task,)), (3,), abs, stages=_chain(),
                                              session=_session(monkeypatch, submit, retries=1), on_attempt=record)
    assert result.status is ExecutionStatus.SUCCEEDED and result.value == 8
    assert [a.status for a in attempts] == [ExecutionStatus.WORKER_FAILED, ExecutionStatus.SUCCEEDED]
    assert len(paths) == 2 and paths[0] == paths[1]


@pytest.mark.parametrize('cancel', (False, True))
def test_stopped_continuation_records_candidate_attempt_but_not_unsubmitted_stage(worker, monkeypatch, cancel):
    attempts, stages, stage_paths = [], [], []
    token = CancellationToken()
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(dask_executor, 'monotonic', lambda: clock.now)
    monkeypatch.setattr(dask_executor, 'sleep', lambda _: None)

    def submit(function, task, payload, evaluate, digest, path, **kwargs):
        assert not isinstance(payload, LocalStageInput), 'A stopped continuation must never be submitted'
        function(task, payload, evaluate, digest, path, **_options(kwargs))
        stage_paths.append(LocalStageInput(0).path(Path(path).parent))
        return Mock(status='finished')

    def on_stage(stage):
        stages.append(stage)
        if cancel:
            token.cancel()
        else:
            clock.now = 2.

    def on_attempt(attempt):
        attempts.append(attempt)
        assert not stage_paths[0].exists()

    plan = DaskEvaluationPlan((EvaluationTask('candidate'),), candidate_timeout_seconds=1.)
    result, = dask_executor.execute_dask_plan(plan, (3,), abs, stages=_chain(),
                                              session=_session(monkeypatch, submit), cancellation=token,
                                              on_stage=on_stage, on_attempt=on_attempt)
    expected = ExecutionStatus.CANCELLED if cancel else ExecutionStatus.TIMED_OUT
    assert result.status is expected
    assert [(a.worker, a.status) for a in attempts] == [('worker-1', expected)]
    assert [(s.stage, s.status) for s in stages] == [('prepare', ExecutionStatus.SUCCEEDED)]


@pytest.mark.parametrize('exclude, total, clocks, status', [
    (True, 900, (), ExecutionStatus.SUCCEEDED),
    (False, 900, (), ExecutionStatus.TIMED_OUT),
    (True, 750, (), ExecutionStatus.TIMED_OUT),
    (False, 900, (800,), ExecutionStatus.SUCCEEDED),
    (False, 900, (752,), ExecutionStatus.TIMED_OUT),
    (True, 900, (3,), ExecutionStatus.SUCCEEDED),
    (True, 750, (800,), ExecutionStatus.TIMED_OUT),
])
def test_gpu_wait_only_pauses_opted_in_candidate_clock(worker, monkeypatch, exclude, total, clocks, status):
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(dask_executor, 'monotonic', lambda: clock.now)
    monkeypatch.setattr(dask_executor, 'sleep', lambda _: None)
    monkeypatch.setattr('fedot_ind.core.optimizer.evaluation.executors.monotonic', lambda: clock.now)
    select = dask_executor.next_ready
    stages = []

    def queue(pending, *args, **kwargs):
        if pending[0].stage.accelerator_mib and clock.now < 750:
            clock.now += 750.
            return None
        return select(pending, *args, **kwargs)

    def submit(function, task, payload, evaluate, digest, path, **kwargs):
        function(task, payload, evaluate, digest, path, **_options(kwargs))
        clock.now += 1.
        return Mock(status='finished')

    monkeypatch.setattr(dask_executor, 'next_ready', queue)
    plan = DaskEvaluationPlan((EvaluationTask('candidate'),), candidate_timeout_seconds=720.,
                              total_timeout_seconds=total, exclude_accelerator_queue=exclude,
                              task_timeout_seconds=clocks)
    session = _session(monkeypatch, submit)
    monkeypatch.setattr(session, 'interrupt_worker', lambda address, future: None)
    result, = dask_executor.execute_dask_plan(plan, (3,), abs, stages=_chain(),
                                              session=session, on_stage=stages.append)
    assert result.status is status
    if status is ExecutionStatus.SUCCEEDED:
        assert result.value == 8 and result.duration_seconds == 752.
        assert stages[-1].queue_seconds == 750.
    elif clocks == (752,):
        assert stages[-1].status is ExecutionStatus.TIMED_OUT
    else:
        assert len(stages) == 1


def test_fit_failure_unwinds_before_worker_cleanup_and_receipt(worker, tmp_path):
    path = tmp_path / '1.result'
    references = []

    def fail(_):
        fit_state = _FitState()
        references.append(ref(fit_state))
        raise ValueError('fit failed')

    def cleanup():
        assert len(references) == 1 and references[0]() is None
        assert not path.exists()

    worker(EvaluationTask('candidate'), None, fail, 'test-digest', path, cleanup=cleanup)
    result = cloudpickle.loads(path.read_bytes())
    assert result.status is ExecutionStatus.FAILED
    assert result.error.error_type == 'ValueError'


def test_failed_cleanup_restarts_owned_worker_before_releasing_gpu_reservation(worker, monkeypatch):
    releases, attempts = [], []

    def cleanup():
        raise RuntimeError('allocator unavailable')

    def submit(function, task, payload, evaluate, digest, path, **kwargs):
        future = Mock(status='finished')
        try:
            function(task, payload, evaluate, digest, path, **_options(kwargs))
        except Exception as error:
            future.status = 'error'
            future.exception.return_value = error
        return future

    session = _session(monkeypatch, submit, retries=1)
    monkeypatch.setattr(session, 'interrupt_worker', lambda address, future: releases.append(address))
    plan = DaskEvaluationPlan((EvaluationTask('candidate'),))
    result, = dask_executor.execute_dask_plan(plan, (3,), abs, stages=_chain(cleanup), session=session,
                                              on_attempt=attempts.append)
    assert releases == ['worker-1']
    assert [a.status for a in attempts] == [ExecutionStatus.WORKER_FAILED]
    assert result.error.error_type == 'StageCleanupError'
