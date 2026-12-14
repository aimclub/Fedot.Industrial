"""Coordinator finalization must not hold up deadlines or Dask teardown."""

from pathlib import Path
from threading import Event, current_thread
from time import sleep
from types import SimpleNamespace
from unittest.mock import Mock

import cloudpickle
import pytest

from fedot_ind.core.optimizer.evaluation import dask_executor as module, executors
from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask, ExecutionError, ExecutionResult, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_config import DaskEvaluationPlan, DaskExecutionConfig
from fedot_ind.core.optimizer.evaluation.dask_stages import DaskStages, EvaluationStage


class _ControlledSession(module.DaskEvaluationSession):
    def __init__(self, workers, held):
        super().__init__(workers, DaskExecutionConfig())
        self.worker_addresses = {f'worker-{i}' for i in range(workers)}
        self.client = SimpleNamespace(submit=self.submit, cancel=Mock())
        self.held = held
        self.submissions = {}
        self.interrupt_worker = Mock()
        self.close = Mock()

    def __enter__(self):
        return self

    def available_workers(self, busy):
        return sorted(self.worker_addresses - set(busy))

    def submit(self, function, task, payload, evaluate, digest, path, **kwargs):
        future = Mock(status='pending')
        future.done.return_value = False
        uid = task.candidate_id
        self.submissions[uid] = future, Path(path), payload
        if uid not in self.held:
            self.publish(uid)
        return future

    def publish(self, uid):
        future, path, value = self.submissions[uid]
        path.write_bytes(cloudpickle.dumps(ExecutionResult(uid, ExecutionStatus.SUCCEEDED, 0., value=value)))
        future.status = 'finished'
        future.done.return_value = True


@pytest.fixture
def clock(monkeypatch):
    pytest.importorskip('distributed')
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(module, 'monotonic', lambda: clock.now)
    monkeypatch.setattr(executors, 'monotonic', lambda: clock.now)
    return clock


def _plan(ids, finalize, workers, **timeouts):
    tasks = tuple(EvaluationTask(uid) for uid in ids)
    return (DaskEvaluationPlan(tasks, max_workers=workers, **timeouts),
            DaskStages(((EvaluationStage('predict', abs),),) * len(ids), finalize=finalize))


def test_finalizer_failure_is_not_retried_and_outcomes_keep_plan_order(clock):
    session = _ControlledSession(2, {'first'})
    session.config = DaskExecutionConfig(retries=2)
    attempts = []

    def finalize(source, receipt):
        if source == 'second':
            raise ValueError('incomplete prediction')
        return receipt.upper()

    def on_attempt(attempt):
        attempts.append(attempt)
        if attempt.candidate_id == 'second':
            session.publish('first')

    ids = ('first', 'second')
    plan, stages = _plan(ids, finalize, 2)
    first, second = module.execute_dask_plan(plan, ids, abs, stages=stages, session=session, on_attempt=on_attempt)

    assert (first.candidate_id, first.status, first.value) == ('first', ExecutionStatus.SUCCEEDED, 'FIRST'), first.error
    assert (second.candidate_id, second.status) == ('second', ExecutionStatus.FAILED)
    assert second.error == ExecutionError('ValueError', 'incomplete prediction')
    assert [(a.candidate_id, a.number) for a in attempts] == [('second', 1), ('first', 1)]


@pytest.mark.parametrize('coordinator', [False, True])
@pytest.mark.parametrize('journal_fails', [False, True])
def test_terminal_success_is_published_only_after_attempt_is_recorded(clock, coordinator, journal_fails):
    session = _ControlledSession(1, set())
    task = EvaluationTask('one')
    plan = DaskEvaluationPlan((task,))
    stages = None
    expected = 'receipt'
    if coordinator:
        expected = 'RECEIPT'
        _, stages = _plan(('one',), lambda _, receipt: receipt.upper(), 1)
    events = []

    def record(attempt):
        events.append(('attempt', attempt.candidate_id, attempt.status))
        if journal_fails:
            raise OSError('attempt journal is unavailable')

    def publish(result):
        events.append(('success', result.candidate_id, result.status))

    result, = module.execute_dask_plan(plan, ('receipt',), abs, session=session, stages=stages,
                                       on_attempt=record, on_success=publish)

    assert events[:1] == [('attempt', 'one', ExecutionStatus.SUCCEEDED)]
    if journal_fails:
        assert len(events) == 1
        assert result.status is ExecutionStatus.WORKER_FAILED
        assert result.error == ExecutionError('OSError', 'attempt journal is unavailable')
    else:
        assert events[1:] == [('success', 'one', ExecutionStatus.SUCCEEDED)]
        assert result.status is ExecutionStatus.SUCCEEDED
        assert result.value == expected


@pytest.mark.parametrize('coordinator', [False, True])
@pytest.mark.parametrize('stop', ['cancel', 'candidate', 'total'])
def test_attempt_observer_cannot_publish_past_either_deadline(clock, coordinator, stop):
    session = _ControlledSession(1, set())
    token = executors.CancellationToken()
    publish = Mock()
    attempts = []
    plan, staged = _plan(('one',), lambda _, receipt: receipt, 1,
                         candidate_timeout_seconds=1. if stop == 'candidate' else 2.,
                         total_timeout_seconds=1. if stop == 'total' else 2.)

    def record(attempt):
        attempts.append(attempt)
        if stop == 'cancel':
            token.cancel()
        else:
            clock.now = 1.

    result, = module.execute_dask_plan(plan, ('receipt',), abs, session=session,
                                       stages=staged if coordinator else None, cancellation=token,
                                       on_attempt=record, on_success=publish)

    assert len(attempts) == 1
    assert attempts[0].status is ExecutionStatus.SUCCEEDED
    assert result.status is (ExecutionStatus.CANCELLED if stop == 'cancel' else ExecutionStatus.TIMED_OUT)
    assert result.candidate_id == 'one'
    assert result.value is None
    assert result.error is not None
    publish.assert_not_called()


def test_slow_finalizer_does_not_block_independent_candidate_deadlines(clock, monkeypatch):
    session = _ControlledSession(1, {'slow-worker'})
    started, interrupted = Event(), Event()
    attempts, threads = [], []

    def finalize(source, receipt):
        if source == 'slow-finalizer':
            threads.append(current_thread())
            started.set()
            assert interrupted.wait(5), 'A running worker was not interrupted while finalization was in progress'
        return receipt.upper()

    def interrupt(worker, future):
        assert future is session.submissions['slow-worker'][0]
        assert attempts[0].candidate_id == 'slow-finalizer'
        interrupted.set()

    def tick(_):
        if 'slow-worker' not in session.submissions:
            clock.now = .25
        elif started.is_set() and clock.now < 1:
            clock.now = 1.
        elif attempts and clock.now == 1:
            clock.now = 1.25
        sleep(.001)

    ids = ('slow-finalizer', 'slow-worker', 'good')
    plan, stages = _plan(ids, finalize, 1, candidate_timeout_seconds=1.)
    monkeypatch.setattr(module, 'sleep', tick)
    session.interrupt_worker.side_effect = interrupt

    results = module.execute_dask_plan(plan, ids, abs, stages=stages, session=session, on_attempt=attempts.append)

    assert [r.candidate_id for r in results] == list(ids)
    assert [r.status for r in results] == [ExecutionStatus.TIMED_OUT, ExecutionStatus.TIMED_OUT,
                                           ExecutionStatus.SUCCEEDED], [r.error for r in results]
    assert [r.value for r in results] == [None, None, 'GOOD']
    assert [r.duration_seconds for r in results[:2]] == [1., 1.]
    assert [(a.candidate_id, a.status) for a in attempts] == [(r.candidate_id, r.status) for r in results]
    session.interrupt_worker.assert_called_once()
    session.close.assert_not_called()
    assert len(threads) == 1 and not threads[0].is_alive()


@pytest.mark.parametrize(('borrowed', 'status'), [(True, ExecutionStatus.CANCELLED),
                                                  (False, ExecutionStatus.TIMED_OUT)])
def test_stop_discards_queued_finalization_and_stops_workers_before_join(clock, monkeypatch, caplog, borrowed, status):
    session = _ControlledSession(2, {'queued', 'running'})
    token = executors.CancellationToken()
    started, cleaned = Event(), Event()
    attempts, stage_receipts, threads, invoked = [], [], [], []

    def finalize(source, receipt):
        invoked.append(source)
        if source == 'first':
            threads.append(current_thread())
            started.set()
            assert cleaned.wait(5), 'Dask teardown waited for the finalizer'
            raise ValueError('late finalization error')
        return receipt

    def tick(_):
        if started.is_set():
            if not session.submissions['queued'][0].done():
                session.publish('queued')
            elif session.submissions['queued'][0].release.called:
                if borrowed:
                    token.cancel()
                else:
                    clock.now = 2.
        sleep(.001)

    def confirm_cleanup():
        assert started.is_set() and threads[0].is_alive()
        assert len(attempts) == 3 and all(a.status is status for a in attempts)
        cleaned.set()

    monkeypatch.setattr(module, 'sleep', tick)
    if borrowed:
        session.interrupt_worker.side_effect = lambda worker, future: confirm_cleanup()
    else:
        monkeypatch.setattr(module, 'DaskEvaluationSession', lambda *args, **kwargs: session)
        session.close.side_effect = confirm_cleanup
    ids = ('first', 'running', 'queued')
    plan, stages = _plan(ids, finalize, 2, total_timeout_seconds=2.)

    results = module.execute_dask_plan(plan, ids, abs, stages=stages, cancellation=token,
                                       session=session if borrowed else None, on_attempt=attempts.append,
                                       on_stage=stage_receipts.append)

    assert [(r.candidate_id, r.status, r.value) for r in results] == [(uid, status, None) for uid in ids]
    assert [s.candidate_id for s in stage_receipts if s.status is ExecutionStatus.SUCCEEDED] == ['first', 'queued']
    if not borrowed:
        assert stage_receipts[0].execution_seconds == 0.
    assert invoked == ['first'] and not threads[0].is_alive()
    assert 'Discarded finalizer for candidate first failed' in caplog.text
    assert 'ValueError: late finalization error' in caplog.text
    if borrowed:
        session.interrupt_worker.assert_called_once()
        session.close.assert_not_called()
    else:
        session.client.cancel.assert_called_once_with(session.submissions['running'][0], force=True)
        session.close.assert_called_once()
