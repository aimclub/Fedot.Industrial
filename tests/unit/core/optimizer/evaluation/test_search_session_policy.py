from types import SimpleNamespace
from contextlib import contextmanager

import pytest

from fedot_ind.core.optimizer.evaluation import dask_dispatcher as module, executors
from fedot_ind.core.optimizer.evaluation.configuration import EvaluationBackend, EvaluationExecutionConfig
from fedot_ind.core.optimizer.evaluation.dask_config import DaskExecutionConfig, DaskLifecycle, DaskEvaluationPlan, parse_dask_config
from fedot_ind.core.optimizer.evaluation.dask_dispatcher import DaskEvaluationDispatcher, dask_session_scope
from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_executor import DaskCleanupError
from fedot_ind.core.optimizer.evaluation.executors import CancellationToken


@pytest.mark.parametrize('value', list(DaskLifecycle))
def test_lifecycle_round_trip(value):
    config = DaskExecutionConfig(lifecycle=value)
    assert parse_dask_config(config.to_record()) == config


def test_json_lifecycle_reaches_evolution_config():
    from fedot_ind.core.optimizer.configuration import normalize_evolution_config
    config = normalize_evolution_config({'evaluation_execution': {'backend': 'dask', 'dask': {'lifecycle': 'search'}}})
    assert config.evaluation_execution.dask.lifecycle is DaskLifecycle.SEARCH


def test_explicit_caller_session_is_not_adopted_or_closed():
    from fedot_ind.core.optimizer.evaluation.dask_executor import DaskEvaluationSession
    config = DaskExecutionConfig(lifecycle=DaskLifecycle.SEARCH)
    session = DaskEvaluationSession(1, config)
    session.client = SimpleNamespace(status='running')
    dispatcher = DaskEvaluationDispatcher.__new__(DaskEvaluationDispatcher)
    dispatcher.config = EvaluationExecutionConfig(EvaluationBackend.DASK, dask=config)
    with dask_session_scope(session):
        with dispatcher.search_scope():
            assert dispatcher._search_session(DaskEvaluationPlan((EvaluationTask('one'),))) is session
            assert dispatcher._search_resources.session is None
    assert session.client.status == 'running'


def test_public_optimizer_owns_scope_even_when_search_raises():
    from fedot_ind.core.optimizer.IndustrialEvoOptimizer import IndustrialEvoOptimizer
    from fedot_ind.core.optimizer.domain import EvolutionPhase
    events = []

    @contextmanager
    def scope():
        events.append('enter')
        try:
            yield
        finally:
            events.append('close')

    optimizer = IndustrialEvoOptimizer.__new__(IndustrialEvoOptimizer)
    optimizer.eval_dispatcher = SimpleNamespace(search_scope=scope)
    optimizer.evolution_state = SimpleNamespace(phase=EvolutionPhase.COMPLETED)

    def fail(objective):
        events.append('search')
        raise RuntimeError('search failure')

    optimizer._optimise = fail
    with pytest.raises(RuntimeError, match='search failure'):
        optimizer.optimise(lambda graph: None)
    assert events == ['enter', 'search', 'close']


def test_lazy_startup_cannot_receive_an_extra_batch_budget(monkeypatch):
    clock, closed = [0.], []

    class Session:
        def __init__(self, *args, **kwargs):
            assert kwargs['startup_timeout'] == 4

        def __enter__(self):
            clock[0] += 5
            return self

        def __exit__(self, *args):
            closed.append(True)

    monkeypatch.setattr(module, 'DaskEvaluationSession', Session)
    monkeypatch.setattr(module, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(executors, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(module, 'execute_dask_plan', lambda *a, **k: pytest.fail('expired budget executed'))
    dispatcher = DaskEvaluationDispatcher.__new__(DaskEvaluationDispatcher)
    dispatcher.config = EvaluationExecutionConfig(EvaluationBackend.DASK,
                                                  dask=DaskExecutionConfig(lifecycle=DaskLifecycle.SEARCH))
    dispatcher.cancellation = CancellationToken()
    with dispatcher.search_scope():
        result, = dispatcher._execute_plan(DaskEvaluationPlan((EvaluationTask('one'),), total_timeout_seconds=4), [1])
    assert result.status.value == 'timed_out' and closed == [True]


@pytest.mark.parametrize(('scenario', 'expected', 'error_type'), [
    ('before', ExecutionStatus.CANCELLED, 'Cancelled'),
    ('during', ExecutionStatus.CANCELLED, 'Cancelled'),
    ('cancel_and_timeout', ExecutionStatus.CANCELLED, 'Cancelled'),
    ('startup_returns_after_cancel', ExecutionStatus.CANCELLED, 'Cancelled'),
    ('timeout', ExecutionStatus.TIMED_OUT, 'EvaluationTimeout'),
    ('worker_failed', ExecutionStatus.WORKER_FAILED, 'RuntimeError'),
])
def test_search_startup_preserves_stop_reason_without_dispatch(monkeypatch, scenario, expected, error_type):
    clock = [0.]
    launches = []
    closed = []
    token = CancellationToken()
    if scenario == 'before':
        token.cancel()

    @contextmanager
    def session(*args, **kwargs):
        launches.append(kwargs['startup_timeout'])
        if scenario in ('cancel_and_timeout', 'timeout'):
            clock[0] = 4.
        if scenario in ('during', 'cancel_and_timeout', 'startup_returns_after_cancel'):
            token.cancel()
        if scenario in ('during', 'cancel_and_timeout'):
            raise InterruptedError('Dask startup cancelled')
        if scenario in ('worker_failed', 'timeout'):
            raise RuntimeError('Dask could not start')
        yield object()
        closed.append(True)

    monkeypatch.setattr(module, 'DaskEvaluationSession', session)
    monkeypatch.setattr(module, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(executors, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(module, 'execute_dask_plan', lambda *a, **k: pytest.fail('stopped plan was submitted'))
    dispatcher = DaskEvaluationDispatcher.__new__(DaskEvaluationDispatcher)
    dispatcher.config = EvaluationExecutionConfig(EvaluationBackend.DASK,
                                                  dask=DaskExecutionConfig(lifecycle=DaskLifecycle.SEARCH))
    dispatcher.cancellation = token
    plan = DaskEvaluationPlan(tuple(EvaluationTask(uid) for uid in ('one', 'two')), total_timeout_seconds=4.)

    with dispatcher.search_scope():
        results = dispatcher._execute_plan(plan, (1, 2))
        assert dispatcher.last_dask_attempts == ()

    assert tuple(row.candidate_id for row in results) == ('one', 'two')
    assert all(row.status is expected and row.error.error_type == error_type for row in results)
    assert launches == ([] if scenario == 'before' else [4.])
    assert closed == ([True] if scenario == 'startup_returns_after_cancel' else [])


def test_search_startup_passes_remaining_budget_and_keeps_cleanup_failure_fatal(monkeypatch):
    clock = [0.]
    closed = []
    token = CancellationToken()

    @contextmanager
    def session(*args, **kwargs):
        clock[0] += 1.5
        yield 'search session'
        closed.append(True)

    def execute(plan, jobs, evaluator, *, session, **kwargs):
        assert plan.total_timeout_seconds == 2.5
        assert plan.candidate_timeout_seconds == 3.
        assert jobs == (1,)
        assert session == 'search session'
        return ('executed',)

    monkeypatch.setattr(module, 'DaskEvaluationSession', session)
    monkeypatch.setattr(module, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(executors, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(module, 'execute_dask_plan', execute)
    monkeypatch.setattr(module, '_GraphEvaluator', lambda *a: None)
    dispatcher = DaskEvaluationDispatcher.__new__(DaskEvaluationDispatcher)
    dispatcher.config = EvaluationExecutionConfig(EvaluationBackend.DASK,
                                                  dask=DaskExecutionConfig(lifecycle=DaskLifecycle.SEARCH))
    dispatcher.cancellation = token
    dispatcher._adapter = dispatcher._objective_eval = dispatcher._cleanup = dispatcher._post_eval_callback = None
    plan = DaskEvaluationPlan((EvaluationTask('one'),), total_timeout_seconds=4., candidate_timeout_seconds=3.)
    with dispatcher.search_scope():
        assert dispatcher._execute_plan(plan, (1,)) == ('executed',)
    assert closed == [True]

    def fail_cleanup(*args, **kwargs):
        token.cancel()
        raise DaskCleanupError('Dask shutdown could not be confirmed')

    monkeypatch.setattr(module, 'DaskEvaluationSession', fail_cleanup)
    with dispatcher.search_scope(), pytest.raises(DaskCleanupError, match='shutdown could not be confirmed'):
        dispatcher._execute_plan(plan, (1,))


@pytest.mark.parametrize('fail', [False, True])
def test_search_creates_one_lazy_session_and_closes_on_every_exit(monkeypatch, fail):
    import fedot_ind.core.optimizer.evaluation.dask_dispatcher as module
    events = []

    class Session:
        def __init__(self, *a, **k):
            events.append('create')

        def __enter__(self):
            events.append('enter')
            return self

        def __exit__(self, *a):
            events.append('close')

    monkeypatch.setattr(module, 'DaskEvaluationSession', Session)
    dispatcher = DaskEvaluationDispatcher.__new__(DaskEvaluationDispatcher)
    dispatcher.config = EvaluationExecutionConfig(EvaluationBackend.DASK,
                                                  dask=DaskExecutionConfig(lifecycle=DaskLifecycle.SEARCH))
    dispatcher.cancellation = CancellationToken()
    plan = DaskEvaluationPlan((EvaluationTask('one'),))

    def run():
        with dispatcher.search_scope():
            assert not events
            assert dispatcher._search_session(plan) is dispatcher._search_session(plan)
            if fail:
                raise RuntimeError('body')

    if fail:
        with pytest.raises(RuntimeError, match='body'):
            run()
    else:
        run()
    assert events == ['create', 'enter', 'close']
    assert dispatcher._search_resources is None
