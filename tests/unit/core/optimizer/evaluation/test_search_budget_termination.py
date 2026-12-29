from datetime import timedelta
from types import SimpleNamespace

import pytest
from hypothesis import given, strategies as st

from fedot_ind.core.optimizer.evaluation.budget import (
    CandidateBudgetExhausted, SearchBudgetExhausted, SearchStopReason, search_deadline_reached,
)
from tests.unit.core.optimizer.evaluation.test_dispatcher import _dispatcher, _individual, _size


@given(st.floats(min_value=0, max_value=1e8, allow_nan=False, allow_infinity=False),
       st.floats(min_value=0, max_value=1e8, allow_nan=False, allow_infinity=False))
def test_deadline_is_monotonic_in_elapsed_time(first, second):
    early, late = sorted((first, second))
    assert not search_deadline_reached(None, late)
    if search_deadline_reached(600, early):
        assert search_deadline_reached(600, late)


def test_no_reproduction_retries_or_preparation_after_search_deadline():
    timer = SimpleNamespace(timeout=timedelta(seconds=600), seconds_from_start=0.)
    dispatcher = _dispatcher()
    evaluate = dispatcher.dispatch(_size, timer)
    assert evaluate([_individual()])
    evaluations = dispatcher.diagnostics_recorder.snapshot().summary
    timer.seconds_from_start = 600.
    for _ in range(4):
        with pytest.raises(SearchBudgetExhausted):
            evaluate([_individual()])
    assert dispatcher.diagnostics_recorder.snapshot().summary == evaluations
    assert dispatcher.evaluation_cache == {}


def test_deadline_exception_does_not_escape_initial_no_result_failure_path():
    timer = SimpleNamespace(timeout=timedelta(seconds=600), seconds_from_start=601.)
    dispatcher = _dispatcher()
    evaluate = dispatcher.dispatch(_size, timer)
    assert evaluate([_individual()]) == []
    assert dispatcher.last_results[0].error.error_type == 'EvaluationTimeout'


def test_new_dispatch_resets_completed_search_state():
    dispatcher = _dispatcher()
    assert dispatcher.dispatch(_size)([_individual()])
    timer = SimpleNamespace(timeout=timedelta(seconds=600), seconds_from_start=601.)
    assert dispatcher.dispatch(_size, timer)([_individual()]) == []


@pytest.mark.parametrize('limit,winner', [(2, 2), (6, 4), (8, 8), (8, 1)])
def test_candidate_limit_selects_from_completed_evaluations_without_a_partial_generation(tmp_path, limit, winner):
    from fedot.core.pipelines.pipeline_builder import PipelineBuilder
    from golem.core.optimisers.genetic.gp_params import GPAlgorithmParameters
    from golem.core.optimisers.objective import Objective
    from golem.core.optimisers.opt_history_objects.individual import Individual

    from benchmark.industrial.experiments.mutation_planning.runner import _environment
    from fedot_ind.core.optimizer.IndustrialEvoOptimizer import IndustrialEvoOptimizer
    from fedot_ind.core.optimizer.configuration import EvolutionConfig
    from fedot_ind.core.optimizer.evaluation.configuration import EvaluationBackend, EvaluationExecutionConfig

    requirements, params, _ = _environment(
        dict(name='budget', task='regression', operations=['ridge'], initial_chain=['ridge']),
        dict(max_depth=4, max_arity=2))
    requirements.keep_history = True
    requirements.agent_dir = str(tmp_path)
    requirements.timeout = timedelta(seconds=120)

    def graph(i):
        return params.adapter.adapt(PipelineBuilder().add_node('ridge', params={'alpha': float(i)}).build())

    visits = []

    def loss(pipeline):
        visits.append(pipeline.root_node.parameters['alpha'])
        return abs(visits[-1] - winner)

    objective = Objective({'loss': loss})
    optimizer = IndustrialEvoOptimizer(
        objective, [graph(i) for i in range(1, 7)], requirements, params,
        GPAlgorithmParameters(pop_size=6, max_pop_size=6),
        EvolutionConfig(evaluation_execution=EvaluationExecutionConfig(EvaluationBackend.SEQUENTIAL)))
    dispatch = optimizer.eval_dispatcher.dispatch

    def limited_dispatch(objective, timer):
        evaluate = dispatch(objective, timer)

        def submit(population):
            completed = evaluate(population[:limit - len(visits)])
            if len(visits) == limit:
                raise CandidateBudgetExhausted
            return completed
        return submit

    optimizer.eval_dispatcher.dispatch = limited_dispatch
    optimizer.reproducer.reproduce = lambda population, evaluate: evaluate([Individual(graph(i)) for i in range(7, 13)])
    result = optimizer.optimise(objective)
    assert visits == list(range(1, limit + 1))
    assert len(optimizer.completed_evaluations.entries) == limit
    assert optimizer.search_stop_reason is SearchStopReason.CANDIDATE_BUDGET
    assert params.adapter.restore(result[0]).root_node.parameters['alpha'] == winner
    assert optimizer.final_individuals[0].fitness.value == 0
    assert optimizer.current_generation_num == len(optimizer.evaluated_population) == int(limit > 6)
    assert optimizer.history.generations[-1].label == 'final_choices'
