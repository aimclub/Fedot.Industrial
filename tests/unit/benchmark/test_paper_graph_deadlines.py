"""Adaptive TSER clocks do not change Dask task ordering or fixed campaign budgets."""
from contextlib import nullcontext
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from benchmark.industrial.experiments.paper_series import campaign, search_recovery, supervised, worker_cache
from benchmark.industrial.experiments.paper_series.budget import tser_budget
from benchmark.industrial.experiments.paper_series.graph_deadlines import GraphClock, GraphLimitPolicy
from benchmark.industrial.experiments.paper_series.locks import save
from benchmark.industrial.experiments.paper_series.tser_scaling import TserExecution
from benchmark.industrial.experiments.supervised_pilot import execution, search_journal, staged
from benchmark.industrial.experiments.supervised_pilot.search_journal import SearchJournal
from benchmark.industrial.experiments.supervised_pilot.space import Branch, Graph, QUANTILE_RIDGE
from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask, ExecutionResult, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_config import DaskEvaluationPlan, DaskExecutionConfig


def receipt():
    recipes = dict(development_sha256='train', recipes={})
    calibration = dict(development_sha256='train', results=[], stages=[])
    for head, seconds in [('tser_resnet', 1700.5), ('tser_inception', 90.), ('cnn2d_regressor', 6400.)]:
        recipes['recipes'][head] = dict(learning_rate=.001, batch_size=128)
        key = head + '-0.001-128'
        calibration['results'].append(dict(candidate_id=key, status='succeeded', error=None))
        for stage, cost in [('prepare', 20.), ('neural', seconds)]:
            calibration['stages'].append(dict(candidate_id=key, stage=stage, status='succeeded',
                                              execution_seconds=cost, queue_seconds=99999.))
    calibration['stages'].extend([dict(candidate_id='tser_resnet-0.001-16', stage='neural',
                                       status='succeeded', execution_seconds=50000.),
                                  dict(candidate_id='tser_resnet-0.001-128', stage='neural',
                                       status='worker_failed', execution_seconds=50000.)])
    return recipes, calibration


def test_only_selected_recipe_service_time_is_charged_once_per_branch():
    policy = GraphLimitPolicy()
    clock = GraphClock.from_train(policy, *receipt())
    ridge = Branch(QUANTILE_RIDGE)
    slow, fast = Branch(('tser_resnet',)), Branch(('tser_inception',))
    cnn = Branch(('recurrence_image', 'cnn2d_regressor'))
    assert clock.seconds(Graph.of([ridge])) == clock.seconds(Graph.of([ridge, fast])) == 720
    assert clock.seconds(Graph.of([slow])) == 2581
    assert clock.seconds(Graph.of([slow, cnn, ridge])) == 12211
    assert replace(clock, policy=GraphLimitPolicy(cap_seconds=800)).seconds(Graph.of([slow])) == 800
    assert tser_budget(calibration=True).candidate_seconds is None


@pytest.mark.parametrize('bad', ['missing', 'status', 'duplicate', 'split', 'profile', 'recipe', 'nan', 'negative'])
def test_clock_rejects_mismatched_train_receipt(bad):
    recipes, calibration = receipt()
    stages = calibration['stages']
    if bad == 'missing':
        stages.pop(0)
    elif bad == 'duplicate':
        stages.append(stages[0])
    elif bad == 'status':
        calibration['results'][0]['status'] = 'timed_out'
    elif bad == 'split':
        calibration['development_sha256'] = 'changed'
    elif bad == 'recipe':
        recipes['recipes'].pop('tser_inception')
    elif bad == 'profile':
        calibration['tser_execution'] = dict(slots=3)
    else:
        stages[0]['execution_seconds'] = float('nan') if bad == 'nan' else -1.
    with pytest.raises(ValueError):
        GraphClock.from_train(GraphLimitPolicy(), recipes, calibration)


@pytest.mark.parametrize('kwargs', [dict(cap_seconds=719), dict(cap_seconds=900.), dict(factor=True),
                                    dict(factor=.999), dict(factor=float('inf')), dict(factor=float('nan'))])
def test_config_has_finite_bounds(kwargs):
    with pytest.raises(ValueError):
        GraphLimitPolicy(**kwargs)


@pytest.mark.parametrize('limits', [[720], (720, 721), (True,), (float('nan'),), (0,), (None,)])
def test_dask_requires_an_immutable_aligned_deadline_vector(limits):
    with pytest.raises(ValueError):
        DaskEvaluationPlan((EvaluationTask('g'),), task_timeout_seconds=limits)


def test_resumed_batch_only_gets_the_clocks_for_missing_tasks(monkeypatch, tmp_path):
    recipes, calibration = receipt()
    clock = GraphClock.from_train(GraphLimitPolicy(), recipes, calibration)
    session = SimpleNamespace(config=DaskExecutionConfig(), max_workers=3)
    monkeypatch.setattr(execution, 'read_development', lambda *a: (SimpleNamespace(dataset='train'),
                                                                   dict(classes=[], inner=[])))
    calls = []

    def submit(plan, payloads, **opts):
        assert plan.exclude_accelerator_queue and plan.total_timeout_seconds is None
        assert plan.candidate_clocks() == {t.candidate_id: clock.seconds(job.graph) for t, job in payloads}
        calls.append(plan.candidate_clocks())
        results = []
        for task in plan.tasks:
            result = ExecutionResult(task.candidate_id, ExecutionStatus.SUCCEEDED, 3., dict(loss=1.))
            opts['on_success'](result)
            results.append(result)
            if len(calls) == 1 and len(results) == 6:
                raise KeyboardInterrupt
        return results

    monkeypatch.setattr(staged, 'execute_pilot_stages', submit)
    journal = SearchJournal(tmp_path / 'checkpoint', '1' * 64)

    def run(current):
        return execution.search(session, None, tmp_path, tser_budget(), 42, 'train', recipes, regression=True,
                                journal=journal, expanded=True, graph_clock=current,
                                accelerator=TserExecution(2).accelerator())

    with pytest.raises(KeyboardInterrupt):
        run(clock)
    with pytest.raises(ValueError, match='incompatible'):
        run(replace(clock, policy=GraphLimitPolicy(factor=2.)))
    result = run(clock)
    assert result['status'] == 'complete'
    assert list(calls[1]) == list(calls[0])[6:]
    assert result['generations'][0]['candidate_limits'] == calls[0]
    assert len(set(calls[0].values())) > 1
    assert result['graph_clock']['policy'] == asdict(clock.policy)
    before = len(calls)
    assert run(clock)['winner'] == result['winner']
    assert len(calls) == before


@pytest.mark.parametrize('adaptive', [True, False])
def test_pinned_campaign_selects_clocks_before_starting_workers(tmp_path, monkeypatch, adaptive):
    profile = dict(tser_calibration=asdict(tser_budget(calibration=True)), tser_search=asdict(tser_budget()))
    policy = GraphLimitPolicy(factor=2., cap_seconds=36000)
    if adaptive:
        profile['tser_graph_limits'] = asdict(policy)
    plan = dict(profile=profile, runtime='runtime', tser={'Example': {}}, inputs={})
    output = tmp_path / 'tser' / 'Example'
    output.mkdir(parents=True)
    pin = save(tmp_path / 'plan.json', plan)
    role = save(output / 'roles.json', dict(development='train'))
    recipes, calibration = receipt()
    save(output / 'recipes.json', recipes)
    save(output / 'calibration.json', calibration)
    save(output / 'calibration-seal.json', campaign.calibration_seal(output, pin, role))
    monkeypatch.setattr(campaign.os, 'umask', lambda *_: None)
    monkeypatch.setattr(search_journal, 'runtime_revision', lambda: 'runtime')
    monkeypatch.setattr(worker_cache, 'worker_caches', lambda: nullcontext(None))
    monkeypatch.setattr(worker_cache, 'verify_indexes', lambda *_: None)
    monkeypatch.setattr(supervised, 'DaskEvaluationSession', lambda *_: nullcontext(None))
    monkeypatch.setattr(search_recovery, 'tser_journal', lambda *_: SimpleNamespace(log_stage=None))
    monkeypatch.setattr(execution, 'search', lambda *args, **kwargs: kwargs['graph_clock'])
    args = [str(tmp_path), pin, 'search', 'tser', 'Example', role]
    clock = campaign.main(args)
    assert clock == (GraphClock.from_train(policy, recipes, calibration) if adaptive else None)
    execution.write_record(output / 'calibration.json', dict(changed=True))
    with pytest.raises(ValueError, match='Changed TSER calibration'):
        campaign.main(args)
