from contextlib import nullcontext
from dataclasses import replace

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import dag_runtime, tsc_v3_search, tsc_work_dispatch
from benchmark.industrial.experiments.supervised_pilot.dag import DagNode, SupervisedDag
from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.runtime import ValidationFold
from benchmark.industrial.experiments.supervised_pilot.space import Branch
from benchmark.industrial.experiments.supervised_pilot.staged import PilotAccelerator, _deterministic_cuda_scope
from benchmark.industrial.experiments.supervised_pilot.training import _training_numerics
from benchmark.industrial.experiments.supervised_pilot.tsc_runtime_v3 import TscJob, evaluate_tsc
from benchmark.industrial.experiments.supervised_pilot.tsc_space_v3 import TscGraph, _component_key
from benchmark.industrial.experiments.supervised_pilot.tsc_tuning import NodeOverride, TscRecipe
from benchmark.industrial.experiments.supervised_pilot.tsc_v3_admission import GpuAdmission
from benchmark.industrial.experiments.supervised_pilot.tsc_work_dispatch import (
    TscDaskMode, _assemble, _classical, _partition_reuse, execute_tsc_work, plan_tsc_work,
)
from benchmark.industrial.experiments.supervised_pilot.tsc_work_cache import ReuseCounts, TscWorkCache, fold_key
from benchmark.industrial.experiments.supervised_pilot.tsc_work_timings import TscWorkTimings
from benchmark.industrial.experiments.supervised_pilot.tsc_cpu_packing import CpuBatch, CpuPackingPolicy, pack_cpu_work
from fedot_ind.core.optimizer.evaluation.contracts import (
    EvaluationTask, ExecutionError, ExecutionResult, ExecutionStatus,
)
from fedot_ind.core.optimizer.evaluation.dask_config import DaskEvaluationPlan
from fedot_ind.core.optimizer.evaluation.dask_stages import AcceleratorBudget


@pytest.fixture
def packet():
    rng = np.random.default_rng(42)
    labels = np.tile(['up', 'down'], 15)
    panel = Panel('Planning', np.arange(30), rng.normal(size=(30, 1, 24)), labels)
    # Deliberately retain non-sorted score keys.
    folds = tuple(ValidationFold(panel.take(train), panel.take(score), ()) for train, score in (
        (tuple(range(20)), tuple(range(29, 19, -1))),
        (tuple(range(10, 30)), tuple(range(9, -1, -1))),
    ))
    dag = SupervisedDag((DagNode('input', 'input'), DagNode('feat', 'recurrence_rqa', ('input',)),
                         DagNode('rf', 'pilot_rf', ('feat',))), 'rf')
    linear = Branch(('recurrence_rqa', 'logreg'))
    jobs = tuple(TscJob(TscGraph.of((dag, linear), name), folds, ('down', 'up'), {}, 'cpu')
                 for name in ('mean', 'weighted_mean', 'logistic'))
    return tuple((EvaluationTask(job.graph.key, 42), job) for job in jobs), dag


def test_work_shares_nested_and_outer_components_but_preserves_output_order(packet):
    payloads, _ = packet
    plan = plan_tsc_work(payloads)
    assert plan.component_requests == 28
    assert plan.unique_components == len(plan.work) == 12
    first, second, third = plan.candidates
    for simple, weighted, logistic in zip(first.groups, second.groups, third.groups, strict=True):
        assert simple.references[0] == weighted.references[-1]
        assert weighted.references == logistic.references
        assert len({ref.work_id for row in weighted.references for ref in row}) == 6
    results = {}
    for unit in plan.work:
        payload = tsc_work_dispatch._worker_payload((unit.task, unit))
        assert not hasattr(payload[1].fold.score, 'target')
        assert payload[1].fold.epoch_fit == unit.fold.epoch_fit
        assert payload[1].fold.epoch_validation == unit.fold.epoch_validation
        results[unit.task.candidate_id] = ExecutionResult(
            unit.task.candidate_id, ExecutionStatus.SUCCEEDED, 0., _classical(payload))
    for row in plan.candidates:
        expected = evaluate_tsc(row.task, row.job)
        actual = _assemble(row, results, 0.).value
        assert actual['loss'] == expected['loss']
        assert actual['folds'] == expected['folds']


def test_work_does_not_share_changed_settings_or_a_different_seed(packet):
    payloads, part = packet
    task, job = payloads[2]
    changed = NodeOverride.of(_component_key(part), 2, 'pilot_rf', n_estimators=32)
    new = replace(job, recipe=TscRecipe(job.graph.key, (changed,)))
    planned = plan_tsc_work((*payloads[:2], (task, new)))
    assert planned.unique_components == 18
    with pytest.raises(ValueError, match='same folds, seed'):
        plan_tsc_work((*payloads[:2], (replace(task, seed=123), new)))
    with pytest.raises(ValueError, match='same folds, seed'):
        plan_tsc_work((*payloads[:2], (task, replace(new, folds=tuple(list(job.folds))))))


def test_failure_of_a_shared_unit_prevents_publishing_dependents(packet):
    plan = plan_tsc_work(packet[0])
    ref = plan.candidates[0].groups[0].references[0][0]
    for candidate in plan.candidates:
        others = {ref.work_id: ExecutionResult(ref.work_id, ExecutionStatus.TIMED_OUT, 0.,
                                               error=ExecutionError('Timeout', 'injected'))}
        # Successful values must never be scored if any dependency failed.
        for group in candidate.groups:
            for row in group.references:
                for item in row:
                    others.setdefault(item.work_id, ExecutionResult(item.work_id, ExecutionStatus.SUCCEEDED, 0.))
        result = _assemble(candidate, others, 1.)
        assert result.candidate_id == candidate.task.candidate_id
        assert result.status is ExecutionStatus.TIMED_OUT
        assert result.value is None


def test_neural_split_is_not_enabled_by_the_classical_work_executor(packet):
    payloads, part = packet
    _, original = payloads[0]
    graph = TscGraph.of((part, Branch(('tsc_resnet',))))
    job = replace(original, graph=graph, device='cuda:0')
    task = EvaluationTask(graph.key, 42)
    work = plan_tsc_work(((task, job),))
    assert sum(unit.neural for unit in work.work) == len(job.folds)
    with pytest.raises(ValueError, match='requires an explicit shared CUDA mode'):
        execute_tsc_work(DaskEvaluationPlan((task,), total_timeout_seconds=10), work,
                         session=None, accelerator=None)


@pytest.mark.parametrize(('workers', 'slots', 'memory'), [(1, 2, 200), (2, 1, 200), (2, 2, 199)])
def test_shared_cuda_requires_a_joint_two_slot_budget(packet, workers, slots, memory):
    task, job = packet[0][0]
    work = plan_tsc_work(((task, replace(job, device='cuda:0')),))
    plan = DaskEvaluationPlan((task,), max_workers=workers, total_timeout_seconds=10)
    with pytest.raises(ValueError, match='two GPU slots'):
        execute_tsc_work(plan, work, session=None, accelerator=PilotAccelerator(AcceleratorBudget(slots, memory), 100),
                         mode=TscDaskMode.SHARED_CUDA_DETERMINISTIC)


def test_shared_cuda_marks_neural_stages_as_deterministic(monkeypatch, packet):
    (task, job), *_ = packet[0]
    graph = TscGraph.of((Branch(('tsc_resnet',)),))
    task, job = replace(task, candidate_id=graph.key), replace(job, device='cuda:0', graph=graph)
    work = plan_tsc_work(((task, job),))
    plan = DaskEvaluationPlan((task,), max_workers=2, total_timeout_seconds=10)
    accelerator = PilotAccelerator(AcceleratorBudget(2, 200), 100)

    def fake_execute(inner, payloads, _evaluate, *, stages, **kwargs):
        assert len(stages.chains) == len(job.folds)
        assert stages.accelerator == accelerator.budget
        for chain in stages.chains:
            prepare, neural = chain
            assert prepare.accelerator_mib == 0
            assert neural.accelerator_mib == 100
            assert neural.evaluate.keywords == {'reserve': 100, 'deterministic_cuda': True}
            assert neural.cleanup.args == ('cuda:0',)
        assert stages.worker_payload is tsc_work_dispatch._worker_payload
        return tuple(ExecutionResult(item.candidate_id, ExecutionStatus.TIMED_OUT, 0.,
                                     error=ExecutionError('Timeout', 'injected')) for item in inner.tasks)

    monkeypatch.setattr(tsc_work_dispatch, 'execute_dask_plan', fake_execute)
    (result,) = execute_tsc_work(plan, work, session=None, accelerator=accelerator,
                                 mode=TscDaskMode.SHARED_CUDA_DETERMINISTIC)
    assert result.candidate_id == graph.key
    assert result.status is ExecutionStatus.TIMED_OUT


def test_callbacks_publish_complete_candidates_before_unrelated_work(monkeypatch, packet):
    work = plan_tsc_work(packet[0])
    plan = DaskEvaluationPlan(tuple(row.task for row in work.candidates), total_timeout_seconds=10)
    published = []

    def fake_execute(inner, payloads, evaluate, *, on_success, **kwargs):
        first_deps = {ref.work_id for group in work.candidates[0].groups
                      for refs in group.references for ref in refs}
        pending = []
        for task, unit in sorted(payloads, key=lambda row: row[0].candidate_id not in first_deps):
            if task.candidate_id not in first_deps:
                assert len(published) == 1
                assert published[0].candidate_id == plan.tasks[0].candidate_id
                assert published[0].status is ExecutionStatus.SUCCEEDED
            result = (ExecutionResult(task.candidate_id, ExecutionStatus.SUCCEEDED, 0., evaluate((task, unit)))
                      if task.candidate_id in first_deps else
                      ExecutionResult(task.candidate_id, ExecutionStatus.TIMED_OUT, 0.,
                                      error=ExecutionError('Timeout', 'injected')))
            if result.status is ExecutionStatus.SUCCEEDED:
                on_success(result)
            pending.append(result)
        return pending

    monkeypatch.setattr(tsc_work_dispatch, 'execute_dask_plan', fake_execute)
    outcomes = execute_tsc_work(plan, work, session=None, accelerator=PilotAccelerator(AcceleratorBudget(2, 200), 100),
                                on_success=published.append)
    assert outcomes[0] is published[0]
    assert all(row.status is ExecutionStatus.TIMED_OUT for row in outcomes[1:])


def test_classical_cache_separates_inner_folds_and_reuses_outer_predictions(monkeypatch, packet):
    payloads, _ = packet
    requested, visits = [], []
    cache = TscWorkCache()
    accelerator = PilotAccelerator(AcceleratorBudget(2, 200), 100)

    def run(inner, work, evaluate, *, on_success, **kwargs):
        visits.append(len(work))
        rows = [ExecutionResult(task.candidate_id, ExecutionStatus.SUCCEEDED, 0., evaluate((task, unit)))
                for task, unit in work]
        for row in rows:
            on_success(row)
        return rows

    def replay(items):
        plan = DaskEvaluationPlan(tuple(task for task, _ in items))
        return execute_tsc_work(plan, plan_tsc_work(items), session=None, accelerator=accelerator,
                                cache=cache, on_reuse=requested.append)

    monkeypatch.setattr(tsc_work_dispatch, 'execute_dask_plan', run)
    (first,) = replay(payloads[:1])
    (weighted,) = replay(payloads[1:2])
    (logistic,) = replay(payloads[2:])
    assert visits == [4, 8]
    assert requested == [ReuseCounts(4, 0, 4), ReuseCounts(12, 4, 8), ReuseCounts(12, 12, 0)]
    for (task, job), row in zip(payloads, (first, weighted, logistic), strict=True):
        assert row.value['folds'] == evaluate_tsc(task, job)['folds']

    task, job = payloads[0]
    first_fold, second_fold = job.folds
    fit = replace(first_fold.fit, features=first_fold.fit.features.copy())
    fit.features[0, 0, 0] += 1
    changed = replace(job, folds=(replace(first_fold, fit=fit), second_fold))
    replay(((task, changed),))
    assert visits[-1] == 2 and requested[-1] == ReuseCounts(4, 2, 2)


def test_cache_schedules_only_missing_members_of_shared_dag(packet):
    (task, job), *_ = packet[0]
    first = plan_tsc_work(((task, job),))
    cache = TscWorkCache()
    todo, restore, hits, counts = _partition_reuse(first.work, cache)
    assert counts == ReuseCounts(4, 0, 4) and not hits
    for unit in todo:
        restore[unit.task.candidate_id].restore(_classical((unit.task, unit)).items, cache)

    dag = job.branches[0]
    override = NodeOverride.of(_component_key(dag), 2, 'pilot_rf', n_estimators=32)
    modified = replace(job, recipe=TscRecipe(job.graph.key, (override,)))
    alternatives = plan_tsc_work(((task, job), (EvaluationTask('different-recipe', 42), modified)))
    todo, restore, hits, counts = _partition_reuse(alternatives.work, cache)
    assert counts == ReuseCounts(6, 4, 2)
    assert len(hits) == 2 and len(todo) == 2
    assert all(len(unit.members) == 1 and unit.members[0].job.recipe for unit in todo)


def _independent_dags(packet):
    task, job = packet[0][0]
    original = packet[1]
    good = replace(original, nodes=tuple(replace(node, operation='logreg') if node.key == 'rf' else node
                                         for node in original.nodes))
    return tuple((replace(task, candidate_id=name), replace(job, graph=TscGraph.of((part,))))
                 for name, part in (('good', good), ('bad', original)))


def test_dag_group_salvages_independent_root_after_a_model_error(monkeypatch, packet):
    jobs = _independent_dags(packet)
    head = dag_runtime._head

    def selected_failure(node, seed, settings=None):
        if node.operation == 'pilot_rf':
            raise ValueError('only the forest failed')
        return head(node, seed, settings)

    monkeypatch.setattr(dag_runtime, '_head', selected_failure)
    work = plan_tsc_work(jobs)
    assert all(len(item.members) == 2 for item in work.work)
    plan = DaskEvaluationPlan(tuple(task for task, _ in jobs))
    monkeypatch.setattr(tsc_work_dispatch, 'execute_dask_plan', _run_stages_locally)
    accelerator = PilotAccelerator(AcceleratorBudget(2, 200), 100)
    good, bad = execute_tsc_work(plan, work, session=None, accelerator=accelerator)
    assert good.status is ExecutionStatus.SUCCEEDED and good.value == dict(
        evaluate_tsc(*jobs[0]), peak_reserved_mib=None)
    assert bad.status is ExecutionStatus.FAILED and bad.error.message == 'only the forest failed'


def test_cached_root_completes_before_a_failed_missing_root(monkeypatch, packet):
    jobs = _independent_dags(packet)
    accelerator = PilotAccelerator(AcceleratorBudget(2, 200), 100)
    cache, published = TscWorkCache(), []
    monkeypatch.setattr(tsc_work_dispatch, 'execute_dask_plan', _run_stages_locally)
    (first,) = execute_tsc_work(DaskEvaluationPlan((jobs[0][0],)), plan_tsc_work(jobs[:1]),
                                session=None, accelerator=accelerator, cache=cache)

    def missing_executor(inner, payloads, _evaluate, **kwargs):
        assert [row.candidate_id for row in published] == ['good']
        assert all(len(unit.members) == 1 and unit.members[0].part == packet[1] for _, unit in payloads)
        return tuple(ExecutionResult(task.candidate_id, ExecutionStatus.WORKER_FAILED, 1.,
                                     error=ExecutionError('WorkerLost', 'injected')) for task in inner.tasks)

    monkeypatch.setattr(tsc_work_dispatch, 'execute_dask_plan', missing_executor)
    good, bad = execute_tsc_work(DaskEvaluationPlan(tuple(task for task, _ in jobs)), plan_tsc_work(jobs),
                                 session=None, accelerator=accelerator, cache=cache, on_success=published.append)
    assert good.value == first.value
    assert bad.status is ExecutionStatus.WORKER_FAILED
    assert [row.candidate_id for row in published] == ['good']


def test_cached_predictions_do_not_allow_late_coordinator_success(monkeypatch, packet):
    jobs = _independent_dags(packet)[:1]
    plan, work = DaskEvaluationPlan((jobs[0][0],)), plan_tsc_work(jobs)
    cache, published = TscWorkCache(), []
    accelerator = PilotAccelerator(AcceleratorBudget(2, 200), 100)
    monkeypatch.setattr(tsc_work_dispatch, 'execute_dask_plan', _run_stages_locally)
    execute_tsc_work(plan, work, session=None, accelerator=accelerator, cache=cache)
    clock = [0.]
    score = tsc_work_dispatch.score_group

    def overrun(*args):
        result = score(*args)
        clock[0] += 2.
        return result

    monkeypatch.setattr(tsc_work_dispatch, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(tsc_work_dispatch, 'score_group', overrun)
    monkeypatch.setattr(tsc_work_dispatch, 'execute_dask_plan', lambda *args, **kwargs: pytest.fail('cache only'))
    (result,) = execute_tsc_work(replace(plan, total_timeout_seconds=1.), work, session=None,
                                 accelerator=accelerator, cache=cache, on_success=published.append)
    assert result.status is ExecutionStatus.TIMED_OUT and not published


def test_cache_budget_keeps_independent_copy_and_uses_least_recently_used_policy():
    cache = TscWorkCache(max_bytes=16, max_entries=2)
    array = np.ones(1)
    cache.put('first', array)
    cache.put('second', array)
    array[0] = 2.
    assert cache.get('first')[0] == 1. and not cache.get('first').flags.writeable
    cache.put('third', array)
    assert cache.get('second') is None and cache.get('third')[0] == 2.
    cache.put('too-large', np.ones(3))
    assert cache.get('too-large') is None and cache.bytes_used == 16


def test_fold_signature_preserves_key_order_and_separates_fit_and_score(packet):
    fold = packet[0][0][1].folds[0]
    reordered = replace(fold, score=fold.score.take(tuple(reversed(fold.score.rows))))
    assert fold_key(fold) != fold_key(reordered)
    assert fold_key(fold) != fold_key(ValidationFold(fold.score, fold.fit, ()))


def test_historical_stage_cost_can_change_dispatch_order_without_reordering_candidates(packet):
    work = plan_tsc_work(packet[0][:1])
    timings = TscWorkTimings()
    left = next(unit for unit in work.work if isinstance(unit.members[0].part, Branch))
    right = next(unit for unit in work.work if isinstance(unit.members[0].part, SupervisedDag))
    timings.observe(right, 1.)
    timings.observe(left, 10.)
    timings.observe(left, 12.)
    timings.observe(left, 1000.)
    assert timings.cost(left) == 12.
    assert timings.order((right, left)) == (left, right)
    assert work.candidates[0].task == packet[0][0][0]


def _run_stages_locally(plan, payloads, _evaluate, *, stages, on_success, **kwargs):
    from fedot_ind.core.optimizer.evaluation.executors import _invoke

    results = [_invoke(task, stages.worker_payload((task, item)), chain[0].evaluate)
               for (task, item), chain in zip(payloads, stages.chains, strict=True)]
    for row in results:
        if row.status is ExecutionStatus.SUCCEEDED:
            on_success(row)
    return results


@pytest.mark.parametrize('representation', [(), ('fourier_basis',), ('wavelet_basis',)])
def test_identical_quantile_prefix_runs_once_per_fold_and_preserves_probabilities(
        monkeypatch, packet, representation):
    _, basis = packet[0][0]
    prefix = (*representation, 'quantile_extractor_torch')
    second = Branch((*prefix, 'logreg'), parameter=1) if representation else Branch((*prefix, 'pilot_rf'))
    branches = (Branch((*prefix, 'logreg')), second)
    graph = TscGraph.of(branches, 'mean')
    job = replace(basis, graph=graph, folds=basis.folds[:1])
    task = EvaluationTask(graph.key, 42)
    work = plan_tsc_work(((task, job),))
    expected = evaluate_tsc(task, job)
    expected_components = {unit.task.candidate_id: _classical((unit.task, unit)).items[0][0]
                           for unit in work.work}
    fitted, evaluated, counts = [], [], []
    fit_prefix = tsc_work_dispatch.fit_prefix
    fit_head = tsc_work_dispatch.fit_prefix_head

    def trace(*args):
        fitted.append(args[1])
        return fit_prefix(*args)

    def trace_head(member, fold, codec, seed, features):
        item = fit_head(member, fold, codec, seed, features)
        evaluated.append(item[0])
        return item

    monkeypatch.setattr(tsc_work_dispatch, 'fit_prefix', trace)
    monkeypatch.setattr(tsc_work_dispatch, 'fit_prefix_head', trace_head)
    monkeypatch.setattr(tsc_work_dispatch, 'execute_dask_plan', _run_stages_locally)
    accelerator = PilotAccelerator(AcceleratorBudget(2, 200), 100)
    (result,) = execute_tsc_work(DaskEvaluationPlan((task,)), work, session=None, accelerator=accelerator,
                                 optimize_cpu=True, on_dispatch=counts.append)
    projected, = fitted
    assert projected.fit is job.folds[0].fit
    assert not hasattr(projected.score, 'target')
    np.testing.assert_array_equal(projected.score.rows, job.folds[0].score.rows)
    for unit, values in zip(work.work, evaluated, strict=True):
        np.testing.assert_array_equal(values, expected_components[unit.task.candidate_id])
    assert result.value['folds'] == expected['folds']
    assert (counts[0].submitted_tasks, counts[0].prefix_batches) == (1, 1)


def test_prefix_groups_respect_parameters_and_fold_identity(monkeypatch, packet):
    _, base = packet[0][0]
    part = Branch(('quantile_extractor_torch', 'logreg'))
    other = Branch(('quantile_extractor_torch', 'pilot_rf'))
    graph = TscGraph.of((part, other))
    changed = replace(base, graph=graph)
    task = EvaluationTask(graph.key, 42)
    with monkeypatch.context() as scoped:
        scoped.setattr(TscJob, 'settings', lambda job, branch: {0: {'window_size': 3}} if branch == part else {})
        work = plan_tsc_work(((task, changed),))
        assert len(work.work) == 4 and pack_cpu_work(work.work, None) == work.work

    work = plan_tsc_work(((task, changed),))
    packed = pack_cpu_work(work.work, None)
    assert len(packed) == 2 and all(batch.shared_prefix for batch in packed)
    assert all(batch.units[0].fold is batch.units[1].fold for batch in packed)
    assert pack_cpu_work(work.work, None, policy=CpuPackingPolicy.short_only) == work.work
    timings = TscWorkTimings()
    for unit in work.work:
        timings.observe(unit, .5)
    prefix_only = pack_cpu_work(work.work, timings, policy=CpuPackingPolicy.prefix_only)
    short_only = pack_cpu_work(work.work, timings, policy=CpuPackingPolicy.short_only)
    assert prefix_only == packed
    assert len(short_only) == len(packed) and all(not batch.shared_prefix for batch in short_only)


def test_measured_short_batch_isolates_failed_logical_task(monkeypatch, packet):
    _, original = packet[0][0]
    folds = original.folds[:1]
    graphs = tuple(TscGraph.of((part,)) for part in original.branches)
    jobs = tuple((EvaluationTask(graph.key, 42), replace(original, graph=graph, folds=folds))
                 for graph in graphs)
    work = plan_tsc_work(jobs)
    timings = TscWorkTimings()
    for unit in work.work:
        timings.observe(unit, .5)
    packed, = pack_cpu_work(work.work, timings)
    assert isinstance(packed, CpuBatch) and not packed.shared_prefix
    assert pack_cpu_work(work.work, timings, policy=CpuPackingPolicy.prefix_only) == work.work
    assert pack_cpu_work(work.work, timings, workers=2) == work.work
    failure = packed.units[0].task.candidate_id
    counts, published = [], []

    def sometimes_fails(payload):
        if payload[0].candidate_id == failure:
            raise RuntimeError('localized failure')
        return _classical(payload)

    monkeypatch.setattr(tsc_work_dispatch, '_classical', sometimes_fails)
    monkeypatch.setattr(tsc_work_dispatch, 'execute_dask_plan', _run_stages_locally)
    plan = DaskEvaluationPlan(tuple(task for task, _ in jobs))
    accelerator = PilotAccelerator(AcceleratorBudget(2, 200), 100)
    results = execute_tsc_work(plan, work, session=None, accelerator=accelerator, optimize_cpu=True,
                               timings=timings, on_dispatch=counts.append, on_success=published.append)
    assert tuple(row.candidate_id for row in results) == tuple(task.candidate_id for task, _ in jobs)
    failed, = (r for r in results if r.status is ExecutionStatus.FAILED)
    assert failed.error.message == 'localized failure'
    assert published == [next(r for r in results if r.status is ExecutionStatus.SUCCEEDED)]
    assert (counts[0].submitted_tasks, counts[0].short_batches) == (1, 1)


@pytest.mark.parametrize('shared', [False, True])
@pytest.mark.parametrize('unbounded', [False, True])
@pytest.mark.parametrize('capture', [False, True])
def test_search_uses_opt_in_mode_and_binds_its_checkpoint(monkeypatch, tmp_path, packet, shared, unbounded, capture):
    task, job = packet[0][0]
    deadlines = (None, None) if unbounded else (900, 1200)
    config = GpuAdmission('cuda:0', 3, 2, 200, 100, *deadlines)
    mode = TscDaskMode.SHARED_CUDA_DETERMINISTIC
    panel = job.folds[0].fit
    monkeypatch.setattr(tsc_v3_search, 'read_development', lambda *_: (
        panel, {'classes': job.classes, 'train_sha256': 'train-digest'}))
    monkeypatch.setattr(tsc_v3_search, '_folds', lambda *_: job.folds)
    monkeypatch.setattr(tsc_v3_search, 'runtime_revision', lambda: 'runtime-digest')

    def session(*_, startup_timeout):
        assert startup_timeout == 60
        return nullcontext('mock-session')

    monkeypatch.setattr(tsc_v3_search, 'DaskEvaluationSession', session)

    def fake_search(space, output, journal, *, seed, binding, batch, budget, capture_scalar_clock):
        assert capture_scalar_clock is capture
        assert binding.get('dask_mode') == (mode.value if shared else None)
        assert seed == 42 and budget == 30
        return batch((job.graph,), lambda row: None)

    def candidate_executor(plan, jobs, *, session, **kwargs):
        assert not shared and session == 'mock-session'
        assert plan.tasks == (task,)
        if unbounded:
            assert plan.candidate_timeout_seconds is plan.total_timeout_seconds is None
        else:
            assert plan.candidate_timeout_seconds == 900 < plan.total_timeout_seconds <= 1200
        return 'candidate'

    def shared_executor(plan, work, *, session, **kwargs):
        assert shared and session == 'mock-session'
        assert plan.tasks == (task,)
        assert plan.candidate_timeout_seconds == plan.total_timeout_seconds == deadlines[0]
        assert work.candidates[0].task == task
        assert kwargs['mode'] is mode
        return mode.value

    monkeypatch.setattr(tsc_v3_search, 'run_search', fake_search)
    monkeypatch.setattr(tsc_v3_search, 'execute_pilot_stages', candidate_executor)
    monkeypatch.setattr(tsc_v3_search, 'execute_tsc_work', shared_executor)
    options = dict(dask_mode=mode) if shared else {}
    if capture:
        options['capture_scalar_clock'] = True
    result = tsc_v3_search.run_on_development(tmp_path, 'receipt', tmp_path, config, 42, 30, **options)
    assert result == (mode.value if shared else 'candidate')


@pytest.mark.parametrize('failed', [False, True])
def test_cuda_scope_restores_settings_and_separates_cache_identity(monkeypatch, failed):
    import torch

    cudnn = torch.backends.cudnn
    monkeypatch.setattr(cudnn, 'is_available', lambda: True)
    monkeypatch.setattr(cudnn, 'enabled', True)
    monkeypatch.setattr(cudnn, 'deterministic', False)
    monkeypatch.setattr(cudnn, 'allow_tf32', True)
    prior = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('high')
        device = torch.device('cuda:0')
        fingerprint = _training_numerics(device)

        def run():
            with _deterministic_cuda_scope():
                assert cudnn.deterministic and not cudnn.allow_tf32
                assert torch.get_float32_matmul_precision() == 'highest'
                assert _training_numerics(device) != fingerprint
                assert _training_numerics(torch.device('cpu')) == ()
                if failed:
                    raise ArithmeticError('training failed')

        if failed:
            with pytest.raises(ArithmeticError, match='training failed'):
                run()
        else:
            run()
        assert not cudnn.deterministic and cudnn.allow_tf32
        assert torch.get_float32_matmul_precision() == 'high'
        assert _training_numerics(device) == fingerprint
    finally:
        torch.set_float32_matmul_precision(prior)
