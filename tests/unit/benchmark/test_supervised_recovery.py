from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
import os
from pathlib import Path
from time import sleep
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import execution, runtime, staged
from benchmark.industrial.experiments.supervised_pilot.branch_cache import BranchCache
from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.protocol import tsc_protocol
from benchmark.industrial.experiments.supervised_pilot.runtime import Job, ValidationFold, evaluate
from benchmark.industrial.experiments.supervised_pilot.search_journal import SearchJournal
from benchmark.industrial.experiments.supervised_pilot.space import Branch, Graph
from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask, ExecutionResult, ExecutionStatus
from fedot_ind.core.optimizer.evaluation import dask_bootstrap
from fedot_ind.core.optimizer.evaluation.dask_config import DaskEvaluationPlan, DaskExecutionConfig
from fedot_ind.core.optimizer.evaluation.dask_executor import DaskEvaluationSession
from fedot_ind.core.optimizer.evaluation.dask_stages import AcceleratorBudget


def _cache_worker(root):
    cache = BranchCache(root, 'a' * 64)

    def compute():
        with (root / 'computed').open('a', encoding='utf-8') as file:
            file.write('once\n')
        sleep(.2)
        return np.array([3., 7.])

    values, reused = cache.prediction('b' * 64, compute, np.asarray)
    return values.tolist(), reused


def test_cache_publishes_one_value_to_two_processes(tmp_path):
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(_cache_worker, [tmp_path, tmp_path]))
    assert sorted(rows) == [([3., 7.], False), ([3., 7.], True)]
    assert (tmp_path / 'computed').read_text(encoding='utf-8') == 'once\n'


def test_cache_does_not_publish_a_failure(tmp_path):
    cache = BranchCache(tmp_path, 'a' * 64)

    def failed():
        raise ValueError('bad fit')

    with pytest.raises(ValueError, match='bad fit'):
        cache.prediction('b' * 64, failed, np.asarray)
    prediction, reused = cache.prediction('b' * 64, lambda: [1., 2.], np.asarray)
    np.testing.assert_array_equal(prediction, [1., 2.])
    assert not reused


def _crash_at_cache_publish(root, *, published):
    original = Path.replace

    def exit_at_replace(path, destination):
        if published:
            original(path, destination)
        os._exit(17)

    Path.replace = exit_at_replace
    BranchCache(root, 'a' * 64).prediction('b' * 64, lambda: [3., 7.], np.asarray)


@pytest.mark.parametrize('published', (False, True))
def test_cache_recovers_after_dying_on_either_side_of_atomic_publish(tmp_path, published):
    worker = get_context('spawn').Process(target=_crash_at_cache_publish, args=(tmp_path,),
                                          kwargs={'published': published})
    worker.start()
    worker.join(timeout=45)
    if worker.is_alive():
        worker.kill()
        worker.join()
        pytest.fail('The test worker did not reach cache publication')
    assert worker.exitcode == 17
    assert bool(list(tmp_path.rglob('*.npz'))) is published
    cache = BranchCache(tmp_path, 'a' * 64)
    prediction, reused = cache.prediction('b' * 64, lambda: [5., 11.], np.asarray)
    assert reused is published
    np.testing.assert_array_equal(prediction, [3., 7.] if published else [5., 11.])
    assert not list(tmp_path.rglob('*.partial'))


def test_cache_partitions_by_revision_seed_order_and_class_map(tmp_path):
    branch = Branch(('recurrence_rqa', 'logreg'))
    cache = BranchCache(tmp_path, 'a' * 64)
    args = dict(development='receipt', fold=(('ordered',),), classes=('a', 'b'), branch=branch, seed=42, device='cpu')
    expected = cache.key(**args)
    assert replace(cache, revision='b' * 64).key(**args) != expected
    for changed in (dict(development='other'), dict(fold=(('reversed',),)), dict(classes=('b', 'a')),
                    dict(branch=replace(branch, parameter=1)), dict(seed=123)):
        assert cache.key(**{**args, **changed}) != expected


def _panel():
    features = np.random.default_rng(42).standard_normal((12, 1, 96))
    return Panel('Synthetic', np.arange(len(features)), features, np.array(['a', 'b'] * 6))


def test_classical_fedot_prediction_cache_preserves_keys_labels_and_values(tmp_path):
    panel = _panel()
    fold = ValidationFold(panel.take(tuple(range(8))), panel.take((8, 9, 10, 11)), (6, 7))
    graph = Graph.of((Branch(('recurrence_rqa', 'logreg')),))
    job = Job(graph, (fold,), ('a', 'b'), {}, 'cpu', 'sealed')
    cache = BranchCache(tmp_path, 'a' * 64)
    expected = evaluate(EvaluationTask('original', 42), job)
    first = evaluate(EvaluationTask('first', 42), replace(job, branch_cache=cache))
    second = evaluate(EvaluationTask('second', 42), replace(job, branch_cache=cache))
    assert first['classical_prediction_reuse'] == 0
    assert second['classical_prediction_reuse'] == 1
    assert expected['folds'] == first['folds'] == second['folds']
    swapped = replace(fold, score=panel.take((9, 8, 10, 11)))
    reordered = evaluate(EvaluationTask('third', 42), replace(job, folds=(swapped,), branch_cache=cache))
    assert reordered['classical_prediction_reuse'] == 0
    assert reordered['folds'][0]['keys'] == [9, 8, 10, 11]


def test_staged_checkpoint_preserves_shared_cache_and_saves_only_final_scores(tmp_path, monkeypatch):
    panel = _panel()
    fold = ValidationFold(panel.take(tuple(range(8))), panel.take((9, 8, 10, 11)), (6, 7))
    graph = Graph.of((Branch(('recurrence_rqa', 'logreg')),))
    cache = BranchCache(tmp_path / 'branch-cache', 'a' * 64)
    job = Job(graph, (fold,), ('a', 'b'), {}, 'cpu', 'sealed', cache)
    predict = Mock(return_value=(np.array([[.2, .8], [.8, .2], [.8, .2], [.2, .8]]), None))
    monkeypatch.setattr(runtime, '_branch_predictions', predict)
    monkeypatch.setattr(dask_bootstrap, 'get_worker',
                        lambda: SimpleNamespace(_industrial_evaluation_manifest='test-digest'))

    def submit(function, *args, **kwargs):
        worker_options = {key: kwargs[key] for key in ('defer_output', 'cleanup') if key in kwargs}
        function(*args, **worker_options)
        return Mock(status='finished')

    session = DaskEvaluationSession(1, DaskExecutionConfig())
    session.digest = 'test-digest'
    session.client = SimpleNamespace(submit=submit)
    session.worker_addresses = {'worker'}
    monkeypatch.setattr(session, 'available_workers', lambda busy: [] if busy else ['worker'])
    task = EvaluationTask(graph.key, 42)
    plan = DaskEvaluationPlan((task,))
    accelerator = staged.PilotAccelerator(AcceleratorBudget(1, 128), 64)
    journal = SearchJournal(tmp_path / 'journal', 'a' * 64)
    with journal.session({'dataset': 'Synthetic'}):
        original, cached = (journal.generation(index, (graph,)) for index in range(2))
        for expected, checkpoint in enumerate((original, cached)):
            publish = Mock(wraps=checkpoint.record)
            result, = staged.execute_pilot_stages(plan, ((task, job),), session=session,
                                                  accelerator=accelerator, on_success=publish)
            assert result.status is ExecutionStatus.SUCCEEDED, result.error
            assert result.value['classical_prediction_reuse'] == expected
            assert result.value['folds'][0]['keys'] == [9, 8, 10, 11]
            assert result.value['folds'][0]['labels'] == ['b', 'a', 'a', 'b']
            publish.assert_called_once_with(result)
            assert checkpoint.load(graph.key) == result
    predict.assert_called_once()


def test_resume_mid_generation_replays_identical_winner_without_refitting(tmp_path, monkeypatch):
    budget = replace(tsc_protocol().search, generations=2, tuning_generations=())
    session = SimpleNamespace(config=DaskExecutionConfig(), max_workers=1)
    monkeypatch.setattr(execution, 'read_development', lambda *_: (
        _panel(), dict(classes=('a', 'b'), inner=[dict(fit=[0, 1, 2, 3], score=[4, 5], epoch_validation=[2, 3])]),
    ))
    seen = []
    interrupt_after = 12

    def fake_batch(_session, jobs, budget, seed, deadline, evaluator, attempts, *, on_success=None, **_):
        rows = []
        for key, _job in jobs:
            result = ExecutionResult(key, ExecutionStatus.SUCCEEDED, 0, dict(loss=int(key[:6], 16) / 16**6))
            seen.append(key)
            if on_success:
                on_success(result)
            rows.append(result)
            if len(seen) == interrupt_after:
                raise InterruptedError('worker harness stopped')
        return tuple(rows)

    monkeypatch.setattr(execution, '_batch', fake_batch)
    output = Path(tmp_path) / 'resumed'
    output.mkdir()
    baseline = tmp_path / 'baseline'
    baseline.mkdir()
    journal = SearchJournal(output / 'checkpoint', 'a' * 64)
    recipe = dict(development_sha256='receipt', recipes={})

    with pytest.raises(InterruptedError, match='stopped'):
        execution.search(session, 'unused', output, budget, 42, 'receipt', recipe, journal=journal)
    persisted = tuple(seen)
    interrupt_after = 0
    seen.clear()
    resumed = execution.search(session, 'unused', output, budget, 42, 'receipt', recipe, journal=journal)
    assert not set(persisted) & set(seen)
    remaining = tuple(seen)
    seen.clear()
    continuous = execution.search(session, 'unused', baseline, budget, 42, 'receipt', recipe)
    assert tuple(seen) == persisted + remaining
    assert resumed['status'] == continuous['status'] == 'complete'
    assert resumed['generations'] == continuous['generations']
    assert resumed['winner'] == continuous['winner']
    with pytest.raises(ValueError, match='Checkpoint is incompatible'):
        execution.search(session, 'unused', output, budget, 123, 'receipt', recipe, journal=journal)
