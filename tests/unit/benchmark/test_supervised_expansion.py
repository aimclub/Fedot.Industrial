from dataclasses import replace
from random import Random

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import training
from benchmark.industrial.experiments.supervised_pilot.data import Panel, canonical_bytes, digest
from benchmark.industrial.experiments.supervised_pilot.expansion_pilot import comparison_jobs
from benchmark.industrial.experiments.supervised_pilot.runtime import Job, ValidationFold, evaluate, fold_groups
from benchmark.industrial.experiments.supervised_pilot.space import (
    CWT_CNN, FUSIONS, RECURRENCE_CNN, Branch, Graph, initial, parse_graph, proposals,
)
from benchmark.industrial.experiments.supervised_pilot.staged import finish_candidate, fit_heads, prepare_candidate
from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask


def _fold():
    features = np.random.default_rng(42).standard_normal((24, 1, 96))
    panel = Panel('Synthetic', np.arange(24), features, np.array(['b', 'a'] * 12))
    return ValidationFold(panel.take(tuple(range(16))), panel.take(tuple(range(16, 24))), (12, 13, 14, 15))


def test_search_has_four_distinct_fusions_and_keeps_old_mean_id():
    initial_graphs = initial(expanded=True)
    mixed = initial_graphs[-1]
    legacy = dict(branches=[dict(operations=b.operations, parameter=b.parameter) for b in mixed.branches])
    assert mixed.key == digest(canonical_bytes(legacy))
    assert parse_graph(legacy) == mixed
    options = proposals((mixed,), set(), 1000, tune=False, rng=Random(42), expanded=True)
    assert {graph.fusion for graph in options if graph.branches == mixed.branches} == set(FUSIONS)
    assert len({replace(mixed, fusion=kind).key for kind in FUSIONS}) == 4
    assert {branch.operations for branch in mixed.branches} == {RECURRENCE_CNN, CWT_CNN}
    assert len(initial_graphs) == len(initial()) == 10
    with pytest.raises(ValueError, match='Fusion is not supported'):
        replace(initial_graphs[0], fusion='weighted_mean')


@pytest.mark.parametrize('fusion', ('weighted_mean', 'ridge'))
def test_regression_fusion_uses_only_the_sealed_internal_pair(fusion):
    source = _fold()
    fit = replace(source.fit, target=np.arange(len(source.fit.rows), dtype=float))
    score = replace(source.score, target=np.arange(len(source.score.rows), dtype=float))
    fold = ValidationFold(fit, score, (12, 13, 14, 15), tuple(range(10)))
    graph = Graph.of((Branch(('recurrence_rqa', 'pilot_ridge')),
                      Branch(('recurrence_rqa', 'pilot_regression_forest'))), fusion)
    task = EvaluationTask('regression-fusion', 42)
    job = Job(graph, (fold,), (), {}, 'cpu')
    (inner, _), = fold_groups(job, task.seed)
    assert tuple(inner.fit.rows) == fold.epoch_fit
    assert tuple(inner.score.rows) == fold.epoch_validation
    first, = evaluate(task, job)['folds']
    changed = replace(fold, score=replace(score, target=score.target + 100.))
    second, = evaluate(task, replace(job, folds=(changed,)))['folds']
    assert first['fusion'] == second['fusion']
    assert first['predictions'] == second['predictions']


@pytest.mark.parametrize('fusion', ('weighted_mean', 'logistic'))
def test_learned_fusions_do_not_use_outer_labels(fusion):
    fold = _fold()
    graph = Graph.of((Branch(('recurrence_rqa', 'logreg')), Branch(('recurrence_rqa', 'pilot_rf'))), fusion)
    job = Job(graph, (fold,), ('a', 'b'), {}, 'cpu')
    task = EvaluationTask('classical', 42)
    group, = fold_groups(job, task.seed)
    nested = group[:-1]
    assert set(np.concatenate([part.score.rows for part in nested])) == set(fold.fit.rows)
    assert all(set(part.fit.rows).isdisjoint(part.score.rows) and set(part.fit.rows).isdisjoint(fold.score.rows)
               and set(part.epoch_validation) < set(part.fit.rows) for part in nested)
    first, = evaluate(task, job)['folds']
    swapped = replace(fold, score=replace(fold.score, target=fold.score.target[::-1]))
    second, = evaluate(task, replace(job, folds=(swapped,)))['folds']
    assert first['fusion'] == second['fusion']
    assert first['probabilities'] == second['probabilities']


def test_cwt_recurrence_learned_graph_is_executable_in_cpu_and_staged_paths(monkeypatch):
    plan = replace(training.training_policy(), min_epochs=1, max_epochs=1, width=4, depth=1)
    monkeypatch.setattr(training, 'training_policy', lambda: plan)
    choices = dict((task.candidate_id, (task, job)) for task, job in comparison_jobs(
        (_fold(),), ('a', 'b'), seed=42, recipe=training.TrainingHyperparameters(.001, 4)))
    task, job = choices['weighted_mean']
    job = replace(job, device='cpu')
    previous = training.torch.get_num_threads()
    training.torch.set_num_threads(1)
    try:
        expected, = evaluate(task, job)['folds']
        training._TRAINED.clear()
        prepared = prepare_candidate((task, job))
        actual, = finish_candidate(job, fit_heads(prepared), seed=task.seed)['folds']
    finally:
        training.torch.set_num_threads(previous)
        training._TRAINED.clear()
    assert actual['fusion']['selected_params'] == expected['fusion']['selected_params']
    assert actual['keys'] == expected['keys']
    np.testing.assert_allclose(actual['probabilities'], expected['probabilities'], atol=1e-7)
    assert [len(row['training']) for row in actual['fusion']['oof_folds']] == [2, 2]
