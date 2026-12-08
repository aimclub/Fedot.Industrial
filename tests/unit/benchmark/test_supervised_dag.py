from dataclasses import asdict, replace

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot.dag import (
    DagNode, SupervisedDag, parse_dag, read_supervised_graph, shared_comparison_graph,
)
from benchmark.industrial.experiments.supervised_pilot.dag_runtime import evaluate_dag
from benchmark.industrial.experiments.supervised_pilot.dag_repeats import paired_reports
from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.runtime import Job, ValidationFold, evaluate
from benchmark.industrial.experiments.supervised_pilot.space import Branch, Graph
from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask


@pytest.mark.parametrize('regression', (False, True))
def test_shared_rqa_preserves_legacy_predictions_and_runs_once_per_phase(regression):
    features = np.random.default_rng(42).standard_normal((16, 1, 96))
    labels = features.mean(axis=(1, 2)) if regression else np.array(['a', 'b'] * 8)
    panel = Panel('Synthetic', np.arange(len(features)), features, labels)
    fold = ValidationFold(panel.take(tuple(range(12))), panel.take((14, 13, 12, 15)), (8, 9, 10, 11))
    classes = () if regression else ('a', 'b')
    shared = shared_comparison_graph(regression=regression)
    copied = shared_comparison_graph(regression=regression, shared=False)
    new = evaluate_dag(shared, fold, classes, 42)
    old = evaluate_dag(copied, fold, classes, 42)
    assert new.prediction.rows == old.prediction.rows == (14, 13, 12, 15)
    np.testing.assert_array_equal(new.prediction.data, old.prediction.data)
    assert [phase for name, phase, _ in new.visits if name == 'features'] == ['fit', 'score']
    assert len([name for name, _, _ in old.visits if name.startswith('features')]) == 4
    names = ('pilot_ridge', 'pilot_regression_forest') if regression else ('logreg', 'pilot_rf')
    legacy_graph = Graph.of(Branch(('recurrence_rqa', name)) for name in names)
    assert read_supervised_graph(asdict(legacy_graph)) == legacy_graph
    legacy, = evaluate(EvaluationTask('legacy', 42), Job(legacy_graph, (fold,), classes, {}, 'cpu'))['folds']
    np.testing.assert_allclose(new.prediction.data, legacy['predictions' if regression else 'probabilities'], atol=1e-8)


def test_hash_and_serialized_fedot_history_keep_shared_identity():
    graph = shared_comparison_graph()
    parsed = parse_dag(graph.record())
    assert parsed.record() == graph.record()
    assert graph.key == replace(graph, nodes=graph.nodes[::-1]).key == parsed.key
    assert graph.key != shared_comparison_graph(shared=False).key
    native = graph.to_history_graph()
    first, second = native.root_node.nodes_from
    assert first.nodes_from[0] is second.nodes_from[0]


def test_paired_repeats_alternate_order_and_never_hide_mismatching_predictions():
    orders = []

    def evaluate(order):
        orders.append(order)
        return {name: dict(keys=(2, 1), predictions=[int(name == 'copied' or len(orders) == 1)],
                           seconds=float(len(orders))) for name in order}

    pairs, summary = paired_reports(evaluate, ('copied', 'shared'), 3)
    assert orders == [('copied', 'shared'), ('shared', 'copied'), ('copied', 'shared')]
    assert [pair['equivalent'] for pair in pairs] == [True, False, False]
    assert summary['shared'] == dict(median_seconds=2., min_seconds=1., max_seconds=3.)


@pytest.mark.parametrize(('nodes', 'root', 'message'), [
    ((DagNode('root', 'logreg', ('root',)),), 'root', 'cycle'),
    ((DagNode('input', 'input'), DagNode('root', 'logreg', ('input',))), 'root', 'incompatible'),
    ((DagNode('root', 'logreg', ('unknown',)),), 'root', 'absent'),
    ((DagNode('input', 'input'), DagNode('feat', 'recurrence_rqa', ('input',)),
      DagNode('root', 'logreg', ('feat',)), DagNode('unused', 'input')), 'root', 'unreachable'),
])
def test_invalid_dags_fail_before_model_execution(nodes, root, message):
    with pytest.raises(ValueError, match=message):
        SupervisedDag(nodes, root)
