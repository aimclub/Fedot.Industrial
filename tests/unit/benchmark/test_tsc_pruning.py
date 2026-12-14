import numpy as np

from benchmark.industrial.experiments.supervised_pilot.dag import DagNode, SupervisedDag
from benchmark.industrial.experiments.supervised_pilot.space import Branch, CWT_CNN, QUANTILE_LOGREG
from benchmark.industrial.experiments.supervised_pilot.tsc_pruning import (
    EvaluationFailure, Measurement, PruningPolicy, complexity, prune_graph, pruning_candidates,
)
from benchmark.industrial.experiments.supervised_pilot.tsc_space_v3 import TscGraph, feature_component, parse_tsc_graph


def graph_with_bypass():
    return TscGraph.of((SupervisedDag((
        DagNode('input', 'input'),
        DagNode('rqa', 'recurrence_rqa', ('input',)),
        DagNode('scale', 'feature_scale', ('rqa',)),
        DagNode('join', 'feature_join', ('rqa', 'scale')),
        DagNode('rf', 'pilot_rf', ('join',)),
        DagNode('logreg', 'logreg', ('rqa',)),
        DagNode('mean', 'pilot_probability_mean', ('rf', 'logreg')),
    ), 'mean'),))


def test_simplifying_bypass_preserves_a_shared_producer():
    source = graph_with_bypass()
    assert complexity(source).fitted_nodes == 3
    options = pruning_candidates(source, 12)
    assert len({c.graph.key for c in options}) == len(options)
    result = next(c.graph for c in options if c.edit == 'component:0:drop_edge:join:0')
    part, = result.components
    by_key = {n.key: n for n in part.nodes}
    assert 'join' not in by_key
    assert by_key['rf'].parents == ('scale',)
    assert by_key['logreg'].parents == by_key['scale'].parents == ('rqa',)
    assert complexity(result).strictly_lighter(complexity(source))
    assert parse_tsc_graph(result.record()).key == result.key
    assert any(node.operation == 'feature_join' for node in source.components[0].nodes)


def test_complexity_counts_fitted_feature_transforms_not_only_heads():
    rqa = TscGraph.of((feature_component('recurrence_rqa', 'logreg'),))
    riemann = TscGraph.of((feature_component('riemann_torch_tangent_mdm', 'logreg'),))
    cwt = TscGraph.of((Branch(CWT_CNN),))
    assert complexity(rqa).fitted_nodes == 1
    assert complexity(riemann).fitted_nodes == complexity(cwt).fitted_nodes == 2


def test_shared_branch_predictions_preserve_keys_after_pruning():
    from benchmark.industrial.experiments.supervised_pilot.dag_runtime import evaluate_dag
    from benchmark.industrial.experiments.supervised_pilot.data import Panel
    from benchmark.industrial.experiments.supervised_pilot.runtime import ValidationFold

    graph = graph_with_bypass()
    edit = next(c for c in pruning_candidates(graph, 12) if c.edit == 'component:0:drop_edge:join:0')
    rng = np.random.default_rng(42)
    features = rng.normal(size=(12, 1, 24)).astype(np.float32)
    keys, classes = np.arange(12), ('a', 'b')
    fit = Panel('Fixture', keys[:8], features[:8], np.array(classes * 4))
    predicted = [10, 8, 11, 9]
    score = Panel('Fixture', keys[predicted], features[predicted], np.array(classes * 2))
    output = evaluate_dag(edit.graph.components[0], ValidationFold(fit, score, ()), classes, 42)
    assert output.prediction.rows == tuple(predicted)
    assert len([n for n, phase, _ in output.visits if n == 'rqa' and phase == 'score']) == 1
    np.testing.assert_allclose(output.prediction.data.sum(axis=1), 1)


def test_pruning_is_off_and_never_uses_an_unpaired_or_slow_candidate():
    graph = TscGraph.of((*graph_with_bypass().components, Branch(QUANTILE_LOGREG)), 'weighted_mean')
    baseline = Measurement((.8, .8, .8), .1)
    options = pruning_candidates(graph, 12)
    assert all(len(item.graph.components) for item in options)
    choices = {
        options[0].graph.key: Measurement((.86, .86, .76), .08),
        options[1].graph.key: Measurement((.8, .8, .8), .12),
        options[2].graph.key: Measurement((.79, .79, .79), .09),
        options[3].graph.key: Measurement((.8,), .09),
    }

    def evaluate(candidate):
        return choices.get(candidate.key, EvaluationFailure('timeout'))

    assert prune_graph(graph, lambda _: pytest_failure()).graph is graph
    result = prune_graph(graph, evaluate, enabled=True, reference=baseline)
    assert result.graph == options[2].graph
    reasons = {trial.edit: trial.result for trial in result.trials}
    assert reasons[options[0].edit] == 'fold_quality_drop'
    assert reasons[options[1].edit] == 'prediction_time_increased'
    assert reasons[options[3].edit] == 'incomplete_folds'
    assert prune_graph(graph, evaluate, enabled=True, reference=Measurement((.8, .8, .8))).graph is graph
    assert prune_graph(graph, evaluate, enabled=True, reference=baseline,
                       policy=PruningPolicy(max_trials=2)).graph is graph


def pytest_failure():
    raise AssertionError('Disabled pruning called the evaluator')
