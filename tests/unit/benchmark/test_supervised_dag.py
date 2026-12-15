from dataclasses import asdict, replace
import json
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import dag_comparison, dag_runtime
from benchmark.industrial.experiments.supervised_pilot.dag import (
    DagNode, SupervisedDag, parse_dag, read_supervised_graph, shared_comparison_graph,
)
from benchmark.industrial.experiments.supervised_pilot.dag_runtime import (
    DagEvaluation, NodeValue, evaluate_dag, evaluate_shared_dags,
)
from benchmark.industrial.experiments.supervised_pilot.dag_repeats import paired_reports, peak_python_bytes
from benchmark.industrial.experiments.supervised_pilot.data import Panel, _write_role, canonical_bytes, digest
from benchmark.industrial.experiments.supervised_pilot.runtime import Job, ValidationFold, evaluate
from benchmark.industrial.experiments.supervised_pilot.space import Branch, Graph
from benchmark.industrial.protocols.assets import AssetCorrupt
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


def test_serialized_graph_distinguishes_parameters_and_preserves_parent_order():
    graph = shared_comparison_graph()
    nodes = (*graph.nodes[:-3], replace(graph.nodes[-3], parameter=2), *graph.nodes[-2:])
    tuned = replace(graph, nodes=nodes)
    reordered = replace(tuned, nodes=(*nodes[:-1], replace(nodes[-1], parents=('b', 'a'))))
    restored = read_supervised_graph(reordered.record())

    assert len({graph.key, tuned.key, reordered.key}) == 3
    parents = restored.to_history_graph().root_node.nodes_from
    assert [parent.name for parent in parents] == ['pilot_rf', 'logreg']
    assert parents[1].parameters['parameter_index'] == 2
    assert parents[0].nodes_from[0] is parents[1].nodes_from[0]


@pytest.mark.parametrize(('field', 'value', 'error'), [
    ('version', 'supervised_dag@2', 'Expected a supervised_dag@1'),
    ('nodes', [{'key': '0', 'operation': 'input', 'parents': []}], 'Malformed DAG node record'),
    ('nodes', [{'key': '0', 'operation': 'input', 'parents': [], 'parameter': False}], 'Unsupported DAG node parameter'),
])
def test_versioned_reader_rejects_malformed_records_without_legacy_fallback(field, value, error):
    with pytest.raises(ValueError, match=error):
        read_supervised_graph({**shared_comparison_graph().record(), field: value})


@pytest.fixture
def mini_fold():
    panel = Panel('Synthetic', np.arange(4), np.arange(12, dtype=float).reshape((4, 1, 3)),
                  np.array(['a', 'b', 'a', 'b']))
    return panel, ValidationFold(panel.take((0, 1)), panel.take((3, 2)), (1,))


def test_runtime_rejects_wrong_task_and_overlapping_partitions_before_fit(mini_fold, monkeypatch):
    _, fold = mini_fold
    graph = shared_comparison_graph()
    monkeypatch.setattr(dag_runtime, '_head', lambda *_: pytest.fail('A model must not be built'))

    with pytest.raises(ValueError, match='task does not match'):
        evaluate_dag(graph, fold, (), 42)
    with pytest.raises(ValueError, match='must be disjoint'):
        evaluate_dag(graph, replace(fold, score=fold.fit), ('a', 'b'), 42)


def test_runtime_rejects_reversed_probability_columns(mini_fold, monkeypatch):
    _, fold = mini_fold
    model = SimpleNamespace(classes_=np.array([1, 0]),
                            predict_proba=lambda _: pytest.fail('Invalid class order must fail before prediction'))
    model.fit = lambda features, target: model
    monkeypatch.setattr(dag_runtime, '_head', lambda *_: model)
    monkeypatch.setattr(dag_runtime, 'RecurrenceTransform', lambda: SimpleNamespace(transform=lambda x: x[:, 0, :]))

    with pytest.raises(ValueError, match='changed the class order'):
        evaluate_dag(shared_comparison_graph(), fold, ('a', 'b'), 42)


@pytest.mark.parametrize(('rows', 'data', 'message'), [
    ((9, 9), [1., 2.], 'identity or multiplicity'),
    ((9, 4), [1.], 'identity or multiplicity'),
    ((9, 4), [1., np.nan], 'non-finite'),
])
def test_node_value_rejects_invalid_row_payloads(rows, data, message):
    with pytest.raises(ValueError, match=message):
        NodeValue(rows, np.array(data))


@pytest.mark.parametrize('mismatch', (False, True))
def test_comparison_cli_reports_identity_mismatch_and_keeps_existing_result(tmp_path, mini_fold, monkeypatch, mismatch):
    panel, _ = mini_fold
    development = tmp_path / 'development'
    receipt = _write_role(development, panel, {
        'role': 'development', 'classes': ['a', 'b'], 'development': [0, 1, 2, 3],
        'inner': [{'fit': [0, 1], 'score': [3, 2], 'epoch_validation': [1]}],
    })
    output = tmp_path / 'nested' / 'comparison.json'
    calls = []

    def evaluate(graph, fold, classes, seed):
        assert tuple(fold.fit.rows) == (0, 1)
        assert tuple(fold.score.rows) == (3, 2)
        assert classes == ('a', 'b') and seed == 123
        shared = sum(node.operation == 'recurrence_rqa' for node in graph.nodes) == 1
        calls.append(shared)
        rows = (2, 3) if mismatch and shared else (3, 2)
        return DagEvaluation(NodeValue(rows, np.array([[.25, .75], [.5, .5]])), ())

    monkeypatch.setattr(dag_comparison, 'evaluate_dag', evaluate)
    args = ['--development', str(development), '--output', str(output), '--seed', '123', '--repeats', '2',
            '--measure-python-memory']
    receipt_hash = digest(canonical_bytes(receipt))
    with pytest.raises(AssetCorrupt):
        dag_comparison.main([*args, '--receipt-sha256', '0' * 64])
    assert not calls and not output.exists()

    args += ['--receipt-sha256', receipt_hash]
    with pytest.raises(SystemExit) as exc:
        dag_comparison.main([*args, '--fold', '1'])
    assert exc.value.code == 2
    assert not calls and not output.exists()

    assert dag_comparison.main(args) == (2 if mismatch else 0)
    assert calls == [False, True, True, False, False, True]
    written = output.read_bytes()
    record = json.loads(written)
    assert record['dataset'] == 'Synthetic' and record['development_sha256'] == receipt_hash
    assert record['official_test_used'] is False
    assert record['complete'] is not mismatch
    expected = None if mismatch else True
    assert record['equivalent'] is expected
    assert [item['equivalent'] for item in record['repeats']] == [expected] * 2
    assert record['results']['copied']['keys'] == [3, 2]
    assert record['summary']['copied']['peak_python_bytes'] > 0
    if mismatch:
        assert all(pair['results']['shared']['status'] == 'failed' for pair in record['repeats'])
        assert 'score object order' in record['results']['shared']['message']
        assert record['summary']['shared']['failed_repeats'] == 2
        assert record['summary']['shared']['peak_python_bytes'] is None
    else:
        assert record['results']['shared']['keys'] == [3, 2]
        assert record['summary']['shared']['peak_python_bytes'] > 0
    with pytest.raises(FileExistsError):
        dag_comparison.main(args)
    assert output.read_bytes() == written and calls == [False, True, True, False, False, True]


def test_allocation_probe_releases_trace_after_failure():
    def fail(labels):
        assert labels == ('shared',) and tracemalloc.is_tracing()
        raise RuntimeError('probe failed')

    assert not tracemalloc.is_tracing()
    with pytest.raises(RuntimeError, match='probe failed'):
        peak_python_bytes(fail, 'shared')
    assert not tracemalloc.is_tracing()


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


def test_execution_interns_nodes_across_roots_without_changing_parent_multiplicity():
    duplicated = SupervisedDag((
        DagNode('in', 'input'),
        DagNode('a', 'recurrence_rqa', ('in',)),
        DagNode('b', 'recurrence_rqa', ('in',)),
        DagNode('one', 'logreg', ('a',)),
        DagNode('two', 'logreg', ('b',)),
        DagNode('three', 'pilot_rf', ('b',)),
        DagNode('out', 'pilot_probability_mean', ('one', 'two', 'three')),
    ), 'out')
    linear = SupervisedDag((
        DagNode('input', 'input'), DagNode('features', 'recurrence_rqa', ('input',)),
        DagNode('head', 'pilot_rf', ('features',)),
    ), 'head')
    features = np.random.default_rng(42).standard_normal((16, 1, 96))
    panel = Panel('Synthetic', np.arange(len(features)), features, np.array(['a', 'b'] * 8))
    fold = ValidationFold(panel.take(tuple(range(12))), panel.take((14, 13, 12, 15)), (8, 9, 10, 11))
    classes = ('a', 'b')
    graphs = (duplicated, linear)
    original = tuple(evaluate_dag(graph, fold, classes, 42) for graph in graphs)
    results, visits = evaluate_shared_dags(graphs, fold, classes, 42, settings=({}, {}))
    assert len(visits) == 9
    for prediction, old in zip(results, original, strict=True):
        assert prediction.rows == old.prediction.rows == (14, 13, 12, 15)
        np.testing.assert_array_equal(prediction.data, old.prediction.data)

    changed = {2: {'n_estimators': 16}}
    results, visits = evaluate_shared_dags(graphs, fold, classes, 42, settings=({}, changed))
    assert len(visits) == 11
    expected = evaluate_dag(linear, fold, classes, 42, settings=changed)
    np.testing.assert_array_equal(results[1].data, expected.prediction.data)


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
