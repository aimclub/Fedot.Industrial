import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import dag_comparison
from benchmark.industrial.experiments.supervised_pilot.dag import parse_dag, shared_comparison_graph
from benchmark.industrial.experiments.supervised_pilot.dag_comparison import _matrices
from benchmark.industrial.experiments.supervised_pilot.dag_mutations import add_feature_path, propose_dag_mutations
from benchmark.industrial.experiments.supervised_pilot.dag_runtime import DagEvaluation, NodeValue
from benchmark.industrial.experiments.supervised_pilot.data import Panel, _write_role, canonical_bytes, digest
from benchmark.industrial.experiments.supervised_pilot.execution import read_record
from benchmark.industrial.experiments.supervised_pilot.runtime import ValidationFold


@pytest.mark.parametrize('regression', (False, True))
def test_seeded_mutations_are_typed_and_exclude_already_seen_graphs(regression):
    graph = shared_comparison_graph(regression=regression, shared=False)
    produced = propose_dag_mutations(graph, set(), seed=42, count=10, allow_log_pool=True)
    replayed = propose_dag_mutations(graph, set(), seed=42, count=10, allow_log_pool=True)
    assert produced == replayed
    assert {row.family for row in produced} == ({'share', 'skip', 'scale'} if regression
                                                else {'share', 'skip', 'scale', 'fusion'})
    assert all(parse_dag(row.graph.record()).key == row.graph.key and row.before == graph.key for row in produced)
    assert next(row for row in produced if row.family == 'share').graph.key == shared_comparison_graph(
        regression=regression, shared=True).key
    seen = {row.graph.key for row in produced}
    assert not propose_dag_mutations(graph, seen, seed=42, count=10, allow_log_pool=True)


def test_feature_join_reuses_original_table_and_preserves_input_order():
    graph = add_feature_path(shared_comparison_graph(), 'a', bypass=True)
    join, = (node for node in graph.nodes if node.operation == 'feature_join')
    lookup = {node.key: node for node in graph.nodes}
    assert lookup[join.parents[0]].operation == 'recurrence_rqa'
    assert lookup[join.parents[1]].parents == (join.parents[0],)
    assert not any(row.family == 'fusion' for row in propose_dag_mutations(graph, set(), seed=42, count=20))


@pytest.mark.parametrize('regression', (False, True))
def test_four_control_arms_execute_and_preserve_rows(regression):
    features = np.random.default_rng(42).standard_normal((16, 1, 96))
    target = features.mean(axis=(1, 2)) if regression else np.array(['a', 'b'] * 8)
    panel = Panel('Synthetic', np.arange(len(features)), features, target)
    validation = ValidationFold(panel.take(tuple(range(12))), panel.take((14, 12, 15, 13)), (8, 9, 10, 11))
    rows = _matrices(validation, () if regression else ('a', 'b'), seed=42, structural=True)
    assert set(rows) == {'copied', 'shared', 'scaled', 'bypass'}
    assert all(row['keys'] == (14, 12, 15, 13) for row in rows.values())
    assert rows['copied']['metrics'] == rows['shared']['metrics']
    assert all(np.isfinite(list(row['metrics'].values())).all() for row in rows.values())


@pytest.fixture
def comparison_cli(tmp_path):
    panel = Panel('Synthetic', np.arange(8), np.ones((8, 1, 16)), np.array(['a', 'b'] * 4))
    fold = dict(fit=[0, 1, 2, 3], score=[7, 4, 6, 5], epoch_validation=[2, 3])
    development = tmp_path / 'development'
    receipt = _write_role(development, panel, dict(role='development', classes=['a', 'b'],
                                                   development=panel.rows.tolist(), inner=[fold]))
    output = tmp_path / 'comparison.json'

    def run(*options):
        code = dag_comparison.main(['--development', str(development), '--output', str(output),
                                    '--receipt-sha256', digest(canonical_bytes(receipt)), *options])
        return code, read_record(output)

    return run


def _prediction(keys=(7, 4, 6, 5)):
    return DagEvaluation(NodeValue(keys, np.array([[.1, .9], [.8, .2], [.7, .3], [.4, .6]])), ())


def test_failed_bypass_preserves_controls_and_does_not_count_as_a_measurement(monkeypatch, comparison_cli):
    def evaluate(graph, fold, classes, seed):
        if any(node.operation == 'feature_join' for node in graph.nodes):
            raise RuntimeError('bypass unavailable')
        return _prediction()

    monkeypatch.setattr(dag_comparison, 'evaluate_dag', evaluate)
    code, report = comparison_cli('--structural', '--repeats', '2', '--measure-python-memory')
    assert code == 2 and report['complete'] is False
    assert report['equivalent'] is True
    assert report['results'] == report['repeats'][0]['results']
    assert report['repeats'][1]['order'][0] == 'bypass'
    for pair in report['repeats']:
        for label in ('copied', 'shared', 'scaled'):
            row = pair['results'][label]
            assert row['keys'] == [7, 4, 6, 5]
            assert row['metrics']['balanced_accuracy'] == 1.
            assert report['summary'][label]['peak_python_bytes'] > 0
        failed = pair['results']['bypass']
        assert failed['status'] == 'failed' and failed['error_type'] == 'RuntimeError'
        assert failed['message'] == 'bypass unavailable' and 'metrics' not in failed
        assert any(node['operation'] == 'feature_join' for node in failed['graph']['nodes'])
    summary = report['summary']['bypass']
    assert summary['failed_repeats'] == 2 and summary['median_seconds'] is None
    assert summary['peak_python_bytes'] is None and summary['memory_failure']['error_type'] == 'RuntimeError'


@pytest.mark.parametrize('mismatch', [False, True])
def test_permuted_classification_keys_cannot_score_or_establish_equivalence(monkeypatch, comparison_cli, mismatch):
    last = _prediction()
    if mismatch:
        last.prediction.data[0] = [.2, .8]
    predictions = iter([_prediction((4, 7, 6, 5)), _prediction(), _prediction(), last])
    monkeypatch.setattr(dag_comparison, 'evaluate_dag', lambda *_: next(predictions))
    code, report = comparison_cli('--repeats', '2')
    assert code == 2 and report['complete'] is False
    failed = report['results']['copied']
    assert failed['status'] == 'failed' and 'object order' in failed['message']
    assert 'metrics' not in failed and 'predictions' not in failed
    assert [pair['equivalent'] for pair in report['repeats']] == [None, not mismatch]
    assert report['equivalent'] is (False if mismatch else None)
    summary = report['summary']['copied']
    assert summary['failed_repeats'] == 1
    assert summary['median_seconds'] == report['repeats'][1]['results']['copied']['seconds']


@pytest.mark.parametrize('failure', [False, True])
def test_memory_probe_does_not_change_successful_control_results(monkeypatch, comparison_cli, failure):
    def probe(evaluate, label):
        if failure and label == 'shared':
            raise RuntimeError('probe unavailable')
        return 128

    monkeypatch.setattr(dag_comparison, 'evaluate_dag', lambda *_: _prediction())
    monkeypatch.setattr(dag_comparison, 'peak_python_bytes', probe)
    code, report = comparison_cli('--measure-python-memory')
    assert code == (2 if failure else 0)
    assert report['complete'] is (not failure) and report['equivalent'] is True
    assert report['summary']['copied']['peak_python_bytes'] == 128
    assert report['summary']['shared']['median_seconds'] == report['results']['shared']['seconds']
    if failure:
        assert report['summary']['shared']['peak_python_bytes'] is None
        assert report['summary']['shared']['memory_failure']['message'] == 'probe unavailable'
