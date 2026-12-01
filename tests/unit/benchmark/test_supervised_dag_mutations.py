import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot.dag import parse_dag, shared_comparison_graph
from benchmark.industrial.experiments.supervised_pilot.dag_comparison import _matrices
from benchmark.industrial.experiments.supervised_pilot.dag_mutations import add_feature_path, propose_dag_mutations
from benchmark.industrial.experiments.supervised_pilot.data import Panel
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
