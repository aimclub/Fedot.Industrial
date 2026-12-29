"""Compatibility of the FUTURE representation catalog with EXP-future-v2."""

import json
from hashlib import sha256

import pytest
from golem.core.optimisers.advisor import DefaultChangeAdvisor
from golem.core.optimisers.graph import OptNode
from golem.core.optimisers.optimizer import GraphGenerationParams

from fedot_ind.core.models.future.interval_config import IntervalModelConfig
from fedot_ind.core.models.future.search.graphs import (
    catalog, from_graph, graph_verifier, prepare, starting_graphs, to_graph,
)
from fedot_ind.core.optimizer.graph_validation import industrial_capability_index
from fedot_ind.core.optimizer.mutation_runtime import load_runtime_operation_catalog


def _node(graph, name):
    return next(node for node in graph.nodes if node.name == name)


def test_ordered_v2_catalog_and_starts():
    verifier = graph_verifier()
    configs = catalog()
    ids = []
    for config in configs:
        graph = to_graph(config)
        assert verifier(graph), verifier.last_report
        assert from_graph(graph) == config
        ids.append(prepare(graph).configuration_id)

    # SHA-256 of the newline-separated configuration IDs exported at c4e3c688.
    assert len(configs) == len(set(ids)) == 216
    assert sha256("\n".join(ids).encode()).hexdigest() == (
        "9a818e8dfb465641fb4441263285dff41a7a60f31f98627dd9a90dae44113b4d"
    )
    assert [configs.index(from_graph(graph)) for graph in starting_graphs()] == [0, 162, 205, 120, 140, 52]


def test_default_model_uses_rotated_hydra_and_joint_heads():
    graph = to_graph(IntervalModelConfig())
    assert _node(graph, "future_tokens_hydra").parameters == {"layout": "rotate"}
    assert json.loads(prepare(graph).configuration_json) == {
        "recipe": ["bottleneck", "stats", "hydra", ["rotate"]], "mode": "values", "epochs": 40,
        "reader": "combined", "classifier": "ridge", "forecast_head": "huber_ridge",
    }


def test_optional_context_is_local_and_visible_to_the_mutation_planner():
    before = dict(industrial_capability_index())
    verifier = graph_verifier()
    index = verifier.capability_index
    params = GraphGenerationParams(
        adapter=verifier.adapter, advisor=DefaultChangeAdvisor("classification"), available_node_types=tuple(index),
    )
    params.verifier = verifier
    operations = load_runtime_operation_catalog(params)
    assert not operations.unavailable
    assert len(index) == 10 and "future_context_optional" in index
    assert {op.name for op in operations.capabilities} == set(index)
    assert before == dict(industrial_capability_index())
    assert set(index).isdisjoint(before)


def test_parameterless_replacement_defaults_and_canonical_snapshot():
    graph = starting_graphs()[0]
    for node in graph.nodes:
        node.content.pop("params")
    _node(graph, "future_fusion_film").nodes_from.reverse()
    snapshot = prepare(graph)
    assert all("params" not in node.content for node in graph.nodes)
    assert _node(snapshot.graph, "future_tokens_hydra").parameters == {"layout": "counts_128"}
    assert _node(snapshot.graph, "future_context_optional").parameters == {"mtf": False, "gaf": False}
    assert _node(snapshot.graph, "future_observed_series").parameters == {"mode": "initial"}
    _node(graph, "future_context_optional").parameters = {"gaf": True}
    assert prepare(graph).configuration_id != snapshot.configuration_id
    assert from_graph(snapshot.graph) == from_graph(starting_graphs()[0]) == catalog()[0]


@pytest.mark.parametrize("name, params", [
    ("future_observed_series", {"mode": "unknown"}),
    ("future_tokens_hydra", {"layout": "counts_256"}),
    ("future_context_optional", {"mtf": 1}),
    ("future_context_optional", {"gaf": None}),
    ("future_fusion_film", {"dropout": 0.1}),
    ("future_joint_head_ridge__huber_ridge", {"seed": 17}),
])
def test_unknown_or_wrongly_typed_parameters_cannot_alias_candidates(name, params):
    graph = starting_graphs()[0]
    _node(graph, name).content["params"] = params
    assert not graph_verifier()(graph)
    with pytest.raises(ValueError, match="Unsupported"):
        prepare(graph)


def test_context_must_share_the_same_source():
    graph = starting_graphs()[0]
    source = _node(graph, "future_observed_series")
    _node(graph, "future_context_optional").nodes_from = [OptNode(source.content.copy())]
    with pytest.raises(ValueError, match="Invalid parents"):
        from_graph(graph)
    assert not graph_verifier()(graph)


def test_duplicate_tokenizer_cannot_replace_context():
    graph = starting_graphs()[0]
    _node(graph, "future_context_optional").content = {"name": "future_tokens_lags"}
    with pytest.raises(ValueError, match="exactly one"):
        prepare(graph)
    assert not graph_verifier()(graph)


def test_layout_is_invalid_after_replacing_hydra_with_lags():
    graph = starting_graphs()[0]
    node = _node(graph, "future_tokens_hydra")
    node.content["name"] = "future_tokens_lags"
    assert not graph_verifier()(graph)
    node.content.pop("params")
    assert graph_verifier()(graph)
    assert from_graph(graph).tokenizer == "lags"


@pytest.mark.parametrize("settings", [
    {"seed": 17}, {"mtf_states": 6}, {"fusion_options": {"dropout": 0.2}}, {"classifier_head": "logistic"},
])
def test_extra_model_settings_cannot_be_lost_in_the_base_graph(settings):
    with pytest.raises(ValueError, match="base FUTURE"):
        to_graph(IntervalModelConfig(**settings))
