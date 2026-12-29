"""Compatibility of the FUTURE representation catalog with EXP-future-v2."""

import json
from dataclasses import replace
from hashlib import sha256

import pytest
from golem.core.optimisers.advisor import DefaultChangeAdvisor
from golem.core.optimisers.graph import OptNode
from golem.core.optimisers.optimizer import GraphGenerationParams

from fedot_ind.core.models.future.interval_classification import PoolingConfig
from fedot_ind.core.models.future.interval_config import IntervalModelConfig
from fedot_ind.core.models.future.interval_forecasting import ForecastConfig
from fedot_ind.core.models.future.interval_ssl_config import IntervalSSLConfig
from fedot_ind.core.models.future.search import graphs
from fedot_ind.core.models.future.search.graphs import (
    GRIDS, catalog, from_graph, graph_verifier, prepare, starting_graphs, to_graph,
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


def test_v2_mutation_order_and_connections():
    index = graph_verifier().capability_index
    assert tuple(index) == (
        "future_observed_series", "future_tokens_hydra", "future_tokens_hydra_lags", "future_tokens_lags",
        "future_fusion_film", "future_fusion_residual", "future_fusion_bottleneck",
        "future_classification_read_combined", "future_joint_head_ridge__huber_ridge", "future_context_optional",
    )
    for graph in starting_graphs():
        for node in graph.nodes:
            op = index[node.name]
            assert op.min_parents == op.max_parents == len(node.nodes_from)
            assert op.input_data_types == tuple(index[p.name].output_data_types[0] for p in node.nodes_from)


def test_declared_parent_controls_construction_validation_and_input_type(monkeypatch):
    original = starting_graphs()[0]
    reader = graphs._ROLES["reader"]
    monkeypatch.setitem(graphs._ROLES, "reader", replace(reader, parents=("fusion", "tokens")))
    graph = to_graph(catalog()[0])
    node = _node(graph, "future_classification_read_combined")
    assert [parent.name for parent in node.nodes_from] == ["future_fusion_film", "future_tokens_hydra"]
    capability = graph_verifier().capability_index[node.name]
    assert capability.input_data_types == ("fused_tokens", "local_tokens")
    assert capability.min_parents == capability.max_parents == 2
    with pytest.raises(ValueError, match="Invalid parents"):
        from_graph(original)


def test_catalog_and_validation_follow_the_same_layout_grid(monkeypatch):
    narrowed = tuple(replace(g, values=("unit",)) if g.parameter == "layout" else g for g in GRIDS)
    monkeypatch.setattr(graphs, "GRIDS", narrowed)
    configs = catalog()
    assert len(configs) == 108
    assert {cfg.tokenizer.value for cfg in configs} == {"unit", "hydra_lags", "lags"}
    graph = to_graph(IntervalModelConfig(tokenizer="unit"))
    node = _node(graph, "future_tokens_hydra")
    node.content.pop("params")
    assert from_graph(graph).tokenizer == "unit"
    node.parameters = {"layout": "rotate"}
    assert not graph_verifier()(graph)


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
    with pytest.raises(ValueError, match="Unsupported") as error:
        prepare(graph)
    assert next(iter(params)) in str(error.value)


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
    {"seed": 17}, {"mtf_states": 6}, {"gaf_bins": 4}, {"max_lags": 2},
    {"fusion_options": {"dropout": 0.2}}, {"ssl_config": IntervalSSLConfig(epochs=80)},
    {"classification_readout": "ordered"}, {"classifier_head": "logistic"},
    {"classifier_head": "linear", "classification_readout": "uniform", "pooling_config": PoolingConfig()},
    {"protocol": "history"}, {"forecast_head": "ridge"}, {"forecast_readout": "ordered"},
    {"forecast_config": ForecastConfig(regularization=2)},
    {"mtf_states": 8, "gaf_bins": 4, "seed": 103},
])
def test_extra_model_settings_cannot_be_lost_in_the_base_graph(settings):
    with pytest.raises(ValueError, match="base FUTURE") as error:
        to_graph(IntervalModelConfig(**settings))
    for field in settings:
        assert field in str(error.value)


def test_roundtrip_error_identifies_nested_fields():
    config = IntervalModelConfig(
        fusion_options={"dropout": 0.2}, ssl_config=IntervalSSLConfig(batch_size=16),
        forecast_config=ForecastConfig(huber_iterations=2),
    )
    with pytest.raises(ValueError) as error:
        to_graph(config)
    for field in ("fusion_options.dropout", "ssl_config.batch_size", "forecast_config.huber_iterations"):
        assert field in str(error.value)
