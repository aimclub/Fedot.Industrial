"""Translate the ordered FUTURE v2 representation space to and from GOLEM graphs."""

from itertools import product

from golem.core.adapter import IdentityAdapter
from golem.core.optimisers.graph import OptGraph, OptNode

from fedot_ind.core.optimizer.evaluation.preparation import PreparedEvaluationGraph, canonical_json
from fedot_ind.core.optimizer.graph_validation import (
    IndustrialGraphVerifier, NodePosition, OperationCapabilities, OperationKind,
)
from fedot_ind.core.optimizer.search_policy import ParameterGrid

from ..enums import IntervalFusionMethod, IntervalTokenizerKind as Tokenizer, IntervalTrainingMode
from ..interval_config import IntervalModelConfig

_SOURCE = "future_observed_series"
_HYDRA = "future_tokens_hydra"
_CONTEXT = "future_context_optional"
_READER = "future_classification_read_combined"
_HEAD = "future_joint_head_ridge__huber_ridge"
_TOKENIZERS = {
    _HYDRA: {
        "counts_128": Tokenizer.hydra,
        "counts_events_256": Tokenizer.filter_events,
        "rotate": Tokenizer.rotate,
        "unit": Tokenizer.unit,
    },
    "future_tokens_hydra_lags": {None: Tokenizer.hydra_lags},
    "future_tokens_lags": {None: Tokenizer.lags},
}
_TOKEN_NODES = {kind: (op, layout) for op, layouts in _TOKENIZERS.items() for layout, kind in layouts.items()}
_FUSIONS = {f"future_fusion_{family.value}": family for family in IntervalFusionMethod}
_ROLES = ((_SOURCE,), tuple(_TOKENIZERS), (_CONTEXT,), tuple(_FUSIONS), (_READER,), (_HEAD,))
_PARENTS = ((), (0,), (0,), (1, 2), (3,), (4,))

# The first choice also applies to a new node proposed without parameters.
_FLAGS = (False, True)
GRIDS = (
    ParameterGrid(_SOURCE, "mode", tuple(mode.value for mode in IntervalTrainingMode)),
    ParameterGrid(_HYDRA, "layout", tuple(_TOKENIZERS[_HYDRA])),
    ParameterGrid(_CONTEXT, "mtf", _FLAGS),
    ParameterGrid(_CONTEXT, "gaf", _FLAGS),
)


def _config(tokenizer, family, mode, mtf=False, gaf=False):
    return IntervalModelConfig(
        tokenizer=tokenizer, family=family, mode=mode, mtf_states=4 if mtf else None, gaf_bins=8 if gaf else None,
    )


def catalog() -> tuple[IntervalModelConfig, ...]:
    """Enumerate operations before parameters to preserve v2 tie-breaking order."""
    return tuple(
        _config(tokenizer, family, mode, mtf, gaf)
        for layouts, family in product(_TOKENIZERS.values(), _FUSIONS.values())
        for mode, tokenizer, mtf, gaf in product(IntervalTrainingMode, layouts.values(), _FLAGS, _FLAGS)
    )


def starting_graphs() -> tuple[OptGraph, ...]:
    """Build fresh, independent graphs for the six v2 population seeds."""
    return tuple(to_graph(config) for config in (
        _config("hydra", "film", "initial"),
        _config("hydra_lags", "residual", "values", mtf=True),
        _config("lags", "bottleneck", "initial", gaf=True),
        _config("rotate", "bottleneck", "values"),
        _config("unit", "bottleneck", "hybrid"),
        _config("filter_events", "residual", "initial"),
    ))


def to_graph(config: IntervalModelConfig) -> OptGraph:
    """Encode a base catalog configuration without silently dropping other settings."""
    mtf, gaf = config.mtf_states is not None, config.gaf_bins is not None
    if config != _config(config.tokenizer, config.family, config.mode, mtf, gaf):
        raise ValueError("Expected a base FUTURE search configuration")
    token, layout = _TOKEN_NODES[config.tokenizer]
    operations = (_SOURCE, token, _CONTEXT, f"future_fusion_{config.family.value}", _READER, _HEAD)
    values = (
        {"mode": config.mode.value}, {"layout": layout} if layout else {}, {"mtf": mtf, "gaf": gaf}, {}, {}, {},
    )
    nodes = []
    for name, params, parents in zip(operations, values, _PARENTS, strict=True):
        nodes.append(OptNode({"name": name, "params": params}, nodes_from=[nodes[i] for i in parents]))
    return OptGraph(nodes[-1])


def _parameters(node):
    params = node.parameters
    grids = [grid for grid in GRIDS if grid.operation == node.name]
    if not isinstance(params, dict) or params.keys() - {grid.parameter for grid in grids}:
        raise ValueError(f"Unsupported parameters for {node.name}")
    result = {}
    for grid in grids:
        value = params.get(grid.parameter, grid.values[0])
        if not any(type(value) is type(v) and value == v for v in grid.values):
            raise ValueError(f"Unsupported {grid.parameter} for {node.name}")
        result[grid.parameter] = value
    return result


def _ordered_nodes(graph):
    if len(graph.nodes) != len(_ROLES):
        raise ValueError("Expected six FUTURE nodes")
    ordered = []
    for names, parents in zip(_ROLES, _PARENTS, strict=True):
        matches = [node for node in graph.nodes if node.name in names]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one of {names}")
        node = matches[0]
        incoming = node.nodes_from or ()
        if len(incoming) != len(parents) or {id(p) for p in incoming} != {id(ordered[i]) for i in parents}:
            raise ValueError(f"Invalid parents for {node.name}")
        ordered.append(node)
    return ordered


def from_graph(graph: OptGraph) -> IntervalModelConfig:
    """Resolve the six roles by operation and check the shared source by node identity."""
    nodes = _ordered_nodes(graph)
    _, tokens, _, fusion, _, _ = nodes
    source, params, context, _, _, _ = map(_parameters, nodes)
    tokenizer = _TOKENIZERS[tokens.name][params.get("layout")]
    return _config(tokenizer, _FUSIONS[fusion.name], source["mode"], **context)


def prepare(graph: OptGraph) -> PreparedEvaluationGraph:
    """Snapshot the v2 evaluation record and rebuild the graph with explicit defaults."""
    config = from_graph(graph)
    token, _ = _TOKEN_NODES[config.tokenizer]
    name = token.removeprefix("future_tokens_")
    variants = [] if name == config.tokenizer.value else [config.tokenizer.value]
    context = "stats" + ("_mtf" if config.mtf_states else "") + ("_gaf" if config.gaf_bins else "")
    record = dict(
        recipe=[config.family.value, context, name, variants],
        epochs=0 if config.mode is IntervalTrainingMode.initial else config.ssl_config.epochs,
        mode=config.mode.value, reader=config.classification_readout.value,
        classifier=config.classifier_head.value, forecast_head=config.forecast_head.value,
    )
    return PreparedEvaluationGraph(to_graph(config), canonical_json(record))


def _operation(name, inputs, output, *, tasks=("classification", "ts_forecasting"),
               kind=OperationKind.TRANSFORM, position=NodePosition.SECONDARY, fitted=True):
    return OperationCapabilities(
        name, kind, inputs, (output,), tasks, allowed_positions=(position,),
        min_parents=len(inputs), max_parents=len(inputs), allows_identical_parents=False,
        requires_fit=fitted, requires_target=kind is OperationKind.MODEL,
    )


def _valid_candidate(graph):
    try:
        from_graph(graph)
    except ValueError:
        return False
    return True


def graph_verifier() -> IndustrialGraphVerifier:
    """Build a search-local verifier with the original v2 operation order."""
    operations = (
        _operation(_SOURCE, (), "ts", kind=OperationKind.DATA_SOURCE, position=NodePosition.PRIMARY, fitted=False),
        *(_operation(name, ("ts",), "local_tokens") for name in _TOKENIZERS),
        *(_operation(name, ("local_tokens", "context_tokens"), "fused_tokens") for name in _FUSIONS),
        _operation(_READER, ("fused_tokens",), "tabular", tasks=("classification",)),
        _operation(_HEAD, ("tabular",), "predictions", tasks=("classification",),
                   kind=OperationKind.MODEL, position=NodePosition.ROOT),
        _operation(_CONTEXT, ("ts",), "context_tokens", fitted=False),
    )
    return IndustrialGraphVerifier(
        adapter=IdentityAdapter(), task_type="classification", input_data_type="ts",
        capability_index={op.name: op for op in operations}, legacy_verifier=_valid_candidate,
    )
