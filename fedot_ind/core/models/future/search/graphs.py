"""Translate the ordered FUTURE v2 representation space to and from GOLEM graphs."""

from dataclasses import dataclass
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


@dataclass(frozen=True)
class _Role:
    operations: tuple[str, ...]
    output: str
    parents: tuple[str, ...] = ()
    tasks: tuple[str, ...] = ("classification", "ts_forecasting")
    kind: OperationKind = OperationKind.TRANSFORM
    position: NodePosition = NodePosition.SECONDARY
    requires_fit: bool = True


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
_FUSION_NODES = {family: name for name, family in _FUSIONS.items()}

# Construction order. Each role consumes the outputs of its named parents.
_ROLES = {
    "source": _Role(
        (_SOURCE,), "ts", kind=OperationKind.DATA_SOURCE, position=NodePosition.PRIMARY, requires_fit=False,
    ),
    "tokens": _Role(tuple(_TOKENIZERS), "local_tokens", ("source",)),
    "context": _Role((_CONTEXT,), "context_tokens", ("source",), requires_fit=False),
    "fusion": _Role(tuple(_FUSIONS), "fused_tokens", ("tokens", "context")),
    "reader": _Role((_READER,), "tabular", ("fusion",), tasks=("classification",)),
    "head": _Role(
        (_HEAD,), "predictions", ("reader",), tasks=("classification",),
        kind=OperationKind.MODEL, position=NodePosition.ROOT,
    ),
}

# v2 encodes optional modalities as flags. The numeric settings belong to this search profile.
_BASE_CONTEXT = {"mtf": ("mtf_states", 4), "gaf": ("gaf_bins", 8)}
GRIDS = (
    ParameterGrid(_SOURCE, "mode", tuple(mode.value for mode in IntervalTrainingMode)),
    ParameterGrid(_HYDRA, "layout", tuple(_TOKENIZERS[_HYDRA])),
    *(ParameterGrid(_CONTEXT, flag, (False, True)) for flag in _BASE_CONTEXT),
)


def _config(tokenizer, family, mode, **flags):
    context = {key: value for flag, (key, value) in _BASE_CONTEXT.items() if flags.get(flag)}
    return IntervalModelConfig(tokenizer=tokenizer, family=family, mode=mode, **context)


def _context_flags(config):
    return {flag: getattr(config, key) is not None for flag, (key, _) in _BASE_CONTEXT.items()}


def _decode(operations, parameters):
    tokenizer = _TOKENIZERS[operations["tokens"]][parameters["tokens"].get("layout")]
    return _config(tokenizer, _FUSIONS[operations["fusion"]], parameters["source"]["mode"], **parameters["context"])


def _grids(operation, grids):
    return {grid.parameter: grid.values for grid in grids if grid.operation == operation}


def _options(operation):
    grids = _grids(operation, GRIDS)
    for values in product(*grids.values()):
        yield dict(zip(grids, values, strict=True))


def catalog() -> tuple[IntervalModelConfig, ...]:
    """Enumerate operations before parameters to preserve v2 tie-breaking order."""
    configs = []
    for names in product(*(role.operations for role in _ROLES.values())):
        operations = dict(zip(_ROLES, names, strict=True))
        for options in product(*(_options(name) for name in names)):
            configs.append(_decode(operations, dict(zip(_ROLES, options, strict=True))))
    return tuple(configs)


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


def _operations(config):
    selected = {"tokens": _TOKEN_NODES[config.tokenizer][0], "fusion": _FUSION_NODES[config.family]}
    return {key: role.operations[0] if len(role.operations) == 1 else selected[key] for key, role in _ROLES.items()}


def _build_graph(config):
    _, layout = _TOKEN_NODES[config.tokenizer]
    settings = {
        "source": {"mode": config.mode.value},
        "tokens": {"layout": layout} if layout is not None else {},
        "context": _context_flags(config),
    }
    nodes = {}
    for key, name in _operations(config).items():
        role = _ROLES[key]
        content = {"name": name, "params": settings.get(key, {})}
        nodes[key] = OptNode(content, nodes_from=[nodes[parent] for parent in role.parents])
    return OptGraph(nodes["head"])


def _changed_fields(expected, restored):
    for key in expected | restored:
        if key not in expected or key not in restored:
            yield key
        elif isinstance(expected[key], dict) and isinstance(restored[key], dict):
            for field in _changed_fields(expected[key], restored[key]):
                yield f"{key}.{field}"
        elif expected[key] != restored[key]:
            yield key


def to_graph(config: IntervalModelConfig) -> OptGraph:
    """Reject any model settings lost when decoding the generated graph."""
    graph = _build_graph(config)
    restored = from_graph(graph)
    if restored != config:
        lost = _changed_fields(config.to_dict(), restored.to_dict())
        raise ValueError(f"Unsupported fields in base FUTURE search configuration: {', '.join(lost)}")
    return graph


def _parameters(node, grids):
    params = node.parameters
    grids = _grids(node.name, grids)
    if not isinstance(params, dict):
        raise ValueError(f"Unsupported parameters for {node.name}")
    if unknown := params.keys() - grids.keys():
        raise ValueError(f"Unsupported parameters for {node.name}: {', '.join(sorted(map(str, unknown)))}")
    result = {}
    for key, choices in grids.items():
        value = params.get(key, choices[0])
        if not any(type(value) is type(v) and value == v for v in choices):
            raise ValueError(f"Unsupported {key} for {node.name}")
        result[key] = value
    return result


def _nodes_by_role(graph):
    if len(graph.nodes) != len(_ROLES):
        raise ValueError("Expected one node per FUTURE role")
    nodes = {}
    for key, role in _ROLES.items():
        matches = [node for node in graph.nodes if node.name in role.operations]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one node for {key}")
        node = matches[0]
        incoming = node.nodes_from or ()
        expected = {id(nodes[parent]) for parent in role.parents}
        if len(incoming) != len(role.parents) or {id(p) for p in incoming} != expected:
            raise ValueError(f"Invalid parents for {node.name}")
        nodes[key] = node
    return nodes


def from_graph(graph: OptGraph) -> IntervalModelConfig:
    """Resolve the six roles by operation and check the shared source by node identity."""
    nodes = _nodes_by_role(graph)
    return _decode(
        {key: node.name for key, node in nodes.items()},
        {key: _parameters(node, GRIDS) for key, node in nodes.items()},
    )


def _record(config):
    token, _ = _TOKEN_NODES[config.tokenizer]
    name = token.removeprefix("future_tokens_")
    variants = [] if name == config.tokenizer.value else [config.tokenizer.value]
    context = "stats" + "".join(f"_{flag}" for flag, enabled in _context_flags(config).items() if enabled)
    return dict(
        recipe=[config.family.value, context, name, variants],
        epochs=0 if config.mode is IntervalTrainingMode.initial else config.ssl_config.epochs,
        mode=config.mode.value, reader=config.classification_readout.value,
        classifier=config.classifier_head.value, forecast_head=config.forecast_head.value,
    )


def prepare(graph: OptGraph) -> PreparedEvaluationGraph:
    """Snapshot the v2 evaluation record and rebuild the graph with explicit defaults."""
    config = from_graph(graph)
    return PreparedEvaluationGraph(_build_graph(config), canonical_json(_record(config)))


def _operation(name, role):
    inputs = tuple(_ROLES[parent].output for parent in role.parents)
    return OperationCapabilities(
        name, role.kind, inputs, (role.output,), role.tasks, allowed_positions=(role.position,),
        min_parents=len(inputs), max_parents=len(inputs), allows_identical_parents=False,
        requires_fit=role.requires_fit, requires_target=role.kind is OperationKind.MODEL,
    )


def _valid_candidate(graph):
    try:
        from_graph(graph)
    except ValueError:
        return False
    return True


def graph_verifier(*, candidate_check=_valid_candidate) -> IndustrialGraphVerifier:
    """Build a search-local verifier with the original v2 operation order."""
    index = {name: _operation(name, role) for role in _ROLES.values() for name in role.operations}
    # v2 offered the optional context last when enumerating mutation candidates.
    index[_CONTEXT] = index.pop(_CONTEXT)
    return IndustrialGraphVerifier(
        adapter=IdentityAdapter(), task_type="classification", input_data_type="ts",
        capability_index=index, legacy_verifier=candidate_check,
    )
