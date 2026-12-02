"""Versioned, typed supervised graph configuration preserving shared parents."""

from dataclasses import dataclass
from enum import Enum

from .data import canonical_bytes, digest
from .tsc_riemann import RIEMANN_OPERATIONS


class Kind(str, Enum):
    PANEL = 'panel'
    FEATURES = 'features'
    PROBABILITIES = 'probabilities'
    VALUES = 'values'


@dataclass(frozen=True)
class Operation:
    inputs: frozenset[Kind]
    output: Kind
    min_parents: int = 1
    max_parents: int = 1
    tunable: bool = False


_FEATURES = frozenset({Kind.FEATURES})
OPERATIONS = {
    'input': Operation(frozenset(), Kind.PANEL, 0, 0),
    'recurrence_rqa': Operation(frozenset({Kind.PANEL}), Kind.FEATURES),
    **{name: Operation(frozenset({Kind.PANEL}), Kind.FEATURES) for name in RIEMANN_OPERATIONS},
    'feature_scale': Operation(_FEATURES, Kind.FEATURES),
    'feature_join': Operation(_FEATURES, Kind.FEATURES, 2, 3),
    'logreg': Operation(_FEATURES, Kind.PROBABILITIES, tunable=True),
    'pilot_rf': Operation(_FEATURES, Kind.PROBABILITIES, tunable=True),
    'pilot_ridge': Operation(_FEATURES, Kind.VALUES, tunable=True),
    'pilot_regression_forest': Operation(_FEATURES, Kind.VALUES, tunable=True),
    'pilot_probability_mean': Operation(frozenset({Kind.PROBABILITIES}), Kind.PROBABILITIES, 2, 3),
    'pilot_probability_log_pool': Operation(frozenset({Kind.PROBABILITIES}), Kind.PROBABILITIES, 2, 3),
    'pilot_prediction_mean': Operation(frozenset({Kind.VALUES}), Kind.VALUES, 2, 3),
}


@dataclass(frozen=True)
class DagNode:
    key: str
    operation: str
    parents: tuple[str, ...] = ()
    parameter: int = 0

    def __post_init__(self):
        if (type(self.key) is not str or not self.key or type(self.operation) is not str
                or self.operation not in OPERATIONS or type(self.parents) is not tuple
                or any(type(parent) is not str or not parent for parent in self.parents)
                or len(set(self.parents)) != len(self.parents)):
            raise ValueError('Malformed or unsupported DAG node')
        rule = OPERATIONS[self.operation]
        if not rule.min_parents <= len(self.parents) <= rule.max_parents:
            raise ValueError('DAG operation arity does not match')
        if type(self.parameter) is not int or self.parameter not in range(4 if rule.tunable else 1):
            raise ValueError('Unsupported DAG node parameter')

    @property
    def kind(self):
        return OPERATIONS[self.operation].output


@dataclass(frozen=True)
class SupervisedDag:
    nodes: tuple[DagNode, ...]
    root: str

    def __post_init__(self):
        if type(self.root) is not str or type(self.nodes) is not tuple or not 1 <= len(self.nodes) <= 24 or (
                any(not isinstance(node, DagNode) for node in self.nodes)):
            raise ValueError('A DAG requires one to 24 nodes')
        order = self.topological()
        if self.root != order[-1].key or order[-1].kind not in (Kind.PROBABILITIES, Kind.VALUES):
            raise ValueError('DAG root must be a prediction')
        if sum(node.operation == 'input' for node in order) != 1:
            raise ValueError('A DAG requires exactly one input panel')
        if order[-1].kind is Kind.VALUES and any(node.operation == RIEMANN_OPERATIONS[1] for node in order):
            raise ValueError('Class-centre Riemann features require a classification DAG')

    def topological(self):
        nodes = {node.key: node for node in self.nodes}
        if len(nodes) != len(self.nodes):
            raise ValueError('DAG node identifiers must be unique')
        ordered, depths, active = [], {}, set()

        def visit(key):
            if key in active:
                raise ValueError('DAG has a cycle')
            if key not in nodes:
                raise ValueError('DAG parent or root is absent')
            if key in depths:
                return depths[key]
            active.add(key)
            node = nodes[key]
            level = 1 + max((visit(parent) for parent in node.parents), default=0)
            if level > 8:
                raise ValueError('DAG exceeds maximum depth')
            if any(nodes[parent].kind not in OPERATIONS[node.operation].inputs for parent in node.parents):
                raise ValueError('DAG edge has incompatible kinds')
            active.remove(key)
            depths[key] = level
            ordered.append(node)
            return level

        visit(self.root)
        if len(ordered) != len(self.nodes):
            raise ValueError('DAG has nodes unreachable from the prediction')
        return tuple(ordered)

    @property
    def regression(self):
        return self.topological()[-1].kind is Kind.VALUES

    def record(self):
        order = self.topological()
        index = {node.key: str(i) for i, node in enumerate(order)}
        return dict(version='supervised_dag@1', root=index[self.root], nodes=[
            dict(key=index[node.key], operation=node.operation, parents=[index[key] for key in node.parents],
                 parameter=node.parameter) for node in order])

    @property
    def key(self):
        return digest(canonical_bytes(self.record()))

    def to_history_graph(self):
        from golem.core.optimisers.graph import OptGraph, OptNode

        nodes = {}
        for node in self.topological():
            nodes[node.key] = OptNode({'name': node.operation, 'params': {'parameter_index': node.parameter}},
                                      nodes_from=[nodes[key] for key in node.parents])
        return OptGraph(nodes[self.root])


def parse_dag(value):
    if type(value) is not dict or set(value) != {'version', 'root', 'nodes'} or (
            value['version'] != 'supervised_dag@1' or type(value['root']) is not str
            or type(value['nodes']) is not list):
        raise ValueError('Expected a supervised_dag@1 record')
    nodes = []
    for row in value['nodes']:
        if type(row) is not dict or set(row) != {'key', 'operation', 'parents', 'parameter'} or (
                type(row['parents']) is not list):
            raise ValueError('Malformed DAG node record')
        nodes.append(DagNode(row['key'], row['operation'], tuple(row['parents']), row['parameter']))
    return SupervisedDag(tuple(nodes), value['root'])


def read_supervised_graph(value):
    from .space import parse_graph

    return parse_dag(value) if isinstance(value, dict) and 'version' in value else parse_graph(value)


def shared_comparison_graph(*, regression=False, shared=True):
    names = ('pilot_ridge', 'pilot_regression_forest', 'pilot_prediction_mean') if regression else (
        'logreg', 'pilot_rf', 'pilot_probability_mean')
    nodes = [DagNode('input', 'input'), DagNode('features', 'recurrence_rqa', ('input',))]
    if not shared:
        nodes.append(DagNode('features-copy', 'recurrence_rqa', ('input',)))
    nodes.extend((DagNode('a', names[0], ('features',)),
                  DagNode('b', names[1], ('features' if shared else 'features-copy',)),
                  DagNode('mean', names[2], ('a', 'b'))))
    return SupervisedDag(tuple(nodes), 'mean')
