"""The PAPER-04 typed graph space, independent of how parents are selected."""

from collections import Counter
from dataclasses import dataclass, replace
from enum import Enum

from .dag import DagNode, SupervisedDag, shared_comparison_graph
from .dag_mutations import _replace_node, _shares, add_feature_path
from .head_params import HEAD_PARAMS
from .tsc_riemann import RIEMANN_OPERATIONS, supports_riemann
from .tsc_space_v3 import feature_component


class Shape(str, Enum):
    TREE = 'tree'
    DAG = 'dag'


class ShapeRejection(ValueError):
    """A well-typed graph uses a structural feature forbidden in this arm."""


_FUSIONS = ('pilot_probability_mean', 'pilot_probability_log_pool')
_EDITS = ('restart', 'head', 'parameter', 'transform', 'scale', 'skip', 'share', 'fusion')


def structure(graph):
    order = graph.topological()
    uses = Counter(parent for node in order for parent in node.parents)
    ancestors, bypasses = {}, 0
    for node in order:
        bypasses += sum(any(parent in ancestors[sibling] for sibling in node.parents if sibling != parent)
                        for parent in node.parents)
        ancestors[node.key] = set(node.parents).union(*(ancestors[parent] for parent in node.parents))
    return dict(shared_nodes=sum(uses[node.key] > 1 for node in order if node.operation != 'input'),
                bypasses=bypasses)


@dataclass(frozen=True)
class DagSpace:
    channels: int
    length: int

    def __post_init__(self):
        if type(self.channels) is not int or type(self.length) is not int or self.channels < 1 or self.length < 8:
            raise ValueError('The classical TSC contrast requires channels and at least eight points')

    @property
    def transforms(self):
        return ('recurrence_rqa', *(RIEMANN_OPERATIONS if supports_riemann(self.channels, self.length) else ()))

    @property
    def operations(self):
        return ('input', *self.transforms, 'feature_scale', 'feature_join', *HEAD_PARAMS, *_FUSIONS)

    def initial(self):
        merged_features = SupervisedDag((
            DagNode('input', 'input'),
            DagNode('left', 'recurrence_rqa', ('input',)),
            DagNode('right', 'recurrence_rqa', ('input',)),
            DagNode('scaled', 'feature_scale', ('right',)),
            DagNode('join', 'feature_join', ('left', 'scaled')),
            DagNode('head', 'logreg', ('join',)),
        ), 'head')
        return (feature_component('recurrence_rqa', 'pilot_rf'), feature_component('recurrence_rqa', 'logreg'),
                shared_comparison_graph(shared=False), merged_features)

    def validate(self, graph, shape):
        if not isinstance(shape, Shape) or not isinstance(graph, SupervisedDag):
            raise ValueError('Expected an explicit graph shape and a validated supervised DAG')
        if graph.regression or any(node.operation not in self.operations for node in graph.nodes):
            raise ValueError('Graph uses an operation outside the frozen classical TSC catalog')
        features = structure(graph)
        if shape is Shape.TREE and (features['shared_nodes'] or features['bypasses']):
            raise ShapeRejection('Tree permits no shared computation or bypass')
        return features

    def record(self):
        return dict(channels=self.channels, length=self.length, operations=self.operations,
                    head_parameters=HEAD_PARAMS, edits=_EDITS, initial=[graph.key for graph in self.initial()])


def _edit(space, parent, family, rng, initial):
    if family == 'restart':
        return rng.choice(initial)
    if family == 'share':
        shares = tuple(_shares(parent))
        if not shares:
            raise ValueError('No matching feature nodes to share')
        return rng.choice(shares)
    if family == 'transform':
        if len(space.transforms) < 2:
            raise ValueError('No alternative transform for this panel')
        node = rng.choice([node for node in parent.topological() if node.operation in space.transforms])
        choices = [name for name in space.transforms if name != node.operation]
        return _replace_node(parent, replace(node, operation=rng.choice(choices)))
    if family == 'fusion':
        fusions = [node for node in parent.topological() if node.operation in _FUSIONS]
        if not fusions:
            raise ValueError('No probability fusion to change')
        node = rng.choice(fusions)
        return _replace_node(parent, replace(node, operation=_FUSIONS[1 - _FUSIONS.index(node.operation)]))
    head = rng.choice([node for node in parent.topological() if node.operation in HEAD_PARAMS])
    if family == 'head':
        next_head, = (name for name in HEAD_PARAMS if name != head.operation)
        return _replace_node(parent, replace(head, operation=next_head, parameter=0))
    if family == 'parameter':
        choices = [index for index in range(len(HEAD_PARAMS[head.operation][1])) if index != head.parameter]
        return _replace_node(parent, replace(head, parameter=rng.choice(choices)))
    return add_feature_path(parent, head.key, bypass=family == 'skip')


def draw(space, parent, rng, initial):
    """One proposal attempt; even an inapplicable edit consumes this draw."""
    family = rng.choice(_EDITS)
    try:
        return family, _edit(space, parent, family, rng, initial), None
    except ValueError as error:
        return family, None, str(error)
