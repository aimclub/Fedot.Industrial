"""Versioned TSC candidates combining linear branches with typed classical DAGs."""

from dataclasses import asdict, dataclass, replace
from itertools import combinations
from random import Random

from .dag import DagNode, SupervisedDag, parse_dag
from .dag_mutations import propose_dag_mutations
from .data import canonical_bytes, digest
from .space import ANCHOR_OPERATIONS, CWT_CNN, FUSIONS, NEURAL, RECURRENCE_CNN, Branch, Graph
from .tsc_riemann import RIEMANN_OPERATIONS, supports_riemann


VERSION = 'tsc_graph@3'
POPULATION = 10
EVOLUTION_GENERATIONS = 30
ELITES = 2
Component = Branch | SupervisedDag


def _record(component):
    return component.record() if isinstance(component, SupervisedDag) else asdict(component)


def _component_key(component):
    return digest(canonical_bytes(_record(component)))


@dataclass(frozen=True)
class TscGraph:
    components: tuple[Component, ...]
    fusion: str = 'mean'

    def __post_init__(self):
        if type(self.components) is not tuple or not 1 <= len(self.components) <= 3 or any(
                not isinstance(part, (Branch, SupervisedDag)) or part.regression for part in self.components):
            raise ValueError('Expected one to three TSC components')
        # A linear MiniRocket branch may exist as a separately scored baseline.
        if any(isinstance(part, Branch) and part.operations not in (*ANCHOR_OPERATIONS, CWT_CNN)
               for part in self.components):
            raise ValueError('A branch is outside the TSC search space')
        keys = tuple(map(_component_key, self.components))
        if keys != tuple(sorted(set(keys))) or self.fusion not in (FUSIONS if len(keys) > 1 else ('mean',)):
            raise ValueError('Invalid component order, repeated component or incompatible fusion')

    @classmethod
    def of(cls, components, fusion='mean'):
        return cls(tuple(sorted(components, key=_component_key)), fusion)

    @property
    def requires_cuda(self):
        return any(isinstance(part, Branch) and part.head in NEURAL for part in self.components)

    @property
    def key(self):
        return digest(canonical_bytes(self.record()))

    def record(self):
        return dict(version=VERSION, components=[_record(part) for part in self.components], fusion=self.fusion)

    def to_history_graph(self):
        from golem.core.optimisers.graph import OptGraph, OptNode

        roots = [(part.to_history_graph() if isinstance(part, SupervisedDag) else
                  Graph.of((part,)).to_history_graph()).root_node for part in self.components]
        return OptGraph(roots[0] if len(roots) == 1 else OptNode(f'pilot_probability_{self.fusion}', nodes_from=roots))


def parse_tsc_graph(value):
    if (not isinstance(value, dict) or set(value) != {'version', 'components', 'fusion'}
            or value['version'] != VERSION or not isinstance(value['components'], list)):
        raise ValueError('Expected a tsc_graph@3 record')
    parts = []
    for row in value['components']:
        if not isinstance(row, dict):
            raise ValueError('Expected a component record')
        if row.get('version') == 'supervised_dag@1':
            parts.append(parse_dag(row))
        elif set(row) == {'operations', 'parameter'} and isinstance(row['operations'], (tuple, list)):
            parts.append(Branch(tuple(row['operations']), row['parameter']))
        else:
            raise ValueError('Unsupported TSC component record')
    return TscGraph(tuple(parts), value['fusion'])


def _feature_pair(transform):
    return SupervisedDag((
        DagNode('input', 'input'), DagNode('left', transform, ('input',)), DagNode('right', transform, ('input',)),
        DagNode('a', 'logreg', ('left',)), DagNode('b', 'pilot_rf', ('right',)),
        DagNode('mean', 'pilot_probability_mean', ('a', 'b')),
    ), 'mean')


def feature_component(transform, head):
    return SupervisedDag((DagNode('input', 'input'), DagNode('features', transform, ('input',)),
                          DagNode('model', head, ('features',))), 'model')


@dataclass(frozen=True)
class TscSpace:
    channels: int
    length: int
    learned_fusion: bool = True

    def __post_init__(self):
        if (type(self.channels) is not int or type(self.length) is not int or self.channels < 1
                or self.length < 2 or type(self.learned_fusion) is not bool):
            raise ValueError('Expected a valid TSC panel and an explicit learned-fusion capability')

    @property
    def transforms(self):
        if self.length < 8:
            return ()
        return ('recurrence_rqa', *(RIEMANN_OPERATIONS if supports_riemann(self.channels, self.length) else ()))

    @property
    def fusions(self):
        return FUSIONS if self.learned_fusion else ('mean', 'log_pool')

    def pool(self):
        linear = tuple(Branch(ops) for ops in (*ANCHOR_OPERATIONS, CWT_CNN) if self.length >= 8 or
                       not any(name.startswith('recurrence_') for name in ops))
        feature_nodes = tuple(feature_component(name, head) for name in self.transforms
                              for head in ('logreg', 'pilot_rf'))
        return (*linear, *feature_nodes, *(_feature_pair(name) for name in self.transforms))

    def initial(self):
        pool = self.pool()
        priority = [TscGraph.of((Branch(CWT_CNN),)),
                    TscGraph.of((Branch(CWT_CNN), Branch(RECURRENCE_CNN))) if self.transforms else
                    TscGraph.of((Branch(CWT_CNN), Branch(('tsc_resnet',))))]
        for name in self.transforms:
            if name in RIEMANN_OPERATIONS:
                priority.append(TscGraph.of((feature_component(name, 'logreg'),)))
        if self.transforms:
            priority.append(TscGraph.of((_feature_pair(self.transforms[0]),)))
        others = (TscGraph.of((part,)) for part in pool)
        return tuple({graph.key: graph for graph in (*priority, *others)}.values())[:POPULATION]


@dataclass(frozen=True)
class TscMutation:
    family: str
    graph: TscGraph
    parent: str | None


def _mutations(space, graph, *, seed):
    parts = graph.components
    for index, part in enumerate(parts):
        if isinstance(part, SupervisedDag):
            for item in propose_dag_mutations(part, set(), seed=seed, count=4):
                group = (*parts[:index], item.graph, *parts[index + 1:])
                if len(set(map(_component_key, group))) == len(group):
                    yield TscMutation(item.family, TscGraph.of(group, graph.fusion), graph.key)
        elif part.head not in NEURAL:
            for parameter in range(4):
                group = (*parts[:index], replace(part, parameter=parameter), *parts[index + 1:])
                if len(set(map(_component_key, group))) == len(group):
                    yield TscMutation('parameters', TscGraph.of(group, graph.fusion), graph.key)
    if len(parts) > 1:
        for fusion in space.fusions:
            yield TscMutation('fusion', TscGraph.of(parts, fusion), graph.key)
    if len(parts) < 3:
        existing = set(map(_component_key, parts))
        for added in space.pool():
            if _component_key(added) not in existing:
                yield TscMutation('add', TscGraph.of((*parts, added), graph.fusion), graph.key)


def propose(space, parents, seen, *, seed, count):
    """Prefer bounded structural changes, then fill from other mutations and new combinations."""
    if type(count) is not int or count < 0:
        raise ValueError('Proposal count must be nonnegative')
    rng = Random(seed)
    mutations = [item for graph in parents for item in _mutations(space, graph, seed=seed)]
    rng.shuffle(mutations)
    structural = [item for item in mutations if item.family in ('share', 'skip')]
    record = dict.fromkeys(seen)
    accepted = []

    def accept(items):
        for item in items:
            if len(accepted) == count:
                break
            if item.graph.key not in record:
                accepted.append(item)
                record[item.graph.key] = None

    accept(structural[:2])
    accept(mutations)
    if len(accepted) < count:
        pool = list(space.pool())
        rng.shuffle(pool)
        accept(TscMutation('combine', TscGraph.of(parts, fusion), None) for width in (2, 3)
               for parts in combinations(pool, width) for fusion in space.fusions)
    return tuple(accepted)
