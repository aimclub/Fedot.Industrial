"""Typed graph grammar, deterministic mutation and selection for the supervised pilots."""

from dataclasses import asdict, dataclass, replace
from itertools import combinations
from random import Random

from .data import canonical_bytes, digest


@dataclass(frozen=True, order=True)
class Branch:
    operations: tuple[str, ...]
    parameter: int = 0

    def __post_init__(self):
        if self.operations not in _BRANCH_OPERATIONS:
            raise ValueError('Unsupported transformation or estimator sequence')
        if type(self.parameter) is not int or self.parameter not in range(4):
            raise ValueError('Unsupported node parameter')
        if self.parameter and self.operations in _MINIROCKET_CONTROLS:
            raise ValueError('MiniRocket baseline parameters are fixed')
        if self.parameter and self.head in NEURAL:
            raise ValueError('Neural recipes are frozen after generation zero')

    @property
    def head(self):
        return self.operations[-1]

    @property
    def regression(self) -> bool:
        return self.operations in _REGRESSION_BRANCH_OPERATIONS


NEURAL = frozenset(('cnn2d_classifier', 'tsc_inception', 'tsc_resnet', 'cnn2d_regressor',
                    'tser_inception', 'tser_resnet'))
MINIROCKET_LOGREG = ('minirocket_extractor', 'logreg')
MINIROCKET_RIDGE = ('minirocket_extractor', 'pilot_ridge')
QUANTILE_LOGREG = ('quantile_extractor_torch', 'logreg')
QUANTILE_RIDGE = ('quantile_extractor_torch', 'pilot_ridge')
RQA_LOGREG = ('recurrence_rqa', 'logreg')
RQA_RIDGE = ('recurrence_rqa', 'pilot_ridge')
RECURRENCE_CNN = ('recurrence_image', 'cnn2d_classifier')
CWT_CNN = ('cwt_image', 'cnn2d_classifier')
FUSIONS = ('mean', 'weighted_mean', 'log_pool', 'logistic')
REGRESSION_FUSIONS = ('mean', 'weighted_mean', 'ridge')
LEARNED_FUSIONS = frozenset(('weighted_mean', 'logistic', 'ridge'))


def _fusion_options(branches):
    if len(branches) == 1:
        return ('mean',)
    if branches[0].regression:
        return ('mean',) if any(branch.head in NEURAL for branch in branches) else REGRESSION_FUSIONS
    return FUSIONS


ANCHOR_OPERATIONS = (
    QUANTILE_LOGREG,
    ('fourier_basis', 'quantile_extractor_torch', 'logreg'),
    ('wavelet_basis', 'quantile_extractor_torch', 'logreg'),
    RQA_LOGREG,
    ('recurrence_rqa', 'pilot_rf'),
    RECURRENCE_CNN,
    ('tsc_inception',),
    ('tsc_resnet',),
    ('quantile_extractor_torch', 'pilot_rf'),
)
REGRESSION_OPERATIONS = (
    QUANTILE_RIDGE,
    ('fourier_basis', 'quantile_extractor_torch', 'pilot_ridge'),
    ('wavelet_basis', 'quantile_extractor_torch', 'pilot_ridge'),
    RQA_RIDGE,
    ('recurrence_rqa', 'pilot_regression_forest'),
    ('recurrence_image', 'cnn2d_regressor'),
    ('tser_inception',),
    ('tser_resnet',),
    ('quantile_extractor_torch', 'pilot_regression_forest'),
)
_MINIROCKET_CONTROLS = (MINIROCKET_LOGREG, MINIROCKET_RIDGE)
_REGRESSION_BRANCH_OPERATIONS = (*REGRESSION_OPERATIONS, MINIROCKET_RIDGE)
_BRANCH_OPERATIONS = (*ANCHOR_OPERATIONS, CWT_CNN, *REGRESSION_OPERATIONS, *_MINIROCKET_CONTROLS)


@dataclass(frozen=True)
class Graph:
    branches: tuple[Branch, ...]
    fusion: str = 'mean'

    def __post_init__(self):
        if (not 1 <= len(self.branches) <= 3 or self.branches != tuple(sorted(self.branches))
                or len({branch.operations for branch in self.branches}) != len(self.branches)):
            raise ValueError('A graph must have one to three distinct, canonically sorted branches')
        if any(branch.operations in _MINIROCKET_CONTROLS for branch in self.branches):
            raise ValueError('MiniRocket is reserved for standalone assessment')
        if len({branch.regression for branch in self.branches}) != 1:
            raise ValueError('A graph cannot combine classification and regression heads')
        if self.fusion not in _fusion_options(self.branches):
            raise ValueError('Fusion is not supported for the task or branch types')

    @classmethod
    def of(cls, branches, fusion='mean'):
        return cls(tuple(sorted(branches)), fusion)

    @property
    def key(self):
        record = asdict(self)
        if self.fusion == 'mean':
            del record['fusion']
        return digest(canonical_bytes(record))

    @property
    def requires_cuda(self):
        return any(branch.head in NEURAL for branch in self.branches)

    @property
    def regression(self):
        return self.branches[0].regression

    def to_history_graph(self):
        from golem.core.optimisers.graph import OptGraph, OptNode

        roots = []
        for branch in self.branches:
            nodes = []
            for name in branch.operations:
                nodes = [OptNode({'name': name, 'params': {'parameter_index': branch.parameter}
                                  if name == branch.head else {}}, nodes_from=nodes)]
            roots.extend(nodes)
        operation = f"pilot_{'prediction' if self.regression else 'probability'}_{self.fusion}"
        return OptGraph(roots[0] if len(roots) == 1 else OptNode(operation, nodes_from=roots))


def parse_graph(value):
    branches = tuple(Branch(tuple(row['operations']), row['parameter']) for row in value['branches'])
    return Graph(branches, value.get('fusion', 'mean'))


def initial(*, regression=False, expanded=False):
    operations = REGRESSION_OPERATIONS if regression else ANCHOR_OPERATIONS
    single_branches = tuple(Graph((Branch(ops),)) for ops in operations)
    pair = (QUANTILE_RIDGE, RQA_RIDGE) if regression else (QUANTILE_LOGREG, RQA_LOGREG)
    ensemble = Graph.of(Branch(ops) for ops in pair)
    if expanded and not regression:
        return (*single_branches[:8], Graph.of((Branch(CWT_CNN),)),
                Graph.of((Branch(CWT_CNN), Branch(RECURRENCE_CNN))))
    return (*single_branches, ensemble)


def proposals(population, seen, count, *, tune, rng: Random, regression=False, expanded=False):
    operations = REGRESSION_OPERATIONS if regression else ANCHOR_OPERATIONS
    if expanded and not regression:
        operations = (*operations, CWT_CNN)
    anchors = tuple(Branch(ops) for ops in operations)
    choices = []
    for parent in population:
        if tune:
            choices.extend(
                Graph.of((*parent.branches[:index], replace(branch, parameter=parameter), *parent.branches[index + 1:]),
                         parent.fusion)
                for index, branch in enumerate(parent.branches) if branch.head not in NEURAL
                for parameter in range(4) if parameter != branch.parameter
            )
        elif len(parent.branches) < 3:
            choices.extend(
                Graph.of((*parent.branches, anchor), parent.fusion) for anchor in anchors
                if anchor.operations not in {branch.operations for branch in parent.branches}
                and parent.fusion in _fusion_options((*parent.branches, anchor))
            )
    if not tune:
        choices.extend(Graph.of(pair) for pair in combinations(anchors, 2))
        choices.extend(Graph.of(group) for group in combinations(anchors, 3))
    if expanded:
        choices.extend(replace(graph, fusion=mode) for graph in population
                       for mode in _fusion_options(graph.branches) if mode != graph.fusion)
        if not tune:
            choices.extend(Graph.of(pair, mode) for pair in combinations(anchors, 2)
                           for mode in _fusion_options(pair)[1:])
    candidates = list({graph.key: graph for graph in choices if graph.key not in seen}.values())
    rng.shuffle(candidates)
    if expanded and not tune:
        comparison = (QUANTILE_RIDGE, RQA_RIDGE) if regression else (QUANTILE_LOGREG, RQA_LOGREG)
        branches = tuple(Branch(ops) for ops in comparison)
        reserved = [Graph.of(branches, mode) for mode in _fusion_options(branches)]
        reserved = [graph for graph in reserved if graph.key not in seen]
        candidates = reserved + [graph for graph in candidates if graph not in reserved]
    return tuple(candidates[:count])


def rank(values):
    return tuple(sorted(values, key=lambda entry: (entry[1], entry[0].key)))
