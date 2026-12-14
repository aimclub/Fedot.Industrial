"""Bounded structural simplification with a paired TRAIN quality guard."""

from dataclasses import dataclass, replace
from math import isfinite
from statistics import mean

from .dag import OPERATIONS, SupervisedDag
from .space import Branch, CWT_CNN, LEARNED_FUSIONS
from .tsc_riemann import RIEMANN_OPERATIONS
from .tsc_space_v3 import TscGraph

_UNARY_IDENTITY = frozenset(('feature_join', 'pilot_probability_mean'))
_FITTED_DAG_OPERATIONS = frozenset(('logreg', 'pilot_rf', 'feature_scale', *RIEMANN_OPERATIONS))


@dataclass(frozen=True)
class Complexity:
    nodes: int
    fitted_nodes: int
    edges: int
    depth: int

    def strictly_lighter(self, reference):
        return (self.nodes <= reference.nodes and self.fitted_nodes <= reference.fitted_nodes
                and (self.nodes, self.fitted_nodes) != (reference.nodes, reference.fitted_nodes))


def complexity(graph):
    sizes, edges, fitted, depths = [], [], [], []
    for part in graph.components:
        if isinstance(part, Branch):
            size = len(part.operations)
            sizes.append(size)
            edges.append(size - 1)
            fitted.append(2 if part.operations == CWT_CNN else 1)
            depths.append(size)
        else:
            order = part.topological()
            level = {}
            for node in order:
                level[node.key] = 1 + max((level[parent] for parent in node.parents), default=0)
            sizes.append(len(order))
            edges.append(sum(len(node.parents) for node in order))
            fitted.append(sum(node.operation in _FITTED_DAG_OPERATIONS for node in order))
            depths.append(level[part.root])
    fusion = len(sizes) > 1
    return Complexity(sum(sizes) + fusion, sum(fitted) + (fusion and graph.fusion in LEARNED_FUSIONS),
                      sum(edges) + (len(sizes) if fusion else 0), max(depths) + fusion)


@dataclass(frozen=True)
class PruningPolicy:
    max_trials: int = 12
    mean_drop: float = .01
    fold_drop: float = .03
    latency_noise: float = .05

    def __post_init__(self):
        if (type(self.max_trials) is not int or self.max_trials < 1
                or not all(type(v) in (float, int) and isfinite(v) and 0 <= v <= 1
                           for v in (self.mean_drop, self.fold_drop, self.latency_noise))
                or self.mean_drop > self.fold_drop):
            raise ValueError('Invalid pruning budget or tolerance')


@dataclass(frozen=True)
class Measurement:
    fold_quality: tuple[float, ...]
    predict_seconds: float | None = None

    def __post_init__(self):
        if (type(self.fold_quality) is not tuple or not self.fold_quality
                or not all(type(v) in (float, int) and isfinite(v) and 0 <= v <= 1 for v in self.fold_quality)
                or (self.predict_seconds is not None
                    and (not isfinite(self.predict_seconds) or self.predict_seconds <= 0))):
            raise ValueError('Invalid TRAIN quality or prediction time')

    @property
    def score(self):
        return mean(self.fold_quality)


@dataclass(frozen=True)
class EvaluationFailure:
    reason: str


@dataclass(frozen=True)
class PruningCandidate:
    graph: TscGraph
    edit: str


@dataclass(frozen=True)
class Trial:
    graph: TscGraph
    edit: str
    measurement: Measurement | None
    complexity: Complexity
    result: str


@dataclass(frozen=True)
class PruningResult:
    graph: TscGraph
    reason: str
    trials: tuple[Trial, ...]


def _replace_parent(nodes, removed, kept):
    return {key: replace(node, parents=tuple(kept if parent == removed else parent for parent in node.parents))
            if removed in node.parents else node for key, node in nodes.items() if key != removed}


def _reachable(nodes, root):
    reachable, pending = set(), [root]
    while pending:
        key = pending.pop()
        if key not in reachable:
            reachable.add(key)
            pending.extend(nodes[key].parents)
    return SupervisedDag(tuple(node for key, node in nodes.items() if key in reachable), root)


def _edit_dag(part, node, *, drop=None):
    nodes = {item.key: item for item in part.topological()}
    if drop is None:
        parents = node.parents
    else:
        parents = tuple(parent for parent in node.parents if parent != drop)
        if len(parents) >= OPERATIONS[node.operation].min_parents:
            nodes[node.key] = replace(node, parents=parents)
            return _reachable(nodes, part.root)
    if len(parents) != 1:
        raise ValueError('A removed node requires an unambiguous replacement')
    return _reachable(_replace_parent(nodes, node.key, parents[0]), parents[0] if node.key == part.root else part.root)


def _part_edits(part):
    if isinstance(part, Branch):
        for index, name in enumerate(part.operations[:-1]):
            try:
                simpler = Branch(part.operations[:index] + part.operations[index + 1:], part.parameter)
            except ValueError:
                continue
            yield simpler, f'bypass:{index}:{name}'
        return
    for node in part.topological():
        if len(node.parents) > 1:
            for index, parent in enumerate(node.parents):
                if len(node.parents) == 2 and node.operation not in _UNARY_IDENTITY:
                    continue
                try:
                    simpler = _edit_dag(part, node, drop=parent)
                except ValueError:
                    continue
                yield simpler, f'drop_edge:{node.key}:{index}'
        elif node.operation == 'feature_scale':
            try:
                simpler = _edit_dag(part, node)
            except ValueError:
                continue
            yield simpler, f'bypass:{node.key}:feature_scale'


def pruning_candidates(graph, max_trials):
    original, seen = complexity(graph), {graph.key}
    components = graph.components
    edits = []
    for index in range(len(components)):
        if len(components) > 1:
            edits.append((components[:index] + components[index + 1:], f'drop_component:{index}'))
    for index, part in enumerate(components):
        for simpler, edit in _part_edits(part):
            edits.append((components[:index] + (simpler,) + components[index + 1:], f'component:{index}:{edit}'))
    result = []
    for parts, edit in edits:
        try:
            candidate = TscGraph.of(parts, graph.fusion if len(parts) > 1 else 'mean')
        except ValueError:
            continue
        if candidate.key not in seen and complexity(candidate).strictly_lighter(original):
            seen.add(candidate.key)
            result.append(PruningCandidate(candidate, edit))
            if len(result) == max_trials:
                break
    return tuple(result)


def pruning_guard(reference, candidate, policy):
    if len(reference.fold_quality) != len(candidate.fold_quality):
        return 'incomplete_folds'
    if any(before - after > policy.fold_drop + 1e-12
           for before, after in zip(reference.fold_quality, candidate.fold_quality, strict=True)):
        return 'fold_quality_drop'
    if reference.score - candidate.score > policy.mean_drop + 1e-12:
        return 'mean_quality_drop'
    if reference.predict_seconds is None or candidate.predict_seconds is None:
        return 'prediction_time_unavailable'
    if candidate.predict_seconds > reference.predict_seconds * (1 + policy.latency_noise):
        return 'prediction_time_increased'
    return 'accepted'


def prune_graph(graph, evaluate, *, enabled=False, policy=PruningPolicy(), reference=None):
    """Evaluate validated one-edit candidates; select only against the paired reference."""
    if not enabled:
        return PruningResult(graph, 'disabled', ())
    candidates = pruning_candidates(graph, policy.max_trials)
    if not candidates:
        return PruningResult(graph, 'no_eligible_structure', ())
    baseline = reference if reference is not None else evaluate(graph)
    if isinstance(baseline, EvaluationFailure) or baseline.predict_seconds is None:
        return PruningResult(graph, 'reference_measurement_unavailable', ())
    trials = []
    for candidate in candidates:
        result = evaluate(candidate.graph)
        if isinstance(result, EvaluationFailure):
            trial = Trial(candidate.graph, candidate.edit, None, complexity(candidate.graph), result.reason)
        else:
            trial = Trial(candidate.graph, candidate.edit, result, complexity(candidate.graph),
                          pruning_guard(baseline, result, policy))
        trials.append(trial)
    winner = min((trial for trial in trials if trial.result == 'accepted'), default=None,
                 key=lambda t: (t.complexity.fitted_nodes, t.complexity.nodes, t.measurement.predict_seconds,
                                -t.measurement.score, t.graph.key))
    return (PruningResult(graph, 'no_admissible_improvement', tuple(trials)) if winner is None
            else PruningResult(winner.graph, 'pruned', tuple(trials)))
