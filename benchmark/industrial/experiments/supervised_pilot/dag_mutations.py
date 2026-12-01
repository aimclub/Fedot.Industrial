"""Reproducible, bounded structural edits of the opt-in supervised DAG."""

from dataclasses import dataclass, replace
from itertools import combinations
from random import Random

from .dag import DagNode, Kind, OPERATIONS, SupervisedDag


@dataclass(frozen=True)
class Mutation:
    family: str
    before: str
    graph: SupervisedDag


def _new_id(graph, suffix, reserved=()):
    known = {node.key for node in graph.nodes} | set(reserved)
    return next(f'{suffix}-{i}' for i in range(len(known) + 1) if f'{suffix}-{i}' not in known)


def _replace_node(graph, node, *added):
    return SupervisedDag(tuple(node if current.key == node.key else current for current in graph.nodes) + added,
                         graph.root)


def add_feature_path(graph, head_key, *, bypass):
    nodes = {node.key: node for node in graph.nodes}
    head = nodes[head_key]
    if not OPERATIONS[head.operation].tunable or len(head.parents) != 1:
        raise ValueError('Feature bypass requires an estimator with one feature parent')
    source, = head.parents
    scaled = DagNode(_new_id(graph, 'scale'), 'feature_scale', (source,))
    if not bypass:
        return _replace_node(graph, replace(head, parents=(scaled.key,)), scaled)
    join_key = _new_id(graph, 'skip', (scaled.key,))
    join = DagNode(join_key, 'feature_join', (source, scaled.key))
    return _replace_node(graph, replace(head, parents=(join.key,)), scaled, join)


def _shares(graph):
    features = tuple(node for node in graph.topological() if node.kind is Kind.FEATURES)
    for keep, remove in combinations(features, 2):
        if (keep.operation, keep.parents, keep.parameter) != (remove.operation, remove.parents, remove.parameter):
            continue
        replacements = []
        for node in graph.nodes:
            if node.key == remove.key:
                continue
            parents = tuple(keep.key if key == remove.key else key for key in node.parents)
            if len(set(parents)) != len(parents):
                break
            replacements.append(replace(node, parents=parents))
        else:
            yield SupervisedDag(tuple(replacements), graph.root)


def propose_dag_mutations(graph, seen, *, seed, count, allow_log_pool=False):
    if type(count) is not int or count < 0:
        raise ValueError('Mutation count must be a nonnegative integer')
    proposals = [('share', candidate) for candidate in _shares(graph)]
    for head in graph.topological():
        if not OPERATIONS[head.operation].tunable:
            continue
        for bypass in (False, True):
            try:
                proposals.append(('skip' if bypass else 'scale', add_feature_path(graph, head.key, bypass=bypass)))
            except ValueError:
                # The original graph is valid; the bounded edit may exceed its depth or node budget.
                continue
    if allow_log_pool:
        root = graph.topological()[-1]
        if root.operation in ('pilot_probability_mean', 'pilot_probability_log_pool'):
            name = ('pilot_probability_log_pool' if root.operation == 'pilot_probability_mean'
                    else 'pilot_probability_mean')
            proposals.append(('fusion', _replace_node(graph, replace(root, operation=name))))
    indexed = {item.key: Mutation(family, graph.key, item) for family, item in proposals
               if item.key != graph.key and item.key not in seen}
    ordered = [indexed[key] for key in sorted(indexed)]
    Random(seed).shuffle(ordered)
    return tuple(ordered[:count])
