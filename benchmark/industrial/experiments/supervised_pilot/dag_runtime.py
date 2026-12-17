"""Fit and evaluate a typed graph with single execution of each node per phase."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler

from .dag import DagNode, Kind, SupervisedDag
from .data import canonical_bytes
from .recurrence import RecurrenceTransform, _logreg_factory
from .runtime import _forest_factory, _regression_forest, _ridge_factory
from .training import LabelCodec
from .tsc_riemann import RIEMANN_OPERATIONS, TscRiemannTransform


@dataclass(frozen=True)
class NodeValue:
    rows: tuple[int, ...]
    data: np.ndarray

    def __post_init__(self):
        if not self.rows or len(set(self.rows)) != len(self.rows) or len(self.rows) != len(self.data):
            raise ValueError('A DAG node changed object identity or multiplicity')
        if not np.isfinite(self.data).all():
            raise ValueError('A DAG node produced non-finite data')


@dataclass(frozen=True)
class DagEvaluation:
    prediction: NodeValue
    visits: tuple[tuple[str, str, float], ...]


@dataclass(frozen=True)
class _Step:
    node: DagNode
    inputs: tuple[int, ...]
    settings: dict | None


def _compile_dags(graphs, settings, *, reuse):
    steps, roots, interned = [], [], {}
    for graph, overrides in zip(graphs, settings, strict=True):
        indexes = {}
        for index, node in enumerate(graph.topological()):
            inputs = tuple(indexes[parent] for parent in node.parents)
            params = overrides.get(index)
            identity = node.operation, node.parameter, inputs, canonical_bytes(params or {})
            if not reuse or identity not in interned:
                interned[identity] = len(steps)
                steps.append(_Step(node, inputs, params))
            indexes[node.key] = interned[identity]
        roots.append(indexes[graph.root])
    return tuple(steps), tuple(roots)


def _head(node, seed, settings=None):
    settings = settings or {}
    parameter = (1., .1, 10., 100.)[node.parameter]
    if node.operation == 'logreg':
        return _logreg_factory(dict(C=settings.get('C', parameter)))
    if node.operation == 'pilot_ridge':
        return _ridge_factory(dict(alpha=parameter))
    factory = _forest_factory if node.operation == 'pilot_rf' else _regression_forest
    count = settings.get('n_estimators', (100, 32, 64, 128)[node.parameter])
    return factory(dict(n_estimators=count, random_state=seed))


def evaluate_dag(graph: SupervisedDag, fold, classes, seed, *, settings=None, measure=None):
    """Evaluate one graph independently, retaining the per-node visit contract."""
    outputs, visits = _evaluate_dags((graph,), fold, classes, seed, (settings or {},), measure, reuse=False)
    return DagEvaluation(outputs[0], visits)


def evaluate_shared_dags(graphs, fold, classes, seed, *, settings, measure=None, reuse=True):
    """Evaluate shared nodes once per phase, only within this fold."""
    return _evaluate_dags(graphs, fold, classes, seed, settings, measure, reuse=reuse)


def _evaluate_dags(graphs, fold, classes, seed, settings, measure, *, reuse):
    if not graphs or any(graph.regression != (not classes) for graph in graphs):
        raise ValueError('Graph task does not match the data task')
    if not set(fold.fit.rows).isdisjoint(fold.score.rows):
        raise ValueError('Fit and score DAG objects must be disjoint')
    codec = LabelCodec(classes) if classes else None
    target = np.asarray(fold.fit.target).reshape(-1) if codec is None else codec.encode(fold.fit.target)
    states, visits = {}, []
    steps, roots = _compile_dags(graphs, settings, reuse=reuse)

    def execute(panel, fitting):
        values = {}
        rows = tuple(map(int, panel.rows))
        phase = 'fit' if fitting else 'score'
        for index, step in enumerate(steps):
            node = step.node
            started = perf_counter()
            name = node.operation
            merge = name in ('pilot_probability_mean', 'pilot_prediction_mean', 'pilot_probability_log_pool')
            if fitting and merge:
                continue
            parents = tuple(values[key] for key in step.inputs)
            if any(parent.rows != rows for parent in parents):
                raise ValueError('DAG edge changed the object order')
            if name == 'input':
                data = panel.features
            elif name == 'recurrence_rqa':
                if fitting:
                    states[index] = RecurrenceTransform()
                data = states[index].transform(parents[0].data)
            elif name in RIEMANN_OPERATIONS:
                values_in = parents[0].data
                if fitting:
                    states[index] = TscRiemannTransform(name, values_in.shape[1:])
                    data = states[index].fit_transform(values_in, target)
                else:
                    data = states[index].transform(values_in)
            elif name == 'feature_scale':
                if fitting:
                    states[index] = StandardScaler().fit(parents[0].data)
                data = states[index].transform(parents[0].data)
            elif name == 'feature_join':
                if any(parent.data.ndim != 2 for parent in parents):
                    raise ValueError('Feature joins require one table per parent')
                data = np.concatenate(tuple(parent.data for parent in parents), axis=1)
            elif name == 'pilot_probability_log_pool':
                logs = np.log(np.maximum(np.stack(tuple(parent.data for parent in parents)), 1e-12))
                data = softmax(logs.mean(axis=0), axis=1)
            elif merge:
                data = np.mean(tuple(parent.data for parent in parents), axis=0)
            else:
                if fitting:
                    states[index] = _head(node, seed, step.settings).fit(parents[0].data, target)
                    visits.append((node.key, phase, perf_counter() - started))
                    continue
                model = states[index]
                if node.kind is Kind.PROBABILITIES:
                    if not np.array_equal(model.classes_, np.arange(len(classes))):
                        raise ValueError('Classifier changed the class order')
                    data = model.predict_proba(parents[0].data)
                else:
                    data = model.predict(parents[0].data).reshape(-1)
            values[index] = NodeValue(rows, np.asarray(data))
            visits.append((node.key, phase, perf_counter() - started))
        return values

    execute(fold.fit, True)

    def predict():
        values = execute(fold.score, False)
        return tuple(values[root] for root in roots)

    predictions = predict() if measure is None else measure(predict)
    return predictions, tuple(visits)
