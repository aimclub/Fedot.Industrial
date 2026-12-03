"""Fit and evaluate a typed graph with single execution of each node per phase."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler

from .dag import Kind, SupervisedDag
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
    if graph.regression != (not classes):
        raise ValueError('Graph task does not match the data task')
    if not set(fold.fit.rows).isdisjoint(fold.score.rows):
        raise ValueError('Fit and score DAG objects must be disjoint')
    codec = None if graph.regression else LabelCodec(classes)
    target = np.asarray(fold.fit.target).reshape(-1) if codec is None else codec.encode(fold.fit.target)
    states, visits = {}, []
    order = graph.topological()
    settings = settings or {}

    def execute(panel, fitting):
        values = {}
        rows = tuple(map(int, panel.rows))
        phase = 'fit' if fitting else 'score'
        for index, node in enumerate(order):
            started = perf_counter()
            name = node.operation
            merge = name in ('pilot_probability_mean', 'pilot_prediction_mean', 'pilot_probability_log_pool')
            if fitting and merge:
                continue
            parents = tuple(values[key] for key in node.parents)
            if any(parent.rows != rows for parent in parents):
                raise ValueError('DAG edge changed the object order')
            if name == 'input':
                data = panel.features
            elif name == 'recurrence_rqa':
                if fitting:
                    states[node.key] = RecurrenceTransform()
                data = states[node.key].transform(parents[0].data)
            elif name in RIEMANN_OPERATIONS:
                values_in = parents[0].data
                if fitting:
                    states[node.key] = TscRiemannTransform(name, values_in.shape[1:])
                    data = states[node.key].fit_transform(values_in, target)
                else:
                    data = states[node.key].transform(values_in)
            elif name == 'feature_scale':
                if fitting:
                    states[node.key] = StandardScaler().fit(parents[0].data)
                data = states[node.key].transform(parents[0].data)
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
                    states[node.key] = _head(node, seed, settings.get(index)).fit(parents[0].data, target)
                    visits.append((node.key, phase, perf_counter() - started))
                    continue
                model = states[node.key]
                if node.kind is Kind.PROBABILITIES:
                    if not np.array_equal(model.classes_, np.arange(len(classes))):
                        raise ValueError('Classifier changed the class order')
                    data = model.predict_proba(parents[0].data)
                else:
                    data = model.predict(parents[0].data).reshape(-1)
            values[node.key] = NodeValue(rows, np.asarray(data))
            visits.append((node.key, phase, perf_counter() - started))
        return values

    execute(fold.fit, True)

    def predict():
        return execute(fold.score, False)[graph.root]

    prediction = predict() if measure is None else measure(predict)
    return DagEvaluation(prediction, tuple(visits))
