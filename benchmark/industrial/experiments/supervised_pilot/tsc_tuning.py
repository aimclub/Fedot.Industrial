"""Versioned per-node settings and bounded tuning of a fixed TSC graph."""

from dataclasses import dataclass
from itertools import zip_longest
from math import isfinite

from .dag import SupervisedDag
from .data import canonical_bytes, digest
from .space import NEURAL
from .training import TrainingHyperparameters, learning_rate_batch_grid, training_policy
from .tsc_pruning import EvaluationFailure
from .tsc_space_v3 import _component_key

VERSION = 'tsc_node_recipe@1'
GRID_VERSION = 'tsc_finalization_grid@1'
HEAD_PARAMS = {'logreg': ('C', (1., .1, 10., 100.)), 'pilot_rf': ('n_estimators', (100, 32, 64, 128))}


@dataclass(frozen=True, order=True)
class NodeOverride:
    component: str
    index: int
    operation: str
    values: tuple[tuple[str, int | float | str], ...]

    def __post_init__(self):
        if (type(self.component) is not str or len(self.component) != 64
                or any(c not in 'abcdef0123456789' for c in self.component)
                or type(self.index) is not int or self.index < 0 or type(self.operation) is not str
                or type(self.values) is not tuple
                or any(type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str
                       or type(pair[1]) not in (int, float, str) for pair in self.values)):
            raise ValueError('Malformed per-node configuration')
        params = dict(self.values)
        if not params or self.values != tuple(sorted(params.items())) or not _valid(self.operation, params):
            raise ValueError('Unsupported node configuration')

    @classmethod
    def of(cls, component, index, operation, **settings):
        return cls(component, index, operation, tuple(sorted(settings.items())))

    def record(self):
        return dict(component=self.component, index=self.index, operation=self.operation, values=dict(self.values))


def _valid(operation, values):
    if operation in HEAD_PARAMS:
        name, grid = HEAD_PARAMS[operation]
        return (set(values) == {name} and values[name] in grid
                and (operation != 'pilot_rf' or type(values[name]) is int))
    if operation in NEURAL:
        policy = training_policy()
        return (set(values) == {'learning_rate', 'batch_size'} and type(values['batch_size']) is int
                and values['learning_rate'] in policy.learning_rates and values['batch_size'] in policy.batches)
    if operation == 'cwt_image':
        return (set(values) == {'wavelet', 'frequencies'} and type(values['frequencies']) is int
                and values['wavelet'] in ('morl', 'mexh') and values['frequencies'] in (8, 12, 16))
    if operation == 'quantile_extractor_torch':
        return (set(values) == {'window_size'} and type(values['window_size']) is int
                and values['window_size'] in (25, 50))
    return False


def _nodes(component):
    if isinstance(component, SupervisedDag):
        return tuple((node.operation, node.parameter) for node in component.topological())
    return tuple((name, component.parameter if i == len(component.operations) - 1 else 0)
                 for i, name in enumerate(component.operations))


@dataclass(frozen=True)
class TscRecipe:
    graph_sha256: str
    overrides: tuple[NodeOverride, ...] = ()

    def __post_init__(self):
        if (type(self.graph_sha256) is not str or len(self.graph_sha256) != 64
                or any(c not in 'abcdef0123456789' for c in self.graph_sha256)
                or type(self.overrides) is not tuple or any(not isinstance(row, NodeOverride) for row in self.overrides)):
            raise ValueError('Malformed TSC recipe')
        keys = tuple((row.component, row.index) for row in self.overrides)
        if keys != tuple(sorted(set(keys))):
            raise ValueError('Recipe overrides must have unique ordered node addresses')

    def validate(self, graph):
        if self.graph_sha256 != graph.key:
            raise ValueError('Recipe is bound to another graph')
        parts = {_component_key(part): _nodes(part) for part in graph.components}
        for row in self.overrides:
            nodes = parts.get(row.component, ())
            if row.index >= len(nodes) or row.operation != nodes[row.index][0]:
                raise ValueError('Recipe address does not match the declared operation')
        return self

    def record(self):
        return dict(version=VERSION, graph_sha256=self.graph_sha256,
                    overrides=[row.record() for row in self.overrides])

    @property
    def key(self):
        return digest(canonical_bytes(self.record()))

    def settings(self, component):
        address = _component_key(component)
        return {row.index: dict(row.values) for row in self.overrides if row.component == address}


def parse_tsc_recipe(record):
    if (type(record) is not dict or set(record) != {'version', 'graph_sha256', 'overrides'}
            or record['version'] != VERSION or type(record['overrides']) is not list):
        raise ValueError('Invalid TSC recipe record')
    overrides = []
    for row in record['overrides']:
        if (type(row) is not dict or set(row) != {'component', 'index', 'operation', 'values'}
                or type(row['values']) is not dict or any(type(key) is not str for key in row['values'])):
            raise ValueError('Invalid override record')
        overrides.append(NodeOverride(row['component'], row['index'], row['operation'],
                                      tuple(sorted(row['values'].items()))))
    return TscRecipe(record['graph_sha256'], tuple(overrides))


def training_recipe(default, values):
    return TrainingHyperparameters(**values) if values else default


def scalogram_spec(values):
    from dataclasses import replace

    import numpy as np

    from .scalogram import default_cwt

    default = default_cwt()
    if not values:
        return default
    return replace(default, wavelets=(values['wavelet'],),
                   frequencies=tuple(np.geomspace(.025, .25, num=values['frequencies']).tolist()))


def _settings(operation, index, recipes, fits, length):
    if operation in HEAD_PARAMS:
        name, grid = HEAD_PARAMS[operation]
        return tuple({name: value} for value in grid if value != grid[index])
    if operation in NEURAL:
        base = recipes[operation]
        base_key = base.learning_rate, tuple(min(base.batch_size, size) for size in fits)
        return tuple(dict(learning_rate=pair.learning_rate, batch_size=pair.batch_size)
                     for pair, first in learning_rate_batch_grid(training_policy(), fits)
                     if pair == first and (pair.learning_rate, tuple(min(pair.batch_size, n) for n in fits)) != base_key)
    if operation == 'cwt_image':
        return (dict(wavelet='mexh', frequencies=12), dict(wavelet='morl', frequencies=8),
                dict(wavelet='morl', frequencies=16))
    if operation == 'quantile_extractor_torch' and length >= 12:
        return (dict(window_size=50), dict(window_size=25))
    return ()


def tuning_candidates(graph, recipes, fits, length, max_trials):
    if (type(max_trials) is not int or max_trials < 1 or not fits
            or any(type(size) is not int or size < 1 for size in fits) or type(length) is not int or length < 2):
        raise ValueError('Tuning requires a positive budget and explicit TRAIN sizes')
    choices = []
    for component in graph.components:
        address = _component_key(component)
        for index, (operation, param) in enumerate(_nodes(component)):
            options = _settings(operation, param, recipes, fits, length)
            choices.append([NodeOverride.of(address, index, operation, **values) for values in options])
    result = []
    for sweep in zip_longest(*choices):
        for override in sweep:
            if override is not None:
                result.append(TscRecipe(graph.key, (override,)))
                if len(result) == max_trials:
                    return tuple(result)
    return tuple(result)


@dataclass(frozen=True)
class TuningTrial:
    recipe: TscRecipe
    status: str
    fold_quality: tuple[float, ...] | None = None


@dataclass(frozen=True)
class TuningResult:
    recipe: TscRecipe
    reason: str
    trials: tuple[TuningTrial, ...]


def tune_graph(graph, recipes, fits, length, evaluate, *, max_trials=12, reference=None, constraint=None):
    baseline = TscRecipe(graph.key)
    options = tuning_candidates(graph, recipes, fits, length, max_trials)
    if not options:
        return TuningResult(baseline, 'not_applicable', ())
    control = reference if reference is not None else evaluate(graph, baseline)
    if isinstance(control, EvaluationFailure):
        return TuningResult(baseline, 'reference_measurement_unavailable', ())
    winner, best, trials = baseline, control.score, []
    for option in options:
        result = evaluate(graph, option)
        if isinstance(result, EvaluationFailure):
            trials.append(TuningTrial(option, result.reason))
        elif len(result.fold_quality) != len(control.fold_quality):
            trials.append(TuningTrial(option, 'incomplete_folds'))
        else:
            rejection = None if constraint is None else constraint(result)
            trials.append(TuningTrial(option, rejection or 'scored', result.fold_quality))
            if rejection is None and isfinite(result.score) and result.score > best + 1e-12:
                best, winner = result.score, option
    reason = 'tuned' if winner != baseline else (
        'no_improvement' if any(t.status == 'scored' for t in trials) else 'no_successful_trial')
    return TuningResult(winner, reason, tuple(trials))
