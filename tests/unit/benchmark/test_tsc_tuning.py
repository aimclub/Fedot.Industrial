import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import scalogram
from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.runtime import ValidationFold
from benchmark.industrial.experiments.supervised_pilot.space import Branch, CWT_CNN, QUANTILE_LOGREG, RECURRENCE_CNN
from benchmark.industrial.experiments.supervised_pilot.staged import _prepare_head
from benchmark.industrial.experiments.supervised_pilot.training import LabelCodec, TrainingHyperparameters
from benchmark.industrial.experiments.supervised_pilot.tsc_pruning import EvaluationFailure, Measurement
from benchmark.industrial.experiments.supervised_pilot.tsc_runtime_v3 import TscJob, linear_output, validate_job
from benchmark.industrial.experiments.supervised_pilot.tsc_space_v3 import TscGraph, _component_key
from benchmark.industrial.experiments.supervised_pilot.tsc_tuning import (
    NodeOverride, TscRecipe, parse_tsc_recipe, tune_graph, tuning_candidates,
)

RECIPES = {'cnn2d_classifier': TrainingHyperparameters(.001, 16)}
CLASSES = ('a', 'b')


def fold():
    rng = np.random.default_rng(42)
    features = rng.normal(size=(10, 1, 24)).astype(np.float32)
    return ValidationFold(Panel('Fixture', np.arange(8), features[:8], np.array(CLASSES * 4)),
                          Panel('Fixture', np.arange(8, 10), features[8:], np.array(CLASSES)), (0, 1))


def override(part, index, **settings):
    return NodeOverride.of(_component_key(part), index, part.operations[index], **settings)


def test_distinct_neural_addresses_and_recipe_round_trip():
    cwt, recurrence = Branch(CWT_CNN), Branch(RECURRENCE_CNN)
    graph = TscGraph.of((cwt, recurrence))
    values = tuple(sorted((override(cwt, 1, learning_rate=.003, batch_size=8),
                           override(recurrence, 1, learning_rate=.001, batch_size=32))))
    recipe = TscRecipe(graph.key, values)
    restored = parse_tsc_recipe(recipe.record()).validate(graph)
    assert restored.key == recipe.key
    assert restored.settings(cwt)[1]['batch_size'] == 8
    assert restored.settings(recurrence)[1]['batch_size'] == 32
    assert restored.key != TscRecipe(graph.key).key
    with pytest.raises(ValueError, match='another graph'):
        validate_job(TscJob(TscGraph.of((cwt,)), (), CLASSES, RECIPES, 'cuda:0', restored))
    with pytest.raises(ValueError, match='does not match'):
        TscRecipe(graph.key, (NodeOverride.of(_component_key(cwt), 0, 'logreg', C=.1),)).validate(graph)


def test_cwt_override_is_used_by_both_runtimes(monkeypatch):
    branch = Branch(CWT_CNN)
    graph = TscGraph.of((branch,))
    recipe = TscRecipe(graph.key, (
        override(branch, 0, wavelet='mexh', frequencies=8),
        override(branch, 1, learning_rate=.003, batch_size=8),
    ))
    split = fold()
    job = TscJob(graph, (split,), CLASSES, RECIPES, 'cuda:0', recipe)
    seen = []

    class Head:
        def __init__(self, _name, params):
            self.trace = dict(device='cuda:0', optimizer_steps=1, route='refit')
            seen.append(params)

        def fit(self, _keys, values, _target, _params):
            self.fit_values = values

        def predict_proba(self, inputs):
            assert inputs.shape[1:] == self.fit_values.shape[1:]
            return np.full((len(inputs), 2), .5)

    monkeypatch.setattr(scalogram, 'ScalogramClassifier', Head)
    result, trace, _ = linear_output(branch, job, split, LabelCodec(CLASSES), 42)
    prepared = _prepare_head(branch, split, LabelCodec(CLASSES), job, 42)
    original = _prepare_head(branch, split, LabelCodec(CLASSES),
                             TscJob(graph, (split,), CLASSES, RECIPES, 'cuda:0'), 42)
    assert seen == [prepared.params]
    assert prepared.params['learning_rate'] == .003 and prepared.params['batch_size'] == 8
    assert prepared.fit.shape[2] == 8 and original.fit.shape[2] == 12
    assert prepared.params['representation_sha256'] != original.params['representation_sha256']
    assert result.shape == (2, 2) and trace['device'] == 'cuda:0'


def test_tuning_requires_complete_folds_and_keeps_default_on_equal_quality():
    graph = TscGraph.of((Branch(QUANTILE_LOGREG),))
    recipes, fits = {}, (14, 14)
    options = tuning_candidates(graph, recipes, fits, 24, 4)
    assert len({r.key for r in options}) == 4
    assert {r.overrides[0].operation for r in options} == {'logreg', 'quantile_extractor_torch'}
    base = Measurement((.7, .8))
    results = {
        options[0].key: Measurement((1.,)),
        options[1].key: EvaluationFailure('timeout'),
        options[2].key: Measurement((.7, .8)),
        options[3].key: Measurement((.8, .8)),
    }

    def evaluate(_graph, recipe):
        return results[recipe.key]

    out = tune_graph(graph, recipes, fits, 24, evaluate, max_trials=4, reference=base)
    assert out.reason == 'tuned' and out.recipe == options[3]
    assert [trial.status for trial in out.trials] == ['incomplete_folds', 'timeout', 'scored', 'scored']
    assert tune_graph(graph, recipes, fits, 24, evaluate, max_trials=3, reference=base).recipe == TscRecipe(graph.key)


def test_window_override_reaches_the_real_quantile_transform(monkeypatch):
    from fedot_ind.core.operation.transformation.torch_backend.statistical.quantile_extractor import TorchQuantileExtractor

    branch = Branch(QUANTILE_LOGREG)
    graph = TscGraph.of((branch,))
    recipe = TscRecipe(graph.key, (override(branch, 0, window_size=50),))
    split = fold()
    received = set()
    original = TorchQuantileExtractor.__init__

    def observe(self, params=None):
        original(self, params)
        received.add(self.window_size)

    monkeypatch.setattr(TorchQuantileExtractor, '__init__', observe)
    from benchmark.industrial.experiments.supervised_pilot.tsc_runtime_v3 import evaluate_tsc
    from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask

    task = EvaluationTask(graph.key, 42)
    result = evaluate_tsc(task, TscJob(graph, (split,), CLASSES, {}, 'cpu', recipe))
    assert result['folds'][0]['keys'] == [8, 9]
    assert received == {50}
