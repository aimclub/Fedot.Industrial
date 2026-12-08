"""Synthetic end-to-end parameter resolution in FEDOT's experimental extension scope."""

import json
from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest
import torch
from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.pipelines.adapters import PipelineAdapter
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.pipelines.pipeline_builder import PipelineBuilder
from fedot.core.pipelines.tuning.search_space import PipelineSearchSpace
from fedot.core.pipelines.tuning.tuner_builder import TunerBuilder
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.metrics_repository import ClassificationMetricsEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum
from fedot.extensions import extension_scope, get_registered_extensions
from golem.core.optimisers.fitness import SingleObjFitness
from golem.core.tuning.hyperopt_tuner import get_node_parameters_for_hyperopt
from golem.core.tuning.search_space import get_node_operation_parameter_label
from golem.core.tuning.simultaneous import SimultaneousTuner
from golem.core.tuning.tuner_interface import BaseTuner
from hyperopt import space_eval

from benchmark.industrial.experiments import tre_product_tuning as experimental
from benchmark.industrial.experiments.tre_product_tuning import ProductBank, ProductNearest, ProductSearchProfile
from fedot_ind.integration.fedot.extensions.manifest import build_industrial_extension_manifest


_CLASSIFICATION = TaskTypesEnum.classification
_REGRESSION = TaskTypesEnum.regression


def _data(task):
    features = torch.randn(14, 2, 24, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    labels = torch.arange(len(features)) % 2 if task is TaskTypesEnum.classification else features.mean(dim=(1, 2))
    data = TensorData(features=features[:10], target=labels[:10], idx=np.arange(10), task=Task(task),
                      data_type=DataTypesEnum.ts)
    test = replace(data, features=features[10:], target=None, idx=np.array([19, 17, 15, 13]), state='predict')
    return data, test


def test_experimental_methods_are_absent_from_the_standard_catalog_and_search():
    default = build_industrial_extension_manifest()
    names = {ProductSearchProfile(bank).operation_name(task)
             for bank in ProductBank for task in (_CLASSIFICATION, _REGRESSION)}
    assert len(names) == 4
    assert not names & {spec.name for spec in (*default.models, *default.transforms)}
    assert not any(PipelineSearchSpace().get_parameters_for_operation(name) for name in names)
    spec = next(spec for spec in default.transforms if spec.name == 'riemann_torch_tangent_mdm')
    assert spec.hyperparams_schema.defaults['tangent_metric'] == 'riemann'
    assert spec.hyperparams_schema.defaults['mdm_metric'] == 'riemann'
    assert 'weight_profile' not in spec.hyperparams_schema.optional


@pytest.mark.parametrize('task', (_CLASSIFICATION, _REGRESSION))
def test_tuner_assignment_survives_fedot_graph_restoration_and_reaches_distance(task, monkeypatch):
    profile = ProductSearchProfile()
    operation = profile.operation_name(task)
    baseline = get_registered_extensions()
    observations = []
    real_distance = experimental.nearest_blocks

    def observe(training, score, *, metric):
        observations.append((metric, training.weights, score.weights))
        return real_distance(training, score, metric=metric)

    monkeypatch.setattr(experimental, 'nearest_blocks', observe)
    data, test = _data(task)
    with extension_scope(profile.manifest()):
        model = PipelineBuilder().add_node(operation).build()
        adapter = PipelineAdapter()
        for metric_index, weight_index, expected_metric, expected_mass in (
                (0, 0, 'log_product', .5),
                (2, 0, 'airm_tangent', .5),
                (0, 1, 'log_product', .75)):
            graph = adapter.adapt(model)
            parameters, _ = get_node_parameters_for_hyperopt(profile.search_space(), 0, graph.root_node)
            metric_key = get_node_operation_parameter_label(0, operation, 'metric')
            weight_key = get_node_operation_parameter_label(0, operation, 'weight_profile')
            assert parameters.keys() == {metric_key, weight_key}
            selection = {metric_key: metric_index, weight_key: weight_index}
            restored = adapter.restore(BaseTuner.set_arg_graph(graph, space_eval(parameters, selection)))
            restored.fit(data)
            out = restored.predict(test, output_mode='labels' if task is TaskTypesEnum.classification else 'default')
            np.testing.assert_array_equal(out.idx, test.idx)
            assert np.isfinite(np.asarray(out.predict)).all()
            other_targets = replace(test, target=torch.full((len(test.idx),), 17))
            second = restored.predict(other_targets,
                                      output_mode='labels' if task is TaskTypesEnum.classification else 'default')
            np.testing.assert_array_equal(out.predict, second.predict)
            used_metric, train_weights, score_weights = observations[-1]
            assert used_metric == expected_metric and train_weights == score_weights
            assert train_weights[0] == expected_mass
            assert sum(train_weights[1:]) == pytest.approx(1. - expected_mass)
    assert get_registered_extensions() == baseline


def test_bounded_mutation_can_choose_both_parameters_but_only_on_the_opt_in_model(monkeypatch):
    profile = ProductSearchProfile()
    mutation = profile.mutation()
    with extension_scope(profile.manifest()):
        graph = PipelineBuilder().add_node(profile.operation_name(_CLASSIFICATION)).build()
        for parameter, choice in (('metric', 'airm_tangent'), ('weight_profile', 'spectral_heavy')):
            monkeypatch.setattr('random.choice', lambda candidates: next(
                item for item in candidates if item[1:] == (parameter, choice)))
            proposal = mutation(graph)
            assert proposal is not graph
            assert proposal.root_node.parameters[parameter] == choice
            assert graph.root_node.parameters.get(parameter) != choice


def test_covariance_only_does_not_offer_or_accept_ineffective_relative_weights():
    profile = ProductSearchProfile(ProductBank.covariance)
    assert tuple(profile.choices) == ('metric',)
    with pytest.raises(ValueError, match='cannot tune relative weights'):
        ProductNearest(bank=profile.bank, task=TaskTypesEnum.regression, weight_profile='lag_heavy')
    with pytest.raises(ValueError):
        ProductNearest(bank=profile.bank, task=TaskTypesEnum.regression, metric='invalid')


def test_saved_pipeline_does_not_rebind_to_a_different_spd_bank():
    original = ProductSearchProfile(ProductBank.covariance)
    other = ProductSearchProfile(ProductBank.delay_cospectra)
    operation = original.operation_name(_CLASSIFICATION)
    data, test = _data(_CLASSIFICATION)
    with extension_scope(original.manifest()):
        model = PipelineBuilder().add_node(operation, params={'metric': 'log_product'}).build()
        payload, _ = model.save()
        model.fit(data)
        expected = model.predict(test, output_mode='labels').predict
        restored = Pipeline().load(json.loads(payload))
        restored.fit(data)
        np.testing.assert_array_equal(restored.predict(test, output_mode='labels').predict, expected)

    with extension_scope(other.manifest()):
        with pytest.raises(ValueError):
            Pipeline().load(json.loads(payload)).fit(data)


def test_documented_tuner_scores_all_three_classes_instead_of_falling_back():
    profile = ProductSearchProfile()
    labels = torch.arange(36) % 3
    t = torch.arange(24, dtype=torch.float64)
    features = ((labels + 1.)[:, None, None] * t[None, None, :])
    data = TensorData(features=features, target=labels, idx=np.arange(len(labels)), task=Task(_CLASSIFICATION),
                      data_type=DataTypesEnum.ts)
    with extension_scope(profile.manifest()):
        model = PipelineBuilder().add_node(profile.operation_name(data.task.task_type)).build()
        tuner = (TunerBuilder(data.task)
                 .with_tuner(SimultaneousTuner)
                 .with_metric(ClassificationMetricsEnum.accuracy)
                 .with_search_space(profile.search_space())
                 .with_n_jobs(1)
                 .with_iterations(3)
                 .build(data))
        tuner.tune(model, show_progress=False)
    assert tuner.was_tuned
    assert abs(tuner.init_metric) == pytest.approx(1.)
    assert abs(tuner.obtained_metric) == pytest.approx(1.)


def test_real_tuner_evaluates_valid_product_candidates_on_a_synthetic_inner_split():
    profile = ProductSearchProfile()
    fit, validation = _data(TaskTypesEnum.classification)
    seen = []

    def objective(candidate):
        parameters = candidate.root_node.parameters
        seen.append((parameters.get('metric'), parameters.get('weight_profile')))
        candidate.fit(fit)
        prediction = candidate.predict(validation, output_mode='labels').predict
        return SingleObjFitness(1. + np.mean(np.asarray(prediction).reshape(-1) != np.array([0, 1, 0, 1])))

    with extension_scope(profile.manifest()):
        model = PipelineBuilder().add_node(profile.operation_name(_CLASSIFICATION)).build()
        tuner = SimultaneousTuner(objective, search_space=profile.search_space(), adapter=PipelineAdapter(),
                                  iterations=4, timeout=timedelta(seconds=30), n_jobs=1)
        tuner.tune(model, show_progress=False)
    assert tuner.was_tuned and np.isfinite(tuner.init_metric)
    assert any(metric in profile.choices['metric'] and weight in profile.choices['weight_profile']
               for metric, weight in seen)
