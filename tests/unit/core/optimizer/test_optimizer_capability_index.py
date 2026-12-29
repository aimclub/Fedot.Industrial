"""Search-local operations, independent of any application model or FEDOT registration."""

from dataclasses import replace
import pickle

import pytest
from fedot.core.pipelines.pipeline_advisor import PipelineChangeAdvisor
from fedot.core.repository.tasks import Task, TaskTypesEnum
from golem.core.adapter import IdentityAdapter
from golem.core.optimisers.advisor import DefaultChangeAdvisor
from golem.core.optimisers.genetic.gp_params import GPAlgorithmParameters
from golem.core.optimisers.genetic.operators.base_mutations import MutationTypesEnum
from golem.core.optimisers.genetic.operators.mutation import Mutation
from golem.core.optimisers.graph import OptGraph, OptNode
from golem.core.optimisers.opt_history_objects.individual import Individual
from golem.core.optimisers.optimization_parameters import GraphRequirements
from golem.core.optimisers.optimizer import GraphGenerationParams

from fedot_ind.core.optimizer.configuration import MutationPlanningPolicy
from fedot_ind.core.optimizer.graph_validation import (
    IndustrialGraphVerifier, NodePosition, OperationCapabilities, OperationKind,
    industrial_capability_index, validate_graph,
)
from fedot_ind.core.optimizer.mutation_runtime import (
    PlannedMutation, install_extension_aware_advisor, load_runtime_operation_catalog, project_for_mutation,
)
from fedot_ind.core.optimizer.randomness import operator_random_scope


@pytest.fixture
def index():
    encoder = OperationCapabilities(
        'encoder_a', OperationKind.TRANSFORM, ('ts',), ('local',), ('classification',),
        allowed_positions=(NodePosition.PRIMARY,), max_parents=0,
    )
    head = OperationCapabilities(
        'predictor', OperationKind.MODEL, ('local',), ('predictions',), ('classification',),
        allowed_positions=(NodePosition.ROOT,), min_parents=1, max_parents=1,
    )
    return {op.name: op for op in (encoder, replace(encoder, name='encoder_b'), head)}


def _params(index, enabled=('encoder_a', 'encoder_b', 'predictor')):
    params = GraphGenerationParams(adapter=IdentityAdapter(), advisor=DefaultChangeAdvisor('classification'),
                                   available_node_types=enabled)
    params.verifier = IndustrialGraphVerifier(adapter=params.adapter, task_type='classification',
                                              input_data_type='ts', capability_index=index)
    return params


def _graph(encoder='encoder_a'):
    return OptGraph(OptNode('predictor', nodes_from=[OptNode(encoder)]))


def test_local_index_is_isolated_and_shared_by_validation_and_planning(index):
    original = dict(industrial_capability_index())
    first = _params(index)
    index['predictor'] = replace(index['predictor'], input_data_types=('other',))
    second = _params(index)
    for params, expected in ((first, True), (second, False), (first, True)):
        graph = _graph()
        assert params.verifier(graph) is expected
        assert validate_graph(project_for_mutation(graph, params)).is_valid is expected
    assert not _params(None).verifier(_graph())
    assert industrial_capability_index() == original


def test_unknown_operations_stay_unavailable_and_factory_limits_the_pool(index):
    params = _params(index, ('encoder_a', 'predictor', 'undeclared'))
    catalog = load_runtime_operation_catalog(params)
    assert {op.name for op in catalog.capabilities} == {'encoder_a', 'predictor'}
    assert catalog.unavailable == ('undeclared',)
    report = params.verifier.verify_with_report(_graph('undeclared'))
    assert 'unknown_operation' in report.error_codes


def test_empty_index_does_not_restore_default_operations():
    name = next(iter(industrial_capability_index()))
    params = _params({}, (name,))
    catalog = load_runtime_operation_catalog(params)
    assert catalog.capabilities == ()
    assert catalog.unavailable == (name,)


def test_local_index_rejects_invalid_entries(index):
    with pytest.raises(TypeError, match='mapping'):
        _params([])
    with pytest.raises(ValueError, match='operation name'):
        _params({'alias': index['encoder_a']})
    with pytest.raises(TypeError, match='OperationCapabilities'):
        _params({'encoder_a': object()})


@pytest.mark.parametrize('name', ['encoder/a', 'encoder_a/variant'])
def test_local_index_rejects_names_truncated_by_graph_projection(index, name):
    index[name] = replace(index['encoder_b'], name=name)
    with pytest.raises(ValueError, match='Local operation name') as error:
        _params(index, enabled=tuple(index))
    assert name in str(error.value)


def test_default_catalog_still_resolves_operation_suffixes():
    name, capability = next(iter(industrial_capability_index().items()))
    params = _params(None, enabled=(name,))
    node, = project_for_mutation(OptGraph(OptNode(f'{name}/1')), params).nodes
    assert node.operation_name == name
    assert node.capabilities == capability


def test_verifier_preserves_read_only_index_across_serialization(index):
    verifier = pickle.loads(pickle.dumps(_params(index).verifier))
    assert verifier(_graph())
    with pytest.raises(TypeError):
        verifier.capability_index['encoder_a'] = index['encoder_b']


def test_default_pipeline_advisor_only_adds_enabled_local_operations(index):
    params = _params(index, ('encoder_a', 'predictor'))
    original = PipelineChangeAdvisor(Task(TaskTypesEnum.classification))
    params.advisor = original
    install_extension_aware_advisor(params)
    assert 'predictor' in params.advisor.models
    assert 'encoder_a' in params.advisor.data_operations
    assert 'encoder_b' not in params.advisor.data_operations
    assert 'predictor' not in original.models
    assert 'encoder_a' not in original.data_operations


def test_planned_mutation_uses_local_replacement_without_registration(index):
    params = _params(index)
    algorithm = GPAlgorithmParameters(mutation_types=[MutationTypesEnum.single_change], mutation_prob=1.)
    operator = Mutation(algorithm, GraphRequirements(max_depth=3, max_arity=2), params)
    mutate = PlannedMutation(operator, params, MutationPlanningPolicy())
    parent = Individual(_graph())
    with operator_random_scope(42):
        child = mutate(parent)
    assert child.graph.descriptive_id == _graph('encoder_b').descriptive_id
    assert params.verifier(child.graph)
    assert parent.graph.descriptive_id == _graph().descriptive_id
