from dataclasses import replace
from copy import deepcopy
import random
from types import SimpleNamespace

import pytest
from fedot.core.pipelines.adapters import PipelineAdapter
from fedot.core.pipelines.node import PrimaryNode, SecondaryNode
from fedot.core.pipelines.pipeline import Pipeline

from fedot_ind.core.optimizer.graph_validation import NodePosition
from fedot_ind.core.optimizer.mutation_runtime import (
    MutationExecutionStatus, PlannedMutation,
    advisor_allows_plan, install_extension_aware_advisor, interpret_graph_spec,
    load_runtime_operation_catalog, project_for_mutation,
)
from fedot_ind.core.optimizer.configuration import EvolutionConfig, MutationPlanningPolicy
from fedot_ind.core.optimizer.IndustrialEvoOptimizer import IndustrialEvoOptimizer
from fedot_ind.core.optimizer.mutation import mutation_weights
from fedot_ind.core.optimizer.randomness import SeededMutation, operator_random_scope
from fedot_ind.core.optimizer.mutation_planning import (
    AddBranch, AppliedMutation, MutationKind, MutationLimits,
    RawInputSpec, apply_mutation_plan, enumerate_mutation_plans,
)
from golem.core.optimisers.adaptive.operator_agent import RandomAgent
from golem.core.optimisers.genetic.gp_params import GPAlgorithmParameters
from golem.core.optimisers.genetic.operators.base_mutations import MutationTypesEnum
from golem.core.optimisers.genetic.operators.mutation import Mutation
from golem.core.optimisers.opt_history_objects.individual import Individual

from benchmark.industrial.experiments.mutation_planning.runner import _environment


def _planned(actions=None, *, policy=None, verifier=None):
    settings = {"max_depth": 5, "max_arity": 3}
    scenario = {"name": "test", "task": "regression", "operations": ["scaling", "ridge", "dtreg", "normalization"],
                "initial_chain": ["scaling", "ridge"]}
    requirements, params, graph = _environment(scenario, settings)
    if verifier is not None:
        params.verifier = verifier
    actions = actions or [MutationTypesEnum.single_change, MutationTypesEnum.single_add]
    algorithm = GPAlgorithmParameters(mutation_types=actions, mutation_prob=1.0,
                                      adaptive_mutation_type=RandomAgent(actions, [1 / len(actions)] * len(actions)))
    operator = PlannedMutation(Mutation(algorithm, requirements, params), params, policy or MutationPlanningPolicy())
    return operator, Individual(graph)


def _context():
    return SimpleNamespace(adapter=PipelineAdapter(), advisor=SimpleNamespace(task="regression"))


def _graph():
    feature = PrimaryNode("scaling")
    feature.parameters = {"with_mean": False}
    model = SecondaryNode("ridge", nodes_from=[feature])
    model.parameters = {"alpha": 10.0}
    return PipelineAdapter().adapt(Pipeline(model))


def test_runtime_projection_is_independent_of_fresh_node_uuids():
    first, second = _graph(), _graph()
    assert first.nodes[0].uid != second.nodes[0].uid
    assert project_for_mutation(first, _context()) == project_for_mutation(second, _context())


def test_interpreter_resets_replaced_parameters_and_does_not_alias_input():
    graph = _graph()
    before = project_for_mutation(graph, _context())
    root = next(node for node in before.nodes if node.operation_name == "ridge")
    after = replace(before, nodes=tuple(
        replace(node, operation_name="dtreg") if node.node_id == root.node_id else node for node in before.nodes))
    result = interpret_graph_spec(graph, before, after)
    by_name = {node.content["name"]: node for node in result.nodes}
    assert by_name["dtreg"].content["params"] == {}
    assert by_name["scaling"].content["params"] == {"with_mean": False}
    by_name["scaling"].content["params"]["with_mean"] = True
    assert graph.nodes[1].content["params"] == {"with_mean": False}
    assert graph.nodes[0].content["name"] == "ridge"


def test_interpreter_rejects_mismatched_projection():
    graph = _graph()
    before = project_for_mutation(graph, _context())
    with pytest.raises(ValueError, match="projection"):
        interpret_graph_spec(graph, replace(before, nodes=()), before)


def test_interpreter_passes_task_to_new_multitask_input_data_operation():
    graph = _graph()
    before = project_for_mutation(graph, _context())
    after = replace(before, nodes=tuple(
        replace(node, operation_name="bagging") if node.operation_name == "scaling" else node
        for node in before.nodes
    ))
    result = interpret_graph_spec(graph, before, after)
    bagging = next(node for node in result.nodes if node.content["name"] == "bagging")
    assert bagging.content["params"] == {"task_type": "regression"}
    assert graph.nodes[1].content["name"] == "scaling"
    assert graph.nodes[1].content["params"] == {"with_mean": False}


def test_catalog_uses_factory_repository_and_keeps_position_restrictions():
    class Repository:
        def get_operations(self, is_primary):
            return ["scaling", "ridge"] if is_primary else ["ridge", "pca"]

    factory = SimpleNamespace(graph_model_repository=Repository(),
                              get_all_available_operations=lambda: pytest.fail("unimplemented accessor"))
    catalog = load_runtime_operation_catalog(SimpleNamespace(node_factory=factory))
    by_name = {operation.name: operation for operation in catalog.capabilities}
    assert set(by_name) == {"scaling", "ridge", "pca"}
    assert not by_name["pca"].supports_position(NodePosition.PRIMARY)
    assert by_name["pca"].supports_position(NodePosition.SECONDARY)
    assert by_name["ridge"].supports_position(NodePosition.ROOT)
    assert catalog.unavailable == ()


def test_catalog_with_no_declared_operation_pool_does_not_invent_models():
    catalog = load_runtime_operation_catalog(SimpleNamespace(node_factory=SimpleNamespace(
        get_all_available_operations=lambda: None)))
    assert catalog.capabilities == ()


def test_native_temporal_arity_is_projected_before_mutation_planning():
    from fedot.core.pipelines.node import PipelineNode
    from fedot_ind.core.optimizer.graph_validation import capabilities_from_runtime_node

    for name in ("lagged", "smoothing", "ar"):
        capability = capabilities_from_runtime_node(PipelineNode(name))
        assert capability.max_parents == 1
    assert capabilities_from_runtime_node(PipelineNode("ridge")).max_parents is None


def test_standard_advisor_classifies_only_enabled_extensions_and_keeps_source_vetoes():
    from fedot.core.pipelines.pipeline_advisor import PipelineChangeAdvisor
    from fedot.core.repository.tasks import Task, TaskTypesEnum
    from golem.core.optimisers.graph import OptNode

    previous = PipelineChangeAdvisor(Task(TaskTypesEnum.regression))
    original_models = list(previous.models)
    operations = ['pdl_reg', 'kernel_ensemble_reg', 'quantile_extractor_torch']
    repository = SimpleNamespace(get_operations=lambda is_primary: operations)
    factory = SimpleNamespace(advisor=previous, graph_model_repository=repository)
    params = SimpleNamespace(advisor=previous, node_factory=factory)

    install_extension_aware_advisor(params)

    assert params.advisor is not previous
    assert factory.advisor is params.advisor
    assert previous.models == original_models
    assert {'pdl_reg', 'kernel_ensemble_reg'} <= set(params.advisor.models)
    assert 'quantile_extractor_torch' in params.advisor.data_operations
    assert 'pdl_clf' not in params.advisor.models
    assert params.advisor.propose_change(OptNode('pdl_reg'), ['kernel_ensemble_reg']) == {'kernel_ensemble_reg'}
    assert not params.advisor.propose_change(OptNode('data_source_ts'), operations)
    assert not params.advisor.propose_parent(OptNode('custom'), operations)


def test_custom_advisor_is_not_replaced_or_given_undeclared_permissions():
    advisor = SimpleNamespace(propose_change=lambda node, candidates: [])
    params = SimpleNamespace(advisor=advisor)
    install_extension_aware_advisor(params)
    assert params.advisor is advisor


def test_interpreter_retains_shared_branch_topology():
    graph = _graph()
    before = project_for_mutation(graph, _context())
    feature = next(n for n in before.nodes if n.operation_name == "scaling")
    root = next(n for n in before.nodes if n.operation_name == "ridge")
    extra = replace(feature, node_id="extra", operation_name="pca", parent_ids=(feature.node_id,))
    after = replace(before, nodes=(replace(root, parent_ids=(feature.node_id, "extra")), feature, extra))
    result = interpret_graph_spec(graph, before, after)
    root_node, feature_node, extra_node = result.nodes
    assert root_node.nodes_from == [feature_node, extra_node]
    assert extra_node.nodes_from[0] is feature_node


def test_planned_branch_is_interpreted_without_cloning_shared_parent():
    operator, parent = _planned()
    before = project_for_mutation(parent.graph, operator.graph_generation_params)
    limits = MutationLimits(max_nodes=8, max_depth=5, max_candidates=128, max_arity=3)
    candidates = enumerate_mutation_plans(before, operator.catalog.capabilities, limits=limits)
    plan = next(plan for plan in candidates.plans if isinstance(plan.edits[0], AddBranch))
    outcome = apply_mutation_plan(before, plan, limits=limits)

    assert isinstance(outcome, AppliedMutation)
    graph = interpret_graph_spec(parent.graph, before, outcome.graph)
    assert operator.graph_generation_params.verifier(graph)
    root = graph.root_node
    assert len(root.nodes_from) == 2
    assert root.nodes_from[1].nodes_from[0] is root.nodes_from[0]


def test_runtime_primary_drop_requires_confirmed_input_and_reuses_existing_data():
    operator, parent = _planned([MutationTypesEnum.single_drop])
    assert operator(parent) == []
    operator.raw_input = RawInputSpec('tabular', True)
    child = operator(parent)

    assert isinstance(child, Individual)
    assert len(child.graph.nodes) == 1
    assert child.graph.root_node.content['name'] == 'ridge'
    assert child.metadata['mutation_plan']['edits'][0]['kind'] == 'drop_primary'
    assert child.metadata['mutation_plan']['raw_input'] == operator.raw_input.to_record()


def test_advisor_veto_is_preserved_for_replacement_and_removal():
    graph = _graph()
    before = project_for_mutation(graph, _context())
    root = before.nodes[0]
    after = replace(before, nodes=(replace(root, operation_name="dtreg"), *before.nodes[1:]))
    advisor = SimpleNamespace(propose_change=lambda node, candidates: [])
    assert not advisor_allows_plan(before, after, graph, advisor)
    removed = replace(before, nodes=(root,))
    advisor = SimpleNamespace(can_be_removed=lambda node: "forbidden")
    assert not advisor_allows_plan(before, removed, graph, advisor)


@pytest.mark.parametrize("permission", ["with_parents", "with_direct_children"])
def test_bypass_does_not_ignore_advisor_subtree_removal_semantics(permission):
    graph = _graph()
    before = project_for_mutation(graph, _context())
    assert not advisor_allows_plan(before, replace(before, nodes=(before.nodes[0],)), graph,
                                   SimpleNamespace(can_be_removed=lambda node: permission))


def test_new_parent_respects_advisor_veto():
    graph = _graph()
    before = project_for_mutation(graph, _context())
    extra = replace(before.nodes[1], node_id="extra")
    after = replace(before, nodes=(replace(before.nodes[0], parent_ids=("extra",)), before.nodes[1], extra))
    assert not advisor_allows_plan(before, after, graph, SimpleNamespace(propose_parent=lambda node, candidates: []))


@pytest.mark.parametrize('allowed', [False, True])
def test_unary_removal_checks_rewired_existing_parent(allowed):
    feature = PrimaryNode('scaling')
    unary = SecondaryNode('normalization', nodes_from=[feature])
    graph = PipelineAdapter().adapt(Pipeline(SecondaryNode('ridge', nodes_from=[unary])))
    before = project_for_mutation(graph, _context())
    root, removed, parent = before.nodes
    after = replace(before, nodes=(replace(root, parent_ids=(parent.node_id,)), parent))
    calls = []

    def propose(node, candidates):
        calls.append((node.content['name'], candidates))
        return candidates if allowed else []

    advisor = SimpleNamespace(can_be_removed=lambda node: 'node_rewire', propose_parent=propose)
    assert advisor_allows_plan(before, after, graph, advisor) is allowed
    assert calls == [('ridge', ['scaling'])]
    assert removed.node_id not in after.node_ids


@pytest.mark.parametrize('allowed', [False, True])
def test_existing_parent_operation_change_requires_new_parent_permission(allowed):
    graph = _graph()
    before = project_for_mutation(graph, _context())
    after = replace(before, nodes=(before.nodes[0], replace(before.nodes[1], operation_name='normalization')))
    calls = []

    def propose(node, candidates):
        calls.append(candidates)
        return candidates if allowed else []

    assert advisor_allows_plan(before, after, graph, SimpleNamespace(propose_parent=propose)) is allowed
    assert calls == [['normalization']]


def test_unchanged_edges_do_not_request_fresh_advisor_permission():
    graph = _graph()
    before = project_for_mutation(graph, _context())
    advisor = SimpleNamespace(propose_parent=lambda *args: pytest.fail('Unchanged edge must not be rechecked'))
    assert advisor_allows_plan(before, before, graph, advisor)
    after = replace(before, nodes=(replace(before.nodes[0], operation_name='dtreg'), before.nodes[1]))
    assert advisor_allows_plan(before, after, graph, advisor)


def test_new_child_internal_edge_also_respects_advisor_veto():
    graph = _graph()
    before = project_for_mutation(graph, _context())
    extra = replace(before.nodes[1], node_id='extra', operation_name='normalization',
                    parent_ids=(before.nodes[1].node_id,))
    after = replace(before, nodes=(*before.nodes, extra))
    assert not advisor_allows_plan(before, after, graph, SimpleNamespace(propose_parent=lambda *args: []))


@pytest.mark.parametrize('name', ['data_source_ts', 'exog_ts', 'custom_model'])
def test_special_nodes_cannot_be_changed_even_with_permissive_advisor(name):
    from golem.core.optimisers.graph import OptGraph, OptNode

    graph = OptGraph([OptNode(name)])
    context = _context()
    context.adapter = None
    before = project_for_mutation(graph, context)
    after = replace(before, nodes=(replace(before.nodes[0], operation_name='ridge'),))
    assert not advisor_allows_plan(before, after, graph, SimpleNamespace(propose_change=lambda node, names: names))


def test_runtime_plan_is_deterministic_replayable_and_does_not_mutate_parent():
    operator, parent = _planned()
    original = deepcopy(parent.graph)
    with operator_random_scope(123):
        first = operator(parent)
    with operator_random_scope(123):
        second = operator(parent)
    assert isinstance(first, Individual)
    assert first.graph == second.graph
    assert first.graph != parent.graph
    assert parent.graph == original
    assert first.metadata["mutation_plan"] == second.metadata["mutation_plan"]
    assert first.metadata["mutation_input"]["schema_version"] == "industrial_graph_spec@1"
    assert operator.last_execution.status is MutationExecutionStatus.ACCEPTED
    assert operator.last_execution.examined <= operator.policy.max_candidates


def test_no_admissible_action_does_not_fall_back_to_unconfigured_operations():
    operator, parent = _planned([MutationTypesEnum.single_edge])
    assert operator(parent) == []
    assert operator.last_execution.status is MutationExecutionStatus.NO_ADMISSIBLE_PLAN


def _extend(operator, parent, *, rounds=1, attempts=2):
    executions = []
    operator.observer = executions.append
    optimizer = object.__new__(IndustrialEvoOptimizer)
    optimizer.graph_generation_params = operator.graph_generation_params
    optimizer.diagnostics_recorder = None
    optimizer.graph_generation_attempts = rounds
    optimizer.min_reproduce_attempt = attempts
    optimizer.evolution_config = EvolutionConfig(random_seed=123)
    optimizer._parent_selection_attempt = 0
    optimizer.mutation = SeededMutation(operator, 123, 'mutation')
    return optimizer._extend_population([parent], 2), executions


def test_empty_selected_family_allows_the_next_agent_choice(monkeypatch):
    actions = [MutationTypesEnum.single_drop, MutationTypesEnum.single_change]
    operator, parent = _planned(actions)
    choices = iter(actions)
    agent = SimpleNamespace(available_actions=actions, choose_action=lambda graph: next(choices))
    monkeypatch.setattr(operator.operator, '_operator_agent', agent)

    population, executions = _extend(operator, parent)

    assert len(population) == 2
    assert [execution.action for execution in executions] == ['single_drop', 'single_change']
    assert executions[0].status is MutationExecutionStatus.NO_PLAN_FOR_ACTION
    assert not executions[0].planning.truncated
    assert executions[1].status is MutationExecutionStatus.ACCEPTED


def test_truncated_catalog_retries_with_reproducible_next_offset():
    def run():
        operator, parent = _planned([MutationTypesEnum.single_change],
                                    policy=MutationPlanningPolicy(max_candidates=1))
        operations = {op.name: op for op in operator.catalog.capabilities}
        # Seed 123 visits the unchanged root first, then its valid replacement.
        operator.catalog = replace(operator.catalog, capabilities=(operations['ridge'], operations['dtreg']))
        population, executions = _extend(operator, parent)
        assert len(population) == 2
        assert [execution.examined for execution in executions] == [1, 1]
        assert executions[0].planning.truncated and not executions[0].planning.plans
        assert not executions[0].parent_exhausted
        assert population[1].metadata['candidate_randomness']['attempt'] == 1
        return population[1].metadata['mutation_plan'], [e.planning.catalog_offset for e in executions]

    assert run() == run()


def test_truncated_catalog_stops_at_attempt_budget():
    operator, parent = _planned([MutationTypesEnum.single_change], policy=MutationPlanningPolicy(max_candidates=1))
    operator.graph_generation_params.advisor.propose_change = lambda node, candidates: []
    population, executions = _extend(operator, parent, rounds=2, attempts=3)
    assert population == [parent]
    assert len(executions) == 6
    assert all(e.examined == 1 and e.planning.truncated for e in executions)


@pytest.mark.parametrize('drop_first', [False, True])
def test_retry_reaches_a_valid_drop_with_one_candidate(drop_first):
    actions = [MutationTypesEnum.single_change, MutationTypesEnum.single_drop]
    if drop_first:
        actions.reverse()
    operator, parent = _planned(actions, policy=MutationPlanningPolicy(max_candidates=1))
    operator.raw_input = RawInputSpec('tabular', True)
    operations = {op.name: op for op in operator.catalog.capabilities}
    operator.catalog = replace(operator.catalog, capabilities=(operations['scaling'], operations['ridge']))

    population, executions = _extend(operator, parent, rounds=2, attempts=3)

    assert len(population) == 2
    assert len(executions) == (1 if drop_first else 2)
    assert all(execution.examined == 1 for execution in executions)
    assert executions[-1].action == 'single_drop'


@pytest.mark.parametrize('cap', [4, 5])
def test_exhausted_replacements_stop_after_one_attempt(cap):
    operator, parent = _planned(
        [MutationTypesEnum.single_change], policy=MutationPlanningPolicy(max_candidates=cap),
    )
    operator.raw_input = RawInputSpec('tabular', True)
    operations = {op.name: op for op in operator.catalog.capabilities}
    operator.catalog = replace(operator.catalog, capabilities=(operations['scaling'], operations['ridge']))

    population, executions = _extend(operator, parent, rounds=2, attempts=3)

    assert population == [parent]
    assert executions[0].examined == 4
    assert len(executions) == 1
    assert executions[0].parent_exhausted


def test_empty_complete_catalog_stops_after_one_attempt():
    operator, parent = _planned([MutationTypesEnum.single_change])
    operator.catalog = replace(operator.catalog, capabilities=())
    population, executions = _extend(operator, parent, rounds=2, attempts=3)
    assert population == [parent]
    assert len(executions) == 1
    assert not executions[0].planning.truncated
    assert executions[0].parent_exhausted
    assert executions[0].status is MutationExecutionStatus.NO_ADMISSIBLE_PLAN


def test_runtime_verifier_can_reject_a_structurally_valid_plan_once():
    calls = []
    operator, parent = _planned(verifier=lambda graph: calls.append(graph) or False)
    assert operator(parent) == []
    assert len(calls) == 1
    assert operator.last_execution.status is MutationExecutionStatus.REJECTED


def test_proposal_filter_keeps_the_available_replacement_before_sampling():
    operator, parent = _planned([MutationTypesEnum.single_change])
    original = deepcopy(parent.graph)
    operator.proposal_eligible = lambda graph: graph.root_node.name == 'dtreg'
    with operator_random_scope(42):
        child = operator(parent)
    assert child.graph.root_node.name == 'dtreg'
    assert parent.graph == original
    execution = operator.last_execution
    assert execution.admissible == 1
    report = execution.to_record()['planning']
    assert report['reason_counts']['search_admission_filtered'] == 1
    assert report['status_counts']['accepted'] == 1
    assert sum(report['status_counts'].values()) == report['examined']


def test_proposal_filter_can_exhaust_the_pool_without_submitting_a_child():
    operator, parent = _planned([MutationTypesEnum.single_change],
                                verifier=lambda graph: pytest.fail("unexpected final verification"))
    operator.proposal_eligible = lambda graph: False
    operator.candidate_observer = lambda child: pytest.fail("unexpected candidate")
    assert operator(parent) == []
    assert operator.last_execution.parent_exhausted
    report = operator.last_execution.to_record()['planning']
    assert report['reason_counts']['search_admission_filtered'] == 2


def test_permissive_proposal_filter_preserves_sampling_and_final_verification():
    verified = []
    operator, parent = _planned(verifier=lambda graph: verified.append(graph) or True)
    with operator_random_scope(17):
        original = operator(parent)
        state = random.getstate()
    operator.proposal_eligible = lambda graph: True
    with operator_random_scope(17):
        child = operator(parent)
        assert random.getstate() == state
    assert child.graph == original.graph
    assert child.metadata["mutation_execution"] == original.metadata["mutation_execution"]
    assert verified == [original.graph, child.graph]


def test_proposal_filter_does_not_override_advisor_vetoes():
    operator, parent = _planned([MutationTypesEnum.single_change])
    operator.graph_generation_params.advisor.propose_change = lambda node, candidates: []
    operator.proposal_eligible = lambda graph: pytest.fail("advisor vetoed this replacement")
    assert operator(parent) == []
    assert operator.last_execution.to_record()['planning']['reason_counts']['advisor_rejected'] == 2


def test_filtered_structural_actions_leave_parameter_mutation_available():
    from fedot_ind.core.optimizer.search_policy import ParameterGrid
    from fedot_ind.core.optimizer.search_policy.parameters import BoundedParameterMutation

    change = BoundedParameterMutation((ParameterGrid('ridge', 'alpha', (7.,)),))
    operator, parent = _planned([MutationTypesEnum.single_change, change])
    operator.proposal_eligible = lambda graph: False
    with operator_random_scope(103):
        child = operator(parent)
    assert child.graph.root_node.parameters['alpha'] == 7.
    assert operator.last_execution.action == 'parameter_change_mutation'
    assert operator.last_execution.to_record()['planning']['reason_counts']['search_admission_filtered'] == 2


def test_parameter_callback_executes_once_on_a_copy():
    calls = []

    def set_alpha(pipeline, **kwargs):
        calls.append(True)
        pipeline.root_node.parameters = {"alpha": 7.0}
        return pipeline

    operator, parent = _planned([set_alpha])
    child = operator(parent)
    assert isinstance(child, Individual)
    assert calls == [True]
    assert child.graph.nodes[0].content["params"] == {"alpha": 7.0}
    assert parent.graph.nodes[0].content["params"] != {"alpha": 7.0}
    assert "mutation_plan" not in child.metadata


def test_zero_probability_preserves_parent_and_empty_population_is_supported():
    operator, parent = _planned()
    operator.parameters.mutation_prob = 0.0
    assert operator(parent) is parent
    assert operator.last_execution.status is MutationExecutionStatus.SKIPPED
    assert operator([]) == []


def test_unknown_task_is_a_structured_rejection_before_random_choice():
    operator, parent = _planned()
    operator.graph_generation_params.advisor.task = None
    assert operator(parent) == []
    assert operator.last_execution.status is MutationExecutionStatus.REJECTED
    assert "explicit graph task" in operator.last_execution.message


def test_mutation_weights_align_with_action_names_and_normalize_subsets():
    strategy = [.15, .15, .30, .10, .30]
    assert mutation_weights([MutationTypesEnum.single_add, MutationTypesEnum.single_change], strategy) == [.4, .6]
    assert mutation_weights([MutationTypesEnum.single_drop], strategy) == [1.0]
    assert mutation_weights([], strategy) == []
    with pytest.raises(ValueError, match="five"):
        mutation_weights([MutationTypesEnum.single_add], [1.0])


def test_planned_operator_worker_state_does_not_capture_coordinator_callback():
    import cloudpickle
    operator, parent = _planned()
    operator.observer = lambda execution: pytest.fail("coordinator callback copied to worker")
    operator.proposal_eligible = lambda graph: False
    restored = cloudpickle.loads(cloudpickle.dumps(operator))
    assert restored.observer is None
    assert restored.proposal_eligible is None
    assert operator.proposal_eligible is not None
    assert operator.observer is not None
    assert isinstance(restored(parent), Individual)


def test_budget_is_spent_only_on_positive_weight_enabled_families():
    operator, parent = _planned([MutationTypesEnum.single_drop])
    operator.policy = replace(operator.policy, max_candidates=1)
    operator.raw_input = RawInputSpec('tabular', True)
    assert isinstance(operator(parent), Individual)
    report = operator.last_execution.to_record()['planning']
    assert report['enabled_kinds'] == ['drop']
    assert report['examined'] == 1
    assert report['family_counts'] == {'drop_primary': 1}
    assert report['status_counts'] == {'accepted': 1}


def test_zero_weight_family_never_consumes_planning_budget(monkeypatch):
    operator, parent = _planned()
    monkeypatch.setattr(operator.agent, 'get_action_probs', lambda graph: [1., 0.])
    operator(parent)
    assert operator.last_execution.to_record()['planning']['enabled_kinds'] == ['replace']


def test_advisor_and_final_verifier_rejections_are_visible_per_candidate():
    operator, parent = _planned([MutationTypesEnum.single_change])
    operator.graph_generation_params.advisor.propose_change = lambda node, candidates: []
    assert operator(parent) == []
    report = operator.last_execution.to_record()['planning']
    assert report['reason_counts']['advisor_rejected'] > 0
    assert any(row['stage'] == 'advisor' for row in report['decisions'])
    assert sum(report['status_counts'].values()) == report['examined']
    operator, parent = _planned(verifier=lambda graph: False)
    assert operator(parent) == []
    report = operator.last_execution.to_record()['planning']
    assert report['reason_counts']['runtime_verifier_rejected'] == 1
    assert sum(row['stage'] == 'runtime' for row in report['decisions']) == 1


def test_primary_feature_branch_is_interpreted_and_respects_advisor():
    from fedot_ind.core.optimizer.mutation_planning import AddPrimaryBranch

    _, params, original = _environment(
        {'name': 'features', 'task': 'regression', 'operations': ['pca', 'poly_features', 'ridge'],
         'initial_chain': ['pca', 'ridge']}, {'max_depth': 5, 'max_arity': 3})
    raw = RawInputSpec('tabular', True)
    before = project_for_mutation(original, params)
    limits = MutationLimits(max_nodes=8, max_depth=5, max_candidates=128, max_arity=3)
    candidates = enumerate_mutation_plans(before, load_runtime_operation_catalog(params).capabilities, limits=limits,
                                          raw_input=raw, kinds=(MutationKind.ADD,))
    plan = next(plan for plan in candidates.plans if isinstance(plan.edits[0], AddPrimaryBranch))
    outcome = apply_mutation_plan(before, plan, limits=limits, raw_input=raw)
    assert advisor_allows_plan(before, outcome.graph, original, params.advisor)
    graph = interpret_graph_spec(original, before, outcome.graph)
    assert params.verifier(graph)
    assert len(graph.root_node.nodes_from) == 2
    assert all(not parent.nodes_from for parent in graph.root_node.nodes_from)


def test_callback_repair_shares_the_remaining_budget_with_input_repair():
    from golem.core.optimisers.graph import OptNode

    def insert_transform(graph, **kwargs):
        root = graph.root_node
        root.parameters = {'alpha': 7.0}
        inserted = SecondaryNode('normalization', nodes_from=root.nodes_from)
        root.nodes_from = [inserted]
        graph.add_node(inserted)
        return graph

    operator, parent = _planned([insert_transform], policy=MutationPlanningPolicy(max_candidates=1, max_nodes=2))
    child = operator(parent)
    assert isinstance(child, Individual)
    assert operator.last_execution.to_record()['repair_examined'] == 1
    assert operator.last_execution.examined == 1
    # The same input repair spends the only remaining proposal before the callback.
    root = parent.graph.root_node
    inserted = OptNode('normalization', nodes_from=root.nodes_from)
    root.nodes_from = [inserted]
    parent.graph.add_node(inserted)
    assert operator(parent) == []
    assert operator.last_execution.examined == 1
    assert operator.last_execution.issue_codes == ('repair_exhausted',)
