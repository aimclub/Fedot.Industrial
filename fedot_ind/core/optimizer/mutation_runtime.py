"""FEDOT/GOLEM effect boundary for immutable structural mutation plans."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from enum import Enum
import random

from golem.core.optimisers.adaptive.operator_agent import RandomAgent
from golem.core.optimisers.opt_history_objects.individual import Individual
from golem.core.optimisers.opt_history_objects.parent_operator import ParentOperator

from golem.core.optimisers.graph import OptGraph, OptNode

from fedot_ind.core.optimizer.graph_validation.adapters import infer_forecast_horizon, project_runtime_graph
from fedot_ind.core.optimizer.graph_validation import (
    GraphSpec, IndustrialGraphVerifier, ModelFeatureFlow, NodePosition, OperationCapabilities, OperationKind,
    capabilities_from_runtime_node, industrial_capability_index, infer_validation_context,
)
from fedot_ind.core.optimizer.configuration import MutationPlanningPolicy
from fedot_ind.core.optimizer.mutation import mutation_name
from fedot_ind.core.optimizer.mutation_planning import (
    AddBranch, AddPrimaryBranch, AppliedMutation, CandidateStatus, DecisionStage,
    DropPrimaryBranch, DropPrimaryTransform, DropTransform, InsertTransform, RawInputSpec, ReplaceOperation,
    RewriteChain, ForkFeatureBranch, PruneFeatureBranch, ForkForecastBranch,
    MutationCandidates, MutationKind, MutationLimits, MutationRejection,
    apply_mutation_plan, repair_graph, select_mutation_plan,
)
from fedot_ind.core.optimizer.mutation_planning.validated import enumerate_validated_mutation_plans


@dataclass(frozen=True)
class RuntimeOperationCatalog:
    """Enabled operations with node-factory position restrictions applied."""

    capabilities: tuple[OperationCapabilities, ...]
    unavailable: tuple[str, ...] = ()


def _local_capabilities(graph_generation_params):
    verifier = getattr(graph_generation_params, 'verifier', None)
    return verifier.capability_index if isinstance(verifier, IndustrialGraphVerifier) else None


def load_runtime_operation_catalog(graph_generation_params) -> RuntimeOperationCatalog:
    """Project enabled operations, never introduce operations from a global pool.

    FEDOT's factory exposes its primary/secondary sets through its repository;
    its get_all_available_operations is not implemented in the pinned version.
    """
    factory = graph_generation_params.node_factory
    repository = getattr(factory, "graph_model_repository", None)
    if repository is not None:
        primary = set(repository.get_operations(is_primary=True))
        secondary = set(repository.get_operations(is_primary=False))
    else:
        getter = getattr(factory, "get_all_available_operations", None)
        names = tuple(getter() or ()) if callable(getter) else ()
        primary, secondary = set(names), set(names)
    local = _local_capabilities(graph_generation_params)
    declared = industrial_capability_index() if local is None else local
    result, unavailable = [], []
    for name in sorted(primary | secondary):
        if not isinstance(name, str):
            unavailable.append(str(name))
            continue
        capability = declared.get(name)
        if capability is None and local is None:
            from fedot.core.pipelines.node import PipelineNode
            capability = capabilities_from_runtime_node(PipelineNode(name), capability_index=declared)
        if capability is None or capability.kind is OperationKind.UNKNOWN:
            unavailable.append(name)
            continue
        if {'forecast_feature_merge', 'forecast_prediction_merge'}.intersection(capability.tags):
            from fedot_ind.integration.fedot.forecast_branches import ForecastPipelineAdapter
            if not isinstance(getattr(graph_generation_params, 'adapter', None), ForecastPipelineAdapter):
                unavailable.append(name)
                continue
        positions = []
        if name in primary and capability.supports_position(NodePosition.PRIMARY):
            positions.append(NodePosition.PRIMARY)
        if name in secondary and capability.supports_position(NodePosition.SECONDARY):
            positions.append(NodePosition.SECONDARY)
        if capability.kind is OperationKind.MODEL and (
            name in primary or name in secondary
        ) and capability.supports_position(NodePosition.ROOT):
            positions.append(NodePosition.ROOT)
        if positions:
            result.append(replace(capability, allowed_positions=tuple(positions)))
        else:
            unavailable.append(name)
    return RuntimeOperationCatalog(tuple(result), tuple(unavailable))


def install_extension_aware_advisor(graph_generation_params) -> None:
    """Classify enabled Industrial operations without bypassing FEDOT vetoes.

    Only the standard advisor is copied. A user-defined advisor/subclass retains
    its own policy. The node factory must share the updated classification.
    """
    from fedot.core.pipelines.pipeline_advisor import PipelineChangeAdvisor

    previous = graph_generation_params.advisor
    if type(previous) is not PipelineChangeAdvisor:
        return
    task, _ = infer_validation_context(graph_generation_params)
    declared = _local_capabilities(graph_generation_params)
    if declared is None:
        declared = industrial_capability_index()
    catalog = load_runtime_operation_catalog(graph_generation_params)
    enabled = tuple(capability for capability in catalog.capabilities
                    if capability.name in declared and task in capability.task_types)
    if not enabled:
        return
    from fedot_ind.integration.fedot.forecast_branches import ForecastPipelineAdapter, ForecastChangeAdvisor
    advisor = (ForecastChangeAdvisor(previous.task)
               if isinstance(getattr(graph_generation_params, 'adapter', None), ForecastPipelineAdapter) else deepcopy(previous))
    advisor.models = list(dict.fromkeys((*previous.models, *(
        capability.name for capability in enabled if capability.kind is OperationKind.MODEL))))
    advisor.data_operations = list(dict.fromkeys((*previous.data_operations, *(
        capability.name for capability in enabled if capability.kind is OperationKind.TRANSFORM))))
    graph_generation_params.advisor = advisor
    factory = graph_generation_params.node_factory
    if getattr(factory, 'advisor', None) is previous:
        factory.advisor = advisor


def project_for_mutation(graph, graph_generation_params) -> GraphSpec:
    """Use stable positional addresses rather than freshly generated runtime UUIDs."""
    task, device = infer_validation_context(graph_generation_params)
    verifier = getattr(graph_generation_params, 'verifier', None)
    _, spec = project_runtime_graph(
        graph, adapter=graph_generation_params.adapter, task_type=task, requested_device=device,
        forecast_horizon=infer_forecast_horizon(graph_generation_params),
        capability_index=_local_capabilities(graph_generation_params),
        input_data_type=getattr(verifier, 'input_data_type', None),
        model_feature_flow=getattr(verifier, 'model_feature_flow',
                                   ModelFeatureFlow.DECLARED_OUTPUT))
    identities = {node.node_id: f"node-{index}" for index, node in enumerate(spec.nodes)}
    return replace(spec, graph_id="mutation-input", nodes=tuple(
        replace(node, node_id=identities[node.node_id],
                parent_ids=tuple(identities.get(parent, f"missing:{parent}") for parent in node.parent_ids))
        for node in spec.nodes
    ))


def interpret_graph_spec(original, before: GraphSpec, after: GraphSpec) -> OptGraph:
    """Materialize a pure graph decision, keeping only unchanged node parameters."""
    from fedot_ind.integration.fedot.extensions.catalog import load_industrial_extension_catalog
    from fedot_ind.integration.fedot.extensions.contracts import IndustrialRuntimeInterface

    original_nodes = tuple(original.nodes)
    if len(original_nodes) != len(before.nodes):
        raise ValueError("Runtime graph does not match mutation projection")
    original_by_id = dict(zip(before.node_ids, original_nodes))
    before_by_id = {node.node_id: node for node in before.nodes}
    declarations = {operation.name: operation for operation in load_industrial_extension_catalog().operations}
    nodes = {}
    for specification in after.nodes:
        previous = before_by_id.get(specification.node_id)
        if previous is not None and previous.operation_name == specification.operation_name:
            content = deepcopy(original_by_id[specification.node_id].content)
        else:
            # Parameters and fitted-node metadata cannot transfer to another model.
            content = {"name": specification.operation_name, "params": {}}
            declaration = declarations.get(specification.operation_name)
            if (declaration is not None
                    and declaration.runtime_interface is IndustrialRuntimeInterface.INPUT_DATA
                    and len(declaration.tasks) > 1 and after.task_type in declaration.tasks):
                content["params"]["task_type"] = after.task_type
        nodes[specification.node_id] = OptNode(content=content)
    for specification in after.nodes:
        nodes[specification.node_id].nodes_from = [nodes[parent] for parent in specification.parent_ids]
    return OptGraph(list(nodes.values()))


def advisor_allows_plan(before: GraphSpec, after: GraphSpec, graph, advisor) -> bool:
    """Preserve FEDOT's domain-specific vetoes that capabilities do not describe."""
    old = {node.node_id: node for node in before.nodes}
    new = {node.node_id: node for node in after.nodes}
    runtime = dict(zip(before.node_ids, graph.nodes))
    for node_id, previous in old.items():
        changed = new.get(node_id)
        protected = any(marker in previous.operation_name for marker in ("data_source", "exog_ts", "custom"))
        if protected and changed != previous:
            return False
        if changed is None:
            can_remove = getattr(advisor, "can_be_removed", None)
            if callable(can_remove) and str(can_remove(runtime[node_id])).split(".")[-1] != "node_rewire":
                return False
        elif changed.operation_name != previous.operation_name:
            propose = getattr(advisor, "propose_change", None)
            if callable(propose) and changed.operation_name not in propose(
                    runtime[node_id], [changed.operation_name]):
                return False
    propose_parent = getattr(advisor, "propose_parent", None)
    if callable(propose_parent):
        for node_id, changed in new.items():
            previous = old.get(node_id)
            previous_parents = ({(parent_id, old[parent_id].operation_name) for parent_id in previous.parent_ids}
                                if previous is not None else set())
            advisor_node = runtime.get(node_id)
            if advisor_node is None or advisor_node.content['name'] != changed.operation_name:
                advisor_node = OptNode(changed.operation_name,
                                       nodes_from=advisor_node.nodes_from if advisor_node is not None else None)
            for parent_id in changed.parent_ids:
                name = new[parent_id].operation_name
                if (parent_id, name) not in previous_parents:
                    if name not in propose_parent(advisor_node, [name]):
                        return False
    return True


class MutationExecutionStatus(str, Enum):
    ACCEPTED = "accepted"
    SKIPPED = "skipped"
    NO_PLAN_FOR_ACTION = "no_plan_for_action"
    NO_ADMISSIBLE_PLAN = "no_admissible_plan"
    REJECTED = "rejected"
    UNSUPPORTED_ACTION = "unsupported_action"


@dataclass(frozen=True)
class MutationExecution:
    status: MutationExecutionStatus
    action: str = ""
    examined: int = 0
    admissible: int = 0
    repair_edits: int = 0
    issue_codes: tuple[str, ...] = ()
    message: str = ""
    planning: MutationCandidates | None = None
    unavailable_operations: tuple[str, ...] = ()

    @property
    def parent_exhausted(self) -> bool:
        return (self.status is MutationExecutionStatus.NO_ADMISSIBLE_PLAN
                and (self.planning is None or not self.planning.truncated))

    def to_record(self):
        return {"schema_version": "industrial_mutation_execution@1", "status": self.status.value,
                "action": self.action, "examined": self.examined, "admissible": self.admissible,
                "repair_edits": self.repair_edits, "issue_codes": list(self.issue_codes), "message": self.message,
                "planning": self.planning.diagnostics_record() if self.planning is not None else None,
                "repair_examined": self.examined - (self.planning.examined if self.planning is not None else 0),
                "unavailable_operations": list(self.unavailable_operations)}


def _runtime_diagnostics(candidates, plan, status, codes=()):
    if plan is None:
        return candidates
    return replace(candidates, diagnostics=tuple(
        replace(item, status=status, stage=DecisionStage.RUNTIME, reason_codes=codes)
        if item.edit == plan.edits[0] else item for item in candidates.diagnostics))


_STRUCTURAL_KINDS = {
    "rewrite_subgraph_mutation": MutationKind.REWRITE,
    "single_change": MutationKind.REPLACE, "simple": MutationKind.REPLACE,
    "single_add": MutationKind.ADD, "growth": MutationKind.ADD,
    "local_growth": MutationKind.ADD, "tree_growth": MutationKind.ADD,
    "single_drop": MutationKind.DROP, "reduce": MutationKind.DROP,
}


class PlannedMutation:
    """Thin interpreter: no random structural retry after a planned proposal.

    Existing parameter/custom callbacks execute once and pass the same verifier.
    RandomAgent weights are masked to actions with an admissible proposal;
    trained agents retain their own choice and receive explicit failed experience.
    Set proposal_eligible on the coordinator to screen structural graphs after
    advisor checks and before sampling. Parameter callbacks keep their own filters.
    """

    proposal_eligible: Callable[[OptGraph], bool] | None = None

    def __init__(self, operator, graph_generation_params, policy: MutationPlanningPolicy, observer=None,
                 *, raw_input: RawInputSpec | None = None):
        self.operator = operator
        self.graph_generation_params = graph_generation_params
        self.policy = policy
        self.catalog = load_runtime_operation_catalog(graph_generation_params)
        self.observer = observer
        self.candidate_observer = None
        self.structure_locked = False
        self.raw_input = raw_input
        self.last_execution = MutationExecution(MutationExecutionStatus.SKIPPED)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "operator"), name)

    def __getstate__(self):
        # The coordinator callback captures an optimizer, never a worker payload.
        return {**self.__dict__, "observer": None, "candidate_observer": None, "proposal_eligible": None}

    def _record(self, execution: MutationExecution):
        self.last_execution = execution
        if self.observer is not None:
            self.observer(execution)

    def _limits(self, *, repair=False):
        return MutationLimits(max_nodes=self.policy.max_nodes,
                              max_depth=self.operator.requirements.max_depth,
                              max_candidates=self.policy.max_candidates,
                              max_arity=self.operator.requirements.max_arity,
                              max_edits=self.policy.max_repair_edits if repair else 1)

    def __call__(self, population, *, family_offset=0):
        parents = [population] if isinstance(population, Individual) else list(population)
        candidates = [self._mutate(parent, family_offset) for parent in parents]
        results = [candidate for candidate in candidates if candidate is not None]
        return (results[0] if results else []) if len(parents) == 1 else results

    def _mutate(self, parent, family_offset=0):
        before = project_for_mutation(parent.graph, self.graph_generation_params)
        repair = repair_graph(before, limits=self._limits(repair=True), raw_input=self.raw_input)
        if isinstance(repair, MutationRejection):
            self._record(MutationExecution(MutationExecutionStatus.REJECTED,
                         examined=repair.examined,
                         issue_codes=repair.report.error_codes if repair.report else (repair.code.value,),
                         message=repair.message))
            return None
        prepared = repair.graph
        if self.structure_locked and repair.edits:
            self._record(MutationExecution(MutationExecutionStatus.REJECTED,
                         message="Input repair would change a locked structure"))
            return None
        if repair.edits and not advisor_allows_plan(
                before, prepared, parent.graph, self.graph_generation_params.advisor):
            self._record(MutationExecution(MutationExecutionStatus.REJECTED,
                         examined=repair.examined, message="Advisor rejected input repair"))
            return None
        operations = self.catalog.capabilities
        actions = tuple(self.operator.agent.available_actions)
        probabilities = None
        if isinstance(self.operator.agent, RandomAgent):
            probabilities = tuple(self.operator.agent.get_action_probs(parent.graph))
            if len(probabilities) != len(actions):
                raise ValueError("Mutation probabilities must match configured actions")
        enabled = tuple(dict.fromkeys(
            _STRUCTURAL_KINDS[mutation_name(action)] for index, action in enumerate(actions)
            if mutation_name(action) in _STRUCTURAL_KINDS
            and (probabilities is None or probabilities[index] > 0)))
        if enabled and family_offset:
            start = family_offset % len(enabled)
            enabled = enabled[start:] + enabled[:start]
        limits = replace(self._limits(), max_candidates=max(0, self.policy.max_candidates - repair.examined))
        enumeration = enumerate_validated_mutation_plans(prepared, operations, limits=limits, kinds=enabled,
                                                         raw_input=self.raw_input, catalog_offset=random.getrandbits(64))
        candidates = enumeration.candidates
        plans_by_kind = {kind: [] for kind in MutationKind}
        edit_kinds = {ReplaceOperation: MutationKind.REPLACE, InsertTransform: MutationKind.ADD,
                      AddBranch: MutationKind.ADD, AddPrimaryBranch: MutationKind.ADD,
                      DropTransform: MutationKind.DROP,
                      DropPrimaryTransform: MutationKind.DROP, DropPrimaryBranch: MutationKind.DROP,
                      RewriteChain: MutationKind.REWRITE, ForkFeatureBranch: MutationKind.REWRITE,
                      ForkForecastBranch: MutationKind.REWRITE,
                      PruneFeatureBranch: MutationKind.REWRITE}
        rejected = {}
        for plan in candidates.plans:
            edit = plan.edits[0]
            outcome = enumeration.outcome_for(plan, prepared, limits, self.raw_input)
            if not isinstance(outcome, AppliedMutation) or not advisor_allows_plan(
                    before, outcome.graph, parent.graph, self.graph_generation_params.advisor):
                rejected[edit] = dict(stage=DecisionStage.ADVISOR, reason_codes=("advisor_rejected",))
            elif self.proposal_eligible is not None and not self.proposal_eligible(
                    interpret_graph_spec(parent.graph, before, outcome.graph)):
                rejected[edit] = dict(stage=DecisionStage.RUNTIME, reason_codes=("search_admission_filtered",))
            else:
                plans_by_kind[edit_kinds[type(edit)]].append(plan)
        candidates = replace(candidates, diagnostics=tuple(
            replace(item, status=CandidateStatus.REJECTED, **rejected[item.edit]) if item.edit in rejected else item
            for item in candidates.diagnostics))
        pools = {kind: replace(candidates, plans=tuple(plans)) for kind, plans in plans_by_kind.items()}
        examined = candidates.examined + repair.examined
        if isinstance(self.operator.agent, RandomAgent):
            viable = []
            from fedot_ind.core.optimizer.search_policy.parameters import BoundedParameterMutation
            for action, weight in zip(actions, probabilities):
                kind = _STRUCTURAL_KINDS.get(mutation_name(action))
                admissible = bool(pools[kind].plans) if kind is not None else callable(action)
                if isinstance(action, BoundedParameterMutation):
                    admissible = action.has_candidates(parent.graph)
                if weight > 0 and admissible:
                    viable.append((action, weight))
            if not viable:
                self._record(MutationExecution(MutationExecutionStatus.NO_ADMISSIBLE_PLAN,
                             examined=examined,
                             planning=candidates, unavailable_operations=self.catalog.unavailable,
                             message="No admissible positive-weight action found within the planning budget"))
                return None
            action = random.choices([item[0] for item in viable], [item[1] for item in viable], k=1)[0]
        else:
            action = self.operator.agent.choose_action(parent.graph)
        name = mutation_name(action)
        if not self.operator._will_mutation_be_applied(action):
            self._record(MutationExecution(MutationExecutionStatus.SKIPPED, action=name, examined=examined,
                                           planning=candidates))
            return parent
        plan = None
        if name in _STRUCTURAL_KINDS:
            pool = pools[_STRUCTURAL_KINDS[name]]
            plan = select_mutation_plan(pool, random.getrandbits(64))
            if plan is None:
                self.operator.agent_experience.collect_experience(parent, action, reward=-1.0)
                # The agent can choose another structural family or a callback next time.
                alternatives = any(plans_by_kind.values()) or any(
                    callable(other) and mutation_name(other) not in _STRUCTURAL_KINDS for other in actions)
                status = (MutationExecutionStatus.NO_PLAN_FOR_ACTION if alternatives
                          else MutationExecutionStatus.NO_ADMISSIBLE_PLAN)
                self._record(MutationExecution(status, action=name, examined=examined, planning=candidates))
                return None
            outcome = enumeration.outcome_for(plan, prepared, self._limits(), self.raw_input)
            if outcome is None:
                outcome = apply_mutation_plan(prepared, plan, limits=self._limits(), raw_input=self.raw_input)
            if not isinstance(outcome, AppliedMutation):
                raise RuntimeError("An enumerated mutation plan could not be applied")
            graph = interpret_graph_spec(parent.graph, before, outcome.graph)
            execution = MutationExecution(MutationExecutionStatus.ACCEPTED, action=name,
                                          examined=examined, admissible=len(pool.plans),
                                          repair_edits=len(repair.edits), planning=candidates,
                                          unavailable_operations=self.catalog.unavailable)
        elif callable(action):
            graph = interpret_graph_spec(parent.graph, before, prepared) if repair.edits else deepcopy(parent.graph)
            graph = self.operator._get_mutation_func(action)(
                graph, requirements=self.operator.requirements,
                graph_gen_params=self.graph_generation_params, parameters=self.operator.parameters)
            changed = project_for_mutation(graph, self.graph_generation_params)
            repair_limits = replace(self._limits(repair=True),
                                    max_candidates=max(0, self.policy.max_candidates - examined))
            fixed = repair_graph(changed, limits=repair_limits, raw_input=self.raw_input)
            examined += fixed.examined
            if isinstance(fixed, MutationRejection):
                self._record(MutationExecution(MutationExecutionStatus.REJECTED, action=name,
                             examined=examined, planning=candidates,
                             issue_codes=fixed.report.error_codes if fixed.report else (fixed.code.value,),
                             message=fixed.message))
                return None
            if fixed.edits:
                if self.structure_locked:
                    self._record(MutationExecution(MutationExecutionStatus.REJECTED, action=name,
                                 message="Parameter repair would change a locked structure"))
                    return None
                if not advisor_allows_plan(changed, fixed.graph, graph, self.graph_generation_params.advisor):
                    self._record(MutationExecution(MutationExecutionStatus.REJECTED, action=name,
                                 examined=examined, planning=candidates,
                                 issue_codes=("advisor_rejected",), message="Advisor rejected callback repair"))
                    return None
                graph = interpret_graph_spec(graph, changed, fixed.graph)
            execution = MutationExecution(MutationExecutionStatus.ACCEPTED, action=name,
                                          examined=examined, repair_edits=len(repair.edits) + len(fixed.edits),
                                          planning=candidates)
        else:
            self._record(MutationExecution(MutationExecutionStatus.UNSUPPORTED_ACTION, action=name,
                                           examined=examined, planning=candidates))
            return None
        verifier = self.graph_generation_params.verifier
        if self.structure_locked:
            from fedot_ind.core.optimizer.mutation_planning._graph import candidate_signature
            if candidate_signature(before) != candidate_signature(project_for_mutation(graph, self.graph_generation_params)):
                raise ValueError('Conservative mutation changed the locked structure')
        if not verifier(graph):
            report = getattr(verifier, "last_report", None)
            self._record(replace(execution, status=MutationExecutionStatus.REJECTED,
                                 issue_codes=report.error_codes if report is not None else (),
                                 planning=_runtime_diagnostics(candidates, plan, CandidateStatus.REJECTED,
                                                               report.error_codes if report is not None else
                                                               ("runtime_verifier_rejected",)),
                                 message="Runtime verifier rejected the planned graph"))
            self.operator.agent_experience.collect_experience(parent, action, reward=-1.0)
            return None
        if graph == parent.graph:
            self._record(replace(execution, status=MutationExecutionStatus.REJECTED,
                                 planning=_runtime_diagnostics(candidates, plan, CandidateStatus.REJECTED,
                                                               ("unchanged_graph",)),
                                 message="Proposal did not change the graph"))
            return None
        execution = replace(execution, planning=_runtime_diagnostics(candidates, plan, CandidateStatus.ACCEPTED))
        self._record(execution)
        metadata = {**self.operator.requirements.static_individual_metadata,
                    "mutation_execution": execution.to_record()}
        if plan is not None:
            metadata["mutation_plan"] = plan.to_record()
            metadata["mutation_input"] = before.to_record()
            metadata["mutation_prepared_input"] = prepared.to_record()
        candidate = Individual(graph, ParentOperator(type_="mutation", operators=name, parent_individuals=parent),
                               metadata=metadata)
        if self.candidate_observer is not None:
            self.candidate_observer(candidate)
        return candidate


def install_planned_mutation(optimizer, policy: MutationPlanningPolicy):
    if not policy.enabled:
        return
    previous = optimizer.mutation
    observer = getattr(optimizer, "_record_mutation_execution", None)
    optimizer.mutation = PlannedMutation(previous, optimizer.graph_generation_params, policy, observer)
    optimizer.operators = [
        optimizer.mutation if operator is previous else operator for operator in optimizer.operators]
    optimizer.reproducer.mutation = optimizer.mutation
