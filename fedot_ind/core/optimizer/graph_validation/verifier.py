"""Compatibility facade around the pure Industrial graph validator."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from fedot_ind.core.models.composite_templates import CompositeHorizonError
from fedot_ind.core.optimizer.graph_validation.adapters import project_runtime_graph
from fedot_ind.core.optimizer.graph_validation.contracts import (
    ModelFeatureFlow,
    OperationCapabilities,
    ValidationIssue,
    ValidationIssueCode,
    ValidationReport,
)
from fedot_ind.core.optimizer.graph_validation.validation import validate_graph


EXPECTED_GRAPH_ADAPTATION_ERRORS = (
    AttributeError,
    IndexError,
    KeyError,
    TypeError,
    ValueError,
)


def _prepare_capability_index(
        index: Mapping[str, OperationCapabilities] | None,
) -> dict[str, OperationCapabilities] | None:
    if index is None:
        return None
    if not isinstance(index, Mapping):
        raise TypeError("Expected a mapping of operation names to capabilities")
    for name, capability in index.items():
        if not isinstance(capability, OperationCapabilities):
            raise TypeError("Expected OperationCapabilities in capability_index")
        if name != capability.name:
            raise ValueError("Capability index key must match the operation name")
        if "/" in name:
            raise ValueError(f"Local operation name {name!r} must not contain '/'")
    return dict(index)


class IndustrialGraphVerifier:
    """Validate graphs and retain the latest report.

    An optional capability index replaces Industrial declarations for this
    verifier and its mutation planner. Only the node factory enables proposals.
    """

    _capability_index: dict[str, OperationCapabilities] | None = None

    def __init__(
            self,
            *,
            adapter: object | None,
            task_type: object | None,
            forecast_horizon: int | None = None,
            requested_device: object | None = None,
            require_serializable: bool = False,
            legacy_verifier: object | None = None,
            input_data_type: object | None = None,
            model_feature_flow: ModelFeatureFlow = ModelFeatureFlow.DECLARED_OUTPUT,
            capability_index: Mapping[str, OperationCapabilities] | None = None,
    ) -> None:
        self._capability_index = _prepare_capability_index(capability_index)
        self.adapter = adapter
        self.task_type = task_type
        self.forecast_horizon = forecast_horizon
        self.requested_device = requested_device
        self.require_serializable = require_serializable
        self.legacy_verifier = legacy_verifier
        self.input_data_type = input_data_type
        self.model_feature_flow = model_feature_flow
        self.last_report: ValidationReport | None = None

    @property
    def capability_index(self) -> Mapping[str, OperationCapabilities] | None:
        """Expose a read-only view while keeping the verifier picklable."""
        return None if self._capability_index is None else MappingProxyType(self._capability_index)

    def __call__(self, graph: object) -> bool:
        return self.verify(graph)

    def verify(self, graph: object) -> bool:
        """Return whether the graph is valid and retain the report in ``last_report``.

        Use the error handling and optional legacy check of ``verify_with_report``.
        """
        return self.verify_with_report(graph).is_valid

    def verify_with_report(self, graph: object) -> ValidationReport:
        """Validate a runtime graph and retain the returned report in ``last_report``.

        Run the optional legacy verifier only after the pure rules accept the
        graph. AttributeError, IndexError, KeyError, TypeError, and ValueError from
        graph projection or legacy verification become report issues. Other
        exceptions, including OSError, propagate; pure-rule exceptions also
        propagate.
        """
        try:
            runtime_graph, spec = project_runtime_graph(
                graph,
                adapter=self.adapter,
                task_type=self.task_type,
                forecast_horizon=self.forecast_horizon,
                requested_device=self.requested_device,
                require_serializable=self.require_serializable,
                input_data_type=self.input_data_type,
                model_feature_flow=self.model_feature_flow,
                capability_index=self.capability_index,
            )
        except CompositeHorizonError as error:
            self.last_report = ValidationReport(
                graph_id=str(getattr(graph, "uid", type(graph).__name__)),
                issues=(ValidationIssue.create(
                    ValidationIssueCode.FORECAST_HORIZON_CONTRACT,
                    str(error),
                ),),
            )
            return self.last_report
        except EXPECTED_GRAPH_ADAPTATION_ERRORS as error:
            report = ValidationReport(
                graph_id=str(getattr(graph, "uid", type(graph).__name__)),
                issues=(ValidationIssue.create(
                    ValidationIssueCode.GRAPH_ADAPTATION_FAILED,
                    "Runtime graph could not be converted into a validation specification.",
                    context={"error_type": type(error).__name__, "message": str(error)},
                ),),
            )
            self.last_report = report
            return report

        report = validate_graph(spec)
        if report.is_valid and self.legacy_verifier is not None:
            try:
                legacy_valid = bool(self.legacy_verifier(runtime_graph))
            except EXPECTED_GRAPH_ADAPTATION_ERRORS as error:
                report = report.append(ValidationIssue.create(
                    ValidationIssueCode.LEGACY_VERIFIER_FAILED,
                    "The compatibility verifier failed while checking the graph.",
                    context={"error_type": type(error).__name__, "message": str(error)},
                ))
            else:
                if not legacy_valid:
                    report = report.append(ValidationIssue.create(
                        ValidationIssueCode.LEGACY_VERIFIER_REJECTED,
                        "The compatibility verifier rejected a graph accepted by pure rules.",
                    ))
        self.last_report = report
        return report
