"""Use only on a verified graph, with the explicit quantile_cpu execution scope."""
from copy import deepcopy

from fedot.core.pipelines.adapters import PipelineAdapter
from fedot.core.pipelines.node import PipelineNode

from fedot_ind.core.operation.transformation.torch_backend.statistical.cascade_admission import (
    QUANTILE, node_scope, parents_ready,
)


class _QuantileNode(PipelineNode):
    def fit(self, *args, **kwargs):
        with node_scope(self):
            return super().fit(*args, **kwargs)

    def predict(self, *args, **kwargs):
        with node_scope(self):
            return super().predict(*args, **kwargs)

    def _tensordata_from_parents(self, *args, **kwargs):
        data = super()._tensordata_from_parents(*args, **kwargs)
        parents_ready(self, data.features)
        return data


class QuantilePipelineAdapter(PipelineAdapter):
    """Leave optimization graphs and unrelated operations on FEDOT's existing path."""

    @staticmethod
    def _transform_to_pipeline_node(node):
        if node.content['name'] != QUANTILE:
            return PipelineAdapter._transform_to_pipeline_node(node)
        return _QuantileNode(operation_type=QUANTILE, content=deepcopy(node.content))
