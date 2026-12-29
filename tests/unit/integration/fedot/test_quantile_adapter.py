"""Exercise the actual deferred boundary. No optimizer, target, or candidate ID in dispatch."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.pipeline_builder import PipelineBuilder
from fedot_ind.core.operation.transformation.torch_backend.statistical import (
    cascade_admission as gate, cascade_statistics as kernels,
)
from fedot_ind.core.operation.transformation.torch_backend.statistical.cpu_windows import quantile_cpu
from fedot_ind.integration.fedot.extensions import industrial_extension_scope
from fedot_ind.integration.fedot.extensions.catalog import load_industrial_extension_catalog
from fedot_ind.integration.fedot.extensions.factories import make_deferred_factory
from fedot_ind.integration.fedot.quantile_adapter import QuantilePipelineAdapter


Q = 'quantile_extractor_torch'
PARAMS = dict(task_type='regression', window_size=10, stride=1,
              add_global_features=True, use_sliding_window=True, use_cache=False)


@pytest.fixture
def source():
    generator = torch.Generator().manual_seed(307)
    return torch.randn(5 * kernels.LENGTH + 2, generator=generator)[2:].reshape(5, kernels.LENGTH)


def runtime(**overrides):
    declaration = load_industrial_extension_catalog().operation(Q)
    return make_deferred_factory(declaration)({**PARAMS, **overrides})


def edge(name=Q):
    return SimpleNamespace(name=Q, nodes_from=[SimpleNamespace(name=name)])


def test_offset_alias_does_not_change_storage_or_input(source):
    before = source.clone()
    state = source.untyped_storage().resizable(), source._version
    view = gate.shared_matrix(source)
    assert view.ctypes.data == source.data_ptr() and not view.flags.owndata
    assert (source.untyped_storage().resizable(), source._version) == state
    assert torch.equal(before.view(torch.int32), source.view(torch.int32))


def test_equal_copy_is_not_an_alias(source, monkeypatch):
    monkeypatch.setattr(torch, 'from_dlpack', lambda data: data.clone())
    assert gate.shared_matrix(source) is None


def test_rejects_noncanonical_state_and_groups(source):
    assert gate.shared_matrix(source[:4]) is None
    assert gate.shared_matrix(source.repeat(2, 1)) is None
    assert gate.shared_matrix(source.double()) is None
    assert gate.shared_matrix(source[:, ::2]) is None
    assert gate.shared_matrix(source.requires_grad_()) is None


@pytest.mark.parametrize('bad', [-0., float('inf'), float('nan'), 1.e25])
def test_bad_element_or_degenerate_prefix_declines(source, bad):
    x = source.numpy()
    x[1, 0] = bad
    assert not gate._safe_prefix(x)
    x[1, :2] = 2.
    assert not gate._safe_prefix(x)


def test_normalized_shape_and_repeat_call_do_not_reuse_admission(monkeypatch, source):
    operation = runtime()
    original = source.clone()
    monkeypatch.setattr(kernels, 'backend', lambda: object())

    def statistics(native, batch):
        return torch.zeros(len(batch), 232902), torch.zeros(len(batch)), torch.ones(len(batch))

    monkeypatch.setattr(kernels, 'cascade_statistics', statistics)
    node = edge()
    with quantile_cpu() as counts, gate.node_scope(node):
        gate.parents_ready(node)
        matrix = operation.transform(source)
        assert counts.fast_cascades == counts.cascade_calls == 1
        assert matrix.shape == (5, 232921) and matrix.dtype == np.float32
        assert operation.implementation.predict.shape == (5, 1, 232921)
        assert np.array_equal(matrix, operation.implementation.predict[:, 0])
        assert gate.checked_request(operation.implementation, source.numpy()) is None
        operation.transform(source[:, :20])
        assert counts.fast_cascades == 1 and counts.declined['tensor'] == 1
    assert torch.equal(original, source)


def test_late_failure_discards_partial_output(monkeypatch, source):
    operation = runtime()
    node = edge()
    monkeypatch.setattr(kernels, 'backend', lambda: object())
    monkeypatch.setattr(kernels, 'cascade_statistics', lambda native, batch: None)
    with quantile_cpu() as counts, gate.node_scope(node):
        gate.parents_ready(node)
        with gate.quantile_invocation(operation, source):
            impl = operation.implementation
            view = source.numpy()
            request = gate.checked_request(impl, view)
            assert request is not None
            assert gate.checked_request(impl, view.copy()) is None
            assert impl._cascade_result(view, request.native) is None
        assert counts.fast_cascades == 0 and counts.declined['late'] == 1


def test_parent_and_settings_are_required_even_for_correct_shape(source):
    with quantile_cpu() as counts:
        for node in [edge('fourier_basis'), edge()]:
            with gate.node_scope(node):
                gate.parents_ready(node)
                op = runtime(use_cache=True)
                with gate.quantile_invocation(op, source):
                    assert gate.checked_request(op.implementation, source.numpy()) is None
        assert counts.declined == {'parent': 1, 'params': 1}


@pytest.mark.parametrize('method', ['fit', 'predict'])
def test_adapter_restores_graph_and_clears_nested_edges_on_failure(monkeypatch, method, source):
    adapter = QuantilePipelineAdapter()

    def fail(node, *args, **kwargs):
        gate.parents_ready(node)
        with gate.quantile_invocation(runtime(use_cache=True), source):
            if node.nodes_from:
                getattr(node.nodes_from[0], method)()
        raise RuntimeError('interrupted')

    with industrial_extension_scope(), quantile_cpu() as counts:
        pipeline = PipelineBuilder().add_node(Q, params=PARAMS).add_node(Q, params=PARAMS).build()
        graph = adapter.adapt(pipeline)
        restored = adapter.restore(graph)
        assert adapter.adapt(restored).descriptive_id == graph.descriptive_id
        monkeypatch.setattr(PipelineNode, method, fail)
        with pytest.raises(RuntimeError, match='interrupted'):
            getattr(restored.root_node, method)()
        with gate.quantile_invocation(runtime(), source):
            assert counts.declined == {'params': 1, 'parent': 2}
        assert counts.cascade_calls == 1
