"""Call-local proof of the parent edge and the exact buffer seen by the deferred transform."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np
import torch

from . import cascade_statistics as kernels
from .cpu_windows import active_counts


QUANTILE = 'quantile_extractor_torch'
_PARAMS = dict(window_size=10, stride=1, use_sliding_window=True,
               add_global_features=True, use_cache=False, task_type='regression')
_edge = ContextVar('industrial_quantile_edge', default=None)
_request = ContextVar('industrial_quantile_request', default=None)


@contextmanager
def node_scope(node):
    """Mask a downstream edge while its parents are computing their own results."""
    token = _edge.set((node, None))
    try:
        yield
    finally:
        _edge.reset(token)


def parents_ready(node, features):
    current = _edge.get()
    if current is not None and current[0] is node:
        names = tuple(parent.name for parent in node.nodes_from or ())
        if node.name == QUANTILE and names == (QUANTILE,):
            _edge.set((node, features))


def _same_params(actual, expected):
    return actual.keys() == expected.keys() and all(
        type(actual[key]) is type(value) and actual[key] == value for key, value in expected.items())


def shared_matrix(x):
    """A temporary DLPack owner avoids changing resizability of the original storage."""
    if (type(x) is not torch.Tensor or x.is_nested or x.layout != torch.strided
            or x.device.type != 'cpu' or x.dtype != torch.float32 or x.ndim != 2
            or x.shape[1] != kernels.LENGTH or len(x) < 5 or len(x) % 9 in (1, 2, 3, 4)
            or x.requires_grad or x.is_inference() or x.is_neg() or x.is_conj()
            or any(name is not None for name in x.names) or not x.is_contiguous()):
        return None
    try:
        if torch.autograd.forward_ad.unpack_dual(x).tangent is not None:
            return None
        values = torch.from_dlpack(x).numpy()
        offset = x.untyped_storage().data_ptr() + x.storage_offset() * x.element_size()
        if (values.ctypes.data != x.data_ptr() or x.data_ptr() != offset
                or values.shape != tuple(x.shape) or values.dtype != np.float32
                or values.strides != tuple(step * x.element_size() for step in x.stride())
                or values.flags.owndata or not values.flags.aligned
                or not values.flags.writeable or not values.flags.c_contiguous):
            return None
    except (RuntimeError, ValueError, BufferError, TypeError, OverflowError):
        return None
    return values


def _safe_prefix(values):
    if (not np.isfinite(values).all() or np.abs(values).max() > 1e24
            or ((values == 0) & np.signbit(values)).any()):
        return False
    # Match the first two detrended prefix values in float32. If they
    # coincide, the Hurst regression may need the reference solver.
    total = values[:, 0] + values[:, 1]
    centre = total / np.float32(2)
    return not ((values[:, 0] - centre) == (total - np.float32(2) * centre)).any()


@dataclass
class _Request:
    owner: object
    view: np.ndarray
    native: object
    completed: bool = False


def _admit(runtime, x, node, parent):
    from fedot_ind.integration.fedot.extensions.factories import DeferredTransform
    from .quantile_extractor import TorchQuantileExtractor, _BATCH_LIMITS, statistical_window_plan
    if type(runtime) is not DeferredTransform or not _same_params(runtime.params, _PARAMS):
        return None, 'params'
    # During the first fit, FEDOT sets operation.fitted_operation before
    # predict_for_fit and publishes node.fitted_operation only on return.
    receiver = node.fitted_operation
    if receiver is None:
        receiver = getattr(node.operation, 'fitted_operation', None)
    if receiver is not runtime:
        return None, 'receiver'
    impl = runtime.implementation
    if type(impl) is not TorchQuantileExtractor:
        return None, 'implementation'
    required = {key: value for key, value in _PARAMS.items() if key != 'task_type'}
    if not _same_params({key: getattr(impl, key, None) for key in required}, required):
        return None, 'state'
    if not _same_params(_BATCH_LIMITS, dict(max_rows=128, max_elements=262144)):
        return None, 'budget'
    values = shared_matrix(x)
    if values is None:
        return None, 'tensor'
    # FEDOT supplies a private clone. Match bytes, including the sign of zero.
    if (type(parent) is not torch.Tensor or parent.is_nested or parent.layout != torch.strided
            or parent.device != x.device or parent.dtype != x.dtype or parent.shape != x.shape
            or not parent.is_contiguous() or parent.is_neg() or parent.is_conj()
            or parent.requires_grad or any(n is not None for n in parent.names)
            or not torch.equal(parent.view(torch.int32), x.view(torch.int32))):
        return None, 'parent_input'
    native = kernels.backend()
    if native is None:
        return None, 'backend'
    if not _safe_prefix(values) or not impl._can_batch_numpy(values):
        return None, 'features'
    plan = statistical_window_plan(values.shape[1], impl.window_size, impl.stride, impl.use_sliding_window)
    if plan.width != kernels.WIDTH or plan.starts != tuple(range(kernels.COUNT)):
        return None, 'windows'
    return _Request(impl, values, native), None


@contextmanager
def quantile_invocation(runtime, x):
    counts = active_counts()
    edge = _edge.get()
    request = None
    if counts is not None:
        counts.quantile_calls += 1
        if edge is None or edge[1] is None:
            reason = 'parent'
        else:
            # Consume the edge before inspecting the argument. Re-entry and
            # retries must produce a new parent result to become eligible.
            _edge.set((edge[0], None))
            counts.cascade_calls += 1
            request, reason = _admit(runtime, x, *edge)
        if reason is not None:
            counts.declined[reason] += 1
    token = _request.set(request)
    try:
        yield
        if request is not None:
            if request.completed:
                counts.fast_cascades += 1
            else:
                counts.declined['late'] += 1
    finally:
        _request.reset(token)


def checked_request(extractor, values):
    request = _request.get()
    if request is None or request.owner is not extractor or request.completed:
        return None
    expected = request.view
    if (values.shape == expected.shape and values.dtype == expected.dtype
            and values.strides == expected.strides and values.ctypes.data == expected.ctypes.data):
        return request
    return None
