"""Explicit, synchronous CPU execution for the audited torch quantile extractor."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import torch


@dataclass
class QuantileCounts:
    window_requests: int = 0
    fast_windows: int = 0
    quantile_calls: int = 0
    cascade_calls: int = 0
    fast_cascades: int = 0
    declined: Counter = field(default_factory=Counter)


_active = ContextVar('industrial_quantile_cpu', default=None)
_STARTS = tuple(range(1815))


@contextmanager
def quantile_cpu():
    """Enable eligible reductions for this synchronous scope. No changes to model parameters."""
    counts = QuantileCounts()
    token = _active.set(counts)
    try:
        yield counts
    finally:
        _active.reset(token)


def active_counts():
    return _active.get()


def supported_cpu():
    return (torch.__version__ == '2.6.0+cpu' and torch.get_num_threads() == 1
            and torch.get_num_interop_threads() == 1 and torch.get_default_dtype() == torch.float32
            and torch.get_default_device().type == 'cpu'
            and torch.backends.cpu.get_cpu_capability() == 'AVX2'
            and not torch.is_autocast_enabled('cpu'))


def _window_block(samples, ranks):
    # The reference uses independent reductions. Expanding the std reduction
    # across rows changes the last bit for some near-identical windows.
    rows = samples.split(1)
    ordered = samples.sort(dim=1).values
    result = samples.new_empty((len(samples), 9))
    result[:, 0] = torch.cat([row.mean(-1) for row in rows])
    result[:, 1] = (ordered[:, 100] + ordered[:, 101]) / 2
    result[:, 2] = torch.cat([row.std(-1, unbiased=False) for row in rows])
    result[:, 3] = samples.max(-1).values
    result[:, 4] = samples.min(-1).values
    # Use strided output columns. Packed lerp may round differently.
    for index, (left, right, weight) in enumerate(ranks, start=5):
        column = result[:, index]
        column.copy_(ordered[:, left])
        column.lerp_(ordered[:, right], weight.expand_as(column))
    return result


def try_windows(values, plan, max_elements, counts):
    """The caller checked dtype, CPU, gradient state and signed zeros."""
    if (type(values) is not torch.Tensor or values.shape != (1, 2016)
            or plan.width != 202 or plan.starts != _STARTS or max_elements != 262144
            or not values.is_contiguous() or values.is_neg() or values.is_inference()
            or not supported_cpu() or not torch.isfinite(values).all()
            or torch.autograd.forward_ad.unpack_dual(values).tangent is not None):
        return None
    positions = values.new_tensor([.05, .25, .75, .95]) * (plan.width - 1)
    ranks = [(int(p), int(p.ceil()), p - p.floor()) for p in positions]
    windows = values[0].unfold(0, plan.width, 1)
    result = torch.cat([_window_block(block, ranks) for block in windows.split(max_elements // plan.width)])
    counts.fast_windows += 1
    return result.reshape(1, -1)
