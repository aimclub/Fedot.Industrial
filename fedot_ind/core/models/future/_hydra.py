"""Fixed Hydra filters and interval-wise responses on the native time grid."""

import numpy as np
import torch
from torch.nn import functional as F

from .intervals import GRID_LENGTH, INTERVAL_COUNT

SCALES = (1, 2, 4, 8, 16)
KERNELS = 8
GROUPS = 16  # Half of 32 groups on levels, half on first differences.
FILTERS = GROUPS * KERNELS
COUNT_WIDTH = len(SCALES) * 2 * 2 * FILTERS
EVENT_GROUPS = len(SCALES) * 2 * 3


def make_filters(seed: int) -> torch.Tensor:
    """Only fitting needs aeon. Its bank depends on grid length and seed alone."""
    # The first import can change the OpenMP thread count before fit even runs.
    threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=[]):
            from aeon.transformations.collection.convolution_based import HydraTransformer

            # An integer random_state makes aeon reseed accelerators as well.
            transformer = HydraTransformer(n_kernels=KERNELS, n_groups=2 * GROUPS, n_jobs=1, random_state=None)
            torch.default_generator.manual_seed(int(seed))
            transformer.fit(np.zeros((1, 1, GRID_LENGTH), dtype=np.float32))
    finally:
        torch.set_num_threads(threads)
    return transformer._hydra.W


def _aggregate(values, bins, reduce="sum"):
    index = bins.expand_as(values)
    out = values.new_zeros((*values.shape[:-1], INTERVAL_COUNT))
    if reduce == "sum":
        return out.scatter_add_(-1, index, values)
    return out.scatter_reduce_(-1, index, values, reduce=reduce)


def _events(response, supported, bins, dilation):
    # Outside the series, convolution padding is known. Inside, all nine taps must be visible.
    pad = 4 * dilation
    padded = F.pad(supported[:, None].float(), (pad, pad), value=1.)
    observed = F.conv1d(padded, response.new_ones((1, 1, 9)), dilation=dilation).eq(9)
    response = response.flatten(1, 2)
    active = (response > 0) & observed
    count = _aggregate(active.float(), bins)
    frequency = count / _aggregate(observed.float(), bins).clamp_min(1)
    strength = _aggregate(response.masked_fill(~active, 0), bins) / count.clamp_min(1)

    # Restart a positive run at each interval boundary and after every inactive sample.
    positions = torch.arange(1, len(bins) + 1)
    boundary = F.pad(bins[1:] != bins[:-1], (1, 0), value=True)
    starts = torch.where(boundary, positions - 1, 0)
    previous = torch.maximum(starts, torch.where(active, 0, positions)).cummax(-1).values
    longest = _aggregate(((positions - previous) * active).float(), bins, "amax")
    duration = longest / _aggregate(torch.ones_like(observed, dtype=torch.float32), bins).clamp_min(1)
    return [v.transpose(1, 2) for v in (frequency, strength, duration)]


def responses(signal, visible, slots, filters, *, unit_step=False, include_events=False):
    """Accumulate weighted maxima and minimum counts for each interval and kernel."""
    length = signal.shape[1]
    axes = ((signal, visible), (signal.diff(), visible[:, 1:] & visible[:, :-1]))
    counts, events = [], []
    for level, scale in enumerate(SCALES):
        dilation = 1 if level == 0 and unit_step else max(1, round(scale * length / GRID_LENGTH))
        for axis, (values, supported) in enumerate(axes):
            response = F.conv1d(values[:, None], filters[level, axis], padding=4 * dilation, dilation=dilation)
            response = response.unflatten(1, (GROUPS, KERNELS))
            # A difference belongs to the interval of its right endpoint.
            bins = slots[axis:]
            maximum, winners = response.max(2)
            for indices, weights in ((winners, maximum), (response.argmin(2), torch.ones_like(maximum))):
                flat = indices + KERNELS * bins
                accum = weights.new_zeros((len(signal), GROUPS, INTERVAL_COUNT * KERNELS))
                accum.scatter_add_(-1, flat, weights.masked_fill(~supported[:, None], 0))
                counts.append(accum.unflatten(-1, (INTERVAL_COUNT, KERNELS)).transpose(1, 2).flatten(2))
            if include_events:
                events.extend(_events(response, supported, bins, dilation))
    result = torch.cat(counts, -1).clamp_min(0).sqrt()
    return torch.cat([result, *events], -1) if events else result
