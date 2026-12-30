"""Interval-aligned context features for FUTURE."""

import torch
from torch.nn import functional as F

from fedot_ind.core.multimodal.data_bundle import MultimodalDataBundle
from fedot_ind.core.multimodal.enums import MultimodalModality as Modality
from fedot_ind.core.multimodal.rules import ModalitySpec

from .intervals import INTERVAL_COUNT, PATCH_SIZE, IntervalInputs
from .local_tokens import LocalTokenizer

_WINDOW = 3 * PATCH_SIZE
_MTF_BINS = 8
_MTF_TENSOR_BYTES = 256 * 1024**2  # CPU working limit per dense temporary, not total process memory.


def _sqrt(x):
    # Use a zero subgradient for constant patches and GAF extrema.
    zero = x == 0
    return x.masked_fill(zero, 1).sqrt().masked_fill(zero, 0)


def _stats(grid, valid):
    patches = grid.unflatten(-1, (INTERVAL_COUNT, PATCH_SIZE))
    active = valid.reshape_as(patches)
    count = active.sum(-1).clamp_min(1)
    mean = patches.sum(-1) / count
    centered = (patches - mean[..., None]).masked_fill(~active, 0)
    scale = _sqrt(centered.square().sum(-1) / count)
    quartiles = torch.nanquantile(
        patches.masked_fill(~active, torch.nan), grid.new_tensor([0.25, 0.5, 0.75]), dim=-1
    ).nan_to_num()
    pairs = active[..., 1:] & active[..., :-1]
    diff = patches.diff().masked_fill(~pairs, 0)
    n_pairs = pairs.sum(-1).clamp_min(1)
    return torch.stack((
        mean.asinh(), scale.log1p(), *quartiles.asinh().unbind(0),
        (diff.sum(-1) / n_pairs).asinh(), (diff.abs().sum(-1) / n_pairs).log1p(),
        active.to(grid.dtype).mean(-1),
    ), dim=-1)


def _windows(x):
    return F.pad(x, (PATCH_SIZE, PATCH_SIZE)).unfold(-1, _WINDOW, PATCH_SIZE)


def _mtf_chunk(values, observed, states):
    indices = ((values + 1) * (states / 2)).long().clamp(0, states - 1)
    membership = F.one_hot(indices, states).to(values.dtype) * observed[..., None]
    transitions = membership[..., :-1, :].transpose(-1, -2) @ membership[..., 1:, :]
    transitions = transitions / transitions.sum(-1, keepdim=True).clamp_min(1)
    counts = observed.unflatten(-1, (_MTF_BINS, -1)).sum(-1).clamp_min(1)
    pooled = membership.unflatten(-2, (_MTF_BINS, -1)).sum(-2) / counts[..., None]
    return (pooled @ transitions @ pooled.transpose(-1, -2)).flatten(2)


def _mtf_batch_rows(states, dtype):
    # one_hot first materializes int64 membership. Transitions are dense in both state axes.
    per_row = INTERVAL_COUNT * max(_WINDOW * states * torch.int64.itemsize, states**2 * dtype.itemsize)
    rows = _MTF_TENSOR_BYTES // per_row
    if not rows:
        raise ValueError(f"MTF needs {per_row} bytes for a single row, limit is {_MTF_TENSOR_BYTES}")
    return rows


def _mtf(values, observed, states):
    rows = _mtf_batch_rows(states, values.dtype)
    if len(values) <= rows:
        return _mtf_chunk(values, observed, states)
    return torch.cat([_mtf_chunk(x, mask, states)
                      for x, mask in zip(values.split(rows), observed.split(rows), strict=True)])


def _gaf(cosine, observed, bins):
    sine = _sqrt((1 - cosine.square()).clamp_min(0)) * observed
    counts = observed.unflatten(-1, (bins, -1)).sum(-1).clamp_min(1)
    c, s = (v.unflatten(-1, (bins, -1)).sum(-1) / counts for v in (cosine, sine))
    return (c.unsqueeze(-1) * c.unsqueeze(-2) - s.unsqueeze(-1) * s.unsqueeze(-2)).flatten(2)


def _validate_context(mtf_states, gaf_bins):
    if mtf_states is not None and (type(mtf_states) is not int or mtf_states < 2):
        raise ValueError("mtf_states must be an integer >= 2")
    if gaf_bins is not None and (type(gaf_bins) is not int or gaf_bins < 1 or _WINDOW % gaf_bins):
        raise ValueError(f"gaf_bins must be a positive integer divisor of {_WINDOW}")


def prepare_local_bundle(
    inputs: IntervalInputs,
    tokenizer: LocalTokenizer,
    *,
    max_lags: int | None = None,
    mtf_states: int | None = None,
    gaf_bins: int | None = None,
) -> MultimodalDataBundle:
    """Build tokens and context from the same visible view. None disables the respective map."""
    _validate_context(mtf_states, gaf_bins)

    grid, valid = inputs.grid, inputs.valid
    streams = {Modality.raw: tokenizer(inputs, max_lags=max_lags), Modality.stats: _stats(grid, valid)}
    if mtf_states is not None or gaf_bins is not None:
        windows, observed = _windows(grid), _windows(valid)
        mean = windows.sum(-1, keepdim=True) / observed.sum(-1, keepdim=True).clamp_min(1)
        centered = (windows - mean).masked_fill(~observed, 0)
        values = centered / centered.abs().amax(-1, keepdim=True).clamp_min(1e-6)
        coverage = observed.to(grid.dtype).mean(-1, keepdim=True)
        if mtf_states is not None:
            streams[Modality.mtf] = torch.cat((_mtf(values, observed, mtf_states), coverage), dim=-1)
        if gaf_bins is not None:
            streams[Modality.gaf] = torch.cat((_gaf(values, observed, gaf_bins), coverage), dim=-1)

    specs = {key: ModalitySpec((3,), (INTERVAL_COUNT, x.shape[-1])) for key, x in streams.items()}
    return MultimodalDataBundle(streams, specs=specs)
