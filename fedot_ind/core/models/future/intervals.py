"""Visibility-aware native intervals and context grid for FUTURE."""

from typing import NamedTuple

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

INTERVAL_COUNT = 16
GRID_LENGTH = 256
PATCH_SIZE = GRID_LENGTH // INTERVAL_COUNT
_SCALE_EPS = 1e-6


class IntervalInputs(NamedTuple):
    """Native indices use -1 for padding. Statistics refer to the first pass."""

    indices: torch.Tensor
    normalized: torch.Tensor
    center: torch.Tensor
    scale: torch.Tensor
    divisor: torch.Tensor
    signal: torch.Tensor
    visible: torch.Tensor
    grid: torch.Tensor
    valid: torch.Tensor


def _normalize(values: torch.Tensor, visible: torch.Tensor):
    observed = values.masked_fill(~visible, 0)
    count = visible.sum(-1, keepdim=True).clamp_min(1)
    center = observed.sum(-1, keepdim=True) / count
    # Summing repeated values can shift the mean enough to create a false scale.
    # amin shares the gradient across ties. Empty rows keep their zero center.
    low = values.masked_fill(~visible, torch.inf).amin(-1, keepdim=True)
    high = values.masked_fill(~visible, -torch.inf).amax(-1, keepdim=True)
    center = torch.where(low == high, low, center)
    centered = (observed - center).masked_fill(~visible, 0)
    variance = centered.square().sum(-1, keepdim=True) / count
    # Even a discarded sqrt(0) can produce NaN gradients during backward.
    tiny = torch.finfo(values.dtype).tiny
    scale = variance.clamp_min(tiny).sqrt()
    small = (variance < tiny).squeeze(-1)
    if small.any():
        deviations = centered[small]
        peak = deviations.abs().amax(-1, keepdim=True).clamp_min(tiny)
        # Divide before sqrt so symmetric deviations recover their exact scale.
        mean_square = (deviations / peak).square().sum(-1, keepdim=True) / count[small]
        rms = mean_square.clamp_min(tiny).sqrt().masked_fill(mean_square == 0, 0)
        scale = scale.masked_scatter(small[:, None], rms * peak)
    normalized = centered / torch.where(scale > _SCALE_EPS, scale, 1.0)

    # Squaring finite float32 observations can overflow. Retry only affected rows.
    unstable = (~torch.isfinite(center) | ~torch.isfinite(scale)).squeeze(-1)
    if unstable.any():
        if values.dtype == torch.float64:
            raise ValueError("Visible observations must have finite mean and scale")
        z, mu, std = _normalize(observed[unstable].cpu().double(), visible[unstable].cpu())
        normalized[unstable] = z.to(normalized)
        # The midpoint of adjacent float32 values may be unrepresentable in float32.
        if values.is_mps:  # MPS cannot store float64 statistics.
            center, scale, unstable = center.cpu(), scale.cpu(), unstable.cpu()
        center, scale = center.double(), scale.double()
        center[unstable] = mu.to(center)
        scale[unstable] = std.to(scale)
    return normalized, center, scale


def _uniform_indices(values: torch.Tensor) -> torch.Tensor:
    """Assign native sample midpoints to equal intervals, padding each row on the right."""
    length = values.shape[1]
    positions = torch.arange(length)
    slots = (2 * positions + 1) * INTERVAL_COUNT // (2 * length)
    return pad_sequence(
        [positions[slots == i] for i in range(INTERVAL_COUNT)], batch_first=True, padding_value=-1
    ).to(values.device)


def _grid_endpoints(length: int):
    points = (torch.arange(GRID_LENGTH, dtype=torch.float64) + 0.5) * length / GRID_LENGTH - 0.5
    points = points.clamp(0, length - 1)
    return points.floor().long(), points.ceil().long()


def _context_grid(normalized: torch.Tensor, visible: torch.Tensor):
    """Resample the context on the fixed grid shared by features and edge masks."""
    grid = F.interpolate(normalized[:, None], size=GRID_LENGTH, mode="linear", align_corners=False)[:, 0]

    # Both endpoints of (j + 0.5) * length / GRID_LENGTH - 0.5 must be visible.
    left, right = _grid_endpoints(normalized.shape[1])
    valid = visible[:, left.to(visible.device)] & visible[:, right.to(visible.device)]
    return grid.masked_fill(~valid, 0), valid


def validate_interval_inputs(values: torch.Tensor, visible: torch.Tensor) -> None:
    """Check the tensor contract before selecting rows or computing features."""
    if values.ndim != 2 or not values.numel() or values.shape != visible.shape:
        raise ValueError("Expected matching non-empty [batch, length] tensors")
    if values.dtype not in (torch.float32, torch.float64) or visible.dtype != torch.bool:
        raise TypeError("Expected float32 or float64 values and a boolean mask")
    if values.device != visible.device:
        raise ValueError("Values and mask must be on the same device")


def prepare_intervals(values: torch.Tensor, visible: torch.Tensor) -> IntervalInputs:
    """Prepare a batch of available prefixes [batch, length]. True means observed."""
    validate_interval_inputs(values, visible)
    indices = _uniform_indices(values)
    normalized, center, scale = _normalize(values, visible)
    divisor = torch.where(scale > _SCALE_EPS, scale, 1.0)
    grid, valid = _context_grid(normalized, visible)

    # The native tokenizer consumes a second normalization, unlike the context grid.
    signal, _, _ = _normalize(normalized, visible)
    return IntervalInputs(indices, normalized, center, scale, divisor, signal, visible, grid, valid)
