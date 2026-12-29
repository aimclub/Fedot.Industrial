"""Native masks shared by FUTURE interval reconstruction objectives."""

from collections import Counter

import numpy as np
import torch

from .enums import IntervalMasking
from .interval_ssl_config import IntervalSSLConfig
from .intervals import INTERVAL_COUNT, PATCH_SIZE, _grid_endpoints

# v2 uses independent NumPy and PyTorch generators with the same training offset.
SSL_SEED_OFFSET = 503
_CHECKPOINT_SEED_OFFSET = 504
_EDGE_PATTERNS = 64
_MAX_EDGE_POINTS = 6  # Per PATCH_SIZE grid points, scaled to each native span.
_MAX_CONTROL_INTERVALS = 4


def _edge_pattern(spans, left, right, length, goal, min_visible_run, rng):
    hidden = np.zeros(length, dtype=bool)
    from_left = bool(rng.integers(2))
    touched = []
    for slot in rng.permutation(INTERVAL_COUNT):
        span = spans[slot]
        count = min(max(1, len(span) * _MAX_EDGE_POINTS // PATCH_SIZE), goal - int(hidden.sum()))
        for size in range(count, 0, -1):
            proposal = hidden.copy()
            proposal[span[:size] if from_left else span[-size:]] = True
            # Interpolation can also invalidate a previously masked neighbour.
            visible = (~(proposal[left] | proposal[right])).reshape(INTERVAL_COUNT, PATCH_SIZE)
            runs = np.lib.stride_tricks.sliding_window_view(visible[touched + [slot]], min_visible_run, axis=-1)
            if runs.all(-1).any(-1).all():
                hidden = proposal
                touched.append(slot)
                break
    if not hidden.any():
        hidden[rng.choice(length, size=max(1, goal), replace=False)] = True
    return hidden


def _edge_patterns(spans, length, config, seed):
    left, right = (x.numpy() for x in _grid_endpoints(length))
    rng = np.random.default_rng(seed)
    goal = min(length - 1, round(length * config.mask_fraction))
    return np.stack([
        _edge_pattern(spans, left, right, length, goal, config.min_visible_run, rng)
        for _ in range(_EDGE_PATTERNS)
    ])


def _edge_masks(spans, length, config, seed):
    patterns = _edge_patterns(spans, length, config, seed)
    # v2 also sampled a whole-interval control after each draw. Preserve the RNG
    # sequence for later views using only the number of choices per volume.
    lengths = list(map(len, spans))
    counts = Counter(
        sum(lengths[i:i + n])
        for n in range(1, _MAX_CONTROL_INTERVALS + 1)
        for i in range(INTERVAL_COUNT - n + 1)
    )
    volumes = sorted(counts)

    def draw(visible, rng):
        if not visible.all() or length < 2:
            raise ValueError("Edge masking requires complete rows of length >= 2. Use observed for gaps")
        hidden = patterns[rng.integers(len(patterns), size=len(visible))]
        balance = 0
        for size in hidden.sum(axis=1):
            balance += int(size)
            volume = min(volumes, key=lambda v: abs(v - balance))
            rng.integers(counts[volume])
            balance -= volume
        # A volume mismatch matters only when comparing against that control.
        return torch.from_numpy(hidden)

    return draw


def _observed_masks(spans, _length, config, _seed):
    def draw(visible, rng):
        if (visible.sum(1) < 3).any():
            raise ValueError("Observed masking needs at least three observations per row")
        available = visible.numpy()
        hidden = np.zeros_like(available)
        for i, row in enumerate(available):
            remaining = min(row.sum() - 2, max(1, round(config.mask_fraction * row.sum())))
            for slot in rng.permutation(INTERVAL_COUNT):
                span = spans[slot]
                offsets = span[row[span]]
                take = min(remaining, len(offsets) // 2)
                if take:
                    hidden[i, offsets[:take] if rng.integers(2) else offsets[-take:]] = True
                    remaining -= take
                if not remaining:
                    break
            if remaining:
                candidates = np.flatnonzero(row & ~hidden[i])
                hidden[i, rng.choice(candidates, size=remaining, replace=False)] = True
        return torch.from_numpy(hidden)

    return draw


_MASKS = {IntervalMasking.edge: _edge_masks, IntervalMasking.observed: _observed_masks}


def make_masks(indices, fit_visible, checkpoint_visible, config: IntervalSSLConfig, seed):
    """Use one stream for all fit views and an independent checkpoint stream."""
    spans = [row[row >= 0].numpy() for row in indices]
    draw = _MASKS[config.masking](spans, fit_visible.shape[1], config, seed)
    rng = np.random.default_rng(seed + SSL_SEED_OFFSET)
    checkpoint_rng = np.random.default_rng(seed + _CHECKPOINT_SEED_OFFSET)
    return [draw(fit_visible, rng) for _ in range(config.num_views)], draw(checkpoint_visible, checkpoint_rng)
