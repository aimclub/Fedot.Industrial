"""Frozen local FUTURE tokens from a fold's visible observations."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.linalg import svd
from torch import nn
from torch.nn import functional as F

from ._hydra import COUNT_WIDTH, EVENT_GROUPS, FILTERS, SCALES, make_filters, responses
from .enums import IntervalTokenizerKind as Kind
from .intervals import INTERVAL_COUNT, IntervalInputs

_WIDTH = 128
_BATCH = 8


@dataclass(frozen=True)
class _TokenizerSpec:
    """Compose the existing Hydra and lag operations without changing the token layout."""

    hydra: bool = True
    rotated_svd: bool = False
    unit_step: bool = False
    events: bool = False
    lags: bool = False


_TOKENIZERS = {
    Kind.hydra: _TokenizerSpec(),
    Kind.filter_events: _TokenizerSpec(events=True),
    Kind.rotate: _TokenizerSpec(rotated_svd=True),
    Kind.unit: _TokenizerSpec(rotated_svd=True, unit_step=True),
    Kind.hydra_lags: _TokenizerSpec(lags=True),
    Kind.lags: _TokenizerSpec(hydra=False, lags=True),
}


def _positions(width: int) -> torch.Tensor:
    positions = torch.arange(INTERVAL_COUNT, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(torch.arange(0, width, 2, dtype=torch.float32) * (-np.log(10_000.0) / width))
    angles = positions * frequencies
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)


class InsufficientSVDRank(ValueError):
    """The fit subset cannot support this projection."""


def _rotated_svd(features: torch.Tensor) -> torch.Tensor:
    x = features.numpy()
    _, s, vt = svd(x, full_matrices=False)
    rank = int((s > s[0] * max(x.shape) * np.finfo(s.dtype).eps).sum())
    if rank < _WIDTH:
        raise InsufficientSVDRank(f"SVD-128 needs at least 128 independent directions, found {rank}")
    basis = vt[:_WIDTH].copy()
    basis *= np.sign(basis[np.arange(_WIDTH), np.abs(basis).argmax(1)])[:, None]
    q, r = np.linalg.qr(np.random.default_rng(20261217).normal(size=(_WIDTH, _WIDTH)))
    rotation = (q * np.sign(np.diag(r))).astype(np.float32)
    projection = basis.T.copy() @ rotation
    if not np.allclose(projection.T @ projection, np.eye(_WIDTH), atol=1e-4):
        raise ValueError("Rotated SVD directions are not orthonormal")
    return torch.from_numpy(projection)


def _random_projection(seed: int, events: bool) -> torch.Tensor:
    rng = torch.Generator().manual_seed(seed)
    counts = torch.randn(COUNT_WIDTH, _WIDTH, generator=rng) / _WIDTH ** 0.5
    if not events:
        return counts
    # Allocate the second 128 columns evenly across the 30 event groups.
    blocks = [counts]
    for i in range(EVENT_GROUPS):
        width = (i + 1) * _WIDTH // EVENT_GROUPS - i * _WIDTH // EVENT_GROUPS
        blocks.append(torch.randn(FILTERS, width, generator=rng) / width ** 0.5)
    return torch.block_diag(*blocks)


def local_lags(inputs: IntervalInputs, max_lags: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool only observed samples and keep a separate availability flag per lag."""
    indices = inputs.indices.clamp_min(0)
    available = (inputs.indices >= 0) & inputs.visible[:, indices]
    lags = inputs.normalized[:, indices].masked_fill(~available, 0)
    if max_lags is not None and lags.shape[-1] > max_lags:
        if max_lags < 1:
            raise ValueError("max_lags must be positive")
        coverage = F.adaptive_avg_pool1d(available.to(lags.dtype), max_lags)
        available = coverage > 0
        lags = F.adaptive_avg_pool1d(lags, max_lags) / coverage.masked_fill(~available, 1)
    return lags, available


class LocalTokenizer(nn.Module):
    """One v2 local representation. Fit once on the training subset, then reuse."""

    def __init__(self, kind: Kind | str = Kind.rotate):
        super().__init__()
        try:
            # Keep the public key and checkpoint metadata plain strings for weights_only loading.
            self.kind = Kind(kind).value
        except ValueError as exc:
            raise ValueError(f"Unknown local representation: {kind!r}") from exc
        self.is_fitted = not self._spec.hydra
        self.register_load_state_dict_pre_hook(self._check_kind)
        events = self._spec.events
        width = 2 * _WIDTH if events else _WIDTH
        self.register_buffer("positions", _positions(width))
        if self._spec.hydra:
            features = COUNT_WIDTH + (EVENT_GROUPS * FILTERS if events else 0)
            self.register_buffer("filters", torch.zeros(len(SCALES), 2, FILTERS, 1, 9))
            self.register_buffer("mean", torch.zeros(features))
            self.register_buffer("scale", torch.ones(features))
            self.register_buffer("projection", torch.zeros(features, width))

    @property
    def _spec(self) -> _TokenizerSpec:
        return _TOKENIZERS[Kind(self.kind)]

    def get_extra_state(self):
        return self.kind, self.is_fitted

    @staticmethod
    def _check_kind(module, state_dict, prefix, *_):
        # set_extra_state runs after PyTorch has already overwritten the filters.
        kind, _ = state_dict.get(prefix + "_extra_state", (None, None))
        if kind != module.kind:
            raise ValueError(f"Expected {module.kind} tokenizer, got {kind}")

    def set_extra_state(self, state):
        self.is_fitted = state[1]

    def _batches(self, inputs, filters, rows):
        if inputs.signal.dtype != torch.float32 or inputs.signal.device.type != "cpu":
            raise ValueError("Local Hydra requires CPU float32 inputs")
        if inputs.signal.shape[1] < 2:
            raise ValueError("First differences require at least two observations")
        lengths = (inputs.indices >= 0).sum(1)
        slots = torch.arange(INTERVAL_COUNT).repeat_interleave(lengths)
        for ix in rows.split(_BATCH):
            yield responses(
                inputs.signal[ix], inputs.visible[ix], slots, filters,
                unit_step=self._spec.unit_step, include_events=self._spec.events,
            )

    @torch.no_grad()
    def fit(self, inputs: IntervalInputs, seed: int = 42) -> "LocalTokenizer":
        """Pass only fit rows. Use at most 4096 intervals in seeded row order."""
        if not self._spec.hydra:
            return self
        filters = make_filters(seed)
        rows = np.random.default_rng(seed).permutation(len(inputs.signal))[:4096 // INTERVAL_COUNT]
        features = torch.cat(list(self._batches(inputs, filters, torch.from_numpy(rows)))).flatten(0, 1)
        mean = features.mean(0)
        zeros = (features == 0).float().mean(0).pow(4)
        # Preserve v2's different float32 addition order for event descriptors.
        if self._spec.events:
            scale = features.std(0).add(zeros).add(1e-8)
        else:
            scale = features.std(0).add(zeros.add(1e-8))
        if self._spec.rotated_svd:
            projection = _rotated_svd((features - mean) / scale)
        else:
            projection = _random_projection(seed, self._spec.events)
        self.filters, self.mean, self.scale, self.projection = filters, mean, scale, projection
        self.is_fitted = True
        return self

    @torch.no_grad()
    def project(self, inputs: IntervalInputs) -> torch.Tensor:
        if not self.is_fitted:
            raise RuntimeError("Fit the tokenizer before computing local tokens")
        if not self._spec.hydra:
            return self.positions.expand(len(inputs.signal), -1, -1)
        parts = []
        for counts in self._batches(inputs, self.filters, torch.arange(len(inputs.signal))):
            features = (counts.flatten(0, 1) - self.mean) / self.scale
            tokens = F.layer_norm(features @ self.projection, (self.positions.shape[1],))
            parts.append(tokens.reshape(len(counts), *self.positions.shape) + self.positions)
        return torch.cat(parts)

    def forward(self, inputs: IntervalInputs, max_lags: int | None = None) -> torch.Tensor:
        shape = self.project(inputs)
        lags, visible = local_lags(inputs, max_lags)
        if not self._spec.lags:
            lags = torch.zeros_like(lags)
        tokens = torch.cat((shape, lags, visible.to(shape.dtype)), dim=-1)
        return F.pad(tokens, (0, -tokens.shape[-1] % 4))
