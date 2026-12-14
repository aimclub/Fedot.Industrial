"""Causal delay coordinates for structured covariance features."""

from math import ceil, log2

import torch

from .torch_spd import BaseTorchSPDBuilder, DenseSPDBatch, TorchCovariances, _as_real_signal_tensor


def _validate_lags(lags):
    if (not isinstance(lags, (tuple, list)) or not lags or lags[0] != 0
            or any(type(lag) is not int or lag < 0 for lag in lags)
            or tuple(sorted(set(lags))) != tuple(lags)):
        raise ValueError('Lags must be increasing integers beginning at zero')
    return tuple(lags)


def delay_coordinates(features, lags):
    """Return lag-major channels over aligned rows t=max(lags), ..., T-1."""
    lags = _validate_lags(lags)
    x = _as_real_signal_tensor(features)
    points = x.shape[-1] - lags[-1]
    if not all(x.shape) or points < 2:
        raise ValueError('The lag grid must leave at least two aligned samples')
    if not bool(torch.isfinite(x).all()):
        raise ValueError('Time series must be finite')
    if len(lags) == 1:
        return x
    return torch.cat(tuple(x[..., lags[-1] - lag:lags[-1] - lag + points] for lag in lags), dim=1)


class TorchDelayCovariances(BaseTorchSPDBuilder):
    def __init__(self, lags=(0, 1), estimator='cov'):
        self.lags = _validate_lags(lags)
        if estimator not in ('cov', 'scm', 'lwf', 'oas'):
            raise ValueError('Expected a native, finite covariance estimator for delay coordinates')
        self.estimator = TorchCovariances(estimator)

    def fit(self, X, y=None):
        delay_coordinates(X, self.lags)
        return self

    def transform_spd(self, X) -> DenseSPDBatch:
        coordinates = delay_coordinates(X, self.lags)
        # A rounded mean of identical samples can leave spurious variance.
        constant = (coordinates == coordinates[..., :1]).all(dim=-1, keepdim=True)
        matrices = self.estimator.transform(coordinates.masked_fill(constant, 0.))
        if not bool(torch.isfinite(matrices).all()):
            raise ValueError('Delay covariance must be finite before regularization')
        size = matrices.shape[-1]
        info = torch.finfo(matrices.dtype)
        scale = matrices.abs().amax(dim=(-2, -1))
        floor = (scale * (size * info.eps)).clamp_min(info.tiny * info.eps)
        # A zero covariance needs an absolute floor. A power of four whitens it exactly.
        zero_floor = 4. ** ceil(log2(info.eps) / 2)
        floor = torch.where(scale == 0, zero_floor, floor)
        spectrum_input = matrices if matrices.dtype in (torch.float32, torch.float64) else matrices.float()
        smallest = torch.linalg.eigvalsh(spectrum_input)[:, 0]
        ridge = (floor - smallest).clamp_min(0).to(matrices.dtype)
        identity = torch.eye(size, dtype=matrices.dtype, device=matrices.device)
        regularized = matrices + ridge[:, None, None] * identity
        if not bool(torch.isfinite(regularized).all()):
            raise ValueError('Delay covariance regularization produced non-finite matrices')
        return DenseSPDBatch(regularized)
