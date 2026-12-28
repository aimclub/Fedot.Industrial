"""Direct multi-step forecasting from frozen FUTURE tokens and observed prefixes."""

from dataclasses import dataclass
from itertools import product
from math import isfinite
from numbers import Integral, Real

import numpy as np
import torch
from sklearn.linear_model import Ridge, RidgeCV

from .enums import IntervalForecastHead as Head, IntervalForecastProtocol as Protocol, IntervalReadout as Readout
from .interval_readout import IntervalFeatures
from .intervals import _SCALE_EPS, _normalize, validate_interval_inputs


@dataclass(frozen=True)
class ForecastConfig:
    """Scale the v2 ridge penalty and configure robust reweighting."""

    regularization: float = 1.0
    huber_cutoff: float = 1.345
    huber_iterations: int = 6

    def __post_init__(self):
        for name in ("regularization", "huber_cutoff"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, float(value))
        n = self.huber_iterations
        if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
            raise ValueError("huber_iterations must be a positive integer")
        object.__setattr__(self, "huber_iterations", int(n))


def _ridge(x, y, protocol, config):
    if protocol is Protocol.history:
        alpha = 0.01 * len(x) * config.regularization
        return Ridge(alpha=alpha, solver="cholesky").fit(x, y)
    alphas = np.logspace(-6, 6, 13) * config.regularization
    if len(x) == 1:
        # Leave-one-out is undefined. The intercept alone reproduces the single target.
        return Ridge(alpha=alphas[0]).fit(x.astype(np.float64), y)
    return RidgeCV(alphas=alphas).fit(x, y)


def _huber_ridge(x, y, protocol, config):
    ridge = _ridge(x, y, protocol, config)
    alpha = ridge.alpha_ if isinstance(ridge, RidgeCV) else ridge.alpha
    model = Ridge(alpha=alpha)

    def errors(estimator):
        return np.sqrt(np.square(estimator.predict(x) - y).mean(axis=1))

    # Keep the initial cutoff fixed and use one weight per row across the full horizon.
    size = errors(ridge)
    cutoff = max(1e-6, config.huber_cutoff * float(np.median(size)))
    for _ in range(config.huber_iterations):
        weights = np.minimum(1.0, cutoff / np.maximum(size, 1e-12))
        model.fit(x, y, sample_weight=weights)
        size = errors(model)
    return model


_HEADS = {Head.huber_ridge: _huber_ridge, Head.ridge: _ridge}
FORECAST_PAIRS = tuple(product((Readout.combined, Readout.ordered), _HEADS))
_DEFAULTS = {
    Protocol.joint: (Readout.combined, Head.huber_ridge),
    Protocol.history: (Readout.ordered, Head.ridge),
}


def _forecast_pair(protocol, readout, head):
    default_readout, default_head = _DEFAULTS[protocol]
    readout = default_readout if readout is None else Readout(readout)
    head = default_head if head is None else Head(head)
    if (readout, head) not in FORECAST_PAIRS:
        raise ValueError(f"Incompatible forecast readout and head: {readout.value}/{head.value}")
    return readout, head


def _design(x, readout, protocol):
    # A7 already scales the two blocks of combined separately.
    if protocol is Protocol.history and readout is Readout.ordered:
        return x / np.sqrt(x.shape[1])
    return x


def _eligible_rows(prefix, visible, protocol):
    observed = visible.any(1)
    if not observed.all() or not torch.isfinite(prefix[visible]).all():
        raise ValueError("Each prefix must have finite observations")
    if protocol is Protocol.joint:
        # v2 tests eligibility with torch.std, separately from the safe normalization divisor.
        if not visible.all():
            raise ValueError("The joint protocol requires complete prefixes")
        return prefix.std(1, correction=0) >= _SCALE_EPS
    return observed


def _validate_suffix(suffix, valid):
    if not isinstance(suffix, torch.Tensor) or suffix.dtype not in (torch.float32, torch.float64):
        raise TypeError("Expected floating-point TRAIN suffixes")
    if suffix.ndim != 2 or len(suffix) != len(valid) or not suffix.shape[1]:
        raise ValueError("Expected TRAIN suffixes of shape [rows, horizon] with positive horizon")
    if not valid.any():
        raise ValueError("No eligible TRAIN prefixes")
    if not torch.isfinite(suffix[valid.to(suffix.device)]).all():
        raise ValueError("Non-finite eligible TRAIN targets")


def _prefix_stats(tokens, prefix, visible, protocol):
    if not isinstance(prefix, torch.Tensor) or not isinstance(tokens, torch.Tensor):
        raise TypeError("Expected token and prefix tensors")
    if visible is None:
        visible = torch.ones_like(prefix, dtype=torch.bool)
    if not isinstance(visible, torch.Tensor):
        raise TypeError("Expected a visibility tensor")
    validate_interval_inputs(prefix, visible)
    if tokens.ndim != 3 or len(prefix) != len(tokens):
        raise ValueError("Expected one observed prefix per token row")
    valid = _eligible_rows(prefix, visible, protocol)
    normalized, center, scale = _normalize(prefix, visible)
    return normalized, center, scale, valid


@dataclass(frozen=True)
class IntervalForecaster:
    """Fitted readout and multi-output regressor. No encoder or TRAIN windows are retained."""

    protocol: Protocol
    features: IntervalFeatures
    model: Ridge | RidgeCV

    @torch.no_grad()
    def predict(self, tokens: torch.Tensor, prefix: torch.Tensor, *, visible: torch.Tensor | None = None) -> np.ndarray:
        """Return prefix-normalized forecasts for joint and original units for history."""
        normalized, center, scale, valid = _prefix_stats(tokens, prefix, visible, self.protocol)
        x = _design(self.features.transform(tokens), self.features.method, self.protocol)
        prediction = self.model.predict(x)
        if self.protocol is Protocol.joint:
            result = np.where(valid[:, None].cpu().numpy(), prediction, normalized[:, -1:].cpu().numpy())
        else:
            # A flat window has zero amplitude even though its safe training divisor is one.
            amplitude = scale.masked_fill(scale <= _SCALE_EPS, 0)
            result = (prediction * amplitude.cpu().numpy() + center.cpu().numpy()).astype(np.float64, copy=False)
        if not np.isfinite(result).all():
            raise FloatingPointError("Non-finite forecast")
        return result


@torch.no_grad()
def fit_interval_forecaster(
    tokens: torch.Tensor,
    prefix: torch.Tensor,
    suffix: torch.Tensor,
    *,
    visible: torch.Tensor | None = None,
    protocol: Protocol | str = Protocol.joint,
    readout: Readout | str | None = None,
    head: Head | str | None = None,
    config: ForecastConfig | None = None,
) -> IntervalForecaster:
    """Fit on TRAIN tokens and raw suffixes. Use only prefixes to derive normalization statistics."""
    protocol = Protocol(protocol)
    readout, head = _forecast_pair(protocol, readout, head)
    if config is None:
        config = ForecastConfig()
    if not isinstance(config, ForecastConfig):
        raise TypeError("Expected a ForecastConfig")

    _, center, scale, valid = _prefix_stats(tokens, prefix, visible, protocol)
    _validate_suffix(suffix, valid)
    divisor = torch.where(scale > _SCALE_EPS, scale, 1.0)
    target = (suffix.to(center.device)[valid] - center[valid]) / divisor[valid]
    if not torch.isfinite(target).all():
        raise ValueError("Non-finite eligible TRAIN targets")

    # All TRAIN prefixes contribute to scaling, only eligible rows contribute to regression.
    features, x = IntervalFeatures.fit_transform(tokens, readout)
    x = _design(x, readout, protocol)
    model = _HEADS[head](x[valid.cpu().numpy()], target.cpu().numpy(), protocol, config)
    return IntervalForecaster(protocol, features, model)


def restore_forecast_rows(prediction: np.ndarray, usable: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Reinsert usable history forecasts in the original order of the seasonal fallback."""
    prediction, usable, fallback = map(np.asarray, (prediction, usable, fallback))
    if fallback.ndim != 2 or not fallback.shape[1] or usable.shape != (len(fallback),) or usable.dtype != np.bool_:
        raise ValueError("Expected fallback [rows, horizon] and one boolean flag per row")
    if prediction.shape != (int(usable.sum()), fallback.shape[1]):
        raise ValueError("Prediction rows or horizon do not match the fallback")
    result = fallback.astype(np.float64, copy=True)
    result[usable] = prediction
    if not np.isfinite(result).all():
        raise ValueError("Non-finite restored forecast")
    return result
