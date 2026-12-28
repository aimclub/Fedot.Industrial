"""Fold-local training of FUTURE interval fusion on visible prefixes."""

from itertools import chain
from math import isfinite
from numbers import Integral
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from fedot_ind.core.multimodal.batching import select_bundle_indices
from fedot_ind.core.multimodal.data_bundle import MultimodalDataBundle
from fedot_ind.core.multimodal.enums import MultimodalModality

from ._interval_masks import SSL_SEED_OFFSET, make_masks
from .enums import IntervalFusionMethod, IntervalTokenizerKind, IntervalTrainingMode
from .interval_fusion import IntervalContextFusion
from .interval_ssl_config import IntervalSSLConfig
from .intervals import IntervalInputs, prepare_intervals, validate_interval_inputs
from .local_context import prepare_local_bundle
from .local_tokens import LocalTokenizer

_MIN_IMPROVEMENT = 1e-5
_MIN_FORECAST_LOSS = 1e-6


class IntervalFit(NamedTuple):
    """Best encoder and checkpoint loss for each epoch. Epoch zero means initial weights."""

    tokenizer: LocalTokenizer
    fusion: IntervalContextFusion
    best_epoch: int
    validation_losses: tuple[float, ...]


class HybridTarget(NamedTuple):
    """Raw TRAIN suffixes [rows, horizon] and eligible rows [rows] in prefix order."""

    suffix: torch.Tensor
    valid: torch.Tensor

    def validate(self, size: int, fit: torch.Tensor, checkpoint: torch.Tensor, *, device: torch.device) -> None:
        if not isinstance(self.suffix, torch.Tensor) or not isinstance(self.valid, torch.Tensor):
            raise TypeError("Hybrid requires suffix and eligibility tensors")
        if self.suffix.device != device or self.valid.device != device:
            raise ValueError("Hybrid targets must be on the same device as the prefixes")
        if self.suffix.ndim != 2 or len(self.suffix) != size or not self.suffix.shape[1]:
            raise ValueError("Expected a TRAIN suffix of shape [rows, horizon] with positive horizon")
        if self.suffix.dtype not in (torch.float32, torch.float64):
            raise TypeError("Expected floating-point TRAIN suffixes")
        if self.valid.shape != (size,) or self.valid.dtype != torch.bool:
            raise ValueError("Expected one boolean eligibility flag per prefix")
        for name, rows in (("fit", fit), ("checkpoint", checkpoint)):
            usable = rows[self.valid[rows]]
            if not len(usable):
                raise ValueError(f"Hybrid requires an eligible suffix in {name}")
            if not torch.isfinite(self.suffix[usable]).all():
                raise ValueError(f"Non-finite eligible suffix in {name}")


class _ForecastView(NamedTuple):
    inputs: MultimodalDataBundle
    target: torch.Tensor
    valid: torch.Tensor


@torch.no_grad()
def _forecast_view(inputs: IntervalInputs, target: HybridTarget, rows, tokenizer, options):
    # Keep the clean prefix independent of the reconstruction mask and future block.
    clean = prepare_local_bundle(inputs, tokenizer, **options)
    valid = target.valid[rows]
    suffix = target.suffix[rows[valid]]
    normalized = suffix.new_zeros((len(rows), suffix.shape[1]), dtype=clean.dtype)
    normalized[valid] = ((suffix - inputs.center[valid]) / inputs.divisor[valid]).to(clean.dtype)
    if not torch.isfinite(normalized).all():
        raise ValueError("Non-finite normalized TRAIN suffix")
    return _ForecastView(clean, normalized, valid)


class _MaskedView(NamedTuple):
    inputs: MultimodalDataBundle
    target: torch.Tensor
    hidden: torch.Tensor
    forecast: _ForecastView | None = None


@torch.no_grad()
def _masked_view(values, visible, hidden, tokenizer, options):
    inputs = prepare_intervals(values, visible & ~hidden)
    bundle = prepare_local_bundle(inputs, tokenizer, **options)
    # Targets use the first normalization, before native tokenization.
    indices = inputs.indices.clamp_min(0)
    target = ((values - inputs.center) / inputs.divisor)[:, indices]
    return _MaskedView(bundle, target, hidden[:, indices] & (inputs.indices >= 0))


class _Values(nn.Module):
    def __init__(self, example: _MaskedView):
        super().__init__()
        tokens = example.inputs.modalities[MultimodalModality.raw]
        self.decoder = nn.Linear(tokens.shape[-1], example.target.shape[-1]).to(tokens)

    def calibrate(self, fusion, view, batch_size):
        """A single reconstruction loss needs no relative weighting."""

    def forward(self, fusion, view, rows):
        tokens = fusion(select_bundle_indices(view.inputs, rows))
        keep = view.hidden[rows]
        target = view.target[rows].masked_fill(~keep, 0)
        errors = F.smooth_l1_loss(self.decoder(tokens), target, reduction="none")
        return errors.masked_fill(~keep, 0).sum() / keep.sum()


class _Hybrid(_Values):
    def __init__(self, example: _MaskedView):
        super().__init__(example)
        tokens = example.inputs.modalities[MultimodalModality.raw]
        self.forecaster = nn.Linear(tokens[0].numel(), example.forecast.target.shape[1]).to(tokens)

    def _components(self, fusion, view, rows):
        masked = super().forward(fusion, view, rows)
        forecast = view.forecast
        eligible = rows[forecast.valid[rows]]
        if not len(eligible):
            return masked, masked.new_zeros(())
        tokens = fusion(select_bundle_indices(forecast.inputs, eligible))
        prediction = self.forecaster(tokens.flatten(1))
        return masked, F.smooth_l1_loss(prediction, forecast.target[eligible])

    @torch.no_grad()
    def calibrate(self, fusion, view, batch_size):
        # v2 calibrates once, with training dropout, before shuffling the fit rows.
        first = view.forecast.valid.nonzero().flatten()[:batch_size]
        masked, future = self._components(fusion, view, first)
        self.weight = float(masked / future.clamp_min(_MIN_FORECAST_LOSS))
        if not isfinite(self.weight):
            raise FloatingPointError("Non-finite Hybrid loss weight")

    def forward(self, fusion, view, rows):
        masked, future = self._components(fusion, view, rows)
        return masked + self.weight * future


_OBJECTIVES = {
    IntervalTrainingMode.initial: None,
    IntervalTrainingMode.values: _Values,
    IntervalTrainingMode.hybrid: _Hybrid,
}


def _train(fusion, objective, views, validation, seed, config: IntervalSSLConfig):
    optimizer = torch.optim.AdamW(
        chain(fusion.parameters(), objective.parameters()), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    # Preserve v2 batch order regardless of decoder initialization and dropout draws.
    generator = torch.Generator().manual_seed(seed + SSL_SEED_OFFSET)
    objective.calibrate(fusion, views[0], config.batch_size)
    losses = []
    best = float("inf")
    validation_rows = torch.arange(validation.inputs.n_samples)
    for epoch in range(1, config.epochs + 1):
        fusion.train()
        objective.train()
        view = views[(epoch - 1) % len(views)]
        for rows in torch.randperm(view.inputs.n_samples, generator=generator).split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(fusion, view, rows)
            loss.backward()
            optimizer.step()

        fusion.eval()
        objective.eval()
        with torch.no_grad():
            loss = float(objective(fusion, validation, validation_rows))
        if not isfinite(loss):
            raise FloatingPointError("Non-finite SSL validation loss")
        losses.append(loss)
        if loss < best - _MIN_IMPROVEMENT:
            best, best_epoch = loss, epoch
            checkpoint = {k: v.clone() for k, v in fusion.state_dict().items()}

    fusion.load_state_dict(checkpoint)
    fusion.zero_grad(set_to_none=True)
    return best_epoch, tuple(losses)


def _rows(indices, size):
    rows = torch.as_tensor(indices, device="cpu")
    if rows.ndim != 1 or rows.dtype not in (torch.int32, torch.int64) or not rows.numel():
        raise ValueError("Expected a non-empty vector of integer row indices")
    if rows.min() < 0 or rows.max() >= size or rows.unique().numel() != rows.numel():
        raise ValueError("Expected unique row indices within the training set")
    return rows.long()


def _validate_split(fit, checkpoint, size, *, require_checkpoint):
    fit = _rows(fit, size)
    if not require_checkpoint:
        return fit, None
    if checkpoint is None:
        raise ValueError("SSL requires checkpoint rows")
    checkpoint = _rows(checkpoint, size)
    if torch.isin(fit, checkpoint).any():
        raise ValueError("Fit and checkpoint rows must be disjoint")
    return fit, checkpoint


def _validate_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= int(seed) < 2**64 - SSL_SEED_OFFSET:
        raise ValueError(f"Expected a nonnegative seed with seed + {SSL_SEED_OFFSET} in the uint64 range")
    return int(seed)


def _resolve_ssl_config(config, options, *, training):
    if config is None:
        # Legacy initial recipes can specify zero epochs. Only SSL consumes these settings.
        if not training and options.get("epochs") == 0:
            options.pop("epochs")
        return IntervalSSLConfig(**options)
    if options:
        raise TypeError("Pass either ssl_config or individual SSL options")
    if not isinstance(config, IntervalSSLConfig):
        raise TypeError("ssl_config must be an IntervalSSLConfig")
    return config


def fit_interval_fusion(
    values: torch.Tensor,
    visible: torch.Tensor,
    fit,
    checkpoint=None,
    *,
    tokenizer: IntervalTokenizerKind | str = IntervalTokenizerKind.rotate,
    family: IntervalFusionMethod | str = IntervalFusionMethod.bottleneck,
    fusion_options: dict | None = None,
    max_lags: int | None = None,
    mtf_states: int | None = None,
    gaf_bins: int | None = None,
    mode: IntervalTrainingMode | str = IntervalTrainingMode.values,
    hybrid_target: HybridTarget | None = None,
    ssl_config: IntervalSSLConfig | None = None,
    seed: int = 42,
    **ssl_options,
) -> IntervalFit:
    """Fit on explicit TRAIN row indices, preserving their order and the caller's CPU RNG.

    Pass only available prefixes. The caller owns group and time boundaries.
    The checkpoint set selects weights and never participates in tokenizer fitting.
    Only Hybrid accepts a separate raw TRAIN suffix. Never append it to values.
    Supply an IntervalSSLConfig or pass its fields directly as keyword arguments.
    """
    validate_interval_inputs(values, visible)
    if values.device.type != "cpu":
        raise ValueError("Interval fitting expects CPU tensors")
    seed = _validate_seed(seed)
    mode = IntervalTrainingMode(mode)
    objective = _OBJECTIVES[mode]
    fit, checkpoint = _validate_split(fit, checkpoint, len(values), require_checkpoint=objective is not None)
    ssl_config = _resolve_ssl_config(ssl_config, ssl_options, training=objective is not None)

    if mode is IntervalTrainingMode.hybrid:
        if not isinstance(hybrid_target, HybridTarget):
            raise TypeError("Hybrid requires a HybridTarget")
        hybrid_target.validate(len(values), fit, checkpoint, device=values.device)
    elif hybrid_target is not None:
        raise ValueError("Only Hybrid accepts a TRAIN suffix")

    values = values.detach()
    options = dict(max_lags=max_lags, mtf_states=mtf_states, gaf_bins=gaf_bins)
    train, seen = values[fit], visible[fit]
    inputs = prepare_intervals(train, seen)
    bank = LocalTokenizer(tokenizer).fit(inputs, seed)
    example = prepare_local_bundle(prepare_intervals(train[:1], seen[:1]), bank, **options)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        fusion = IntervalContextFusion(example, family, **(fusion_options or {}))
        if objective is None:
            return IntervalFit(bank, fusion.eval(), 0, ())

        held_values, held_seen = values[checkpoint], visible[checkpoint]
        masks, held = make_masks(inputs.indices, seen, held_seen, ssl_config, seed)
        views = [_masked_view(train, seen, mask, bank, options) for mask in masks]
        validation = _masked_view(held_values, held_seen, held, bank, options)
        if hybrid_target is not None:
            forecast = _forecast_view(inputs, hybrid_target, fit, bank, options)
            views = [view._replace(forecast=forecast) for view in views]
            held_inputs = prepare_intervals(held_values, held_seen)
            validation = validation._replace(
                forecast=_forecast_view(held_inputs, hybrid_target, checkpoint, bank, options)
            )
        torch.default_generator.manual_seed(seed + SSL_SEED_OFFSET)
        epoch, losses = _train(fusion, objective(views[0]), views, validation, seed, ssl_config)
    return IntervalFit(bank, fusion, epoch, losses)
