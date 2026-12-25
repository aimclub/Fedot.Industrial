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
from .enums import IntervalFusionMethod, IntervalTrainingMode
from .interval_fusion import IntervalContextFusion
from .interval_ssl_config import IntervalSSLConfig
from .intervals import prepare_intervals, validate_interval_inputs
from .local_context import prepare_local_bundle
from .local_tokens import LocalTokenizer

_MIN_IMPROVEMENT = 1e-5


class IntervalFit(NamedTuple):
    """Best encoder and checkpoint loss for each epoch. Epoch zero means initial weights."""

    tokenizer: LocalTokenizer
    fusion: IntervalContextFusion
    best_epoch: int
    validation_losses: tuple[float, ...]


class _View(NamedTuple):
    inputs: MultimodalDataBundle
    target: torch.Tensor
    hidden: torch.Tensor


@torch.no_grad()
def _masked_view(values, visible, hidden, tokenizer, options):
    inputs = prepare_intervals(values, visible & ~hidden)
    bundle = prepare_local_bundle(inputs, tokenizer, **options)
    # Targets use the first normalization, before native tokenization.
    indices = inputs.indices.clamp_min(0)
    target = ((values - inputs.center) / inputs.divisor)[:, indices]
    return _View(bundle, target, hidden[:, indices] & (inputs.indices >= 0))


class _Values(nn.Module):
    def __init__(self, example: _View):
        super().__init__()
        tokens = example.inputs.modalities[MultimodalModality.raw]
        self.decoder = nn.Linear(tokens.shape[-1], example.target.shape[-1]).to(tokens)

    def forward(self, fusion, view, rows):
        tokens = fusion(select_bundle_indices(view.inputs, rows))
        keep = view.hidden[rows]
        target = view.target[rows].masked_fill(~keep, 0)
        errors = F.smooth_l1_loss(self.decoder(tokens), target, reduction="none")
        return errors.masked_fill(~keep, 0).sum() / keep.sum()


_OBJECTIVES = {IntervalTrainingMode.initial: None, IntervalTrainingMode.values: _Values}


def _train(fusion, objective, views, validation, seed, config: IntervalSSLConfig):
    optimizer = torch.optim.AdamW(
        chain(fusion.parameters(), objective.parameters()), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    generator = torch.Generator().manual_seed(seed + SSL_SEED_OFFSET)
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
    tokenizer: str = "rotate",
    family: IntervalFusionMethod | str = IntervalFusionMethod.bottleneck,
    fusion_options: dict | None = None,
    max_lags: int | None = None,
    mtf_states: int | None = None,
    gaf_bins: int | None = None,
    mode: IntervalTrainingMode | str = IntervalTrainingMode.values,
    ssl_config: IntervalSSLConfig | None = None,
    seed: int = 42,
    **ssl_options,
) -> IntervalFit:
    """Fit on explicit TRAIN row indices, preserving their order and the caller's CPU RNG.

    Pass only available prefixes. The caller owns group and time boundaries.
    The checkpoint set selects weights and never participates in tokenizer fitting.
    Supply an IntervalSSLConfig or pass its fields directly as keyword arguments.
    """
    validate_interval_inputs(values, visible)
    if values.device.type != "cpu":
        raise ValueError("Interval fitting expects CPU tensors")
    seed = _validate_seed(seed)
    objective = _OBJECTIVES[IntervalTrainingMode(mode)]
    fit, checkpoint = _validate_split(fit, checkpoint, len(values), require_checkpoint=objective is not None)
    ssl_config = _resolve_ssl_config(ssl_config, ssl_options, training=objective is not None)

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
        torch.default_generator.manual_seed(seed + SSL_SEED_OFFSET)
        epoch, losses = _train(fusion, objective(views[0]), views, validation, seed, ssl_config)
    return IntervalFit(bank, fusion, epoch, losses)
