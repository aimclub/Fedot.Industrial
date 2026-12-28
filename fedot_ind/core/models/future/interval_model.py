"""Standalone FUTURE inference with one encoder for classification and forecasting."""

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from .enums import IntervalTrainingMode
from .interval_classification import IntervalClassifier, fit_interval_classifier
from .interval_config import IntervalModelConfig
from .interval_forecasting import IntervalForecaster, _eligible_rows, _validate_suffix, fit_interval_forecaster
from .interval_ssl import HybridTarget, IntervalFit, _rows, _validate_split, fit_interval_fusion
from .intervals import prepare_intervals, validate_interval_inputs
from .local_context import prepare_local_bundle

_ENCODING_BATCH = 64  # v2 inference batch, independent of the optimizer batch size.


class IntervalPredictions(NamedTuple):
    """One result per prefix. An absent task returns None."""

    labels: np.ndarray | None
    forecast: np.ndarray | None


def _visibility(prefix, visible):
    if not isinstance(prefix, torch.Tensor):
        raise TypeError("Expected a prefix tensor")
    if visible is None:
        visible = torch.ones_like(prefix, dtype=torch.bool)
    if not isinstance(visible, torch.Tensor):
        raise TypeError("Expected a visibility tensor")
    validate_interval_inputs(prefix, visible)
    if not torch.isfinite(prefix[visible]).all():
        raise ValueError("Non-finite visible observations")
    return visible


def _validate_train_split(n, fit_rows, checkpoint_rows, mode):
    fit, checkpoint = _validate_split(
        fit_rows, checkpoint_rows, n,
        require_checkpoint=mode is not IntervalTrainingMode.initial or checkpoint_rows is not None,
    )
    checkpoint_size = 0 if checkpoint is None else len(checkpoint)
    if len(fit) + checkpoint_size != n:
        raise ValueError("fit_rows and checkpoint_rows must cover exactly the supplied TRAIN fold")
    return fit, checkpoint


def _prepare_targets(prefix, visible, config, *, labels, labeled_rows, suffix):
    """Validate task supervision and expose suffixes to the encoder only in Hybrid."""
    if labels is None and labeled_rows is not None:
        raise ValueError("labeled_rows requires labels")
    if labels is not None:
        n = len(prefix)
        labeled_rows = torch.arange(n) if labeled_rows is None else _rows(labeled_rows, n)
        if np.shape(labels) != (len(labeled_rows),):
            raise ValueError("Pass only the labels corresponding to labeled_rows, in order")

    if suffix is None:
        if labels is None:
            raise ValueError("Supply TRAIN labels or suffixes")
        if config.mode is IntervalTrainingMode.hybrid:
            raise ValueError("Hybrid requires raw TRAIN suffixes")
        return labeled_rows, None

    valid = _eligible_rows(prefix, visible, config.protocol)
    _validate_suffix(suffix, valid)
    target = HybridTarget(suffix.detach(), valid) if config.mode is IntervalTrainingMode.hybrid else None
    return labeled_rows, target


@torch.no_grad()
def _encode(encoder, config, prefix, visible):
    tokens = []
    for x, mask in zip(prefix.split(_ENCODING_BATCH), visible.split(_ENCODING_BATCH), strict=True):
        bundle = prepare_local_bundle(prepare_intervals(x, mask), encoder.tokenizer, **config.context_options)
        tokens.append(encoder.fusion(bundle))
    return torch.cat(tokens)


@dataclass(frozen=True, eq=False)
class FutureIntervalModel:
    """Fitted FUTURE model. Use fit or load_checkpoint to construct an instance."""

    config: IntervalModelConfig
    encoder: IntervalFit
    prefix_length: int
    classifier: IntervalClassifier | None
    forecaster: IntervalForecaster | None

    @classmethod
    def fit(
        cls,
        prefix: torch.Tensor,
        *,
        fit_rows,
        checkpoint_rows=None,
        visible: torch.Tensor | None = None,
        labels=None,
        labeled_rows=None,
        suffix: torch.Tensor | None = None,
        config: IntervalModelConfig | None = None,
    ) -> "FutureIntervalModel":
        """Fit on a single TRAIN fold. Supply labels, suffixes or both.

        Args:
            prefix: Observed TRAIN inputs [rows, length], excluding the forecast horizon.
            fit_rows: Indices for tokenizer fitting and SSL updates.
            checkpoint_rows: Remaining TRAIN indices for SSL epoch selection.
                Required for values and hybrid. Neither split may contain outer validation or TEST.
            visible: Boolean prefix mask. By default every sample is visible.
            labels: Only the authorized class labels, in labeled_rows order.
            labeled_rows: Unique TRAIN indices for classification. Defaults to all TRAIN rows.
            suffix: Raw TRAIN targets [rows, horizon] for forecasting and, in hybrid, SSL.
            config: IntervalModelConfig. Defaults to rotate, bottleneck and values.

        Returns:
            A frozen encoder with a fitted head for each supplied target.
        """
        if config is None:
            config = IntervalModelConfig()
        if not isinstance(config, IntervalModelConfig):
            raise TypeError("Expected an IntervalModelConfig")
        visible = _visibility(prefix, visible)
        fit, checkpoint = _validate_train_split(len(prefix), fit_rows, checkpoint_rows, config.mode)
        labeled_rows, target = _prepare_targets(
            prefix, visible, config, labels=labels, labeled_rows=labeled_rows, suffix=suffix,
        )

        encoder = fit_interval_fusion(
            prefix, visible, fit, checkpoint, tokenizer=config.tokenizer, family=config.family,
            fusion_options=config.fusion_options, mode=config.mode, hybrid_target=target,
            ssl_config=config.ssl_config, seed=config.seed, **config.context_options,
        )
        encoder.fusion.requires_grad_(False)
        tokens = _encode(encoder, config, prefix, visible)
        classifier = forecaster = None
        if labels is not None:
            classifier = fit_interval_classifier(
                tokens[labeled_rows], labels, readout=config.classification_readout,
                head=config.classifier_head, seed=config.seed, pooling_config=config.pooling_config,
            )
        if suffix is not None:
            forecaster = fit_interval_forecaster(
                tokens, prefix, suffix, visible=visible, protocol=config.protocol,
                readout=config.forecast_readout, head=config.forecast_head, config=config.forecast_config,
            )
        return cls(config, encoder, prefix.shape[1], classifier, forecaster)

    @property
    def horizon(self) -> int | None:
        """Number of jointly predicted steps, or None for classification alone."""
        return None if self.forecaster is None else self.forecaster.model.coef_.shape[0]

    def encode(self, prefix: torch.Tensor, *, visible: torch.Tensor | None = None) -> torch.Tensor:
        """Return frozen tokens [rows, intervals, width] for observed prefixes only."""
        visible = _visibility(prefix, visible)
        if prefix.shape[1] != self.prefix_length:
            raise ValueError(f"Expected prefix length {self.prefix_length}")
        if prefix.dtype != self.encoder.fusion.projections[0].weight.dtype:
            raise TypeError("Expected the same prefix dtype as during fit")
        return _encode(self.encoder, self.config, prefix, visible)

    def predict(self, prefix: torch.Tensor, *, visible: torch.Tensor | None = None) -> IntervalPredictions:
        """Encode once. Forecasts use normalized units in joint and original units in history."""
        tokens = self.encode(prefix, visible=visible)
        labels = self.classifier.predict(tokens) if self.classifier is not None else None
        forecast = self.forecaster.predict(tokens, prefix, visible=visible) if self.forecaster is not None else None
        return IntervalPredictions(labels, forecast)

    def save_checkpoint(self, path: str | Path) -> None:
        """Save a versioned inference checkpoint without TRAIN rows or optimizer state."""
        from ._interval_checkpoint import save_checkpoint

        save_checkpoint(self, path)

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> "FutureIntervalModel":
        """Restore the fitted model without training data or refitting any components."""
        from ._interval_checkpoint import load_checkpoint

        return cls(**load_checkpoint(path))
