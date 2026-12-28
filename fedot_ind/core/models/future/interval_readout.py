"""Fixed token readouts shared by interval task heads."""

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from .enums import IntervalReadout


def _ordered(tokens):
    return tokens.flatten(1).cpu().numpy()


def _mean_max(tokens):
    return torch.cat((tokens.mean(1), tokens.amax(1)), dim=-1).cpu().numpy()


# In v2 the order of the blocks and their separate energy scales matter.
FIXED_READOUTS = {
    IntervalReadout.combined: (_ordered, _mean_max),
    IntervalReadout.ordered: (_ordered,),
    IntervalReadout.mean_max: (_mean_max,),
}


def validate_tokens(tokens: torch.Tensor, shape: torch.Size | None = None) -> None:
    """Check the token layout and values without moving the tensor."""
    if not isinstance(tokens, torch.Tensor) or tokens.dtype not in (torch.float32, torch.float64):
        raise TypeError("Expected float32 or float64 tokens")
    if tokens.ndim != 3 or not tokens.numel():
        raise ValueError("Expected non-empty tokens [rows, intervals, width]")
    if shape is not None and tokens.shape[1:] != shape:
        raise ValueError("Interval count and width must match the fitted tokens")
    if not torch.isfinite(tokens).all():
        raise ValueError("Expected finite tokens")


def frozen_tokens(tokens: torch.Tensor, shape: torch.Size | None = None) -> torch.Tensor:
    """Validate and detach the encoder output on its original device."""
    validate_tokens(tokens, shape)
    return tokens.detach()


@dataclass(frozen=True)
class IntervalFeatures:
    """Per-block scaling fitted on the rows supplied by the task."""

    method: IntervalReadout
    scalers: tuple[StandardScaler, ...]
    shape: torch.Size

    @classmethod
    def fit(cls, tokens: torch.Tensor, method: IntervalReadout | str) -> "IntervalFeatures":
        features, _ = cls._fit_blocks(tokens, method)
        return features

    @classmethod
    def fit_transform(
        cls, tokens: torch.Tensor, method: IntervalReadout | str,
    ) -> tuple["IntervalFeatures", np.ndarray]:
        """Fit and scale the same TRAIN blocks without extracting them twice."""
        features, blocks = cls._fit_blocks(tokens, method)
        return features, features._scale(blocks)

    @classmethod
    def _fit_blocks(cls, tokens, method):
        method = IntervalReadout(method)
        if method not in FIXED_READOUTS:
            raise ValueError(f"{method.value} requires a pooling head")
        train = frozen_tokens(tokens)
        blocks = tuple(block(train) for block in FIXED_READOUTS[method])
        scalers = tuple(StandardScaler().fit(x) for x in blocks)
        return cls(method, scalers, train.shape[1:]), blocks

    def transform(self, tokens: torch.Tensor) -> np.ndarray:
        tokens = frozen_tokens(tokens, self.shape)
        return self._scale(block(tokens) for block in FIXED_READOUTS[self.method])

    def _scale(self, raw_blocks):
        blocks = [scaler.transform(x) for x, scaler in zip(raw_blocks, self.scalers, strict=True)]
        if len(blocks) == 1:
            return blocks[0]
        return np.concatenate([x / np.sqrt(x.shape[1]) for x in blocks], axis=1)
