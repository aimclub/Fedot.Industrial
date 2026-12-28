"""Fixed token readouts shared by interval task heads."""

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from .enums import IntervalReadout


def _ordered(tokens):
    return tokens.flatten(1).numpy()


def _mean_max(tokens):
    return torch.cat((tokens.mean(1), tokens.amax(1)), dim=-1).numpy()


# In v2 the order of the blocks and their separate energy scales matter.
FIXED_READOUTS = {
    IntervalReadout.combined: (_ordered, _mean_max),
    IntervalReadout.ordered: (_ordered,),
    IntervalReadout.mean_max: (_mean_max,),
}


def frozen_tokens(tokens: torch.Tensor, shape=None) -> torch.Tensor:
    """Detach the encoder graph before fitting or applying a CPU readout."""
    if not isinstance(tokens, torch.Tensor) or tokens.dtype not in (torch.float32, torch.float64):
        raise TypeError("Expected float32 or float64 tokens")
    if tokens.ndim != 3 or not tokens.numel():
        raise ValueError("Expected non-empty tokens [rows, intervals, width]")
    if shape is not None and tokens.shape[1:] != shape:
        raise ValueError("Interval count and width must match the fitted tokens")
    tokens = tokens.detach().cpu()
    if not torch.isfinite(tokens).all():
        raise ValueError("Expected finite tokens")
    return tokens


@dataclass(frozen=True)
class IntervalFeatures:
    """Per-block scaling fitted on the rows supplied by the task."""

    method: IntervalReadout
    scalers: tuple[StandardScaler, ...]

    @classmethod
    def fit(cls, tokens: torch.Tensor, method: IntervalReadout | str) -> "IntervalFeatures":
        method = IntervalReadout(method)
        if method not in FIXED_READOUTS:
            raise ValueError(f"{method.value} requires a pooling head")
        return cls(method, tuple(StandardScaler().fit(block(tokens)) for block in FIXED_READOUTS[method]))

    def transform(self, tokens: torch.Tensor) -> np.ndarray:
        blocks = [scaler.transform(block(tokens))
                  for block, scaler in zip(FIXED_READOUTS[self.method], self.scalers, strict=True)]
        if len(blocks) == 1:
            return blocks[0]
        return np.concatenate([x / np.sqrt(x.shape[1]) for x in blocks], axis=1)
