"""Settings shared by interval reconstruction and training."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

from .enums import IntervalMasking
from .intervals import PATCH_SIZE


@dataclass(frozen=True)
class IntervalSSLConfig:
    """Configure Values or Hybrid training.

    Args:
        masking: IntervalMasking.edge for complete prefixes or observed for gapped windows.
        mask_fraction: Fraction of samples to hide in each view.
        min_visible_run: Minimum consecutive visible grid points for edge masks.
        num_views: Number of training masks cycled across epochs.
        epochs: Number of epochs before restoring the best checkpoint.
        batch_size: SSL minibatch size.
        learning_rate: AdamW learning rate.
        weight_decay: AdamW weight decay.
    """

    masking: IntervalMasking | str = IntervalMasking.edge
    mask_fraction: float = 0.25
    min_visible_run: int = 9
    num_views: int = 3
    epochs: int = 40
    batch_size: int = 64
    learning_rate: float = 0.001
    weight_decay: float = 0.0001

    def __post_init__(self):
        object.__setattr__(self, "masking", IntervalMasking(self.masking))
        for name in ("min_visible_run", "num_views", "epochs", "batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))
        if self.min_visible_run > PATCH_SIZE:
            raise ValueError(f"min_visible_run must be at most {PATCH_SIZE}")

        for name in ("mask_fraction", "learning_rate", "weight_decay"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            object.__setattr__(self, name, float(value))
        if not 0 < self.mask_fraction < 1:
            raise ValueError("mask_fraction must lie strictly between 0 and 1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be nonnegative")
