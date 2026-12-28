"""Fit one lightweight classifier on the authorized rows of a frozen token stream."""

from dataclasses import dataclass
from itertools import product
from math import isfinite
from numbers import Integral, Real
from secrets import randbits

import numpy as np
import torch
from sklearn.base import ClassifierMixin
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, RidgeClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestCentroid
from sklearn.utils.multiclass import check_classification_targets
from torch import nn
from torch.nn import functional as F

from .enums import IntervalClassifierHead as Head, IntervalReadout as Readout
from .interval_readout import FIXED_READOUTS, IntervalFeatures, frozen_tokens, validate_tokens


@dataclass(frozen=True)
class PoolingConfig:
    """Training settings for uniform and content pooling, independent of the fold seed."""

    seed: int | None = 42
    max_iter: int = 45
    l2: float = 0.01

    def __post_init__(self):
        if self.seed is not None:
            if (isinstance(self.seed, bool) or not isinstance(self.seed, Integral)
                    or not -(2**63) <= int(self.seed) < 2**64):
                raise ValueError("seed must be a valid PyTorch integer seed or None")
            object.__setattr__(self, "seed", int(self.seed))
        if isinstance(self.max_iter, bool) or not isinstance(self.max_iter, Integral) or self.max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if isinstance(self.l2, bool) or not isinstance(self.l2, Real) or not isfinite(self.l2) or self.l2 < 0:
            raise ValueError("l2 must be finite and nonnegative")
        object.__setattr__(self, "max_iter", int(self.max_iter))
        object.__setattr__(self, "l2", float(self.l2))


def _logistic(labels, seed):
    smallest = np.unique(labels, return_counts=True)[1].min()
    if smallest < 2:
        return LogisticRegression(C=10.0, class_weight="balanced", max_iter=1000)
    folds = StratifiedKFold(n_splits=min(3, smallest), shuffle=True, random_state=seed)
    return LogisticRegressionCV(
        Cs=(1.0, 10.0, 100.0), cv=folds, scoring="f1_macro", class_weight="balanced", max_iter=1000
    )


_FIXED_HEADS = {
    Head.ridge: lambda labels, seed: RidgeClassifierCV(alphas=np.logspace(-6, 6, 13), class_weight="balanced"),
    Head.logistic: _logistic,
    Head.centroid: lambda labels, seed: NearestCentroid(),
}

# The order also resolves ties in the v2 TRAIN selector.
CLASSIFICATION_PAIRS = (
    *product(FIXED_READOUTS, _FIXED_HEADS),
    (Readout.uniform, Head.linear),
    (Readout.content, Head.linear),
)


class _PoolClassifier(nn.Module):
    """Standardize token channels before uniform or learned content pooling."""

    def __init__(self, train, classes, method):
        super().__init__()
        width = train.shape[-1]
        self.register_buffer("center", train.mean((0, 1)))
        scale = train.std((0, 1), correction=0)
        self.register_buffer("scale", torch.where(scale > 1e-6, scale, 1.0))
        self.query = nn.Parameter(train.new_zeros(width)) if method is Readout.content else None
        # Initialize with the isolated generator before moving the layer to the token device.
        self.classifier = nn.Linear(width, classes, device=torch.default_generator.device)

    def normalize(self, tokens):
        return (tokens.to(self.center) - self.center) / self.scale

    def predict(self, tokens):
        return self(self.normalize(tokens)).argmax(dim=1).cpu().numpy()

    def forward(self, tokens):
        if self.query is None:
            pooled = tokens.mean(1)
        else:
            weights = (tokens @ self.query / np.sqrt(tokens.shape[-1])).softmax(dim=1)
            pooled = (weights.unsqueeze(-1) * tokens).sum(1)
        return self.classifier(pooled)


@torch.enable_grad()
def _fit_pool(tokens, codes, method, config: PoolingConfig):
    target = torch.as_tensor(codes, dtype=torch.long, device=tokens.device)
    weights = 1.0 / torch.bincount(target).to(tokens.dtype)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(config.seed if config.seed is not None else randbits(64))
        model = _PoolClassifier(tokens, len(weights), method).to(tokens)
    train = model.normalize(tokens)
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=config.max_iter, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        penalty = sum(p.square().sum() for name, p in model.named_parameters() if name != "classifier.bias")
        loss = F.cross_entropy(model(train), target, weight=weights) + config.l2 * penalty
        if not torch.isfinite(loss):
            raise ValueError("Non-finite pooling loss")
        loss.backward()
        return loss

    optimizer.step(closure)
    optimizer.zero_grad(set_to_none=True)
    return model.eval()


@dataclass(frozen=True)
class IntervalClassifier:
    """Fitted readout and classifier, independent of the encoder and the evaluation batch."""

    shape: torch.Size
    classes: np.ndarray
    model: ClassifierMixin | _PoolClassifier | None
    features: IntervalFeatures | None = None
    norm: float = 1.0

    @torch.no_grad()
    def predict(self, tokens: torch.Tensor) -> np.ndarray:
        if self.features is not None:
            x = self.features.transform(tokens)
            return self.model.predict(x / self.norm if self.norm != 1.0 else x)
        tokens = frozen_tokens(tokens, self.shape)
        if self.model is None:
            return np.full(len(tokens), self.classes[0])
        return self.classes[self.model.predict(tokens)]


def fit_interval_classifier(
    tokens: torch.Tensor,
    labels,
    *,
    readout: Readout | str = Readout.combined,
    head: Head | str = Head.ridge,
    seed: int = 42,
    pooling_config: PoolingConfig | None = None,
) -> IntervalClassifier:
    """Fit on labeled TRAIN rows only. The fold seed controls logistic CV, pooling_config controls linear heads."""
    readout, head = Readout(readout), Head(head)
    if (readout, head) not in CLASSIFICATION_PAIRS:
        raise ValueError(f"Incompatible readout and head: {readout.value}/{head.value}")
    if pooling_config is not None:
        if head is not Head.linear:
            raise ValueError("pooling_config requires a linear head")
        if not isinstance(pooling_config, PoolingConfig):
            raise TypeError("Expected a PoolingConfig")
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()
    labels = np.asarray(labels)
    if not isinstance(tokens, torch.Tensor):
        raise TypeError("Expected a token tensor")
    if labels.ndim != 1 or labels.shape != tokens.shape[:1]:
        raise ValueError("Expected one class label per TRAIN row")
    check_classification_targets(labels)
    classes, codes = np.unique(labels, return_inverse=True)
    shape = tokens.shape[1:]
    if len(classes) == 1:
        validate_tokens(tokens)
        return IntervalClassifier(shape, classes, None)
    if head is Head.linear:
        model = _fit_pool(frozen_tokens(tokens), codes, readout, pooling_config or PoolingConfig())
        return IntervalClassifier(shape, classes, model)

    features, x = IntervalFeatures.fit_transform(tokens, readout)
    norm = 1.0
    if head is Head.logistic:
        norm = np.sqrt(max(1.0, float(np.square(x).sum(axis=1).mean())))
        x = x / norm
    model = _FIXED_HEADS[head](labels, seed).fit(x, labels)
    return IntervalClassifier(shape, classes, model, features, norm)
