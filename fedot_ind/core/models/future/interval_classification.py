"""Fit one lightweight classifier on the authorized rows of a frozen token stream."""

from dataclasses import dataclass
from itertools import product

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
from .interval_readout import FIXED_READOUTS, IntervalFeatures, frozen_tokens

_POOL_SEED = 42  # Fixed in v2 even when the fold seed changes.
_POOL_STEPS = 45
_POOL_L2 = 0.01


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
        self.query = nn.Parameter(torch.zeros(width)) if method is Readout.content else None
        self.classifier = nn.Linear(width, classes)

    def normalize(self, tokens):
        return (tokens.to(self.center) - self.center) / self.scale

    def predict(self, tokens):
        return self(self.normalize(tokens)).argmax(dim=1).numpy()

    def forward(self, tokens):
        if self.query is None:
            pooled = tokens.mean(1)
        else:
            weights = (tokens @ self.query / np.sqrt(tokens.shape[-1])).softmax(dim=1)
            pooled = (weights.unsqueeze(-1) * tokens).sum(1)
        return self.classifier(pooled)


@torch.enable_grad()
def _fit_pool(tokens, codes, method):
    target = torch.as_tensor(codes, dtype=torch.long)
    weights = 1.0 / torch.bincount(target).to(tokens.dtype)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(_POOL_SEED)
        model = _PoolClassifier(tokens, len(weights), method).to(tokens)
    train = model.normalize(tokens)
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=_POOL_STEPS, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        penalty = sum(p.square().sum() for name, p in model.named_parameters() if name != "classifier.bias")
        loss = F.cross_entropy(model(train), target, weight=weights) + _POOL_L2 * penalty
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
        tokens = frozen_tokens(tokens, self.shape)
        if self.model is None:
            return np.full(len(tokens), self.classes[0])
        if isinstance(self.model, _PoolClassifier):
            return self.classes[self.model.predict(tokens)]
        x = self.features.transform(tokens)
        return self.model.predict(x / self.norm if self.norm != 1.0 else x)


def fit_interval_classifier(
    tokens: torch.Tensor,
    labels,
    *,
    readout: Readout | str = Readout.combined,
    head: Head | str = Head.ridge,
    seed: int = 42,
) -> IntervalClassifier:
    """Pass only labeled TRAIN tokens and their labels, in the same order."""
    readout, head = Readout(readout), Head(head)
    if (readout, head) not in CLASSIFICATION_PAIRS:
        raise ValueError(f"Incompatible readout and head: {readout.value}/{head.value}")
    train = frozen_tokens(tokens)
    labels = np.asarray(labels)
    if labels.shape != (len(train),):
        raise ValueError("Expected one class label per TRAIN row")
    check_classification_targets(labels)
    classes, codes = np.unique(labels, return_inverse=True)
    shape = train.shape[1:]
    if len(classes) == 1:
        return IntervalClassifier(shape, classes, None)
    if head is Head.linear:
        return IntervalClassifier(shape, classes, _fit_pool(train, codes, readout))

    features = IntervalFeatures.fit(train, readout)
    x = features.transform(train)
    norm = 1.0
    if head is Head.logistic:
        norm = np.sqrt(max(1.0, float(np.square(x).sum(axis=1).mean())))
        x = x / norm
    model = _FIXED_HEADS[head](labels, seed).fit(x, labels)
    return IntervalClassifier(shape, classes, model, features, norm)
