"""Fit structured Riemannian features on a panel, then project new objects."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from itertools import repeat
from math import isfinite, sqrt
from numbers import Integral, Real

import numpy as np
import torch

from fedot_ind.core.operation.transformation.representation.manifold.torch_delay import TorchDelayCovariances
from fedot_ind.core.operation.transformation.representation.manifold.torch_mdm import (
    TorchClassCentroids, TorchMDMDistances,
)
from fedot_ind.core.operation.transformation.representation.manifold.torch_spd import (
    BaseTorchSPDBuilder, DenseSPDBatch, DenseSPDReference, RaggedBlockSPDBatch, RaggedBlockSPDReference,
    TorchBlockCovariances, TorchCoSpectra, TorchCovariances, TorchShrinkage, UniformBlockSPDBatch,
    UniformBlockSPDReference,
)
from fedot_ind.core.operation.transformation.representation.manifold.torch_tangent_space import (
    TorchSPDCentroid, TorchTangentSpace,
)


_BUILDERS = {
    "covariance": TorchCovariances,
    "delay_covariance": TorchDelayCovariances,
    "grouped_covariance": TorchBlockCovariances,
    "cospectra": TorchCoSpectra,
}
_DTYPES = {"float32": torch.float32, "float64": torch.float64}
_GEOMETRY_OPTIONS = {
    "tol", "max_iter", "initial_step", "median_tol", "median_max_iter", "median_step_size", "eigenvalue_floor",
}


@dataclass(frozen=True)
class _View:
    builder: BaseTorchSPDBuilder
    shrinkage: TorchShrinkage
    weight: float


def _views_from_config(payload):
    if not isinstance(payload, (list, tuple)) or not payload:
        raise ValueError("views must contain at least one SPD view.")

    views = []
    seen = set()
    for view in payload:
        if not isinstance(view, Mapping) or set(view) - {"name", "builder", "weight", "shrinkage", "params"}:
            raise ValueError("Each view must be a mapping with supported fields.")
        name = view.get("name")
        if not isinstance(name, str) or not name.strip() or name in seen:
            raise ValueError("View names must be nonempty and unique.")
        builder_name = view.get("builder")
        if not isinstance(builder_name, str) or builder_name not in _BUILDERS:
            raise ValueError(f"Unknown SPD builder: {builder_name!r}.")
        weight = view.get("weight", 1.0)
        if isinstance(weight, bool) or not isinstance(weight, Real) or not isfinite(weight) or weight <= 0:
            raise ValueError("View weight must be finite and positive.")
        builder = _BUILDERS[builder_name].from_params(deepcopy(view.get("params", {})))
        if isinstance(builder, (TorchCovariances, TorchBlockCovariances)):
            if builder.estimator not in TorchCovariances.native_estimators:
                raise ValueError(f"Estimator {builder.estimator!r} has no supported native Torch path.")
        views.append(_View(builder, TorchShrinkage(view.get("shrinkage", 0.1)), float(weight)))
        seen.add(name)
    return tuple(views)


def _centroid_options(values):
    if not isinstance(values, Mapping) or set(values) - _GEOMETRY_OPTIONS:
        raise ValueError("Unsupported centroid parameters.")
    for key, value in values.items():
        if key == "eigenvalue_floor" and value is None:
            continue
        kind = Integral if key.endswith("max_iter") else Real
        if isinstance(value, bool) or not isinstance(value, kind) or not isfinite(value) or value <= 0:
            raise ValueError(f"Centroid parameter {key} must be a positive finite {kind.__name__}.")
    return dict(values)


def _blocks(batch):
    if isinstance(batch, DenseSPDBatch):
        return (batch.matrices,)
    if isinstance(batch, UniformBlockSPDBatch):
        return batch.matrices.unbind(dim=1)
    return batch.matrices


def _split_reference(reference, batches):
    blocks = iter(reference.matrices)
    for batch in batches:
        if isinstance(batch, DenseSPDBatch):
            yield DenseSPDReference(next(blocks))
            continue
        view = tuple(next(blocks) for _ in batch.block_shapes)
        if isinstance(batch, UniformBlockSPDBatch):
            yield UniformBlockSPDReference(torch.stack(view))
        else:
            yield RaggedBlockSPDReference(view)


@dataclass(frozen=True)
class _FittedView:
    weight_per_block: float
    tangent: TorchTangentSpace
    distances: TorchMDMDistances | None


@dataclass(frozen=True)
class _FittedProduct:
    channels: int
    views: tuple[_FittedView, ...]
    classes: np.ndarray | None


class MultiViewRiemannFeatures:
    """Provide tangent coordinates and, for TSC, optional distances to class centres.

    Args:
        params: Ordered view definitions, geometry settings and Torch device/dtype.
        class_distances: Append distances to class centres fitted from training labels.
    """

    def __init__(self, params: Mapping, *, class_distances: bool = False):
        expected = {"views", "tangent_metric", "mdm_metric", "centroid_type", "centroid_params",
                    "torch_device", "torch_dtype"}
        if not isinstance(params, Mapping) or set(params) - expected:
            raise ValueError("Unsupported multi-view Riemann parameters.")
        self._views = _views_from_config(params.get("views"))
        self._tangent_metric = params.get("tangent_metric", "riemann")
        self._mdm_metric = params.get("mdm_metric", "riemann")
        self._centroid_type = params.get("centroid_type", "mean")
        self._centroid_params = _centroid_options(params.get("centroid_params", {}))
        self._device = torch.device(params.get("torch_device", "cpu"))
        if self._device.type not in {"cpu", "cuda"}:
            raise ValueError("Riemann features support only CPU and CUDA devices.")
        if self._device.type == "cuda":
            index = self._device.index
            if not torch.cuda.is_available() or (index is not None and index >= torch.cuda.device_count()):
                raise ValueError(f"The requested CUDA device {self._device} is unavailable.")
        self._dtype = _DTYPES.get(params.get("torch_dtype", "float64"))
        if self._dtype is None:
            raise ValueError("torch_dtype must be float32 or float64.")

        self._class_distances = class_distances
        self._fitted: _FittedProduct | None = None
        # Validate geometry options once using the same constructors as fit.
        self._centroid(self._tangent_metric)
        if self._class_distances:
            self._centroid(self._mdm_metric)

    @property
    def classes_(self) -> np.ndarray | None:
        """Return the labels in the order of the fitted distance columns."""
        if self._fitted is None or self._fitted.classes is None:
            return None
        return self._fitted.classes.copy()

    def _signals(self, features):
        signals = torch.as_tensor(features)
        if signals.ndim != 3 or not all(signals.shape) or signals.shape[2] < 2:
            raise ValueError("Expected (objects, channels, time) with at least two time samples.")
        if signals.is_complex() or signals.dtype == torch.bool:
            raise ValueError("Signals must be real-valued.")
        signals = signals.detach().to(device=self._device, dtype=self._dtype)
        if not bool(torch.isfinite(signals).all()):
            raise ValueError("Signals must be finite in the requested dtype.")
        return signals

    def _build_spd(self, signals):
        return tuple(view.shrinkage.transform(view.builder.transform_spd(signals)) for view in self._views)

    def _centroid(self, metric):
        return TorchSPDCentroid(metric=metric, centroid_type=self._centroid_type, **self._centroid_params)

    def _references(self, batch, metric, labels, block_weights=None):
        if labels is None:
            return (self._centroid(metric).fit(batch, block_weights=block_weights).centroid_,)
        estimator = TorchClassCentroids(metric=metric, centroid_type=self._centroid_type, **self._centroid_params)
        return estimator.fit(batch, labels, block_weights=block_weights).centroids_

    def _product_references(self, batches, weights, metric, labels=None):
        if self._centroid_type == "mean":
            return tuple(self._references(batch, metric, labels) for batch in batches)
        # A product median shares one distance across blocks; separate medians are not equivalent.
        packed = RaggedBlockSPDBatch(tuple(block for batch in batches for block in _blocks(batch)))
        block_weights = tuple(w for w, batch in zip(weights, batches) for w in repeat(w, len(batch.block_shapes)))
        references = self._references(packed, metric, labels, block_weights)
        return tuple(zip(*(_split_reference(reference, batches) for reference in references)))

    @staticmethod
    def _labels(target, n_samples):
        if isinstance(target, torch.Tensor):
            target = target.detach().cpu().numpy()
        labels = np.asarray(target)
        if labels.shape not in {(n_samples,), (n_samples, 1)} or labels.dtype.kind not in "biufU":
            raise ValueError("Class distances require one label per training object.")
        labels = labels.reshape(-1)
        if labels.dtype.kind == "f" and not np.isfinite(labels).all():
            raise ValueError("Class distances require finite training labels.")
        return labels

    def _fit_product(self, signals, batches, labels):
        weights = tuple(view.weight / len(batch.block_shapes) for view, batch in zip(self._views, batches))
        tangent = self._product_references(batches, weights, self._tangent_metric)
        mdm = (self._product_references(batches, weights, self._mdm_metric, labels)
               if labels is not None else (None,) * len(batches))
        floor = self._centroid_params.get("eigenvalue_floor")
        views = tuple(
            _FittedView(
                weight,
                TorchTangentSpace(refs[0], metric=self._tangent_metric, eigenvalue_floor=floor),
                None if centroids is None else TorchMDMDistances(
                    centroids, metric=self._mdm_metric, eigenvalue_floor=floor,
                ),
            )
            for weight, refs, centroids in zip(weights, tangent, mdm)
        )
        return _FittedProduct(signals.shape[1], views, None if labels is None else np.unique(labels))

    @staticmethod
    def _project(state, batches):
        coordinates = []
        squares = []
        for view, batch in zip(state.views, batches):
            coordinates.append(sqrt(view.weight_per_block) * view.tangent.transform(batch))
            if view.distances is not None:
                squares.append(view.weight_per_block * view.distances.transform(batch).square())
        if squares:
            coordinates.append(sum(squares).sqrt())
        result = torch.cat(coordinates, dim=1)
        if not bool(torch.isfinite(result).all()):
            raise ValueError("Riemann features are not finite.")
        return result

    def _fit(self, features, target, *, project):
        with torch.no_grad():
            signals = self._signals(features)
            labels = self._labels(target, len(signals)) if self._class_distances else None
            batches = self._build_spd(signals)
            state = self._fit_product(signals, batches, labels)
            result = self._project(state, batches) if project else None
        self._fitted = state
        return result

    def fit(self, features, target=None):
        """Learn all reference geometry from the given training panel."""
        self._fit(features, target, project=False)
        return self

    def fit_transform(self, features, target=None) -> torch.Tensor:
        """Build SPD matrices once for both fitting and projecting the training panel."""
        return self._fit(features, target, project=True)

    def transform(self, features) -> torch.Tensor:
        """Project the input in the fitted spaces without changing the reference geometry."""
        state = self._fitted
        if state is None:
            raise ValueError("Riemann features must be fitted before transform.")
        with torch.no_grad():
            signals = self._signals(features)
            if signals.shape[1] != state.channels:
                raise ValueError("The number of channels must match the fitted panel.")
            return self._project(state, self._build_spd(signals))


def classification_riemann_features(params: Mapping) -> MultiViewRiemannFeatures:
    """Build the supervised variant with explicit class-distance features."""
    return MultiViewRiemannFeatures(params, class_distances=True)
