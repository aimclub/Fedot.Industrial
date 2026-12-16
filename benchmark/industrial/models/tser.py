"""Explicit TSER controls and optional reference estimators from aeon."""

from dataclasses import dataclass
from importlib import import_module
from os import sep
from tempfile import TemporaryDirectory

import numpy as np

from benchmark.industrial.core import RunStatus
from benchmark.industrial.errors import BenchmarkRegressionError


AEON_TYPES = {
    "freshprince_regressor": ("aeon.regression.feature_based", "FreshPRINCERegressor", ("tsfresh",)),
    "drcif_regressor": ("aeon.regression.interval_based", "DrCIFRegressor", ()),
    "dtw_1nn_regressor": ("aeon.regression.distance_based", "KNeighborsTimeSeriesRegressor", ()),
    "rocket_ridge_regressor": ("aeon.transformations.collection.convolution_based", "Rocket", ()),
    "minirocket_ridge_regressor": ("aeon.transformations.collection.convolution_based", "MiniRocket", ()),
    "multirocket_ridge_regressor": ("aeon.transformations.collection.convolution_based", "MultiRocket", ()),
    "inceptiontime_regressor": ("aeon.regression.deep_learning", "InceptionTimeRegressor", ("tensorflow",)),
}
TSER_ADAPTERS = frozenset(AEON_TYPES) | {"ed_1nn_regressor", "flat_forest_regressor"}
_FIXED_RIDGE_TRANSFORMS = {"minirocket_ridge_regressor", "multirocket_ridge_regressor"}


def restore_tser_panel(matrix, dimensions, *, metadata=None):
    """Recover the channel-major layout recorded by the dataset parser."""
    if metadata is not None and (not metadata.get("uniform_channel_layout", True)
                                 or not metadata.get("aligned_channel_grid", True)):
        raise BenchmarkRegressionError("TSER panel needs equal-length channels on an aligned sampling grid.")
    x = np.asarray(matrix, dtype=float)
    if (type(dimensions) is not int or dimensions <= 0 or x.ndim != 2 or not all(x.shape)
            or x.shape[1] % dimensions):
        raise BenchmarkRegressionError("TSER rows do not match the declared channel layout.")
    return x.reshape(len(x), dimensions, x.shape[1] // dimensions)


@dataclass
class TSERRegressor:
    adapter: str
    name: str
    params: dict
    tags: tuple[str, ...] = ("tser", "regression")
    estimator_: object = None

    @property
    def optional(self):
        return self.adapter in AEON_TYPES

    @property
    def uses_panel(self):
        return self.optional

    def _external_type(self):
        module, name, dependencies = AEON_TYPES[self.adapter]
        for dependency in dependencies:
            import_module(dependency)
        library = import_module(module)
        try:
            return getattr(library, name)
        except AttributeError as error:
            raise ImportError(f"{module} does not export {name}") from error

    def availability(self):
        if self.optional:
            try:
                self._external_type()
            except (ImportError, OSError) as error:
                extra = " and the optional TensorFlow runtime" if self.adapter == "inceptiontime_regressor" else ""
                return RunStatus.NOT_AVAILABLE, f"Install fedot-ind[tser]{extra}: {error}"
        return RunStatus.SUCCESS, "ready"

    def _estimator(self):
        params = dict(self.params)
        if self.adapter == "ed_1nn_regressor":
            from sklearn.neighbors import KNeighborsRegressor
            return KNeighborsRegressor(n_neighbors=1, metric="euclidean", **params)
        if self.adapter == "flat_forest_regressor":
            from sklearn.ensemble import RandomForestRegressor
            return RandomForestRegressor(**({"random_state": 0, "n_jobs": 1} | params))
        estimator = self._external_type()
        if self.adapter == "dtw_1nn_regressor":
            return estimator(**({"n_neighbors": 1, "distance": "dtw", "n_jobs": 1} | params))
        if self.adapter == "rocket_ridge_regressor":
            from sklearn.linear_model import RidgeCV
            from sklearn.pipeline import make_pipeline
            alphas = tuple(params.pop("alphas", (.1, 1., 10.)))
            return make_pipeline(estimator(**({"random_state": 0, "n_jobs": 1} | params)), RidgeCV(alphas=alphas))
        if self.adapter in _FIXED_RIDGE_TRANSFORMS:
            from sklearn.linear_model import Ridge
            from sklearn.pipeline import make_pipeline
            alpha = params.pop("alpha", 1.0)
            return make_pipeline(estimator(**({"random_state": 0, "n_jobs": 1} | params)), Ridge(alpha=alpha))
        if self.adapter == "inceptiontime_regressor":
            return estimator(**({"random_state": 0} | params))
        return estimator(**({"random_state": 0, "n_jobs": 1} | params))

    @staticmethod
    def _validate(features):
        x = np.asarray(features, dtype=float)
        if x.ndim not in (2, 3) or not all(x.shape) or not np.isfinite(x).all():
            raise BenchmarkRegressionError("TSER reference adapters require finite, equal-length inputs.")
        return x

    def fit(self, features, target):
        x, y = self._validate(features), np.asarray(target, dtype=float)
        if y.shape != (len(x),) or not np.isfinite(y).all():
            raise BenchmarkRegressionError("TSER requires one finite target per record.")
        estimator = self._estimator()
        if self.adapter == "inceptiontime_regressor":
            # aeon writes a transient checkpoint even with persistent saving disabled.
            with TemporaryDirectory(prefix="tser-inception-") as directory:
                estimator.set_params(file_path=directory + sep)
                self.estimator_ = estimator.fit(x, y)
        else:
            self.estimator_ = estimator.fit(x, y)

    def predict(self, features):
        if self.estimator_ is None:
            raise BenchmarkRegressionError("Fit the TSER model before predicting.")
        x = self._validate(features)
        y = np.asarray(self.estimator_.predict(x), dtype=float)
        if y.shape != (len(x),) or not np.isfinite(y).all():
            raise BenchmarkRegressionError("TSER model did not return one finite value per record.")
        return y
