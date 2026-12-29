from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from fedot_ind.integration.fedot.compatibility import InputData

from fedot.core.operations.operation_parameters import OperationParameters
from fedot_ind.core.models.base_extractor import BaseExtractor
from fedot_ind.core.operation.transformation.torch_backend.enums import (
    STAT_FEATURE_CONFIG,
)
from fedot_ind.core.operation.transformation.representation.statistical.methods import (
    STAT_METHODS_GLOBAL_TORCH,
    STAT_METHODS_TORCH,
)
from fedot_ind.core.operation.transformation.torch_backend.statistical.tools import (
    build_default_feature_config,
    method_registry,
    normalize_feature_key,
)
from fedot_ind.core.operation.transformation.representation.statistical.windows import statistical_window_plan
from .window_batch import window_statistics


DEFAULT_CONFIG = build_default_feature_config(STAT_METHODS_TORCH)
DEFAULT_GLOBAL_CONFIG = build_default_feature_config(
    STAT_METHODS_GLOBAL_TORCH
)
_BATCH_LIMITS = json.loads(Path(__file__).with_name('batch_defaults.json').read_text(encoding='utf-8'))


class TorchQuantileExtractor(BaseExtractor):
    """
    A PyTorch-based feature extractor for computing statistical features from time series data.

    This class extracts statistical features (such as mean, variance, quantiles, etc.) from time series,
    both globally and within sliding windows. It supports batch processing and GPU acceleration.

    Attributes:
        window_size (int): The size of the sliding window for local feature extraction. Defaults to 0.
        stride (int): The stride for the sliding window. Defaults to 1.
        add_global_features (bool): If True, global statistical features are concatenated with window-based features.
                                    Defaults to True.
    """

    def __init__(self, params: Optional[OperationParameters] = None):
        params = params or OperationParameters()
        super().__init__(params)
        self.window_size = params.get('window_size', 0)
        self.stride = params.get('stride', 1)
        self.add_global_features = params.get('add_global_features', True)
        self.logging_params.update({'Wsize': self.window_size,
                                    'Stride': self.stride})
        self.config = self._normalize_feature_config(
            params.get('stat_feature_config', DEFAULT_CONFIG)
        )
        self.global_config = self._normalize_feature_config(
            params.get('stat_feature_global_config', DEFAULT_GLOBAL_CONFIG)
        )
        self._methods_local = method_registry(STAT_METHODS_TORCH)
        self._methods_global = method_registry(STAT_METHODS_GLOBAL_TORCH)

    @staticmethod
    def _normalize_feature_config(config: Any) -> STAT_FEATURE_CONFIG:
        normalized: STAT_FEATURE_CONFIG = {}
        if not config:
            return normalized
        for raw_key, raw_params in dict(config).items():
            feature = normalize_feature_key(raw_key)
            normalized[feature] = dict(raw_params or {})
        return normalized

    @staticmethod
    def _supported_kwargs(method: callable, kwargs: dict[str, Any]) -> dict[str, Any]:
        signature = inspect.signature(method)
        if any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        ):
            return dict(kwargs)
        return {
            key: value
            for key, value in kwargs.items()
            if key in signature.parameters
        }

    @staticmethod
    def _apply_feature_method(
        method: callable,
        time_series: torch.Tensor,
        axis: int,
        kwargs: dict[str, Any],
    ):
        if kwargs:
            return method(time_series, axis=axis, **kwargs)
        return method(time_series, axis)

    def _select_methods(self, add_global_features: bool) -> list[tuple[callable, dict[str, Any]]]:
        method_map = self._methods_global if add_global_features else self._methods_local
        config = self.global_config if add_global_features else self.config
        selected = []
        for feature, feature_kwargs in config.items():
            method = method_map.get(feature)
            if method is not None:
                selected.append(
                    (
                        method,
                        ({} if not feature_kwargs and type(self) is TorchQuantileExtractor
                         and self._supported_kwargs is _AUDITED_SUPPORTED_KWARGS
                         and any(method is audited for audited in _AUDITED_METHODS)
                         else self._supported_kwargs(method, dict(feature_kwargs))),
                    )
                )
        return selected

    @staticmethod
    def _as_feature_matrix(features: list, source: torch.Tensor) -> torch.Tensor:
        n_samples = source.shape[0] if source.ndim > 1 else 1
        matrices = []
        for feature in features:
            tensor = torch.as_tensor(feature, device=source.device, dtype=torch.float32)
            if tensor.ndim == 0:
                tensor = tensor.reshape(1, 1).expand(n_samples, 1)
            elif tensor.shape[0] == n_samples:
                tensor = tensor.reshape(n_samples, -1)
            else:
                tensor = tensor.reshape(1, -1).expand(n_samples, -1)
            matrices.append(tensor)
        return torch.cat(matrices, dim=-1)

    def extract_stats_features_torch(self, ts: torch.Tensor, axis: int) -> torch.Tensor:
        """
        This method computes global statistical features and window-based features,
        then concatenates them if `add_global_features` is True.

        Args:
            ts (torch.Tensor): Input time series tensor.
            axis (int): Axis along which to compute features.

        Returns:
            torch.Tensor: Concatenated statistical features.
                If `add_global_features` is True, returns global + window features.
                Otherwise, returns only window features.
        """
        global_features = self._as_feature_matrix(
            self.get_statistical_features_torch(
                ts,
                add_global_features=self.add_global_features,
                axis=axis,
            ),
            ts,
        )
        used_window_fallback = False
        if self.window_size == 0 or ts.shape[axis] <= 5:
            window_stat_features = self._as_feature_matrix(
                self.get_statistical_features_torch(ts, axis=axis),
                ts,
            )
            used_window_fallback = True
        else:
            window_stat_features = self.apply_window_for_stat_feature_torch(
                ts_data=ts, feature_generator=self.get_statistical_features_torch, window_size=self.window_size)
        if self.add_global_features:
            if self.window_size != 0 and not used_window_fallback:
                n_samples = int(ts.shape[0]) if ts.ndim > 1 else 1
                if window_stat_features.ndim == 2 and n_samples == 1:
                    window_stat_features = window_stat_features.reshape(1, -1)
                else:
                    window_stat_features = window_stat_features.reshape(n_samples, -1)
            return torch.cat([global_features, window_stat_features], dim=-1)
        else:
            return window_stat_features

    def generate_features_from_ts(self, ts: torch.Tensor, ) -> torch.Tensor:
        """
        Generate statistical features from a single time series or a batch of time series.

        Args:
            ts (torch.Tensor): Input tensor with dimension 1, 2, or 3.

        Returns:
            torch.Tensor: Extracted statistical features as a CPU tensor.
        """
        if not isinstance(ts, torch.Tensor):
            ts = torch.as_tensor(ts, dtype=torch.float32)
        elif not torch.is_floating_point(ts):
            ts = ts.float()
        if ts.ndim == 1:
            ts = ts.unsqueeze(0)
        if ts.ndim > 2:
            self.is_multichanel = True
        features = self.extract_stats_features_torch(ts, axis=-1)
        features = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        return features.cpu()

    def apply_window_for_stat_feature_torch(self, ts_data, feature_generator, window_size=None):
        plan = statistical_window_plan(ts_data.shape[-1], self.window_size if window_size is None else window_size,
                                       self.stride, self.use_sliding_window)
        if (self._can_batch_windows(ts_data, feature_generator)
                and ts_data.shape[0] * plan.width <= _BATCH_LIMITS['max_elements']):
            return window_statistics(ts_data, plan, _BATCH_LIMITS['max_elements'])
        return torch.cat([self._as_feature_matrix(feature_generator(ts_data[..., start:start + plan.width]), ts_data)
                          for start in plan.starts], dim=-1)

    def _can_batch_windows(self, values, generator):
        return (type(self) is TorchQuantileExtractor and values.ndim == 2 and values.device.type == 'cpu'
                and values.dtype == torch.float32 and not values.requires_grad and bool(torch.isfinite(values).all())
                and getattr(generator, '__self__', None) is self
                and getattr(generator, '__func__', None) is TorchQuantileExtractor.get_statistical_features_torch
                and tuple((key, tuple(params.items())) for key, params in self.config.items()) == _AUDITED_LOCAL_CONFIG
                and tuple(self._methods_local.items()) == _AUDITED_LOCAL_METHODS
                and all(getattr(getattr(self, name), '__func__', getattr(self, name)) is method
                        for name, method in _AUDITED_IMPLEMENTATION))

    def _transform(self, input_data: InputData):
        values = input_data.features
        if not self._can_batch_numpy(values):
            return super()._transform(input_data)
        from .cascade_admission import checked_request
        request = checked_request(self, values)
        if request is not None:
            result = self._cascade_result(values, request.native)
            if result is not None:
                self.predict = self._clean_predict(result)
                request.completed = True
                return self.predict
        rows = values.reshape(-1, values.shape[-1])
        channels = values.shape[1] if values.ndim == 3 else 1
        batch_size = max(1, min(_BATCH_LIMITS['max_rows'], _BATCH_LIMITS['max_elements'] // rows.shape[-1]))
        batch_size = max(channels, batch_size // channels * channels)
        batches = []
        for start in range(0, len(rows), batch_size):
            # The old NumPy per-sample path converts to float32, including float64 inputs.
            batch = torch.as_tensor(rows[start:start + batch_size], dtype=torch.float32)
            batches.append(self._generate_numpy_batch(batch, channels).numpy())
        features = np.concatenate(batches, axis=0)
        self.predict = self._clean_predict(features.reshape(len(values), channels, -1))
        return self.predict

    def _cascade_result(self, values, native):
        from .cascade_statistics import cascade_statistics

        blocks = []
        for start in range(0, len(values), 9):
            batch = torch.as_tensor(values[start:start + 9], dtype=torch.float32)
            calculated = cascade_statistics(native, batch)
            if calculated is None:
                return None
            windows, medians, hurst = calculated
            global_features = self._numpy_batch_statistics(batch, True, combined=(medians, hurst))
            features = torch.cat((global_features, windows), dim=-1)
            if features.shape != (len(batch), 232921) or features.dtype != torch.float32:
                return None
            if not torch.isfinite(features).all():
                return None
            blocks.append(features.numpy())
        return np.concatenate(blocks, axis=0).reshape(len(values), 1, -1)

    def _generate_numpy_batch(self, batch: torch.Tensor, channels: int = 1) -> torch.Tensor:
        global_features = self._numpy_batch_statistics(batch, self.add_global_features, channels)
        if self.window_size:
            local_features = torch.cat([self.apply_window_for_stat_feature_torch(
                sample, self.get_statistical_features_torch) for sample in batch.split(channels)], dim=0)
        else:
            local_features = self._numpy_batch_statistics(batch, False, channels)
        features = torch.cat((global_features, local_features), dim=-1) if self.add_global_features else local_features
        return torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    def _numpy_batch_statistics(self, batch: torch.Tensor, global_features: bool, channels: int = 1,
                                *, combined=None) -> torch.Tensor:
        features = []
        for method, kwargs in self._select_methods(global_features):
            if combined is not None and method is _AUDITED_MOVING_MEDIAN:
                feature = combined[0]
            elif combined is not None and method is _AUDITED_HURST:
                feature = combined[1]
            elif method is _AUDITED_HURST:
                feature = self._apply_feature_method(method, batch, -1, kwargs)
            else:
                # Even short reductions can round differently across batch widths.
                # Preserve the original per-observation channel group, including entropy padding.
                parts = []
                for sample in batch.split(channels):
                    value = self._apply_feature_method(method, sample, -1, kwargs)
                    parts.append(self._as_feature_matrix([value], sample))
                feature = torch.cat(parts, dim=0)
            features.append(feature)
        return self._as_feature_matrix(features, batch)

    def _can_batch_numpy(self, values) -> bool:
        # Customized implementations keep their existing path.
        if (type(self) is not TorchQuantileExtractor or type(values) is not np.ndarray
                or values.ndim not in (2, 3) or values.shape[0] < 2 or values.shape[-1] < 2
                or (values.ndim == 3 and (values.shape[1] < 1
                    or values.shape[1] > _BATCH_LIMITS['max_rows']
                    or values.shape[1] * values.shape[-1] > _BATCH_LIMITS['max_elements']))
                or not values.flags.c_contiguous or values.dtype.kind not in 'biuf'
                or not np.isfinite(values).all()
                or (self.window_size != 0 and values.shape[-1] <= 5)
                or not self.channel_extraction or self.is_multichanel
                or self.use_feature_filter or self.feature_filter is not None):
            return False
        if (tuple((key, tuple(params.items())) for key, params in self.config.items()) != _AUDITED_LOCAL_CONFIG
                or tuple((key, tuple(params.items())) for key, params in self.global_config.items()) !=
                _AUDITED_GLOBAL_CONFIG
                or tuple(self._methods_local.items()) != _AUDITED_LOCAL_METHODS
                or tuple(self._methods_global.items()) != _AUDITED_GLOBAL_METHODS):
            return False
        for name, method in _AUDITED_IMPLEMENTATION:
            actual = getattr(self, name)
            if getattr(actual, '__func__', actual) is not method:
                return False
        return True

    def get_statistical_features_torch(
            self,
            time_series: torch.Tensor,
            add_global_features: bool = False,
            axis: int = -1,
            max_elements: int = 50000000) -> tuple:
        """
        Method for creating baseline statistical features for a given time series.
        Creates batches, if number of values in time series is more than max_elements.

        Args:
            add_global_features: if True, global features are added to the feature set
            time_series: time series for which features are generated
            max_elements: threshold for using batches

        Returns:
            tuple: features

        """
        if self.is_multichanel:
            if time_series.ndim > 3:
                batch, b, *rest = time_series.shape
                time_series = time_series.reshape(batch, b, -1)

        if add_global_features:
            list_of_methods = self._select_methods(add_global_features=True)
        else:
            list_of_methods = self._select_methods(add_global_features=False)

        if time_series.numel() <= max_elements:
            return [
                self._apply_feature_method(
                    method,
                    time_series,
                    axis,
                    kwargs,
                )
                for method, kwargs in list_of_methods
            ]
        B = time_series.shape[0]
        elems_per_sample = time_series[0].numel()
        batch_size = max(1, max_elements // elems_per_sample)
        accumulators = [[] for _ in list_of_methods]
        for start in range(0, B, batch_size):
            end = min(start + batch_size, B)
            ts_batch = time_series[start:end]
            batch_results = [
                self._apply_feature_method(
                    method,
                    ts_batch,
                    axis,
                    kwargs,
                )
                for method, kwargs in list_of_methods
            ]
            for i, res in enumerate(batch_results):
                accumulators[i].append(res)

        merged = []
        for parts in accumulators:
            if isinstance(parts[0], (float, int)):
                merged.append(
                    torch.tensor(parts) if isinstance(parts[0], torch.Tensor) else parts
                )
            else:
                merged.append(torch.cat(parts, dim=0))
        return merged

    def transform(self, X: InputData | torch.Tensor) -> torch.Tensor:
        if isinstance(X, InputData):
            return super().transform(X)
        result = self.generate_features_from_ts(X)
        if isinstance(X, torch.Tensor):
            result = result.to(X.device)
        return torch.nan_to_num(result)


_AUDITED_LOCAL_CONFIG = tuple((key, tuple(value.items())) for key, value in DEFAULT_CONFIG.items())
_AUDITED_GLOBAL_CONFIG = tuple((key, tuple(value.items())) for key, value in DEFAULT_GLOBAL_CONFIG.items())
_AUDITED_LOCAL_METHODS = tuple(method_registry(STAT_METHODS_TORCH).items())
_AUDITED_GLOBAL_METHODS = tuple(method_registry(STAT_METHODS_GLOBAL_TORCH).items())
_AUDITED_METHODS = tuple(method for _, method in (*_AUDITED_LOCAL_METHODS, *_AUDITED_GLOBAL_METHODS))
_AUDITED_SUPPORTED_KWARGS = TorchQuantileExtractor._supported_kwargs
_AUDITED_HURST = STAT_METHODS_GLOBAL_TORCH['hurst_exponent_']
_AUDITED_MOVING_MEDIAN = STAT_METHODS_GLOBAL_TORCH['mean_moving_median_']
_AUDITED_IMPLEMENTATION = tuple((name, getattr(TorchQuantileExtractor, name)) for name in (
    'generate_features_from_ts', 'extract_stats_features_torch', 'get_statistical_features_torch',
    '_select_methods', '_apply_feature_method', '_supported_kwargs', '_as_feature_matrix', '_clean_predict',
    '_generate_numpy_batch', '_numpy_batch_statistics', '_cascade_result',
    'apply_window_for_stat_feature_torch', '_can_batch_windows',
))
