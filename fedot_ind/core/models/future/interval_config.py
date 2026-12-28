"""One serializable recipe for the FUTURE interval encoder and its task heads."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from types import MappingProxyType

from .enums import (
    IntervalClassifierHead,
    IntervalForecastHead,
    IntervalForecastProtocol,
    IntervalFusionMethod,
    IntervalReadout,
    IntervalTokenizerKind,
    IntervalTrainingMode,
)
from .interval_classification import CLASSIFICATION_PAIRS, PoolingConfig
from .interval_forecasting import ForecastConfig, _forecast_pair
from .interval_ssl import _validate_seed
from .interval_ssl_config import IntervalSSLConfig
from .local_context import _validate_context


@dataclass(frozen=True, kw_only=True)
class IntervalModelConfig:
    """Configure a shared encoder. Enum members and their string values are interchangeable.

    Args:
        tokenizer: hydra, filter_events, rotate (default), unit, hydra_lags or lags.
        family: film, residual or bottleneck (default).
        fusion_options: Constructor options for the chosen fusion, e.g. dropout.
        max_lags: Positive cap on lag slots per interval. None keeps every slot.
        mtf_states: Enable MTF with this many states. None disables it.
        gaf_bins: Enable GAF with this resolution. None disables it.
        mode: initial (no SSL), values (default) or hybrid (requires TRAIN suffixes).
        ssl_config: SSL settings including masking (edge or observed).
        classification_readout: combined, ordered or mean_max for fixed heads.
            Use uniform or content with linear.
        classifier_head: ridge, logistic, centroid or linear. See CLASSIFICATION_PAIRS.
        pooling_config: Optional settings for the linear classifier only.
        protocol: joint returns normalized forecasts, history returns original units.
        forecast_readout: combined or ordered. Defaults to combined for joint, ordered for history.
        forecast_head: huber_ridge (joint default) or ridge (history default).
        forecast_config: Penalty multiplier and Huber reweighting settings.
        seed: Fold seed for the encoder and logistic CV. Pooling uses its own seed.
    """

    tokenizer: IntervalTokenizerKind | str = IntervalTokenizerKind.rotate
    family: IntervalFusionMethod | str = IntervalFusionMethod.bottleneck
    fusion_options: Mapping[str, int | float | bool | str] = field(default_factory=dict)
    max_lags: int | None = None
    mtf_states: int | None = None
    gaf_bins: int | None = None
    mode: IntervalTrainingMode | str = IntervalTrainingMode.values
    ssl_config: IntervalSSLConfig = field(default_factory=IntervalSSLConfig)
    classification_readout: IntervalReadout | str = IntervalReadout.combined
    classifier_head: IntervalClassifierHead | str = IntervalClassifierHead.ridge
    pooling_config: PoolingConfig | None = None
    protocol: IntervalForecastProtocol | str = IntervalForecastProtocol.joint
    forecast_readout: IntervalReadout | str | None = None
    forecast_head: IntervalForecastHead | str | None = None
    forecast_config: ForecastConfig = field(default_factory=ForecastConfig)
    seed: int = 42

    def __post_init__(self):
        _validate_context(self.mtf_states, self.gaf_bins)
        object.__setattr__(self, "seed", _validate_seed(self.seed))
        if not isinstance(self.fusion_options, Mapping) or any(
            not isinstance(k, str) or type(v) not in (int, float, bool, str) for k, v in self.fusion_options.items()
        ):
            raise TypeError("Expected named scalar fusion options")
        object.__setattr__(self, "fusion_options", MappingProxyType(dict(self.fusion_options)))
        for name, enum in (
            ("tokenizer", IntervalTokenizerKind), ("family", IntervalFusionMethod),
            ("mode", IntervalTrainingMode), ("protocol", IntervalForecastProtocol),
            ("classification_readout", IntervalReadout), ("classifier_head", IntervalClassifierHead),
        ):
            object.__setattr__(self, name, enum(getattr(self, name)))
        readout, head = _forecast_pair(self.protocol, self.forecast_readout, self.forecast_head)
        object.__setattr__(self, "forecast_readout", readout)
        object.__setattr__(self, "forecast_head", head)
        if (self.classification_readout, self.classifier_head) not in CLASSIFICATION_PAIRS:
            raise ValueError("Incompatible classification readout and head")
        if self.pooling_config is not None and self.classifier_head is not IntervalClassifierHead.linear:
            raise ValueError("pooling_config requires a linear head")
        if self.max_lags is not None and (type(self.max_lags) is not int or self.max_lags < 1):
            raise ValueError("max_lags must be a positive integer")
        for name, cls in _SETTINGS.items():
            value = getattr(self, name)
            if not isinstance(value, cls) and not (name == "pooling_config" and value is None):
                raise TypeError(f"Expected {cls.__name__} for {name}")

    @property
    def context_options(self) -> dict:
        """Use the same feature layout for masked, training and inference views."""
        return dict(max_lags=self.max_lags, mtf_states=self.mtf_states, gaf_bins=self.gaf_bins)

    def to_dict(self) -> dict:
        """Export the resolved recipe with plain keys for JSON and weights-only checkpoints."""
        result = dict(vars(self), fusion_options=dict(self.fusion_options))
        for key, value in result.items():
            if isinstance(value, Enum):
                result[key] = value.value
            elif is_dataclass(value):
                result[key] = asdict(value)
        result["ssl_config"]["masking"] = self.ssl_config.masking.value
        return result

    @classmethod
    def from_dict(cls, data: Mapping) -> "IntervalModelConfig":
        """Rebuild a recipe from JSON-compatible values."""
        options = dict(data)
        for key, settings in _SETTINGS.items():
            if options.get(key) is not None:
                options[key] = settings(**options[key])
        return cls(**options)


_SETTINGS = {"ssl_config": IntervalSSLConfig, "pooling_config": PoolingConfig, "forecast_config": ForecastConfig}
