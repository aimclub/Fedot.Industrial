"""Shared enums for FUTURE model composition."""

from enum import Enum


class FusionMethod(str, Enum):
    """Supported FUTURE fusion methods."""

    concat = "concat"
    gated = "gated"
    film = "film"
    raw_centered_residual = "raw_centered_residual"
    ordinary_bottleneck = "ordinary_bottleneck"
    raw_residual_bottleneck = "raw_residual_bottleneck"
    context_only_residual_bottleneck = "context_only_residual_bottleneck"


class IntervalTokenizerKind(str, Enum):
    """Local tokenizers in order of first appearance in the v2 catalog."""

    hydra = "hydra"
    filter_events = "filter_events"
    rotate = "rotate"
    unit = "unit"
    hydra_lags = "hydra_lags"
    lags = "lags"


class IntervalFusionMethod(str, Enum):
    """Fusion choices for the aligned FUTURE token streams."""

    film = "film"
    residual = "residual"
    bottleneck = "bottleneck"


class IntervalTrainingMode(str, Enum):
    """Training strategies for interval fusion."""

    initial = "initial"
    values = "values"
    hybrid = "hybrid"


class IntervalMasking(str, Enum):
    """Choose the mask protocol independently of the training objective."""

    edge = "edge"
    observed = "observed"


class FusionInputsParam(str, Enum):
    """Constructor argument that receives the resolved fusion input count.

    ``n_inputs`` — all active modalities (count = N).
    ``n_context_inputs`` — all modalities except raw (count = N - 1).
    """

    n_inputs = "n_inputs"
    n_context_inputs = "n_context_inputs"

    @property
    def excludes_raw(self) -> bool:
        return self is FusionInputsParam.n_context_inputs


class IntervalReadout(str, Enum):
    """Ways to read a sequence of fused interval tokens."""

    combined = "combined"
    ordered = "ordered"
    mean_max = "mean_max"
    uniform = "uniform"
    content = "content"


class IntervalClassifierHead(str, Enum):
    """Lightweight classifiers for frozen FUTURE tokens."""

    ridge = "ridge"
    logistic = "logistic"
    centroid = "centroid"
    linear = "linear"


class IntervalForecastHead(str, Enum):
    """Regressors that predict the whole horizon from frozen interval tokens."""

    huber_ridge = "huber_ridge"
    ridge = "ridge"


class IntervalForecastProtocol(str, Enum):
    """Scale and regularization conventions for FUTURE forecasts."""

    joint = "joint"
    history = "history"
