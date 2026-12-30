"""FEDOT catalog imports; expose the same names to Industrial on either layout."""
from . import SPLIT_OPERATIONS

if SPLIT_OPERATIONS:
    from fedot.core.operations.implementations.data_operations.decompose import (
        DecomposerClassImplementation,
    )
    from fedot.core.operations.implementations.data_operations.features_reducing import (
        KernelPCAImplementation,
        PCAImplementation,
    )
    from fedot.core.operations.implementations.data_operations.legacy_imputation import (
        ImputationImplementation,
    )
    from fedot.core.operations.implementations.data_operations.resampling import (
        ResampleImplementation,
    )
    from fedot.core.operations.implementations.data_operations.sklearn_filters import (
        IsolationForestClassImplementation,
        IsolationForestRegImplementation,
    )
    from fedot.core.operations.implementations.data_operations.tabular import (
        NormalizationImplementation,
        ScalingImplementation,
    )
    from fedot.core.operations.implementations.models.boosting import (
        FedotCatBoostClassificationImplementation,
        FedotCatBoostRegressionImplementation,
    )
    from fedot.core.operations.implementations.models.forecasting.arima import (
        STLForecastARIMAImplementation,
    )
    from fedot.core.operations.implementations.models.forecasting.statsmodels import (
        AutoRegImplementation,
        ExpSmoothingImplementation,
    )
else:
    from fedot.core.operations.evaluation.operation_implementations.data_operations.decompose import (
        DecomposerClassImplementation,
    )
    from fedot.core.operations.evaluation.operation_implementations.data_operations.features_reducing import (
        PCAImplementation,
    )
    from fedot.core.operations.evaluation.operation_implementations.data_operations.sklearn_filters import (
        IsolationForestClassImplementation,
        IsolationForestRegImplementation,
    )
    from fedot.core.operations.evaluation.operation_implementations.data_operations.sklearn_imbalanced_class import (
        ResampleImplementation,
    )
    from fedot.core.operations.evaluation.operation_implementations.data_operations.sklearn_transformations import (
        ImputationImplementation,
        KernelPCAImplementation,
        NormalizationImplementation,
        ScalingImplementation,
    )
    from fedot.core.operations.evaluation.operation_implementations.models.boostings_implementations import (
        FedotCatBoostClassificationImplementation,
        FedotCatBoostRegressionImplementation,
    )
    from fedot.core.operations.evaluation.operation_implementations.models.ts_implementations.arima import (
        STLForecastARIMAImplementation,
    )
    from fedot.core.operations.evaluation.operation_implementations.models.ts_implementations.statsmodels import (
        AutoRegImplementation,
        ExpSmoothingImplementation,
    )

__all__ = (
    "AutoRegImplementation",
    "DecomposerClassImplementation",
    "ExpSmoothingImplementation",
    "FedotCatBoostClassificationImplementation",
    "FedotCatBoostRegressionImplementation",
    "ImputationImplementation",
    "IsolationForestClassImplementation",
    "IsolationForestRegImplementation",
    "KernelPCAImplementation",
    "NormalizationImplementation",
    "PCAImplementation",
    "ResampleImplementation",
    "STLForecastARIMAImplementation",
    "ScalingImplementation",
)
