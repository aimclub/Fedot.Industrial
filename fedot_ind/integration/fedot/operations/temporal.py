"""FEDOT temporal imports; expose the same names to Industrial on either layout."""
from . import SPLIT_OPERATIONS

if SPLIT_OPERATIONS:
    from fedot.core.operations.implementations.data_operations.ts_transformations import (
        ExogDataTransformationImplementation,
        GaussianFilterImplementation,
        LaggedTransformationImplementation,
        TsSmoothingImplementation,
        transform_features_and_target_into_lagged,
    )
else:
    from fedot.core.operations.evaluation.operation_implementations.data_operations.ts_transformations import (
        ExogDataTransformationImplementation,
        GaussianFilterImplementation,
        LaggedTransformationImplementation,
        TsSmoothingImplementation,
        transform_features_and_target_into_lagged,
    )

__all__ = (
    "ExogDataTransformationImplementation",
    "GaussianFilterImplementation",
    "LaggedTransformationImplementation",
    "TsSmoothingImplementation",
    "transform_features_and_target_into_lagged",
)
