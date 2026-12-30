"""FEDOT interfaces imports; expose the same names to Industrial on either layout."""
from . import SPLIT_OPERATIONS

if SPLIT_OPERATIONS:
    from fedot.core.operations.implementations.base import (
        DataOperationImplementation,
        ModelImplementation,
    )
else:
    from fedot.core.operations.evaluation.operation_implementations.implementation_interfaces import (
        DataOperationImplementation,
        ModelImplementation,
    )

__all__ = (
    "DataOperationImplementation",
    "ModelImplementation",
)
