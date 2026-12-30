"""FEDOT base imports; expose the same names to Industrial on either layout."""
from . import SPLIT_OPERATIONS

if SPLIT_OPERATIONS:
    from fedot.core.operations.strategies.base import (
        EvaluationStrategy,
    )
else:
    from fedot.core.operations.evaluation.evaluation_interfaces import (
        EvaluationStrategy,
    )

__all__ = (
    "EvaluationStrategy",
    "convert_to_multivariate_model",
)


def convert_to_multivariate_model(sklearn_model, train_data):
    """Fit the legacy multi-output adapter for the Industrial preprocessing path."""
    from fedot.core.repository.tasks import TaskTypesEnum
    from sklearn.multioutput import MultiOutputClassifier, MultiOutputRegressor

    task = train_data.task.task_type
    if task == TaskTypesEnum.classification:
        wrapper = MultiOutputClassifier
    elif task in (TaskTypesEnum.regression, TaskTypesEnum.ts_forecasting):
        wrapper = MultiOutputRegressor
    else:
        raise ValueError(f"Multi-output prediction is unsupported for {task}")
    return wrapper(sklearn_model).fit(train_data.features, train_data.target)
