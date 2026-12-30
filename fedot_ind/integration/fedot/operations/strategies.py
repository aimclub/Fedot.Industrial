"""FEDOT strategies imports; expose the same names to Industrial on either layout."""
from . import SPLIT_OPERATIONS

if SPLIT_OPERATIONS:
    from fedot.core.repository.operation_implementation import StrategyReference
    from fedot.core.operations.strategies.models.forecasting import (
        ForecastingStrategy as FedotTsForecastingStrategy,
    )
    from fedot.core.operations.strategies.models.sklearn import (
        SklearnClassificationStrategy as SkLearnClassificationStrategy,
        SklearnRegressionStrategy as SkLearnRegressionStrategy,
    )
else:
    from fedot.core.operations.evaluation.classification import (
        SkLearnClassificationStrategy,
    )
    from fedot.core.operations.evaluation.regression import (
        SkLearnRegressionStrategy,
    )
    from fedot.core.operations.evaluation.time_series import (
        FedotTsForecastingStrategy,
    )


def resolve_strategy(strategy):
    if SPLIT_OPERATIONS and isinstance(strategy, StrategyReference):
        return strategy.load()
    return strategy


__all__ = (
    "resolve_strategy",
    "FedotTsForecastingStrategy",
    "SkLearnClassificationStrategy",
    "SkLearnRegressionStrategy",
)
