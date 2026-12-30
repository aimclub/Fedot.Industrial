"""These checks must run on both profiles; an import failure is not a skip."""
from importlib import import_module

import pytest


@pytest.mark.parametrize("module", [
    "fedot_ind.api.main",
    "fedot_ind.core.repository.model_repository",
    "fedot_ind.core.operation.interfaces.forecasting_runtime_strategy",
    "fedot_ind.core.operation.interfaces.detection_runtime_strategy",
    "fedot_ind.core.operation.interfaces.neural_forecasting_strategy",
    "fedot_ind.core.models.detection.anomaly_detector",
])
def test_public_runtime_modules_are_importable(module):
    assert import_module(module).__name__ == module


def test_registration_restores_previous_state():
    from fedot.extensions import get_registered_extensions
    from fedot_ind.integration.fedot.extensions import industrial_extension_scope

    before = get_registered_extensions()
    with industrial_extension_scope():
        assert get_registered_extensions()
    assert get_registered_extensions() == before


def test_exclusions_do_not_require_removed_implementations():
    from fedot_ind.core.repository.excluded import TEMPORARY_EXCLUDED

    assert {"knn", "knnreg", "label_encoding", "one_hot_encoding"} <= set().union(*TEMPORARY_EXCLUDED.values())


def test_strategy_resolution_preserves_feature_contract():
    from fedot_ind.core.optimizer.graph_validation.adapters import _preserves_tensor_features
    from fedot_ind.integration.fedot.operations import SPLIT_OPERATIONS
    from fedot_ind.integration.fedot.operations.strategies import SkLearnRegressionStrategy

    strategy = SkLearnRegressionStrategy
    if SPLIT_OPERATIONS:
        from fedot.core.repository.operation_implementation import StrategyReference

        strategy = StrategyReference(strategy.__module__, strategy.__name__)
    assert _preserves_tensor_features({"supported_strategies": strategy})
    assert not _preserves_tensor_features({"supported_strategies": object()})
