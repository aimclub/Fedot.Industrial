from types import SimpleNamespace

import numpy as np

from fedot_ind.core.operation.transformation.representation.tabular.tabular_extractor import TabularExtractor


def test_default_pipeline_fits_once_and_preserves_a_single_score_row(monkeypatch):
    from fedot_ind.core.kernel_learning.generators.base import to_fedot_input_data
    from fedot_ind.core.operation.transformation.representation.tabular import tabular_extractor as module
    from fedot_ind.integration.fedot.compatibility import TensorData

    calls = []

    class Pipeline:
        def fit(self, data):
            assert isinstance(data, TensorData) and data.target is not None
            calls.append('fit')
            return SimpleNamespace(features=data.features, predict=None)

        def predict(self, data):
            assert isinstance(data, TensorData) and data.target is None
            calls.append('predict')
            return SimpleNamespace(features=data.features[:, 0], predict=None)

    head = SimpleNamespace(parameters={})
    template = SimpleNamespace(heads=[head], build=Pipeline)
    monkeypatch.setattr(module, 'KERNEL_BASELINE_FEATURE_GENERATORS', {'quantile_extractor': template})
    extractor = TabularExtractor({'reduce_dimension': False})
    x = np.arange(40, dtype=float).reshape(4, 1, 10)
    features = extractor._transform(to_fedot_input_data(x, [0, 1, 0, 1]))
    held_out = extractor._transform(to_fedot_input_data(x[:1]))
    assert calls == ['fit', 'predict'] and not head.parameters
    assert features.shape == (4, 10)
    np.testing.assert_array_equal(held_out, features[:1])


def test_nested_basis_parameters_match_fedot_contract():
    from copy import deepcopy

    from fedot.extensions.contracts import unwrap_extension_result
    from fedot.extensions.parameter_rules import resolve_extension_params
    from fedot.extensions.runtime_rules import require_extension_spec
    from fedot_ind.core.repository.constanst_repository import KERNEL_BASELINE_FEATURE_GENERATORS
    from fedot_ind.integration.fedot.extensions import industrial_extension_scope

    with industrial_extension_scope():
        for template in KERNEL_BASELINE_FEATURE_GENERATORS.values():
            for node in deepcopy(template).build().nodes:
                name = node.operation.operation_type
                spec = require_extension_spec(name)
                params = unwrap_extension_result(resolve_extension_params(spec, node.parameters))
                if name.endswith('_basis'):
                    assert params['use_cache'] is False
                if name == 'eigen_basis':
                    assert params['window_size'] == 20 and params['rank_regularization'] == 'knee_point'


def test_tabular_reducer_pads_short_transform_features_to_fitted_width():
    extractor = TabularExtractor({'reduce_dimension': True})
    train_features = np.array([
        [1.0, 0.0, 0.0, 0.5],
        [0.0, 1.0, 0.0, 0.2],
        [0.0, 0.0, 1.0, 0.1],
        [1.0, 1.0, 0.0, 0.3],
    ])
    train_target = np.array([0, 1, 0, 1])

    train_reduced = extractor._reduce_dim(train_features, train_target)
    test_reduced = extractor._reduce_dim(np.array([[1.0, 0.0], [0.0, 1.0]]), None)

    assert test_reduced.shape[0] == 2
    assert test_reduced.shape[1] == train_reduced.shape[1]
    assert extractor.feature_alignment_ == {
        'expected_width': 4,
        'actual_width': 2,
        'action': 'padded',
    }


def test_tabular_reducer_truncates_wide_transform_features_to_fitted_width():
    extractor = TabularExtractor({'reduce_dimension': True})
    train_features = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
    ])

    train_reduced = extractor._reduce_dim(train_features, np.array([0, 1, 0, 1]))
    test_reduced = extractor._reduce_dim(np.array([[1.0, 0.0, 0.0, 3.0, 4.0]]), None)

    assert test_reduced.shape[0] == 1
    assert test_reduced.shape[1] == train_reduced.shape[1]
    assert extractor.feature_alignment_ == {
        'expected_width': 3,
        'actual_width': 5,
        'action': 'truncated',
    }
