"""Behaviour required from patched current and pristine candidate FEDOT."""
from dataclasses import replace
from unittest.mock import Mock

import fedot
import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from fedot.core.data.merge.data_merger import TensorDataMerger
from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.operations.model import Model
from fedot.core.pipelines.pipeline_builder import PipelineBuilder
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum


@pytest.mark.parametrize('classes', [2, 3])
@pytest.mark.parametrize('operation,model', [('logit', LogisticRegression), ('dt', DecisionTreeClassifier)])
@pytest.mark.parametrize('output_mode', ['labels', 'full_probs'])
def test_native_classifiers_preserve_tensor_contract_and_match_sklearn(classes, operation, model, output_mode):
    x = np.random.default_rng(11).normal(size=(60, 4)).astype('float32')
    y = np.arange(60) % classes
    data = fedot.create_data(x, target=y, task='classification')
    features_before, target_before = data.features.clone(), data.target.clone()
    pipeline = PipelineBuilder().add_node(operation, params={'random_state': 7}).build()
    pipeline.fit(data)
    prediction_input = replace(data, target=None, state='predict')
    output = pipeline.predict(prediction_input, output_mode=output_mode)
    reference = model(random_state=7).fit(x, y)
    expected = reference.predict(x) if output_mode == 'labels' else reference.predict_proba(x)
    np.testing.assert_allclose(output.predict.detach().numpy().squeeze(), expected, rtol=1e-5, atol=1e-6)
    assert output.idx.tolist() == data.idx.tolist()
    assert output.task == data.task
    assert output.predict.device == data.device
    assert output.target is None
    torch.testing.assert_close(data.features, features_before)
    torch.testing.assert_close(data.target, target_before)


def branch(indices, features):
    return TensorData(task=Task(TaskTypesEnum.classification), data_type=DataTypesEnum.table,
                      idx=np.asarray(indices), features=torch.as_tensor(features, dtype=torch.float32),
                      target=torch.tensor([1, 0, 1]))


@pytest.mark.parametrize('indices', [[9, 2, 7], ['z', 'a', 'm']])
def test_aligned_fusion_keeps_non_sorted_index_feature_target_correspondence(indices):
    left, right = branch(indices, [[10], [20], [30]]), branch(indices, [[11, 12], [21, 22], [31, 32]])
    result = TensorDataMerger([left, right]).merge()
    np.testing.assert_array_equal(result.idx, indices)
    torch.testing.assert_close(result.features, torch.tensor([[10., 11., 12.], [20., 21., 22.], [30., 31., 32.]]))
    torch.testing.assert_close(result.target, left.target)
    assert result.predict is None
    torch.testing.assert_close(left.features, torch.tensor([[10.], [20.], [30.]]))


@pytest.mark.parametrize('node_id', [None, '', 'tree'])
def test_prediction_cache_needs_a_real_node_id(node_id):
    x = np.arange(60, dtype='float32').reshape(20, 3)
    data = fedot.create_data(x, target=np.arange(20) % 2, task='classification')
    model = Model('dt')
    cache = Mock()
    cache.load_node_prediction.return_value = None
    fitted, _ = model.fit(None, data, predictions_cache=cache, fold_id=2, descriptive_id=node_id)
    model.predict(fitted, replace(data, target=None), predictions_cache=cache,
                  fold_id=2, descriptive_id=node_id)
    for method in (cache.load_node_prediction, cache.save_node_prediction):
        if not node_id:
            method.assert_not_called()
        else:
            assert len(method.call_args_list) == 2
            assert [call.kwargs['is_fit'] for call in method.call_args_list] == [True, False]
            assert all(call.args[0].split('|')[0] == node_id and call.args[2] == 2
                       for call in method.call_args_list)
