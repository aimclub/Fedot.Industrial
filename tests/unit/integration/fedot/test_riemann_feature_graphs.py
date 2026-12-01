import numpy as np
import pytest
from fedot import create_data
from fedot.core.pipelines.pipeline_builder import PipelineBuilder
from fedot.core.repository.tasks import TaskTypesEnum
from fedot.extensions import ExtensionContractError

from benchmark.industrial.examples.riemann_feature_suite import run_example
from fedot_ind.integration.fedot.extensions import build_industrial_extension_manifest, industrial_extension_scope
from fedot_ind.integration.fedot.extensions.discovery import default_industrial_available_operations


def test_riemann_features_are_explicit_and_respect_task_boundaries():
    transforms = {spec.name: spec for spec in build_industrial_extension_manifest().transforms}
    tangent = transforms["riemann_torch_tangent"].capabilities
    supervised = transforms["riemann_torch_tangent_mdm"].capabilities
    assert set(tangent.tasks) == {TaskTypesEnum.classification, TaskTypesEnum.regression}
    assert supervised.tasks == (TaskTypesEnum.classification,)
    assert tangent.requires_fit and not tangent.requires_target
    assert supervised.requires_fit and supervised.requires_target
    assert "riemann_extractor" in transforms
    for task in ("classification", "regression"):
        assert not {"riemann_torch_tangent", "riemann_torch_tangent_mdm"}.intersection(
            default_industrial_available_operations(task)
        )


def test_real_riemann_classification_and_regression_graphs_predict_in_input_order():
    classification, regression = run_example()
    assert classification["operations"] == ("riemann_torch_tangent_mdm", "riemann_demo_logreg")
    assert classification["prediction_shape"] == (6, 2)
    assert regression["operations"] == ("riemann_torch_tangent", "riemann_demo_ridge")
    assert regression["prediction_shape"] in ((6,), (6, 1))
    assert classification["rows"] == regression["rows"] == [16, 12, 14, 17, 13, 15]


def test_task_mismatch_is_rejected_when_fitting_the_class_distance_node():
    x = np.arange(60.0).reshape(5, 3, 4)
    data = create_data(x, target=np.arange(5.0), task="regression", data_type="ts", use_cache=False)
    with industrial_extension_scope():
        graph = PipelineBuilder().add_node("riemann_torch_tangent_mdm").build()
        with pytest.raises(ExtensionContractError) as error:
            graph.fit(data)
        assert error.value.code == "unsupported_task"
