"""Fit two explicit Riemann feature graphs on a small synthetic panel."""

import json
from dataclasses import replace
from functools import partial

import numpy as np
import torch
from fedot import create_data
from fedot.core.pipelines.pipeline_builder import PipelineBuilder
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import TaskTypesEnum
from fedot.extensions import ExtensionManifest, ExternalModelSpec, ModelCapabilities, extension_scope
from sklearn.linear_model import LogisticRegression, Ridge

from fedot_ind.integration.fedot.extensions import industrial_extension_scope


def _linear_estimator(estimator, params):
    return estimator(**params)


def _linear_models():
    cases = (
        ("riemann_demo_logreg", LogisticRegression, TaskTypesEnum.classification),
        ("riemann_demo_ridge", Ridge, TaskTypesEnum.regression),
    )
    return ExtensionManifest(
        "industrial_riemann_example", "1.0.0", module=__name__,
        models=tuple(ExternalModelSpec(
            name, partial(_linear_estimator, estimator), ModelCapabilities((task,), (DataTypesEnum.tabular,)),
        ) for name, estimator, task in cases),
    )


def _fit_graph(features, target, task, operations):
    data = create_data(features[:12], target=target[:12], task=task, data_type="ts", use_cache=False)
    held_out = np.array([16, 12, 14, 17, 13, 15])
    evaluation = create_data(features[held_out], task=task, data_type="ts", use_cache=False)
    evaluation = replace(evaluation, idx=torch.as_tensor(held_out), target=None, state="predict")
    views = [
        {"name": "raw", "builder": "covariance"},
        {"name": "groups", "builder": "grouped_covariance", "params": {"group_sizes": [1, 2]}},
        {"name": "spectrum", "builder": "cospectra", "params": {"window": 16}},
    ]
    graph = PipelineBuilder().add_node(operations[0], params={"views": views}).add_node(operations[1]).build()
    try:
        graph.fit(data)
        mode = "full_probs" if task == "classification" else "default"
        result = graph.predict(evaluation, output_mode=mode)
        prediction = np.asarray(result.predict)
        if not np.array_equal(result.idx, held_out) or not np.isfinite(prediction).all():
            raise RuntimeError("The pipeline did not preserve finite predictions and object identities.")
        return {"task": task, "operations": operations, "prediction_shape": tuple(prediction.shape),
                "rows": held_out.tolist()}
    finally:
        graph.unfit()


def run_example():
    """Run the classification and regression graphs without using a data archive."""
    rng = np.random.default_rng(42)
    scale = np.linspace(0.7, 2.0, 18)
    features = rng.normal(size=(len(scale), 3, 32)) * scale[:, None, None]
    with industrial_extension_scope(), extension_scope(_linear_models()):
        return (
            _fit_graph(features, np.arange(len(scale)) % 2, "classification",
                       ("riemann_torch_tangent_mdm", "riemann_demo_logreg")),
            _fit_graph(features, scale, "regression", ("riemann_torch_tangent", "riemann_demo_ridge")),
        )


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2))
