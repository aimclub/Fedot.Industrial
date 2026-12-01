import pickle

import numpy as np
import pytest
import torch
from pyriemann.estimation import CoSpectra, Covariances, Shrinkage
from pyriemann.tangentspace import TangentSpace

from fedot_ind.core.operation.transformation.representation.manifold.multi_view import (
    MultiViewRiemannFeatures, classification_riemann_features,
)


RAW = {"name": "raw", "builder": "covariance"}
GROUPED = {"name": "groups", "builder": "grouped_covariance", "params": {"group_sizes": [1, 2]}}
SPECTRAL = {"name": "frequency", "builder": "cospectra", "weight": 4.0, "shrinkage": 0.0, "params": {"window": 8}}


@pytest.fixture
def panel():
    return np.random.default_rng(41).normal(size=(6, 3, 24))


def test_tangent_columns_match_independent_raw_grouped_and_spectral_references(panel):
    signals = panel * 1.25
    shrinkage = Shrinkage(shrinkage=0.1)
    covariance = Covariances(estimator="scm")
    train_cov = shrinkage.fit_transform(covariance.fit_transform(panel))
    predict_cov = shrinkage.transform(covariance.transform(signals))
    raw = TangentSpace(metric="euclid").fit(train_cov).transform(predict_cov)

    # Shrinkage preserves the same trace target for all blocks in the grouped view.
    grouped = []
    for dims in (slice(0, 1), slice(1, 3)):
        grouped.append(TangentSpace(metric="euclid").fit(train_cov[:, dims, dims])
                       .transform(predict_cov[:, dims, dims]))
    grouped = np.concatenate(grouped, axis=1) / np.sqrt(2.0)

    cospectra = CoSpectra(window=8)
    train_spectra = cospectra.fit_transform(panel)
    predict_spectra = cospectra.transform(signals)
    n_bins = train_spectra.shape[-1]
    spectral = np.concatenate([
        TangentSpace(metric="euclid").fit(train_spectra[..., i]).transform(predict_spectra[..., i])
        for i in range(n_bins)
    ], axis=1) * np.sqrt(4.0 / n_bins)

    transform = MultiViewRiemannFeatures({"views": [RAW, GROUPED, SPECTRAL], "tangent_metric": "euclid"}).fit(panel)
    np.testing.assert_allclose(transform.transform(signals), np.column_stack((raw, grouped, spectral)),
                               rtol=1e-7, atol=1e-8)


def test_class_distances_use_sorted_train_labels_and_weighted_block_norms(panel):
    labels = np.array(["cat", "Dog", "cat", "Dog", "cat", "Dog"])
    transform = classification_riemann_features(
        {"views": [RAW, {**GROUPED, "weight": 3.0}], "tangent_metric": "euclid", "mdm_metric": "euclid"}
    ).fit(panel, labels)
    result = transform.transform(panel)
    np.testing.assert_array_equal(transform.classes_, ["Dog", "cat"])
    covariances = Shrinkage(shrinkage=0.1).fit_transform(Covariances(estimator="scm").fit_transform(panel))
    expected = []
    for label in ("Dog", "cat"):
        delta = covariances - covariances[labels == label].mean(axis=0)
        dense = (delta ** 2).sum(axis=(1, 2))
        groups = delta[:, 0, 0] ** 2 + (delta[:, 1:, 1:] ** 2).sum(axis=(1, 2))
        expected.append(np.sqrt(dense + 1.5 * groups))
    np.testing.assert_allclose(result[:, -2:], np.column_stack(expected), rtol=1e-7, atol=1e-8)


def test_product_median_is_not_the_pair_of_component_medians():
    covariance_pairs = np.array([[1.0, 1.0], [3.0, 1.0], [1.0, 3.0]])
    values = np.sqrt(covariance_pairs)
    signals = np.stack((-values, values), axis=2)
    transform = MultiViewRiemannFeatures({
        "views": [{"name": "scalars", "builder": "grouped_covariance",
                   "params": {"group_sizes": [1, 1]}, "shrinkage": 0.0}],
        "tangent_metric": "euclid",
        "centroid_type": "median",
        "centroid_params": {"median_tol": 1e-11, "median_max_iter": 150},
    })
    # The Fermat point of this right isosceles triangle is not a sample.
    median = 2.0 - 1.0 / np.sqrt(3.0)
    np.testing.assert_allclose(transform.fit_transform(signals), (covariance_pairs - median) / np.sqrt(2.0),
                               rtol=1e-7, atol=1e-8)


def test_class_medians_preserve_dense_and_frequency_references_through_round_trip(panel):
    features = panel[[0, 0, 5, 5]]
    labels = [8, 8, 2, 2]
    transform = classification_riemann_features({
        "views": [SPECTRAL, RAW], "tangent_metric": "euclid", "mdm_metric": "euclid",
        "centroid_type": "median", "torch_dtype": "float32",
    })
    fitted = transform.fit_transform(features, labels)
    assert fitted.dtype == torch.float32
    classes = transform.classes_
    np.testing.assert_array_equal(classes, [2, 8])
    assert (fitted[[0, 1], -2] > 0).all() and (fitted[[2, 3], -1] > 0).all()
    torch.testing.assert_close(fitted[[0, 1], -1], torch.zeros(2), atol=1e-7, rtol=0)
    torch.testing.assert_close(fitted[[2, 3], -2], torch.zeros(2), atol=1e-7, rtol=0)
    restored = pickle.loads(pickle.dumps(transform))
    torch.testing.assert_close(restored.transform(panel), transform.transform(panel))


def test_transform_preserves_order_and_failed_refit_keeps_previous_centres(panel, monkeypatch):
    transform = MultiViewRiemannFeatures({"views": [RAW, SPECTRAL]})
    with pytest.raises(ValueError, match="fitted"):
        transform.transform(panel)
    original = transform._build_spd
    calls = []

    def build(signals):
        calls.append(signals.shape)
        return original(signals)

    monkeypatch.setattr(transform, "_build_spd", build)
    fitted = transform.fit_transform(panel)
    assert len(calls) == 1
    assert transform.classes_ is None
    order = [4, 1, 0]
    torch.testing.assert_close(transform.transform(panel[order]), fitted[order])
    with pytest.raises(ValueError, match="time dimension"):
        transform.fit(panel[..., :7])
    torch.testing.assert_close(transform.transform(panel), fitted)
    with pytest.raises(ValueError, match="channels"):
        transform.transform(panel[:, :2])


@pytest.mark.parametrize("panel", [
    np.empty((0, 3, 4)), np.empty((2, 0, 4)), np.ones((2, 3, 1)),
    np.zeros((2, 3)), np.full((2, 3, 4), np.nan), np.full((2, 3, 4), 1j),
])
def test_invalid_panels_are_rejected(panel):
    with pytest.raises(ValueError, match="objects|finite|real-valued"):
        MultiViewRiemannFeatures({"views": [RAW]}).fit(panel)


@pytest.mark.parametrize(("params", "error"), [
    ({}, "at least one"),
    ({"views": [RAW, RAW]}, "unique"),
    ({"views": [{**RAW, "weight": 0}]}, "weight"),
    ({"views": [{**RAW, "name": "", "shrinkage": 0.5}]}, "unique"),
    ({"views": [{**RAW, "builder": "unknown"}]}, "Unknown SPD builder"),
    ({"views": [{**RAW, "params": {"estimator": "mcd"}}]}, "native Torch"),
    ({"views": [RAW], "torch_dtype": "int32"}, "torch_dtype"),
    ({"views": [RAW], "torch_device": "meta"}, "only CPU and CUDA"),
    ({"views": [RAW], "centroid_params": {"max_iter": 0}}, "positive"),
    ({"views": [RAW], "centroid_params": {"not_a_parameter": 0.5}}, "Unsupported centroid"),
])
def test_invalid_configs_are_rejected_without_fitting(params, error):
    with pytest.raises(ValueError, match=error):
        MultiViewRiemannFeatures(params)


@pytest.mark.parametrize("labels", [None, np.zeros((6, 2)), [0, 1], [1, 0, 0, 0, 1, np.nan]])
def test_class_distances_require_one_valid_training_label_per_row(panel, labels):
    with pytest.raises(ValueError, match="label"):
        classification_riemann_features({"views": [RAW]}).fit(panel, labels)


def test_cuda_request_is_not_silently_run_on_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA device"):
        MultiViewRiemannFeatures({"views": [RAW], "torch_device": "cuda:0"})
