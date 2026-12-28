"""Frozen classification heads, v2 catalog order and TRAIN boundaries."""

from itertools import product

import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV

from fedot_ind.core.models.future.enums import IntervalClassifierHead, IntervalReadout
from fedot_ind.core.models.future.interval_classification import (
    CLASSIFICATION_PAIRS,
    PoolingConfig,
    fit_interval_classifier,
)
from fedot_ind.core.models.future.interval_readout import FIXED_READOUTS, IntervalFeatures, frozen_tokens
from fedot_ind.core.models.future.interval_ssl import fit_interval_fusion
from fedot_ind.core.models.future.intervals import prepare_intervals
from fedot_ind.core.models.future.local_context import prepare_local_bundle

_PAIRS = (
    *product(("combined", "ordered", "mean_max"), ("ridge", "logistic", "centroid")),
    ("uniform", "linear"),
    ("content", "linear"),
)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def test_v2_order_and_registry_coverage():
    assert CLASSIFICATION_PAIRS == _PAIRS
    assert {r for r, _ in CLASSIFICATION_PAIRS} == set(IntervalReadout)
    assert {h for _, h in CLASSIFICATION_PAIRS} == set(IntervalClassifierHead)


# Predictions recorded with c4e3c688, including non-contiguous class labels.
_EXPECTED = (
    [9, 5, 2, 5, 9, 5], [9, 9, 2, 5, 9, 5], [9, 2, 2, 5, 9, 5],
    [2, 9, 5, 5, 9, 5], [2, 9, 2, 2, 9, 5], [2, 9, 2, 5, 9, 5],
    [9, 5, 2, 5, 9, 5], [2, 9, 2, 5, 9, 2], [9, 2, 2, 5, 9, 2],
    [9, 5, 2, 5, 2, 5], [2, 2, 2, 5, 2, 5],
)


@pytest.mark.parametrize(("pair", "expected"), list(zip(_PAIRS, _EXPECTED, strict=True)))
def test_v2_predictions_and_query_isolation(pair, expected):
    data = np.random.default_rng(10).integers(-100, 101, size=(24, 16, 5))
    x = torch.from_numpy(data.astype(np.float32))
    before = torch.get_rng_state()
    model = fit_interval_classifier(x[:18], [2, 5, 9] * 6, readout=pair[0], head=pair[1])
    q = x[18:].clone()
    np.testing.assert_array_equal(model.predict(q), expected)
    q[1:] = 1e4
    assert model.predict(q)[0] == expected[0]
    np.testing.assert_array_equal(model.predict(x[18:]), expected)
    assert torch.equal(before, torch.get_rng_state())


def test_combined_scales_blocks_separately_using_only_train():
    x = torch.tensor([[[1.], [2.]], [[3.], [6.]]])
    q = torch.tensor([[[5.], [0.]]])
    features = IntervalFeatures.fit(x, "combined")
    # Query mean 2.5, maximum 5. TRAIN means [1.5, 4.5] and maxima [2, 6].
    np.testing.assert_allclose(features.transform(q), np.array([[3, -2, -1 / 3, 0.5]]) / np.sqrt(2), rtol=1e-6)


@pytest.mark.parametrize("method", FIXED_READOUTS)
def test_direct_readout_accepts_autograd_and_checks_the_original_layout(method):
    x = torch.arange(48, dtype=torch.float64).reshape(4, 3, 4).requires_grad_()
    q = x[:2] + 1
    features = IntervalFeatures.fit(x, method)
    fitted, train = IntervalFeatures.fit_transform(x, method)
    np.testing.assert_array_equal(train, features.transform(x))
    np.testing.assert_array_equal(fitted.transform(q), features.transform(q))
    expected = IntervalFeatures.fit(x.detach(), method).transform(q.detach())
    np.testing.assert_array_equal(features.transform(q), expected)
    assert x.requires_grad and q.requires_grad and x.grad is None
    # Same flattened width or same channel count can hide a changed interval layout.
    for invalid in (q.reshape(2, 4, 3), q[:, :1]):
        with pytest.raises(ValueError, match="width"):
            features.transform(invalid)


def test_direct_readout_validates_fit_and_transform():
    x = torch.ones(2, 3, 4)
    features = IntervalFeatures.fit(x, "ordered")
    for invalid in (x[:0], x[:, 0], x * torch.nan, x * torch.inf):
        with pytest.raises(ValueError):
            IntervalFeatures.fit(invalid, "ordered")
        with pytest.raises(ValueError):
            features.transform(invalid)
    with pytest.raises(TypeError):
        IntervalFeatures.fit(x.long(), "ordered")
    with pytest.raises(TypeError):
        features.transform(x.long())


def test_freezing_only_detaches_and_preserves_storage(monkeypatch):
    x = torch.ones(2, 3, 4, requires_grad=True)

    def unexpected_cpu(*args, **kwargs):
        pytest.fail("Freezing must not request a CPU transfer")

    monkeypatch.setattr(torch.Tensor, "cpu", unexpected_cpu)
    frozen = frozen_tokens(x)
    assert frozen.device == x.device and frozen.data_ptr() == x.data_ptr()
    assert not frozen.requires_grad and x.requires_grad


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_heads_accept_tensor_labels_and_keep_pooling_on_token_device(device):
    x = torch.arange(48, device=device, dtype=torch.float32).reshape(6, 4, 2).requires_grad_()
    labels = torch.tensor([0, 1, 0, 1, 0, 1], device=device)
    pooled = fit_interval_classifier(x, labels, readout="content", head="linear")
    assert all(t.device == x.device for t in (*pooled.model.parameters(), *pooled.model.buffers()))
    fixed = fit_interval_classifier(x, labels)
    for model in (fixed, pooled):
        assert isinstance(model.predict(x), np.ndarray)
    assert x.grad is None


@pytest.mark.parametrize("pair", CLASSIFICATION_PAIRS)
def test_single_class_is_constant_for_every_valid_pair(pair):
    x = torch.zeros(1, 3, 2)
    model = fit_interval_classifier(x, ["only"], readout=pair[0], head=pair[1])
    np.testing.assert_array_equal(model.predict(x.expand(2, -1, -1)), ["only", "only"])


def test_logistic_uses_only_available_classes_and_examples():
    x = torch.randn((6, 4, 2), generator=torch.Generator().manual_seed(3))
    rare = fit_interval_classifier(x, [0, 1, 1, 1, 1, 1], head="logistic")
    assert isinstance(rare.model, LogisticRegression) and rare.model.C == 10
    cv = fit_interval_classifier(x, [0, 1, 1, 1, 1, 0], head="logistic", seed=17)
    assert isinstance(cv.model, LogisticRegressionCV)
    assert cv.model.cv.n_splits == 2 and cv.model.cv.random_state == 17


@pytest.mark.parametrize("readout", ["uniform", "content"])
def test_pooling_settings_and_local_rng(readout, monkeypatch):
    x = torch.randn((8, 4, 3), generator=torch.Generator().manual_seed(7))
    before = torch.get_rng_state()

    def weights(config=None, fold_seed=42):
        fitted = fit_interval_classifier(
            x, [2, 9] * 4, readout=readout, head="linear", seed=fold_seed, pooling_config=config,
        )
        return fitted.model.classifier.weight.detach()

    original = weights()
    assert torch.equal(original, weights(PoolingConfig(seed=42, max_iter=45, l2=0.01), fold_seed=103))
    assert not torch.equal(original, weights(PoolingConfig(l2=1.0)))
    assert not torch.equal(original, weights(PoolingConfig(max_iter=1)))

    # Control the entropy source so the random mode can be tested without probabilistic assertions.
    seeds = iter([17, 103])
    monkeypatch.setattr("fedot_ind.core.models.future.interval_classification.randbits", lambda bits: next(seeds))
    random_config = PoolingConfig(seed=None, max_iter=1, l2=0)
    first, second = weights(random_config), weights(random_config)
    assert torch.equal(first, weights(PoolingConfig(seed=17, max_iter=1, l2=0)))
    assert torch.equal(second, weights(PoolingConfig(seed=103, max_iter=1, l2=0)))
    assert not torch.equal(first, second)
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("field, value", [
    ("seed", True), ("seed", 0.5), ("seed", 2**64), ("seed", -(2**63) - 1),
    ("max_iter", False), ("max_iter", 0), ("max_iter", 1.5),
    ("l2", True), ("l2", -1), ("l2", np.nan), ("l2", np.inf),
])
def test_invalid_pooling_config(field, value):
    with pytest.raises(ValueError, match=field):
        PoolingConfig(**{field: value})


def test_invalid_pooling_options_rejected_before_single_class_fallback():
    x = torch.ones(1, 3, 2)
    with pytest.raises(ValueError, match="linear"):
        fit_interval_classifier(x, [1], pooling_config=PoolingConfig())
    with pytest.raises(TypeError, match="PoolingConfig"):
        fit_interval_classifier(x, [1], readout="content", head="linear", pooling_config={})


def test_heads_leave_fused_tokens_and_encoder_untouched():
    x = torch.randn((12, 61), generator=torch.Generator().manual_seed(9))
    visible = torch.ones_like(x, dtype=torch.bool)
    fitted = fit_interval_fusion(x[:10], visible[:10], range(8), [8, 9], tokenizer="lags", family="film", epochs=1)
    bundle = prepare_local_bundle(prepare_intervals(x, visible), fitted.tokenizer)
    fusion = fitted.fusion
    before = {k: v.clone() for k, v in fusion.state_dict().items()}
    fusion.zero_grad(set_to_none=True)
    tokens = fusion(bundle)
    snapshot = tokens.detach().clone()
    labeled = [8, 4, 0, 3, 6, 2]
    for readout, head in CLASSIFICATION_PAIRS:
        model = fit_interval_classifier(tokens[labeled], ["a", "b"] * 3, readout=readout, head=head)
        assert set(model.predict(tokens[10:])) <= {"a", "b"}
    assert all(p.grad is None for p in fusion.parameters())
    assert not fusion.training
    assert all(torch.equal(before[k], v) for k, v in fusion.state_dict().items())
    assert torch.equal(tokens, snapshot) and torch.equal(fusion(bundle), snapshot)


@pytest.mark.parametrize("pair", [
    ("uniform", "ridge"), ("ordered", "linear"), ("invalid", "logistic"), ("content", "invalid"),
])
def test_invalid_pair_rejected_even_for_one_class(pair):
    with pytest.raises(ValueError):
        fit_interval_classifier(torch.ones(1, 2, 3), [0], readout=pair[0], head=pair[1])


def test_rejects_misaligned_or_invalid_inputs():
    x = torch.ones(2, 4, 3)
    for invalid in (x[:0], x[:, 0], x * torch.nan):
        with pytest.raises(ValueError):
            fit_interval_classifier(invalid, [0, 1])
    with pytest.raises(TypeError):
        fit_interval_classifier(x.long(), [0, 1])
    for labels in ([0], [[0], [1]], [0.1, 0.5]):
        with pytest.raises(ValueError):
            fit_interval_classifier(x, labels)
    model = fit_interval_classifier(x, [0, 0])
    with pytest.raises(ValueError, match="width"):
        model.predict(x.reshape(2, 3, 4))
