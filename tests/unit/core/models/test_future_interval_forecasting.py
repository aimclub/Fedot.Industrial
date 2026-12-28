"""Reference forecasts and data boundaries for frozen interval heads."""

from itertools import product

import numpy as np
import pytest
import torch

from fedot_ind.core.models.future.enums import IntervalForecastHead, IntervalForecastProtocol, IntervalReadout
from fedot_ind.core.models.future.interval_classification import fit_interval_classifier
from fedot_ind.core.models.future.interval_forecasting import (
    FORECAST_PAIRS,
    ForecastConfig,
    fit_interval_forecaster,
    restore_forecast_rows,
)
from fedot_ind.core.models.future.interval_ssl import fit_interval_fusion
from fedot_ind.core.models.future.intervals import prepare_intervals
from fedot_ind.core.models.future.local_context import prepare_local_bundle


@pytest.fixture
def data():
    rng = np.random.default_rng(77)
    train = torch.from_numpy(rng.integers(-6, 7, size=(12, 4, 2)).astype(np.float64))
    query = torch.from_numpy(rng.integers(-6, 7, size=(2, 4, 2)).astype(np.float64))
    prefix = torch.tensor([[0., 2., 0., 2.]], dtype=torch.float64).repeat(12, 1)
    suffix = torch.from_numpy(rng.integers(-5, 6, size=(12, 3)).astype(np.float64))
    suffix[0] += 20  # One outlier across the entire horizon.
    observed = torch.tensor([[2., 6., 2., 6.], [3., 3., 3., 3.]], dtype=torch.float64)
    return train, prefix, suffix, query, observed


def test_v2_forecast_catalog_and_defaults(data):
    train, prefix, suffix, *_ = data
    assert FORECAST_PAIRS == tuple(product(("combined", "ordered"), ("huber_ridge", "ridge")))
    assert {head for _, head in FORECAST_PAIRS} == set(IntervalForecastHead)
    joint = fit_interval_forecaster(train, prefix, suffix)
    history = fit_interval_forecaster(train, prefix, suffix, protocol=IntervalForecastProtocol.history)
    assert joint.features.method is IntervalReadout.combined
    assert history.features.method is IntervalReadout.ordered
    assert history.model.alpha == pytest.approx(0.01 * len(train))


def test_forecast_config_controls_penalty_and_reweighting(data):
    train, prefix, suffix, q, observed = data
    config = ForecastConfig(regularization=2, huber_cutoff=0.5, huber_iterations=1)
    model = fit_interval_forecaster(train, prefix, suffix, protocol="history", head="huber_ridge", config=config)
    assert model.model.alpha == pytest.approx(0.02 * len(train))
    for alternative in (ForecastConfig(2, 1.345, 1), ForecastConfig(2, 0.5, 6)):
        other = fit_interval_forecaster(
            train, prefix, suffix, protocol="history", head="huber_ridge", config=alternative,
        )
        assert not np.allclose(model.predict(q, observed), other.predict(q, observed))


# c4e3c688, float64. Query two is flat in both protocols.
@pytest.mark.parametrize("protocol,readout,head,expected", [
    ("joint", "combined", "huber_ridge", [1.93689499, 2.36404736, -2.39159795]),
    ("joint", "combined", "ridge", [2.28197479, 2.63507630, -2.00767962]),
    ("joint", "ordered", "huber_ridge", [0.66417308, 2.30263065, -1.93978193]),
    ("joint", "ordered", "ridge", [0.68211897, 2.39506989, -1.89813210]),
    ("history", "combined", "huber_ridge", [13.60945472, 7.86911923, -4.85805956]),
    ("history", "combined", "ridge", [12.29013006, 6.85488414, -5.92195620]),
    ("history", "ordered", "huber_ridge", [1.83422288, 6.46610201, -3.38132140]),
    ("history", "ordered", "ridge", [-0.12340636, 5.10136332, -4.87447200]),
])
def test_v2_forecasts_and_query_isolation(data, protocol, readout, head, expected):
    train, prefix, suffix, q, observed = data
    model = fit_interval_forecaster(train, prefix, suffix, protocol=protocol, readout=readout, head=head)
    pred = model.predict(q, observed)
    assert pred.shape == (2, 3)
    np.testing.assert_allclose(pred[0], expected, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(pred[1], [0.] * 3 if protocol == "joint" else [3.] * 3)
    q[1] += 1000
    observed[1] = observed[0] * 100
    np.testing.assert_allclose(model.predict(q, observed)[0], expected, rtol=1e-6, atol=1e-7)


def test_joint_scales_all_train_prefixes_but_ignores_ineligible_targets(data):
    train, prefix, suffix, q, observed = data
    prefix[0] = 3
    a = fit_interval_forecaster(train, prefix, suffix)
    suffix[0] = torch.nan
    b = fit_interval_forecaster(train, prefix, suffix)
    np.testing.assert_array_equal(a.predict(q, observed), b.predict(q, observed))
    np.testing.assert_allclose(b.features.scalers[0].mean_, train.flatten(1).mean(0).numpy())
    observed[1] = torch.tensor([0., 0., 0., 4e-7])
    np.testing.assert_allclose(b.predict(q, observed)[1], [3e-7] * 3, atol=1e-13)


@pytest.mark.parametrize("readout,head", FORECAST_PAIRS)
@pytest.mark.parametrize("level", [100.1, 100.3])
def test_history_flat_prefix_uses_unit_training_divisor_and_zero_prediction_amplitude(readout, head, level):
    tokens = torch.zeros(4, 4, 2, dtype=torch.float32)
    prefix = torch.full((4, 48), level, dtype=torch.float32)
    model = fit_interval_forecaster(
        tokens, prefix, prefix[:, :2] + 1, protocol="history", readout=readout, head=head,
    )
    query = prefix[:2].clone()
    query[0, ::2], query[0, 1::2] = 99., 101.
    prediction = model.predict(tokens[:2], query)
    np.testing.assert_allclose(prediction[0], [101., 101.], rtol=1e-6)
    np.testing.assert_array_equal(prediction[1], prefix[1, :2].numpy())


def test_history_ignores_hidden_prefix_values_and_restores_observed_scale(data):
    train, prefix, suffix, q, observed = data
    mask = torch.ones_like(prefix, dtype=torch.bool)
    mask[:, 0] = False
    model = fit_interval_forecaster(train, prefix, suffix, visible=mask, protocol="history")
    prefix[:, 0] = torch.nan
    changed = fit_interval_forecaster(train, prefix, suffix, visible=mask, protocol="history")
    pred = model.predict(q, observed, visible=mask[:2])
    observed[:, 0] = -1e6
    np.testing.assert_array_equal(pred, changed.predict(q, observed, visible=mask[:2]))
    np.testing.assert_allclose(changed.predict(q, 2 * observed + 10, visible=mask[:2]), 2 * pred + 10)


def test_history_restores_only_missing_rows_from_fallback():
    fallback = np.array([[1., 2.], [3., 4.], [5., 6.]])
    pred = np.array([[10., 11.], [12., 13.]])
    result = restore_forecast_rows(pred, [True, False, True], fallback)
    np.testing.assert_array_equal(result, [pred[0], fallback[1], pred[1]])
    np.testing.assert_array_equal(restore_forecast_rows(pred[:0], [False] * 3, fallback), fallback)
    assert not np.shares_memory(fallback, result)
    with pytest.raises(ValueError, match="horizon"):
        restore_forecast_rows(pred[:, :1], [True, False, True], fallback)
    with pytest.raises(ValueError, match="boolean"):
        restore_forecast_rows(pred, [1, 0, 1], fallback)


@pytest.mark.parametrize("head", IntervalForecastHead)
def test_one_eligible_row_and_single_step(data, head):
    train, prefix, suffix, q, observed = data
    prefix[1:] = 0
    model = fit_interval_forecaster(train, prefix, suffix[:, :1], head=head)
    np.testing.assert_allclose(model.predict(q, observed), [[suffix[0, 0].item() - 1], [0.]])


def test_forecasting_keeps_shared_encoder_and_classifier_frozen():
    x = torch.randn(12, 61, generator=torch.Generator().manual_seed(17))
    prefix = x[:, :48]
    visible = torch.ones_like(prefix, dtype=torch.bool)
    enc = fit_interval_fusion(prefix[:10], visible[:10], range(10), tokenizer="lags", mode="initial", family="film")
    bundle = prepare_local_bundle(prepare_intervals(prefix, visible), enc.tokenizer)
    state = {k: v.clone() for k, v in enc.fusion.state_dict().items()}
    tokens = enc.fusion(bundle)
    snapshot = tokens.detach().clone()
    classifier = fit_interval_classifier(tokens[:6], [2, 9] * 3)
    before = classifier.predict(tokens[10:])
    for readout, head in FORECAST_PAIRS:
        model = fit_interval_forecaster(tokens[:10], prefix[:10], x[:10, 48:], readout=readout, head=head)
        assert model.predict(tokens[10:], prefix[10:]).shape == (2, 13)
    assert all(torch.equal(state[k], v) for k, v in enc.fusion.state_dict().items())
    assert all(p.grad is None for p in enc.fusion.parameters())
    assert not enc.fusion.training and torch.equal(tokens, snapshot) and torch.equal(enc.fusion(bundle), snapshot)
    np.testing.assert_array_equal(before, classifier.predict(tokens[10:]))


@pytest.mark.parametrize("kwargs", [
    {"head": "unknown"}, {"readout": "mean_max"}, {"protocol": "unknown"}, {"readout": "content"},
])
def test_invalid_forecast_choice(data, kwargs):
    with pytest.raises(ValueError):
        fit_interval_forecaster(*data[:3], **kwargs)


@pytest.mark.parametrize("kwargs", [
    {"regularization": 0}, {"regularization": np.inf}, {"huber_cutoff": np.nan}, {"huber_cutoff": -1},
    {"huber_iterations": 0}, {"huber_iterations": 1.5}, {"huber_iterations": True},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ForecastConfig(**kwargs)


def test_invalid_forecast_inputs(data):
    train, prefix, suffix, q, observed = data
    for invalid in (suffix[:-1], suffix[:, :0], suffix[:, 0], suffix * torch.nan):
        with pytest.raises(ValueError):
            fit_interval_forecaster(train, prefix, invalid)
    with pytest.raises(ValueError, match="eligible"):
        fit_interval_forecaster(train, torch.zeros_like(prefix), suffix)
    mask = torch.zeros_like(prefix, dtype=torch.bool)
    with pytest.raises(ValueError, match="observations"):
        fit_interval_forecaster(train, prefix, suffix, visible=mask, protocol="history")
    mask[:, 0] = True
    with pytest.raises(ValueError, match="complete"):
        fit_interval_forecaster(train, prefix, suffix, visible=mask)
    with pytest.raises(TypeError, match="floating"):
        fit_interval_forecaster(train, prefix, suffix.long())
    model = fit_interval_forecaster(train, prefix, suffix)
    with pytest.raises(ValueError, match="prefix"):
        model.predict(q, observed[:1])
    with pytest.raises(ValueError, match="width"):
        model.predict(q.reshape(2, 2, 4), observed)
