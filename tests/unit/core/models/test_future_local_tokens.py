"""Regression tests for the six native FUTURE representations."""

from io import BytesIO

import pytest
import torch

from fedot_ind.core.models.future._hydra import _events, make_filters
from fedot_ind.core.models.future.enums import IntervalTokenizerKind as Kind
from fedot_ind.core.models.future.intervals import prepare_intervals
from fedot_ind.core.models.future.local_tokens import LocalTokenizer, _TOKENIZERS, _rotated_svd, local_lags


def test_v2_tokenizer_keys_and_default():
    assert all(key is kind for key, kind in zip(_TOKENIZERS, Kind, strict=True))
    assert tuple(k.value for k in Kind) == ("hydra", "filter_events", "rotate", "unit", "hydra_lags", "lags")
    assert LocalTokenizer().kind == "rotate"


def test_unit_dilation_moves_only_the_finest_response():
    # An impulse at 33 is seen from 31 (step 2) or 32 (step 1), across a boundary.
    signal = torch.zeros(1, 512)
    signal[0, 33] = 1
    filters = torch.zeros(5, 2, 128, 1, 9)
    filters[:, 0, 0, 0, 5] = 1
    inputs = prepare_intervals(signal, torch.ones_like(signal, dtype=torch.bool))._replace(signal=signal)
    rows = torch.arange(1)
    base = next(LocalTokenizer(Kind.rotate)._batches(inputs, filters, rows))
    unit = next(LocalTokenizer(Kind.unit)._batches(inputs, filters, rows))
    assert base[0, :2, 0].tolist() == [1, 0]
    assert unit[0, :2, 0].tolist() == [0, 1]
    assert base[:, :, 512:].equal(unit[:, :, 512:])


def test_events_require_all_taps_and_restart_at_interval_boundaries():
    support = torch.ones(1, 32, dtype=torch.bool)
    support[0, 5] = False
    # One missing sample invalidates centers 1 through 9. The longest run is 10..15.
    frequency, strength, duration = _events(torch.ones(1, 1, 1, 32), support, torch.arange(32) // 16, 1)
    assert frequency[0, :2, 0].tolist() == [1, 1]
    assert strength[0, :2, 0].tolist() == [1, 1]
    assert duration[0, :2, 0].tolist() == [6 / 16, 1]


def test_lags_use_first_pass_and_preserve_visibility_through_pooling():
    x = torch.arange(33, dtype=torch.float32)[None]
    # The midpoint at index 16 starts interval 8, which contains 16, 17 and 18.
    inputs = prepare_intervals(x, x != 17)
    lags, visible = local_lags(inputs, max_lags=2)
    assert lags[0, 8].equal(inputs.normalized[0, [16, 18]])
    assert visible[0, 8].all()
    tokens = LocalTokenizer("lags")(inputs)
    assert tokens.shape == (1, 16, 136)
    assert tokens[0, 8, 128:131].equal(inputs.normalized[0, 16:19])
    assert tokens[0, 8, 131:].tolist() == [1, 0, 1, 0, 0]
    assert tokens[0, 0, 131:].tolist() == [1, 1, 0, 0, 0]


@pytest.mark.parametrize("dtype, delta", [(torch.float32, 1e-23), (torch.float64, 1e-200)])
def test_lag_pooling_preserves_precision_and_masked_gradients(dtype, delta):
    values = torch.tensor([[-delta, delta] * 24, [0.] * 48], dtype=dtype, requires_grad=True)
    visible = torch.zeros_like(values, dtype=torch.bool)
    visible[0, ::3] = True
    tokens = LocalTokenizer("lags")(prepare_intervals(values, visible), max_lags=1)
    # Each nonempty interval contains one visible observation out of three.
    torch.testing.assert_close(tokens[0, :, 128], values[0, ::3], atol=0, rtol=4 * torch.finfo(dtype).eps)
    assert tokens[0, :, 129].bool().all()
    assert tokens[1, :, 128:].count_nonzero() == 0
    tokens[0, 0, 128].backward()
    assert torch.isfinite(values.grad).all()
    assert values.grad[~visible].count_nonzero() == 0
    assert values.grad[0, 0] > 0


def test_rank_deficient_svd_does_not_fall_back_to_random():
    features = torch.eye(128)
    features[-1] = 0
    with pytest.raises(ValueError, match="found 127"):
        _rotated_svd(features)


@pytest.mark.parametrize("kind", [Kind.rotate, Kind.unit])
def test_svd_tokenizers_reject_low_rank_banks(kind, monkeypatch):
    monkeypatch.setattr(
        "fedot_ind.core.models.future.local_tokens.make_filters", lambda seed: torch.zeros(5, 2, 128, 1, 9),
    )
    x = torch.ones(1, 32)
    model = LocalTokenizer(kind)
    # One row supplies only 16 intervals, even when minimum counts are nonzero.
    with pytest.raises(ValueError, match="SVD-128"):
        model.fit(prepare_intervals(x, x.bool()))
    assert not model.is_fitted


def test_svd_retains_subspace_and_rotates_coordinates():
    features = torch.diag(torch.arange(128, 0, -1, dtype=torch.float32))
    projection = _rotated_svd(features)
    torch.testing.assert_close(projection.T @ projection, torch.eye(128), atol=1e-5, rtol=0)
    assert projection.abs().max() < 0.5
    assert projection.equal(_rotated_svd(features))


def test_unfitted_or_unknown_bank_is_rejected():
    x = torch.ones(1, 32)
    with pytest.raises(RuntimeError, match="Fit"):
        LocalTokenizer()(prepare_intervals(x, x.bool()))
    with pytest.raises(ValueError, match="Unknown"):
        LocalTokenizer("unknown")


def test_rejected_checkpoint_leaves_nested_bank_unchanged():
    model = torch.nn.Sequential(LocalTokenizer("rotate"))
    model[0].filters.fill_(1)
    incompatible = torch.nn.Sequential(LocalTokenizer("unit"))
    with pytest.raises(ValueError, match="unit"):
        model.load_state_dict(incompatible.state_dict())
    assert (model[0].filters == 1).all()


def test_aeon_bank_preserves_rng_and_thread_count(monkeypatch):
    pytest.importorskip("aeon")

    def reject_reseed(*args):
        pytest.fail("CPU filter fitting must not reseed accelerators")

    monkeypatch.setattr(torch.cuda, "manual_seed_all", reject_reseed)
    monkeypatch.setattr(torch.mps, "manual_seed", reject_reseed)
    monkeypatch.setattr(torch.xpu, "manual_seed_all", reject_reseed)
    rng, threads = torch.get_rng_state(), torch.get_num_threads()
    filters = make_filters(42)
    assert filters.shape == (5, 2, 128, 1, 9)
    assert torch.get_rng_state().equal(rng)
    assert torch.get_num_threads() == threads
    # First CPU kernel from the v2 reference (aeon 1.0.0, seed 42).
    expected = torch.tensor([
        0.18731159, 0.14633983, 0.09167422, -0.18849470, 0.07095691,
        -0.10732332, 0.00371742, -0.14181714, -0.06236483,
    ])
    torch.testing.assert_close(filters[0, 0, 0, 0], expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kind", Kind)
def test_frozen_tokens_ignore_hidden_values_and_survive_reload(kind, monkeypatch):
    # Exercise fitting and serialization in CI without requiring the optional aeon extra.
    def fixed_filters(seed):
        return torch.randn(5, 2, 128, 1, 9, generator=torch.Generator().manual_seed(seed))

    monkeypatch.setattr("fedot_ind.core.models.future.local_tokens.make_filters", fixed_filters)
    x = torch.randn(14, 384, generator=torch.Generator().manual_seed(17))
    fit = prepare_intervals(x[:12], torch.ones_like(x[:12], dtype=torch.bool))
    visible = torch.ones_like(x[12:], dtype=torch.bool)
    visible[:, 30:90] = False
    query = prepare_intervals(x[12:], visible)
    model = LocalTokenizer(kind).fit(fit, seed=42)
    tokens = model(query)
    width = 256 if kind is Kind.filter_events else 128
    assert tokens.shape == (2, 16, width + 48)
    assert tokens[:, :, width + 24:].bool().equal(visible.reshape(2, 16, 24))
    expected = query.normalized if kind in (Kind.hydra_lags, Kind.lags) else torch.zeros_like(query.normalized)
    assert tokens[:, :, width:width + 24].reshape_as(expected).equal(expected)
    assert torch.isfinite(tokens).all()

    checkpoint = BytesIO()
    state = model.state_dict()
    assert type(model.kind) is str and type(state["_extra_state"][0]) is str
    assert state["_extra_state"] == (kind.value, True)
    torch.save(state, checkpoint)
    checkpoint.seek(0)
    restored = LocalTokenizer(kind.value)
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    changed = prepare_intervals(x[12:].masked_fill(~visible, float("nan")), visible)
    assert restored(changed).equal(tokens)
