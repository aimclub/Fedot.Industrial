"""Local context on visible FUTURE intervals."""

from math import asinh, log1p

import pytest
import torch

from fedot_ind.core.models.future.intervals import prepare_intervals
from fedot_ind.core.models.future.local_context import prepare_local_bundle
from fedot_ind.core.models.future.local_tokens import LocalTokenizer
from fedot_ind.core.multimodal.enums import MultimodalModality as Modality


@pytest.mark.parametrize("states", [None, 4, 6, 8])
@pytest.mark.parametrize("bins", [None, 4, 8])
def test_bundle_preserves_tokens_order_and_independent_contexts(states, bins):
    x = torch.randn(2, 157, generator=torch.Generator().manual_seed(42))
    inputs = prepare_intervals(x, x > -1)
    tokenizer = LocalTokenizer("lags")
    bundle = prepare_local_bundle(inputs, tokenizer, max_lags=2, mtf_states=states, gaf_bins=bins)
    full = prepare_local_bundle(inputs, tokenizer, mtf_states=states or 4, gaf_bins=bins or 8)
    expected = {Modality.raw: 132, Modality.stats: 8}
    if states:
        expected[Modality.mtf] = 65
    if bins:
        expected[Modality.gaf] = bins ** 2 + 1

    assert bundle.available_modalities == list(expected)
    assert bundle.modalities[Modality.raw].equal(tokenizer(inputs, max_lags=2))
    for name, width in expected.items():
        assert bundle.shapes[name] == (2, 16, width)
        assert bundle.specs[name].shape == (16, width)
        if name != Modality.raw:
            assert bundle.modalities[name].equal(full.modalities[name])


@pytest.mark.parametrize("gap", [False, True])
def test_two_visible_points_define_quartiles_directed_transitions_and_angles(gap):
    # In the left-padded window, these points occupy bins 2 and 3 of 8.
    x = torch.full((1, 256), torch.nan)
    x[0, 1], x[0, 3 if gap else 2] = -1, 1
    inputs = prepare_intervals(x, x.isfinite())
    bundle = prepare_local_bundle(inputs, LocalTokenizer("lags"), mtf_states=4, gaf_bins=8)
    _, stats, mtf, gaf = bundle.modalities.values()
    diff = 0 if gap else 2
    expected = torch.tensor([0, log1p(1), asinh(-0.5), 0, asinh(0.5), asinh(diff), log1p(diff), 2 / 16])
    torch.testing.assert_close(stats[0, 0], expected)
    assert stats[0, 1:].count_nonzero() == 0

    transitions = torch.zeros(8, 8)
    if not gap:
        transitions[2, 3] = 1
    cosines = torch.tensor([0., 0., -1., 1., 0., 0., 0., 0.])
    torch.testing.assert_close(mtf[0, 0, :-1], transitions.flatten())
    torch.testing.assert_close(gaf[0, 0, :-1], torch.outer(cosines, cosines).flatten())
    for field in (mtf, gaf):
        torch.testing.assert_close(field[0, :2, -1], torch.full((2,), 2 / 48))
        assert field[0, 2:].count_nonzero() == 0


@pytest.mark.parametrize("states, expected", [
    (2, [1, 1, 1, 1]), (4, [1, 1, 1, 1]), (6, [1, 1, 0, 1]), (8, [0, 1, 1, 1]),
    (9, [0, 1, 1, 1]), (48, [0, 1, 0, 1]), (64, [0, 1, 0, 0]),
])
def test_mtf_resolution_changes_state_membership(states, expected):
    # Window 1 has one transition, -1 to -0.7, and one observation per occupied bin.
    x = torch.full((1, 256), torch.nan)
    # -0.675 shares a state with -0.7 at 48 levels but not at 64.
    x[0, [5, 6, 12, 18, 24, 30, 36, 42]] = torch.tensor([-1., -0.7, -0.6, -0.675, 0.675, 0.6, 0.7, 1.])
    inputs = prepare_intervals(x, x.isfinite())
    bundle = prepare_local_bundle(inputs, LocalTokenizer("lags"), mtf_states=states)
    field = bundle.modalities[Modality.mtf]
    assert field.shape == (1, 16, 65)
    assert field[0, 1, :4].tolist() == expected


@pytest.mark.parametrize("bins", [1, 2, 3, 4, 6, 8, 12, 16, 24, 48])
def test_gaf_pools_the_full_angular_field_for_each_window_divisor(bins):
    x = torch.arange(256, dtype=torch.float64)[None]
    inputs = prepare_intervals(x, torch.ones_like(x, dtype=torch.bool))
    bundle = prepare_local_bundle(inputs, LocalTokenizer("lags"), gaf_bins=bins)
    field = bundle.modalities[Modality.gaf]
    assert field.shape == (1, 16, bins ** 2 + 1)
    # The first complete window is a linear ramp with cosine values from -1 to 1.
    angles = torch.linspace(-1, 1, 48, dtype=x.dtype).acos()
    full = (angles[:, None] + angles[None, :]).cos()
    expected = full.reshape(bins, 48 // bins, bins, 48 // bins).mean((1, 3))
    torch.testing.assert_close(field[0, 1, :-1], expected.flatten())
    assert field[0, 1, -1] == 1


def test_hidden_samples_cannot_change_any_stream():
    x = torch.randn(3, 79, generator=torch.Generator().manual_seed(17))
    visible = x > 0
    visible[0] = False
    tokenizer = LocalTokenizer("lags")
    clean, masked = [
        prepare_local_bundle(prepare_intervals(values, visible), tokenizer, mtf_states=6, gaf_bins=4)
        for values in (x, x.masked_fill(~visible, torch.nan))
    ]
    for name, stream in clean.modalities.items():
        assert stream.equal(masked.modalities[name])
        if name != Modality.raw:
            assert stream[0].count_nonzero() == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_constant_and_extreme_angles_have_finite_gradients(dtype):
    x = torch.tensor([[1, 1, 1], [-1, 0, 1]], dtype=dtype, requires_grad=True)
    inputs = prepare_intervals(x, torch.ones_like(x, dtype=torch.bool))
    bundle = prepare_local_bundle(inputs, LocalTokenizer("lags"), mtf_states=8, gaf_bins=4)
    _, stats, mtf, gaf = bundle.modalities.values()
    assert bundle.dtype == dtype
    for field in (mtf, gaf):
        torch.testing.assert_close(field[0, [0, -1], -1], x.new_full((2,), 2 / 3))
    torch.testing.assert_close(gaf[0, 1, :-1], x.new_full((16,), -1.))
    (stats.sum() + gaf.sum()).backward()
    assert x.grad.isfinite().all()


@pytest.mark.parametrize("key, value", [
    ("mtf_states", 0), ("mtf_states", 1), ("mtf_states", 4.0), ("mtf_states", True),
    ("gaf_bins", -4), ("gaf_bins", 0), ("gaf_bins", 5), ("gaf_bins", 8.0), ("gaf_bins", True),
])
def test_invalid_map_parameters_fail_before_tokenization(key, value):
    x = torch.ones(1, 16)
    inputs = prepare_intervals(x, x.bool())
    with pytest.raises(ValueError, match=key):
        prepare_local_bundle(inputs, LocalTokenizer(), **{key: value})


@pytest.mark.parametrize("dtype,rows", [(torch.float32, 2), (torch.float64, 1)])
def test_mtf_chunks_preserve_each_row(monkeypatch, dtype, rows):
    from fedot_ind.core.models.future import local_context as context

    x = torch.randn(5, 16, 48, dtype=dtype, generator=torch.Generator().manual_seed(17))
    seen = x > -1
    expected = context._mtf(x, seen, 64)
    # Two int64 one-hot rows fit, but only one float64 transition matrix per interval.
    monkeypatch.setattr(context, "_MTF_TENSOR_BYTES", 2 * 16 * 48 * 64 * 8)
    assert context._mtf_batch_rows(64, dtype) == rows
    torch.testing.assert_close(context._mtf(x, seen, 64), expected, rtol=0, atol=0)


def test_mtf_checks_dense_transition_size_before_allocating(monkeypatch):
    from fedot_ind.core.models.future import local_context as context

    monkeypatch.setattr(context.F, "one_hot", lambda *args: pytest.fail("unexpected allocation"))
    monkeypatch.setattr(context, "_MTF_TENSOR_BYTES", 16 * 128**2 * 4)
    assert context._mtf_batch_rows(128, torch.float32) == 1
    x = torch.zeros(1, 16, 48, dtype=torch.float64)
    with pytest.raises(ValueError, match="single row"):
        context._mtf(x, x == 0, 128)
