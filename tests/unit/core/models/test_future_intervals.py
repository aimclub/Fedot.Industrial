"""Contract tests for the native and interpolated FUTURE inputs."""

import pytest
import torch

from fedot_ind.core.models.future.intervals import prepare_intervals


def test_interval_midpoints_and_right_padding():
    values = torch.arange(17, dtype=torch.float32)[None]
    result = prepare_intervals(values, torch.ones_like(values, dtype=torch.bool))
    assert result.indices.tolist() == (
        [[i, -1] for i in range(8)] + [[8, 9]] + [[i, -1] for i in range(10, 17)]
    )


def test_hidden_values_do_not_affect_either_view():
    values = torch.tensor([[1., float("nan"), 5.]], dtype=torch.float64)
    visible = torch.tensor([[True, False, True]])
    result = prepare_intervals(values, visible)
    other = prepare_intervals(values.masked_fill(~visible, 1234.), visible)
    torch.testing.assert_close(result, other, atol=0, rtol=0)
    assert result.center.item() == 3
    assert result.scale.item() == result.divisor.item() == 2
    assert result.signal.tolist() == [[-1, 0, 1]]
    assert result.visible.equal(visible)
    # The central gap invalidates both interpolation segments.
    assert result.valid[0].tolist() == [True] * 43 + [False] * 170 + [True] * 43
    assert result.grid[0].tolist() == [-1] * 43 + [0] * 170 + [1] * 43


def test_exact_grid_point_needs_only_its_own_observation():
    values = torch.arange(256, dtype=torch.float32)[None]
    visible = values.remainder(2) == 0
    result = prepare_intervals(values, visible)
    assert result.valid.equal(visible)
    assert result.grid.equal(result.normalized)


def test_native_signal_uses_second_pass_but_grid_uses_first():
    # The float32 midpoint rounds down, leaving a nonzero first-pass mean.
    values = torch.tensor([[16777216., 16777218.]], dtype=torch.float32)
    result = prepare_intervals(values, torch.ones_like(values, dtype=torch.bool))
    assert result.normalized[0, 0] == result.grid[0, 0] == 0
    assert result.grid[0, -1] == result.normalized[0, -1]
    assert result.grid[0, 128].item() == pytest.approx(129 / 256 * 2**0.5)
    assert result.signal.tolist() == [[-1, 1]]


def test_flat_missing_and_small_scales_remain_distinct_from_divisor():
    values = torch.tensor([[7., 7.], [1., 2.], [-1e-6, 1e-6]])
    visible = torch.tensor([[True, True], [False, False], [True, True]])
    result = prepare_intervals(values, visible)
    assert result.center.flatten().tolist() == [7, 0, 0]
    assert result.scale.flatten().equal(torch.tensor([0., 0., 1e-6]))
    assert (result.divisor == 1).all()
    assert result.normalized[:2].count_nonzero() == 0
    assert result.normalized[2].equal(values[2])
    assert not result.valid[1].any()
    assert result.indices.flatten().tolist() == [-1] * 4 + [0] + [-1] * 7 + [1] + [-1] * 3


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_masked_flat_prefix_keeps_exact_center_and_distributes_gradients(dtype):
    values = torch.full((1, 49), 100.3, dtype=dtype)
    values[:, 0] = torch.nan
    visible = torch.isfinite(values)
    result = prepare_intervals(values.requires_grad_(), visible)
    assert result.center.item() == values[0, 1].item()
    assert result.scale.item() == 0
    assert result.divisor.item() == 1
    assert result.normalized.count_nonzero() == 0
    result.center.sum().backward()
    torch.testing.assert_close(values.grad, visible.to(dtype) / 48)


@pytest.mark.parametrize("dtype, delta", [(torch.float32, 1e-23), (torch.float64, 1e-200)])
def test_tiny_deviations_keep_nonzero_scale_and_unit_divisor(dtype, delta):
    values = torch.tensor([[-delta, delta, 7.], [0., 0., 0.]], dtype=dtype)
    visible = torch.tensor([[True, True, False], [True, True, True]])
    result = prepare_intervals(values, visible)
    assert result.scale.flatten().equal(torch.tensor([delta, 0.], dtype=dtype))
    assert (result.divisor == 1).all()
    assert result.normalized.equal(values.masked_fill(~visible, 0))


@pytest.mark.parametrize("dtype, delta", [(torch.float32, 1e-23), (torch.float64, 1e-200)])
def test_backward_with_tiny_constant_and_regular_rows(dtype, delta):
    values = torch.tensor([[-delta, delta], [0., 0.], [-2., 2.]], dtype=dtype, requires_grad=True)
    result = prepare_intervals(values, torch.ones_like(values, dtype=torch.bool))
    (result.scale.sum() + result.signal[:, 1].sum()).backward()
    expected = torch.tensor([[-1., 1.], [-0.5, 0.5], [-0.5, 0.5]], dtype=dtype)
    torch.testing.assert_close(values.grad, expected)


def test_float32_overflow_is_recovered_per_row():
    values = torch.tensor([[1e30, -1e30], [1., 3.]], dtype=torch.float32)
    result = prepare_intervals(values, torch.ones_like(values, dtype=torch.bool))
    assert result.scale.flatten().equal(torch.tensor([1e30, 1.]))
    assert result.normalized.tolist() == [[1, -1], [-1, 1]]


def test_recovered_statistics_reproduce_normalization_of_adjacent_float32_values():
    first = torch.tensor(1e30, dtype=torch.float32)
    second = first.nextafter(torch.full_like(first, torch.inf))
    values = torch.stack((first, second))[None]
    result = prepare_intervals(values, torch.ones_like(values, dtype=torch.bool))
    assert result.normalized.dtype == values.dtype
    assert result.center.dtype == result.scale.dtype == result.divisor.dtype == torch.float64
    assert result.normalized.tolist() == [[-1, 1]]
    assert ((values - result.center) / result.divisor).equal(result.normalized)


def test_reject_invalid_inputs():
    values = torch.ones(1, 3)
    visible = values.bool()
    with pytest.raises(TypeError):
        prepare_intervals(values, values)
    with pytest.raises(ValueError):
        prepare_intervals(values, visible[:, :2])
    with pytest.raises(ValueError):
        prepare_intervals(values[:, :0], visible[:, :0])
    with pytest.raises(ValueError):
        prepare_intervals(values.fill_(float("inf")), visible)
