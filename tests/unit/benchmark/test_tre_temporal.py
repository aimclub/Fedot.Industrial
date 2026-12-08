import numpy as np
import pytest
import torch

from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.runtime import ValidationFold
from benchmark.industrial.experiments.tre_temporal import aligned_views, compare_cases, evaluate_case, target_interval
from fedot_ind.core.operation.transformation.representation.manifold.torch_delay import (
    TorchDelayCovariances, delay_coordinates,
)
from fedot_ind.core.operation.transformation.representation.manifold.torch_spd import TorchCoSpectra


def test_toy_distinguishes_temporal_order_without_changing_raw_variance():
    x = torch.tensor([[[0., 0., 0., 1., 1., 1.]], [[0., 0., 1., 1., 0., 1.]]], dtype=torch.float64)
    np.testing.assert_allclose(x.var(dim=-1).numpy().ravel(), [.30, .30])
    blocks = TorchDelayCovariances().transform_spd(x).matrices.numpy()
    np.testing.assert_allclose(blocks[:, 0, 1], [.20, -.05], atol=1e-14)
    expected = np.stack([np.cov(np.stack((row[0, 1:], row[0, :-1]))) for row in x.numpy()])
    np.testing.assert_allclose(blocks, expected, atol=1e-14)


@pytest.mark.parametrize('bad', [(1,), (0, 0), (0, True), (0, 2, 1), (0, -1), (0, 3)])
def test_delay_coordinates_reject_invalid_or_too_long_lags(bad):
    with pytest.raises(ValueError):
        delay_coordinates(torch.ones((2, 2, 4)), bad)


def test_delay_coordinates_preserve_the_multivariate_order():
    x = torch.arange(24, dtype=torch.float64).reshape(2, 2, 6)
    y = delay_coordinates(x, (0, 1, 3))
    for i, lag in enumerate((0, 1, 3)):
        assert torch.equal(y[:, i * 2:(i + 1) * 2, :], x[..., 3 - lag:6 - lag])


@pytest.mark.parametrize(('length', 'stop'), ((17, 17), (29, 29), (32, 29), (33, 33)))
def test_control_views_share_actual_target_positions_without_dropping_lag_history(length, stop):
    x = np.arange(6 * length, dtype=float).reshape(2, 3, length)
    positions = x[..., 1:stop]
    assert target_interval(length, compare_cases()[0]) == (0, length)
    for case in compare_cases()[1:]:
        assert target_interval(length, case) == (1, stop)
        for view, signals in aligned_views(x, case):
            if view['builder'] == 'delay_covariance':
                windows = delay_coordinates(signals, view['params']['lags']).numpy()
                np.testing.assert_array_equal(windows[:, :3], positions)
                np.testing.assert_array_equal(windows[:, 3:], x[..., :stop - 1])
            else:
                np.testing.assert_array_equal(signals, np.concatenate((positions,) * case.repeat_channels, axis=1))


def test_real_spectral_windows_drop_the_same_tail_as_matched_covariance():
    cases = {case.name: case for case in compare_cases()}
    x = np.random.default_rng(42).standard_normal((2, 2, 32))
    changed = x.copy()
    changed[..., 29:] += 100.
    for name in ('matched_covariance', 'delay_covariance', 'cospectra', 'delay_cospectra'):
        for (_, left), (_, right) in zip(aligned_views(x, cases[name]), aligned_views(changed, cases[name]), strict=True):
            np.testing.assert_array_equal(left, right)

    view, matched = next(aligned_views(x, cases['cospectra']))
    builder = TorchCoSpectra(**view['params'])
    torch.testing.assert_close(builder.transform(matched), builder.transform(x[..., 1:]))
    changed[..., 26] += 100.
    _, used_sample_changed = next(aligned_views(changed, cases['cospectra']))
    assert not torch.allclose(builder.transform(matched), builder.transform(used_sample_changed))


def test_alignment_rejects_insufficient_time_before_fitting():
    with pytest.raises(ValueError, match='at least two'):
        tuple(aligned_views(np.ones((2, 3, 2)), compare_cases()[1]))
    with pytest.raises(ValueError, match='at least one full spectral window'):
        tuple(aligned_views(np.ones((2, 3, 16)), compare_cases()[1]))


@pytest.mark.parametrize('regression', (False, True))
def test_all_baselines_remain_finite_and_keep_row_keys_for_constant_signals(regression):
    x = np.ones((12, 2, 20))
    y = np.arange(12, dtype=float) if regression else np.array(['a', 'b'] * 6)
    panel = Panel('Constant', np.arange(len(y)), x, y)
    fold = ValidationFold(panel.take(tuple(range(8))), panel.take((10, 8, 11, 9)), (6, 7))
    for case in compare_cases():
        report = evaluate_case(fold, () if regression else ('a', 'b'), case)
        assert report['keys'] == [10, 8, 11, 9]
        assert report['target_stop'] == (17 if case.match_spectral_windows else 20)
        assert np.isfinite(list(report['metrics'].values())).all()
