import numpy as np
import pytest
import torch

from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.runtime import ValidationFold
from benchmark.industrial.experiments.tre_temporal import compare_cases, evaluate_case
from fedot_ind.core.operation.transformation.representation.manifold.torch_delay import (
    TorchDelayCovariances, delay_coordinates,
)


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


@pytest.mark.parametrize('regression', (False, True))
def test_all_baselines_remain_finite_and_keep_row_keys_for_constant_signals(regression):
    x = np.ones((12, 2, 20))
    y = np.arange(12, dtype=float) if regression else np.array(['a', 'b'] * 6)
    panel = Panel('Constant', np.arange(len(y)), x, y)
    fold = ValidationFold(panel.take(tuple(range(8))), panel.take((10, 8, 11, 9)), (6, 7))
    for _, views, trim in compare_cases():
        report = evaluate_case(fold, () if regression else ('a', 'b'), views, trim)
        assert report['keys'] == [10, 8, 11, 9]
        assert np.isfinite(list(report['metrics'].values())).all()
