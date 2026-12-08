import numpy as np
import pytest
import torch
from scipy.linalg import logm
from torch.autograd import gradcheck

from benchmark.industrial.experiments import tre_learned_anchor as anchors
from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.runtime import ValidationFold


def test_log_gradient_matches_independent_difference_at_repeated_eigenvalue():
    matrix = 2. * torch.eye(3, dtype=torch.float64)
    matrix.requires_grad_()
    direction = torch.tensor([[.2, .4, 0], [.4, .3, -.2], [0, -.2, .5]], dtype=torch.float64)
    weights = torch.tensor([[.4, .3, .1], [.3, -.2, .7], [.1, .7, .8]], dtype=torch.float64)
    out, = torch.autograd.grad((anchors.spd_log(matrix) * weights).sum(), matrix)
    a, tangent, w = matrix.detach().numpy(), direction.numpy(), weights.numpy()
    eps = 1e-5
    expected = ((logm(a + eps * tangent) - logm(a - eps * tangent)) * w).sum() / (2 * eps)
    assert float((out * direction).sum()) == pytest.approx(expected, abs=1e-8)
    assert gradcheck(lambda t: anchors._SymmetricFunction.apply(t, 'invsqrt'), (matrix,))


def test_log_euclidean_anchor_change_is_a_translated_coordinate_system():
    matrices = torch.stack((torch.eye(2, dtype=torch.float64), torch.diag(torch.tensor([2., 4.])).double()))
    a, b = torch.eye(2, dtype=torch.float64), torch.tensor([[2., .2], [.2, 1.]], dtype=torch.float64)
    x = anchors.upper(anchors.spd_log(matrices) - anchors.spd_log(a))
    y = anchors.upper(anchors.spd_log(matrices) - anchors.spd_log(b))
    w = torch.tensor([.1, .3, .7], dtype=torch.float64)
    bias = (anchors.upper(anchors.spd_log(b) - anchors.spd_log(a)) @ w).item()
    torch.testing.assert_close(x @ w, y @ w + bias)


def _data():
    x = torch.tensor([[[2., .2], [.2, 1.]], [[1., .2], [.2, 2.]], [[.7, .1], [.1, 3.]],
                      [[3., .2], [.2, .8]]], dtype=torch.float64)
    return x, torch.tensor([0, 1, 1, 0]), torch.eye(2, dtype=torch.float64)


@pytest.mark.parametrize('route', ('fixed', 'exponential', 'riemannian'))
def test_updates_preserve_finite_positive_definite_state(route):
    matrices, target, initial = _data()
    state, _, _ = anchors.fit_anchor(matrices, target, 2, initial, route=route, steps=8)
    assert state.rejected is None
    assert len(state.losses) == 8
    assert np.isfinite(state.losses).all()
    assert (torch.linalg.eigvalsh(state.anchor) > 0).all()
    assert state.losses[-1] < state.losses[0]
    assert torch.equal(state.anchor, initial) == (route == 'fixed')


def test_failure_does_not_publish_a_partially_updated_estimator(monkeypatch):
    matrices, target, initial = _data()

    def reject(*_):
        raise ValueError('rejected update')

    monkeypatch.setattr(anchors, 'riemannian_step', reject)
    state, _, _ = anchors.fit_anchor(matrices, target, 2, initial, route='riemannian', steps=8)
    assert state.rejected == 'ValueError: rejected update'
    assert state.losses == ()
    torch.testing.assert_close(state.anchor, initial)
    assert state.weights.count_nonzero() == state.bias.count_nonzero() == 0


def test_anchor_comparison_keeps_both_lag_coordinates_and_score_order():
    x = np.random.default_rng(42).standard_normal((12, 1, 21))
    panel = Panel('Anchor', np.arange(len(x)), x, np.array(['a', 'b'] * 6))
    fold = ValidationFold(panel.take(tuple(range(8))), panel.take((11, 8, 10, 9)), (6, 7))
    result = anchors.compare_anchors(fold, ('a', 'b'))
    assert np.asarray(result['initial']).shape == (2, 2)
    assert result['keys'] == [11, 8, 10, 9]
    assert set(result['results']) == {'fixed', 'exponential', 'riemannian'}
    assert all(row['rejected'] is None for row in result['results'].values())
