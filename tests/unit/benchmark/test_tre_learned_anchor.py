import numpy as np
import pytest
import torch
from scipy.linalg import expm, logm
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


def test_exponential_step_uses_log_initial_and_the_absolute_exponential_differential():
    matrices, _, _ = _data()
    initial = torch.diag(torch.tensor([1., 4.], dtype=torch.float64))
    target = torch.tensor([-1., 1., .3, -.5], dtype=torch.float64)
    latent = logm(initial.numpy())

    def coordinates(s):
        inv = expm(-.5 * s)
        logs = np.stack([logm(inv @ m.numpy() @ inv) for m in matrices])
        return logs[:, (0, 0, 1), (0, 1, 1)] * [1., np.sqrt(2.), 1.]

    x = coordinates(latent)
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .05)
    # The first update affects only the zero-initialized linear model.
    y = target.numpy()
    w = .06 * ((x - center) / scale).T @ y / len(y)
    b = .06 * y.mean()

    def objective(s):
        prediction = ((coordinates(s) - center) / scale) @ w + b
        return np.mean((prediction - y)**2)

    gradient = np.zeros_like(latent)
    for i, j in zip(*np.triu_indices(2)):
        delta = np.zeros_like(latent)
        delta[i, j] = delta[j, i] = 1e-5
        derivative = (objective(latent + delta) - objective(latent - delta)) / 2e-5
        gradient[i, j] = gradient[j, i] = derivative if i == j else derivative / 2
    assert abs(gradient[0, 1]) > 1e-5
    state, _, _ = anchors.fit_anchor(matrices, target, 0, initial, route='exponential', steps=2, anchor_rate=.1)
    assert state.rejected is None
    np.testing.assert_allclose(state.anchor, expm(latent - .1 * gradient), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize(('rate', 'reason'), ((6e307, 'prediction'), (1e160, 'loss')))
def test_last_step_rejects_nonfinite_prediction_or_loss_even_with_finite_weights(rate, reason):
    initial = torch.eye(2, dtype=torch.float64)
    block = torch.stack((initial / np.e, initial * np.e))
    target = torch.tensor([-1., 1.], dtype=torch.float64)
    state, _, _ = anchors.fit_anchor(block, target, 0, initial, route='fixed', steps=1, head_rate=rate)
    assert state.rejected and reason in state.rejected
    assert state.losses == ()
    assert state.weights.count_nonzero() == state.bias.count_nonzero() == 0
    assert torch.equal(state.anchor, initial)


@pytest.mark.parametrize('route', ('exponential', 'riemannian'))
def test_late_overflow_preserves_entire_last_accepted_state(route, monkeypatch):
    matrices, target, initial = _data()
    expected, _, _ = anchors.fit_anchor(matrices, target, 2, initial, route=route, steps=3)
    assert expected.rejected is None
    grad = torch.autograd.grad
    calls = 0

    def overflow(*args, **kwargs):
        nonlocal calls
        calls += 1
        dw, db, da = grad(*args, **kwargs)
        if calls == 4:
            dw = torch.full_like(dw, 1e200)
        return dw, db, da

    monkeypatch.setattr(torch.autograd, 'grad', overflow)
    actual, _, _ = anchors.fit_anchor(matrices, target, 2, initial, route=route, steps=4)
    assert actual.rejected and 'loss' in actual.rejected
    assert actual.losses == expected.losses
    for name in ('anchor', 'weights', 'bias'):
        assert torch.equal(getattr(actual, name), getattr(expected, name))


@pytest.mark.parametrize('silent', (False, True))
def test_unconverged_common_anchor_never_reaches_training(silent, monkeypatch):
    amplitudes = np.array([0., 100., 100., 100.] * 2 + [1., 2.])
    features = amplitudes[:, None, None] * np.arange(17)
    panel = Panel('Commuting', np.arange(10), features, np.array(['a', 'b'] * 5))
    fold = ValidationFold(panel.take(tuple(range(8))), panel.take((8, 9)), (6, 7))
    if silent:
        monkeypatch.setattr(anchors, 'mean_riemann', lambda x, **kwargs: x.mean(dim=0))
    monkeypatch.setattr(anchors, 'fit_anchor', lambda *args, **kwargs: pytest.fail('invalid anchor accepted'))
    with pytest.raises(ValueError, match='converge|residual'):
        anchors.compare_anchors(fold, ('a', 'b'))


def test_commuting_blocks_start_every_route_at_the_geometric_mean():
    matrices = torch.diag_embed(torch.tensor([[1., 4.], [4., 16.]], dtype=torch.float64))
    expected = torch.diag(torch.tensor([2., 8.], dtype=torch.float64))
    initial, residual = anchors._initial_anchor(matrices)
    assert residual <= 1e-9
    torch.testing.assert_close(initial, expected, rtol=1e-12, atol=1e-12)
    for route in ('fixed', 'exponential', 'riemannian'):
        state, _, _ = anchors.fit_anchor(matrices, torch.tensor([0, 1]), 2, initial, route=route, steps=1)
        assert state.rejected is None
        torch.testing.assert_close(state.anchor, expected, rtol=1e-12, atol=1e-12)


def test_anchor_comparison_keeps_both_lag_coordinates_and_score_order():
    x = np.random.default_rng(42).standard_normal((12, 1, 21))
    panel = Panel('Anchor', np.arange(len(x)), x, np.array(['a', 'b'] * 6))
    fold = ValidationFold(panel.take(tuple(range(8))), panel.take((11, 8, 10, 9)), (6, 7))
    result = anchors.compare_anchors(fold, ('a', 'b'))
    assert result['initial_residual'] <= 1e-9
    assert np.asarray(result['initial']).shape == (2, 2)
    assert result['keys'] == [11, 8, 10, 9]
    assert set(result['results']) == {'fixed', 'exponential', 'riemannian'}
    assert all(row['rejected'] is None for row in result['results'].values())
