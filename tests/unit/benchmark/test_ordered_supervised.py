from collections import OrderedDict
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from benchmark.industrial.experiments.paper_ordered_windows import (
    ImageWindowProjection, WindowProjection, replace_convolutions,
)
from benchmark.industrial.experiments.supervised_pilot import training
from benchmark.industrial.experiments.supervised_pilot.regression import neural_regressor
from benchmark.industrial.protocols.paper_forecast_recipes import ORDERED_WINDOWS


@pytest.mark.parametrize('bias', [False, True])
@pytest.mark.parametrize('batch,shape,padding', [(1, (1, 1), 0), (3, (3, 5), (1, 2)), (2, (2, 4), (0, 1))])
def test_image_projection_matches_values_and_gradients(bias, batch, shape, padding):
    original = nn.Conv2d(2, 3, shape, padding=padding, bias=bias).double()
    projected = ImageWindowProjection(original)
    assert projected.weight is original.weight and projected.bias is original.bias
    x = torch.linspace(-1., 1., batch * 2 * 7 * 9, dtype=torch.float64).view(batch, 2, 7, 9)
    x = x.transpose(-2, -1).requires_grad_()
    actual, expected = projected(x), original(x)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    upstream = torch.sin(torch.arange(actual.numel(), dtype=torch.float64)).view_as(actual)
    args = (x, *original.parameters())
    torch.testing.assert_close(torch.autograd.grad(actual, args, upstream),
                               torch.autograd.grad(expected, args, upstream), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('kwargs', [dict(stride=2), dict(dilation=2), dict(groups=2),
                                    dict(padding='same'), dict(padding_mode='reflect')])
def test_incompatible_image_projection_never_partly_converts_model(kwargs):
    first = nn.Conv1d(2, 2, 3)
    model = nn.Sequential(first, nn.Sequential(nn.Conv2d(2, 2, 3, **kwargs)))
    with pytest.raises(ValueError, match='Conv2d'):
        replace_convolutions(model, include_images=True)
    assert model[0] is first


@pytest.mark.parametrize('family,shape,projection', [
    ('cnn2d_regressor', (1, 4, 7), ImageWindowProjection),
    ('tser_inception', (1, 16), WindowProjection),
    ('tser_resnet', (2, 21), WindowProjection),
])
def test_profile_is_explicit_and_preserves_state(family, shape, projection):
    params = dict(batch_size=32, learning_rate=0.001, device='cpu')
    native = neural_regressor(family, params)._init(shape)
    ordered = neural_regressor(family, dict(**params, fit_profile=ORDERED_WINDOWS))._init(shape)
    assert not any(isinstance(m, projection) for m in native.modules())
    assert any(isinstance(m, projection) for m in ordered.modules())
    assert not any(isinstance(m, (nn.Conv1d, nn.Conv2d)) for m in ordered.modules())
    ordered.load_state_dict(native.state_dict())
    with pytest.raises(ValueError, match='profile'):
        neural_regressor(family, dict(**params, fit_profile='unknown'))


def test_fit_cache_separates_profiles_and_restores_ordered_model(monkeypatch):
    monkeypatch.setattr(training, '_TRAINED', OrderedDict())
    policy = replace(training.training_policy(), min_epochs=1, max_epochs=1, depth=1, width=4)
    params = dict(fit_rows=list(range(11)), epoch_validation=[9, 10], class_count=2, seed=42, channels=1,
                  length=16, batch_size=8, learning_rate=0.001, device='cpu')
    x = np.random.default_rng(42).normal(size=(11, 1, 16))
    y = np.arange(11) % 2

    def fit(options):
        model = training.NeuralClassifier('tsc_resnet', options, policy)
        return model.fit(params['fit_rows'], x, y, options)

    native = fit(params)
    ordered = fit(dict(**params, fit_profile=ORDERED_WINDOWS))
    reused = fit(dict(**params, fit_profile=ORDERED_WINDOWS))
    assert native.trace['route'] == ordered.trace['route'] == 'refit'
    assert ordered.trace['fit_profile'] == ORDERED_WINDOWS
    assert reused.trace['route'] == 'exact'
    assert isinstance(reused.model[0][0], WindowProjection)
    np.testing.assert_array_equal(ordered.predict_proba(x), reused.predict_proba(x))
