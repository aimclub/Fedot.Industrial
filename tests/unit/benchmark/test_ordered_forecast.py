from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from benchmark.industrial.experiments import paper_forecast_refit as fit
from benchmark.industrial.experiments.paper_ordered_windows import WindowProjection, ordered_batches
from benchmark.industrial.protocols.paper_forecast_recipes import CONTROL, ORDERED_WINDOWS, Plan


def _case():
    return Plan('M', '1' * 64, '2' * 64, 130, 18, 12, 24, 42, 'cpu', (76, 94), (112,), 900)


@pytest.mark.parametrize('size', [1, 3, 5, 7, 15])
@pytest.mark.parametrize('bias', [False, True])
def test_ordered_projection_matches_double_reference_and_all_gradients(size, bias):
    layer = nn.Conv1d(3, 4, size, padding=size // 2, bias=bias).double()
    model = WindowProjection(layer)
    x = torch.linspace(-1., 1., 2 * 24 * 3, dtype=torch.float64).view(2, 24, 3).transpose(1, 2)
    x.requires_grad_()
    actual, expected = model(x), layer(x)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    upstream = torch.sin(torch.arange(actual.numel(), dtype=torch.float64)).reshape(actual.shape)
    args = (x, *layer.parameters())
    lhs = torch.autograd.grad(actual, args, upstream)
    rhs = torch.autograd.grad(expected, args, upstream)
    for value, reference in zip(lhs, rhs, strict=True):
        torch.testing.assert_close(value, reference, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('kwargs', [dict(stride=2), dict(groups=2), dict(dilation=2), dict(padding='same'),
                                    dict(padding=1, padding_mode='reflect')])
def test_projection_rejects_unsupported_geometry(kwargs):
    with pytest.raises(ValueError, match='Conv1d'):
        WindowProjection(nn.Conv1d(2, 4, 3, **kwargs))


def test_batches_preserve_order_and_partial_tail_every_epoch():
    x = torch.arange(24).reshape(4, 6).T
    y = torch.arange(6)
    batches = ordered_batches(x, y, 4)
    for _ in range(2):
        assert [len(v) for _, v in batches] == [4, 2]
        assert torch.equal(torch.cat([v for v, _ in batches]), x)
        assert torch.equal(torch.cat([v for _, v in batches]), y)
    with pytest.raises(ValueError, match='aligned'):
        ordered_batches(x, y[:-1], 4)


@pytest.mark.parametrize('family', ['deepar', 'inception', 'resnet'])
def test_ordered_anchor_preserves_parameters_but_never_shares_cached_weights(family):
    native = _case()
    ordered = replace(native, fit_profile=ORDERED_WINDOWS)
    assert native.key != ordered.key
    device = torch.device('cpu')
    x = np.arange(76, dtype=float)

    def key(plan):
        return fit._weight_key(x, plan, family, CONTROL, 'screening', device)

    assert key(native).digest != key(ordered).digest
    runs = [fit._new_run(x, family, plan, CONTROL, device, 2) for plan in (native, ordered)]
    a, b = [run.model.state_dict() for run in runs]
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert any(isinstance(m, WindowProjection) for m in runs[1].model.modules()) == (family != 'deepar')
    assert not any(isinstance(m, nn.Conv1d) for m in runs[1].model.modules())
    for first, second in zip(runs[0].session._train, runs[1].session._train, strict=True):
        assert all(torch.equal(x, y) for x, y in zip(first, second, strict=True))
    windows = x[None, -24:]
    np.testing.assert_allclose(runs[0].predict(windows), runs[1].predict(windows), rtol=1e-5, atol=1e-5)
