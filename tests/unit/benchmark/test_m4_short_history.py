from hashlib import sha256

import numpy as np
import pytest

from benchmark.industrial.experiments.paper_m4_short import short_forecast
from benchmark.industrial.protocols.assets import AssetCorrupt
from benchmark.industrial.protocols.paper import identity
from benchmark.industrial.protocols.paper_m4 import GROUPS, M4_GROUPS, PANEL_SHA256, REVISION, frozen_panel
from benchmark.industrial.protocols.paper_m4_access import TRAIN_VERSION
from benchmark.industrial.protocols.paper_m4_short import FULL, SHORT, route, routes
from benchmark.industrial.protocols.schema import ProtocolError


@pytest.fixture
def seal():
    prefixes = {key: dict(length=300, sha256=identity(key), train_git_blob=GROUPS[name].train_git_blob)
                for name, ids in frozen_panel().items() for key in ids}
    return dict(version=TRAIN_VERSION, revision=REVISION, panel_sha256=PANEL_SHA256, role='train', prefixes=prefixes)


@pytest.mark.parametrize('group', M4_GROUPS)
def test_routing_threshold_retains_official_horizon(group):
    name = frozen_panel()[group][0]
    h, s = M4_GROUPS[group]
    minimum = max(48, 24 + h) + 4 * h
    assert route(name, minimum).method == FULL
    for length in range(2 * h + 3, minimum):
        plan = route(name, length)
        assert plan.method == SHORT
        assert (plan.horizon, plan.season, plan.assessment_origin) == (h, s, length - h)
        assert 2 <= plan.window <= 12
        assert plan.assessment_origin - h - plan.window + 1 >= plan.window
    with pytest.raises(ProtocolError, match='insufficient TRAIN'):
        route(name, 2 * h + 2)


def test_manifest_requires_exact_panel_and_independent_digest(seal):
    pin = identity(seal)
    rows = routes(seal, pin)
    assert len(rows) == 600 and 'Y15064' not in rows
    prefixes = seal['prefixes']
    seal['prefixes'] = dict(reversed(prefixes.items()))
    assert routes(seal, pin) == rows
    extra = seal['prefixes'].pop(frozen_panel()['Yearly'][0])
    with pytest.raises(ProtocolError, match='digest'):
        routes(seal, pin)
    with pytest.raises(ProtocolError, match='every series'):
        routes(seal, identity(seal))
    seal['prefixes']['Y15064'] = extra
    with pytest.raises(ProtocolError, match='pinned M4 source'):
        routes(seal, identity(seal))


def _bind(root, seal, values, group='Yearly'):
    name = frozen_panel()[group][0]
    path = root / name / 'forecast-train.npy'
    path.parent.mkdir(exist_ok=True)
    np.save(path, values, allow_pickle=False)
    seal['prefixes'][name].update(length=len(values), sha256=sha256(path.read_bytes()).hexdigest())
    return name


def _reference(history, horizon, season, window):
    z = (history - history.mean()) / history.std()
    xy = np.lib.stride_tricks.sliding_window_view(z, window + horizon)
    x, y = xy[:, :window], xy[:, window:]
    xc = x - x.mean(axis=0)
    weights = np.linalg.solve(xc.T @ xc + np.eye(window), xc.T @ (y - y.mean(axis=0)))
    prediction = (z[-window:] - x.mean(axis=0)) @ weights + y.mean(axis=0)
    return (np.resize(history[-season:], horizon) + prediction * history.std() + history.mean()) / 2


@pytest.mark.parametrize('group,length,horizon,season,window', [('Yearly', 15, 6, 1, 2), ('Quarterly', 42, 8, 4, 12)])
def test_separated_prefix_and_final_refit(tmp_path, seal, group, length, horizon, season, window):
    values = np.random.default_rng(42).normal(size=length)
    name = _bind(tmp_path, seal, values, group)

    def predict(role):
        return short_forecast(tmp_path, seal, identity(seal), name, role=role)

    earlier = predict('assessment')
    np.testing.assert_allclose(earlier, _reference(values[:-horizon], horizon, season, window), atol=1e-10)
    values[-horizon:] += 100
    _bind(tmp_path, seal, values, group)
    np.testing.assert_array_equal(earlier, predict('assessment'))
    np.testing.assert_allclose(predict('final'), _reference(values, horizon, season, window), atol=1e-10)


def test_constant_short_series_and_no_fallback_for_full_length(tmp_path, seal):
    name = _bind(tmp_path, seal, np.full(15, 7.))
    kwargs = (tmp_path, seal, identity(seal))
    np.testing.assert_array_equal(short_forecast(*kwargs, name, role='assessment'), np.full(6, 7.))
    with pytest.raises(ProtocolError, match='eligible'):
        short_forecast(*kwargs, frozen_panel()['Monthly'][0], role='assessment')
    with pytest.raises(ProtocolError, match='explicit'):
        short_forecast(*kwargs, name, role='other')
    (tmp_path / name / 'forecast-train.npy').write_bytes(b'unsealed')
    with pytest.raises(AssetCorrupt):
        short_forecast(*kwargs, name, role='final')


@pytest.mark.parametrize('values', [np.ones((15, 1)), np.full(15, np.nan), np.full(15, 1j)])
def test_invalid_series_is_never_fitted(tmp_path, seal, values):
    name = _bind(tmp_path, seal, values)
    with pytest.raises(ValueError, match='numeric contract'):
        short_forecast(tmp_path, seal, identity(seal), name, role='assessment')
