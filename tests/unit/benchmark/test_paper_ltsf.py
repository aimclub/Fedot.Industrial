from dataclasses import replace
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from benchmark.industrial.evaluation import paper_dlinear
from benchmark.industrial.evaluation.paper_ltsf import Batch, BatchKey, Prediction, Score, load_development, score_batch
from benchmark.industrial.protocols.paper import identity
from benchmark.industrial.protocols import paper_ltsf
from benchmark.industrial.protocols.assets import AssetCorrupt
from benchmark.industrial.protocols.paper_ltsf import DevelopmentReceipt, HORIZONS, Protocol, Span
from benchmark.industrial.protocols.schema import ProtocolError


@pytest.mark.parametrize(('dataset', 'rows', 'channels', 'spans', 'checksum'), [
    ('Electricity', 26304, 321, (18412, 21044), 'lfs-sha256'),
    ('Weather', 52696, 21, (36887, 42157), 'git-blob-sha1'),
])
def test_source_versions_and_all_window_boundaries_are_pinned(dataset, rows, channels, spans, checksum):
    a, b = spans
    for horizon in HORIZONS:
        plan = Protocol(dataset, horizon)
        assert plan.release.rows == rows and len(plan.release.channels) == channels
        assert plan.release.channels[-1] == 'OT' and plan.release.checksum_type == checksum
        assert plan.release.record()['revision'] == 'ffdb671c1a34bbed9fa689dbc4bcbf1ac7c5ba4a'
        assert plan.spans == dict(train=Span(0, a), validation=Span(a, b), reserved_test=Span(b, rows))
        assert (plan.origins('train')[0], plan.origins('train')[-1]) == (95, a - horizon - 1)
        assert (plan.origins('validation')[0], plan.origins('validation')[-1]) == (a - 1, b - horizon - 1)
        assert len(plan.origins('validation')) == b - a - horizon + 1
        assert plan.record()['metrics'] == ('mse', 'mae') and plan.record()['lookback'] == 96
        assert not plan.record()['official_test_used']
        with pytest.raises(ProtocolError, match='Only TRAIN and validation'):
            plan.origins('reserved_test')
    assert '\ufffd' in Protocol('Weather', 96).release.channels[16]
    with pytest.raises(ProtocolError, match='declared LTSF horizon'):
        Protocol(dataset, 24)


def test_offline_manifest_lists_eight_distinct_pins(capsys):
    assert paper_ltsf.main([]) == 0
    records = json.loads(capsys.readouterr().out)
    assert {(row['dataset'], row['horizon']) for row in records} == {
        (name, horizon) for name in ('Weather', 'Electricity') for horizon in HORIZONS}
    for row in records:
        expected = row.pop('protocol_sha256')
        assert identity(row) == expected


@pytest.fixture
def prefix(tmp_path, monkeypatch):
    original = paper_ltsf.RELEASES['Weather']
    release = replace(original, rows=2400, channels=('a', 'b'), byte_size=1_000_000)
    monkeypatch.setattr(paper_ltsf, 'RELEASES', dict(paper_ltsf.RELEASES, Weather=release))
    plan = Protocol('Weather', 96)
    end = plan.spans['train'].stop
    n = plan.spans['validation'].stop
    date = pd.date_range('2020-01-01 00:10:00', periods=n, freq='10min')
    values = np.column_stack((np.arange(n, dtype=float), np.ones(n) * 3))
    values[end:] += 10000.
    directory = tmp_path / release.directory
    directory.mkdir()
    path = directory / 'development.csv'

    def write(frame):
        frame.to_csv(path, index=False)
        content = path.read_bytes()
        return DevelopmentReceipt(release.key, sha256(content).hexdigest(), len(content), '1' * 64)

    frame = pd.DataFrame({'date': date, 'a': values[:, 0], 'b': values[:, 1]})
    receipt = write(frame)
    return plan, receipt, frame, write, path


def _read(plan, receipt, path):
    return load_development(plan, plan.key, receipt, receipt.key, path.parent.parent)


def test_train_fitted_scaler_and_causal_validation_lookback(prefix):
    plan, receipt, frame, write, path = prefix
    data = _read(plan, receipt, path)
    cut = plan.spans['train'].stop
    expected_mean = (cut - 1) / 2
    expected_scale = np.sqrt((cut**2 - 1) / 12)
    assert data.scale.means == (expected_mean, 3.)
    np.testing.assert_allclose(data.scale.scales, (expected_scale, 1.))
    origin = cut - 1
    valid = data.batch('validation', (origin,))
    assert valid.history.shape == valid.truth.shape == (1, 96, 2)
    assert valid.key.origins == (origin,) and valid.key.channels == ('a', 'b')
    assert valid.history[0, 0, 0] == pytest.approx((cut - 96 - expected_mean) / expected_scale)
    assert valid.history[0, -1, 1] == 0.
    assert valid.truth[0, 0, 0] == pytest.approx((cut + 10000 - expected_mean) / expected_scale)
    assert valid.truth[0, 0, 1] == 10000.
    assert valid.history.base is None and not valid.history.flags.writeable
    with pytest.raises(ProtocolError, match='inside their declared split'):
        data.batch('train', (origin,))
    with pytest.raises(ProtocolError, match='Only TRAIN and validation'):
        data.batch('reserved_test', (plan.spans['reserved_test'].start - 1,))
    other = frame.copy()
    other.loc[cut:, 'a'] += 5000
    other_data = _read(plan, write(other), path)
    assert other_data.scale.means == data.scale.means
    assert other_data.scale.scales == data.scale.scales
    assert other_data.scale.key != data.scale.key


def test_exact_prefix_identity_and_byte_boundary(prefix):
    plan, receipt, frame, write, path = prefix
    root = path.parent.parent
    with pytest.raises(ProtocolError, match='independent pin'):
        load_development(plan, '0' * 64, receipt, receipt.key, root)
    with pytest.raises(ProtocolError, match='authorized prefix'):
        load_development(plan, plan.key, receipt, '0' * 64, root)
    foreign = replace(receipt, release_sha256='2' * 64)
    with pytest.raises(ProtocolError, match='exact release'):
        _read(plan, foreign, path)
    with path.open('ab') as stream:
        stream.write(b'unauthorized trailing bytes')
    with pytest.raises(AssetCorrupt, match='size does not match'):
        _read(plan, receipt, path)
    truncated = frame.iloc[:-1]
    with pytest.raises(ProtocolError, match='end before reserved TEST'):
        _read(plan, write(truncated), path)
    wrong_sha = replace(receipt, prefix_sha256='2' * 64, byte_size=path.stat().st_size)
    with pytest.raises(AssetCorrupt, match='SHA-256'):
        _read(plan, wrong_sha, path)


def test_channel_order_and_chronology_are_checked_at_ingress(prefix):
    plan, _, frame, write, path = prefix
    with pytest.raises(ProtocolError, match='unexpected channel order'):
        _read(plan, write(frame[['date', 'b', 'a']]), path)
    reversed_pair = frame.iloc[[0, 2, 1, *range(3, len(frame))]]
    with pytest.raises(ProtocolError, match='increasing'):
        _read(plan, write(reversed_pair), path)
    off_grid = frame.copy()
    off_grid.loc[2, 'date'] += pd.Timedelta(minutes=1)
    with pytest.raises(ProtocolError, match='pinned timestamp grid'):
        _read(plan, write(off_grid), path)
    missing = frame.copy()
    missing.loc[2, 'a'] = np.nan
    with pytest.raises(ProtocolError, match='finite observations'):
        _read(plan, write(missing), path)


def test_metrics_compare_the_same_multivariate_axis_and_scale(prefix):
    plan, receipt, _, _, path = prefix
    dev = _read(plan, receipt, path)
    first = plan.origins('validation')[0]
    batch = dev.batch('validation', (first, first + 1))
    values = batch.truth + np.array([3., 1.])
    key = batch.key
    expected = Score(5., 2., 2 * 96 * 2)
    assert score_batch(batch, Prediction(key, values)) == expected
    assert score_batch(batch, Prediction(key, batch.truth)) == Score(0., 0., expected.values)
    for changed in (replace(key, channels=('b', 'a')), replace(key, origins=(first + 1, first)),
                    replace(key, scaler_sha256='f' * 64), replace(key, protocol_sha256='f' * 64)):
        with pytest.raises(ProtocolError, match='origin order, channel order or TRAIN scale'):
            score_batch(batch, Prediction(changed, values))
    with pytest.raises(ProtocolError, match='Expected finite multivariate forecasts'):
        score_batch(batch, Prediction(key, values[:, :, :1]))
    with pytest.raises(ProtocolError, match='Expected finite multivariate forecasts'):
        score_batch(batch, Prediction(key, np.full_like(values, np.nan)))
    origins = tuple(origin for item in dev.validation_batches(16) for origin in item.key.origins)
    assert origins == tuple(plan.origins('validation')) and len(origins) % 16 != 0


def test_dlinear_uses_shared_linear_projections_and_endpoint_padding(prefix):
    plan, _, _, _, _ = prefix
    assert plan.recipe.record()['channel_mode'] == 'shared'
    assert plan.recipe.record()['checkpoint'] == 'earliest_min_validation_mse'
    assert tuple(plan.recipe.lr(i) for i in range(1, 5)) == (.0001, .0001, .00005, .000025)
    assert Protocol('Electricity', 96).recipe.initial_lr == .001
    state = torch.random.get_rng_state().clone()
    model = paper_dlinear.build_dlinear(plan)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert sum(parameter.numel() for parameter in model.parameters()) == 2 * plan.horizon * (96 + 1)
    with torch.no_grad():
        for layer in (model.seasonal, model.trend):
            layer.weight.zero_()
            layer.bias.zero_()
        model.trend.weight[0, 0] = 1.
        model.seasonal.weight[1, 0] = 1.
        values = torch.stack((torch.arange(96), torch.full((96,), 4)), dim=-1)[None].float()
        forecast = model(values)
    assert tuple(forecast.shape) == (1, 96, 2)
    assert forecast[0, 0].tolist() == pytest.approx([sum(range(13)) / 25, 4.])
    assert forecast[0, 1].tolist() == pytest.approx([-sum(range(13)) / 25, 0.])
    with pytest.raises(ProtocolError, match='expects'):
        model(values[:, :, :1])


def test_dlinear_checkpoint_contract_without_training(prefix, monkeypatch):
    plan, receipt, _, _, path = prefix
    dev = _read(plan, receipt, path)
    observed_lr = []
    scores = iter((1., .4, .4, .6, .7))

    def fake_epoch(data, model, optim, device, generator):
        assert data is dev and device == 'cpu'
        observed_lr.append(optim.param_groups[0]['lr'])
        with torch.no_grad():
            model.trend.bias.fill_(len(observed_lr))

    def fake_validation(data, model, device):
        value = next(scores)
        return Score(value, value, 2)

    monkeypatch.setattr(paper_dlinear, '_fit_epoch', fake_epoch)
    monkeypatch.setattr(paper_dlinear, '_validate', fake_validation)
    fitted = paper_dlinear.fit_dlinear(dev)
    assert fitted.best_epoch == 2 and len(fitted.validation) == 5
    assert observed_lr == [plan.recipe.lr(epoch) for epoch in range(1, 6)]
    assert fitted.model.trend.bias.tolist() == [2.] * plan.horizon and not fitted.model.training


def test_epoch_uses_only_complete_train_batches_with_a_fake_update(monkeypatch):
    calls = []

    def batch(role, origins):
        ids = tuple(origins)
        calls.append((role, ids))
        return SimpleNamespace(history=np.zeros((len(ids), 3, 2)), truth=np.zeros((len(ids), 3, 2)))

    class Model:
        def train(self):
            pass

        def __call__(self, tensor):
            return tensor + 1

    protocol = SimpleNamespace(recipe=SimpleNamespace(batch_size=4), origins=lambda _: range(9))
    data = SimpleNamespace(protocol=protocol, batch=batch)
    optimizer = SimpleNamespace(zero_grad=lambda **_: None, step=lambda: calls.append('fake_step'))
    monkeypatch.setattr(torch.Tensor, 'backward', lambda _: None)
    paper_dlinear._fit_epoch(data, Model(), optimizer, 'cpu', torch.Generator(device='cpu').manual_seed(7))
    assert calls[1::2] == ['fake_step', 'fake_step']
    left, right = calls[::2]
    assert left[0] == right[0] == 'train'
    assert len(set(left[1] + right[1])) == 8
    protocol.origins = lambda _: range(2)
    with pytest.raises(ProtocolError, match='complete DLinear batch'):
        paper_dlinear._fit_epoch(data, Model(), optimizer, 'cpu', torch.Generator(device='cpu').manual_seed(7))


def test_validation_weights_the_short_final_batch_by_forecast_cells():
    key = BatchKey('a' * 64, 'b' * 64, 'validation', ('a', 'b'), (100, 101))
    batches = (Batch(key, np.ones((2, 1, 2)), np.zeros((2, 1, 2))),
               Batch(replace(key, origins=(102,)), np.ones((1, 1, 2)) * 2, np.zeros((1, 1, 2))))

    class IdentityModel:
        def eval(self):
            pass

        def __call__(self, variables):
            return variables

    data = SimpleNamespace(protocol=SimpleNamespace(recipe=SimpleNamespace(batch_size=2)),
                           validation_batches=lambda _: iter(batches))
    assert paper_dlinear._validate(data, IdentityModel(), 'cpu') == Score(2., 4. / 3, 6)
