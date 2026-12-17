from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from benchmark.industrial.experiments import paper_forecast_recipe_run, paper_forecast_refit as fit
from benchmark.industrial.experiments.paper_exact_weights import (
    ExactWeightStore, FitEvidence, IncompatibleWeights, WeightConflict, WeightKey, prefix_digest,
)
from benchmark.industrial.protocols.paper_forecast_recipes import CONTROL, Plan, Recipe


def _key(**changes):
    base = dict(task='Series', role='screening', cutoff=20, context=5, family='resnet', horizon=2,
                seed=42, recipe=CONTROL)
    base.update({name + '_sha256': '1' * 64 for name in (
        'train', 'split', 'prefix', 'architecture', 'inputs', 'epoch_policy', 'runtime', 'numerics')})
    return WeightKey(**{**base, **changes})


def _model(value=1., dtype=torch.float32):
    model = nn.Sequential(nn.Linear(5, 2), nn.BatchNorm1d(2)).to(dtype)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(value)
    return model


def _evidence():
    return FitEvidence(20, 14, 2, 2, 0., 1., 0., 1.)


@pytest.mark.parametrize('change', [
    dict(task='Other'), dict(role='assessment'), dict(train_sha256='2' * 64), dict(split_sha256='2' * 64),
    dict(prefix_sha256='2' * 64), dict(cutoff=21), dict(context=6), dict(horizon=3), dict(seed=123),
    dict(family='deepar'), dict(architecture_sha256='2' * 64), dict(inputs_sha256='2' * 64),
    dict(recipe=Recipe(300, 32)), dict(recipe=Recipe(1000, 64)), dict(epoch_policy_sha256='2' * 64),
    dict(runtime_sha256='2' * 64), dict(numerics_sha256='2' * 64),
])
def test_each_exact_identity_part_isolates_the_checkpoint(tmp_path, change):
    store = ExactWeightStore(tmp_path)
    key = _key()
    assert store.publish(key, _model(), _evidence())
    altered = _key(**change)
    assert key.digest != altered.digest and store.read(altered) is None


def test_prefix_hash_distinguishes_order_content_and_dtype():
    original = np.arange(20, dtype=np.float64)
    assert prefix_digest(original) == prefix_digest(original.copy())
    assert prefix_digest(original) != prefix_digest(original[::-1])
    assert prefix_digest(original) != prefix_digest(original + .01)
    assert prefix_digest(original) != prefix_digest(original.astype('float32'))
    with pytest.raises(ValueError, match='finite ordered'):
        prefix_digest(np.array([np.nan]))


def test_checkpoint_does_not_alias_source_snapshot_or_receiver(tmp_path):
    key, store = _key(), ExactWeightStore(tmp_path)
    source = _model()
    store.publish(key, source, _evidence())
    path, = list(tmp_path.iterdir())
    original = path.read_bytes()
    snapshot = store.read(key)
    first, second = _model(0.), _model(0.)
    with torch.no_grad():
        source[0].weight.zero_()
    snapshot.restore(first)
    with torch.no_grad():
        first[0].weight.add_(5)
        first[1].num_batches_tracked.add_(3)
    snapshot.restore(second)
    torch.testing.assert_close(second[0].weight, torch.ones_like(second[0].weight), rtol=0, atol=0)
    assert second[1].num_batches_tracked.item() == 0
    store.read(key).restore(first)
    assert torch.equal(first[0].weight, second[0].weight)
    assert path.read_bytes() == original


@pytest.mark.parametrize('type_change', ['shape', 'dtype', 'names'])
def test_incompatible_receiver_is_rejected_before_copy(tmp_path, type_change):
    key, store = _key(), ExactWeightStore(tmp_path)
    store.publish(key, _model(), _evidence())
    receiver = (nn.Sequential(nn.Linear(4, 2), nn.BatchNorm1d(2)) if type_change == 'shape'
                else _model(0., dtype=torch.float64) if type_change == 'dtype' else nn.Linear(5, 2))
    before = {name: tensor.clone() for name, tensor in receiver.state_dict().items()}
    with pytest.raises(IncompatibleWeights, match='names, shapes or dtypes'):
        store.read(key).restore(receiver)
    assert all(torch.equal(value, before[name]) for name, value in receiver.state_dict().items())


@pytest.mark.parametrize('change', ['garbage', 'identity', 'weights', 'normalization', 'partial'])
def test_present_incompatible_files_do_not_become_cache_misses(tmp_path, change):
    key, store = _key(), ExactWeightStore(tmp_path)
    store.publish(key, _model(), _evidence())
    path, = list(tmp_path.iterdir())
    if change == 'garbage':
        path.write_bytes(b'not a checkpoint')
    elif change == 'partial':
        path.write_bytes(path.read_bytes()[:64])
    else:
        row = torch.load(path, weights_only=True)
        if change == 'identity':
            row['key']['seed'] = 999
        elif change == 'weights':
            row['weights']['0.weight'].add_(.5)
        else:
            row['evidence']['x_spread'] = 0.
        torch.save(row, path)
    with pytest.raises(IncompatibleWeights):
        store.read(key)


def test_concurrent_publication_is_idempotent_and_never_replaces_first_write(tmp_path):
    key, store, state = _key(), ExactWeightStore(tmp_path), _model()
    together = Event()

    def publish(_):
        assert together.wait(timeout=5)
        return store.publish(key, state, _evidence())

    with ThreadPoolExecutor(max_workers=4) as threads:
        futures = [threads.submit(publish, index) for index in range(4)]
        together.set()
        assert sum(item.result(timeout=10) for item in futures) == 1
    path, = list(tmp_path.iterdir())
    before = path.read_bytes()
    with pytest.raises(WeightConflict, match='already owns'):
        store.publish(key, _model(2.), _evidence())
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


def test_cancel_before_commit_and_missing_fit_evidence_leave_no_artifact(tmp_path):
    store, key = ExactWeightStore(tmp_path), _key()
    after_serializing = iter((False, True))
    with pytest.raises(InterruptedError, match='cancelled'):
        store.publish(key, _model(), _evidence(), cancelled=lambda: next(after_serializing))
    assert not list(tmp_path.iterdir())
    with pytest.raises(IncompatibleWeights, match='full-prefix'):
        store.publish(key, _model(), replace(_evidence(), refit_steps=0))
    assert not list(tmp_path.iterdir())


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(5, 2)

    def forward(self, windows):
        return self.linear(windows[:, 0])


@pytest.fixture
def admitted(monkeypatch, tmp_path):
    plan = Plan('Synthetic', '1' * 64, '2' * 64, 80, 2, 4, 5, 42, 'cpu', (52, 56), (60,), 100.)
    store, history = ExactWeightStore(tmp_path), np.arange(52, dtype=np.float64)
    monkeypatch.setattr(paper_forecast_recipe_run, '_runtime', lambda: plan.runtime_sha256)
    monkeypatch.setattr(fit, '_network', lambda *args: (_Tiny(), nn.MSELoss()))

    def successful(prefix, plan, family, recipe, device):
        assert len(prefix) == 52 and not prefix.flags.writeable
        model, _ = fit._model_for_run(family, plan, device)
        x_scale, y_scale = fit.Scale(17., 4.), fit.Scale(9., 2.)
        state = SimpleNamespace(model=model, x_scale=x_scale, y_scale=y_scale, predict=lambda window:
                                fit._point_forecast(model, window, x_scale, y_scale, False, device))
        trace = dict(route='fresh_full_refit', full_end=52, full_rows=46, selected_epoch=2,
                     selection_optimizer_steps=8, refit_optimizer_steps=4)
        return state, trace

    monkeypatch.setattr(fit, '_fit_state', successful)
    return plan, history, store


def test_exact_hit_matches_scratch_and_never_allocates_optimizer(monkeypatch, admitted):
    plan, history, store = admitted
    scratch, _ = fit.fit_exact_prefix(history, plan, plan.key, 'resnet', CONTROL, role='screening')
    first, fresh = fit.fit_exact_prefix(history, plan, plan.key, 'resnet', CONTROL, role='screening', store=store)
    assert fresh['publication'] == 'created' and fresh['refit_optimizer_steps'] == 4
    np.testing.assert_array_equal(scratch, first)

    def forbidden(*args, **kwargs):
        pytest.fail('A fit or optimizer was entered on an exact hit')

    monkeypatch.setattr(fit, '_fit_state', forbidden)
    monkeypatch.setattr(torch.optim, 'AdamW', forbidden)
    replay, hit = fit.fit_exact_prefix(history, plan, plan.key, 'resnet', CONTROL, role='screening', store=store)
    assert replay.tobytes() == first.tobytes()
    assert hit['weight_key'] == fresh['weight_key']
    assert hit['route'] == 'exact' and hit['selection_optimizer_steps'] == hit['refit_optimizer_steps'] == 0


def test_actual_profile_and_admitted_role_are_part_of_the_guard(monkeypatch, admitted):
    plan, history, store = admitted
    real = fit._numerics
    first = fit._weight_key(history, plan, 'resnet', CONTROL, 'screening', torch.device('cpu'))
    monkeypatch.setattr(fit, '_numerics', lambda device: {**real(device), 'matmul_precision': 'other'})
    other = fit._weight_key(history, plan, 'resnet', CONTROL, 'screening', torch.device('cpu'))
    assert first.digest != other.digest
    with pytest.raises(ValueError, match='admitted TRAIN role'):
        fit.fit_exact_prefix(history, plan, plan.key, 'resnet', CONTROL, role='assessment', store=store)
    with pytest.raises(ValueError, match='pinned exact'):
        fit.fit_exact_prefix(history, plan, '0' * 64, 'resnet', CONTROL, role='screening', store=store)


@pytest.mark.parametrize('failure', ['fit', 'cancel', 'prediction'])
def test_failed_or_cancelled_refit_does_not_publish(monkeypatch, admitted, failure):
    plan, history, store = admitted
    stopped, successful = Event(), fit._fit_state

    def fail_or_cancel(*args):
        if failure == 'fit':
            raise RuntimeError('fit failed')
        run, trace = successful(*args)
        if failure == 'cancel':
            stopped.set()
            run.predict = lambda window: pytest.fail('A cancelled fit must not continue to prediction')
        else:
            run.predict = lambda window: np.array([[np.nan, 0.]])
        return run, trace

    monkeypatch.setattr(fit, '_fit_state', fail_or_cancel)
    with pytest.raises((RuntimeError, ValueError, InterruptedError)):
        fit.fit_exact_prefix(history, plan, plan.key, 'resnet', CONTROL, role='screening', store=store,
                             cancelled=stopped.is_set)
    assert not list(store.directory.iterdir())
