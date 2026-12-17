from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from benchmark.industrial.experiments import paper_forecast_recipe_run as runner
from benchmark.industrial.protocols.assets import LocalAsset
from benchmark.industrial.protocols.paper_forecast_recipes import ARCHITECTURES, CONTROL, Plan, Recipe, Trial, choose, grid


def _plan(**kwargs):
    base = dict(task='Synthetic H2', train_sha256='1' * 64, runtime_sha256='2' * 64, train_length=80, horizon=2,
                season=4, context=5, seed=42, device='cpu', screening=(52, 56), assessment=(60, 67), total_seconds=1000.)
    return Plan(**{**base, **kwargs})


def _trials(plan, change=lambda family, recipe, origin: 1.):
    return [Trial(family, recipe, origin, 1., rmse=rmse, reason='synthetic failure' if rmse is None else None)
            for family, recipe in grid() for origin in plan.screening
            for rmse in (change(family, recipe, origin),)]


def test_grid_and_control_are_pinned_to_the_three_architectures():
    catalog = grid()
    assert len(catalog) == len(set(catalog)) == 18
    assert Counter(family for family, _ in catalog) == dict(deepar=6, inception=6, resnet=6)
    assert {recipe.lr_micros for family, recipe in catalog if family == 'deepar'} == {300, 1000}
    for family in ('inception', 'resnet'):
        assert {recipe.lr_micros for head, recipe in catalog if head == family} == {1000, 3000}
    assert {recipe.batch_size for _, recipe in catalog} == {16, 32, 64}
    plan = _plan()
    frozen, missing = choose(plan, _trials(plan))
    assert not missing and dict(frozen.choices) == dict.fromkeys(ARCHITECTURES, CONTROL)
    config = frozen.config(plan)
    assert all(value == dict(learning_rate=.001, batch_size=32) for value in config.values())
    config['resnet']['batch_size'] = 16
    assert frozen.config(plan)['resnet']['batch_size'] == 32
    with pytest.raises(ValueError, match='exact task'):
        frozen.config(replace(plan, seed=9))


def test_failed_window_never_wins_and_ties_without_control_are_deterministic():
    plan = _plan()

    def score(family, recipe, origin):
        if family == 'resnet' and recipe in (CONTROL, Recipe(1000, 16)):
            return None if origin == 56 else .1
        return 2. if recipe == CONTROL else 1.

    frozen, missing = choose(plan, _trials(plan, score))
    assert not missing
    assert dict(frozen.choices) == dict(deepar=Recipe(300, 16), inception=Recipe(1000, 16), resnet=Recipe(1000, 64))
    broken = _trials(plan, lambda family, recipe, origin: None if family == 'inception' else 1.)
    assert choose(plan, broken) == (None, ('inception',))
    with pytest.raises(ValueError, match='exactly one'):
        choose(plan, broken[:-1] + [broken[0]])


@pytest.mark.parametrize('bad', [
    dict(screening=(52, 53)), dict(assessment=(57,)), dict(assessment=(79,)), dict(screening=(40, 56)),
    dict(total_seconds=float('inf')), dict(device='cuda'), dict(train_sha256='broken'),
])
def test_plan_rejects_leakage_and_unsupported_configuration(bad):
    with pytest.raises(ValueError):
        _plan(**bad)


@pytest.fixture
def train_asset(tmp_path, monkeypatch):
    path = tmp_path / 'forecast-train.npy'
    np.save(path, np.arange(80, dtype=float), allow_pickle=False)
    asset = LocalAsset(path.name, sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(runner, '_runtime', lambda: '2' * 64)
    return tmp_path, asset


def test_exact_screening_grid_and_shared_recipes_with_no_future_input(train_asset, monkeypatch):
    root, asset = train_asset
    plan = _plan(train_sha256=asset.sha256)
    calls = []

    def fake_fit(history, received, family, recipe):
        assert received == plan and history.base is None and not history.flags.writeable
        origin = len(history)
        np.testing.assert_array_equal(history, np.arange(origin))
        calls.append((family, recipe, origin))
        correction = float(recipe.batch_size != 64)
        return np.arange(origin, origin + plan.horizon) + correction, dict(route='fresh_full_refit', full_end=origin)

    monkeypatch.setattr(runner, '_fit', fake_fit)
    result = runner.run_on_train(root, asset, plan, plan.key)
    assert calls[:36] == [(family, recipe, origin) for family, recipe in grid() for origin in plan.screening]
    assert Counter((family, origin) for family, _, origin in calls[36:]) == {
        (family, origin): 2 for family in ARCHITECTURES for origin in plan.assessment}
    assert result['recipe'] == dict(deepar=dict(learning_rate=.0003, batch_size=64),
                                    inception=dict(learning_rate=.001, batch_size=64),
                                    resnet=dict(learning_rate=.001, batch_size=64))
    assert result['complete'] and result['coverage'] == dict(expected=6, fixed=6, screened=6, paired=6)
    assert all(row['rmse_screened_minus_fixed'] == -1. for row in result['pairs'])
    assert all(row['mase_screened_minus_fixed'] == -.25 for row in result['pairs'])
    json.dumps(result, allow_nan=False)


def test_screening_is_charged_before_assessment_and_overrun_cannot_count(train_asset, monkeypatch):
    root, asset = train_asset
    plan = _plan(train_sha256=asset.sha256, total_seconds=37.5)
    clock = iter(range(500))
    monkeypatch.setattr(runner, 'perf_counter', lambda: next(clock))
    monkeypatch.setattr(runner, '_fit', lambda x, p, f, r: (
        np.full(p.horizon, x[-1]), dict(route='fresh_full_refit', full_end=len(x))))
    result = runner.run_on_train(root, asset, plan, plan.key)
    assert result['total_seconds'] == dict(cap=37.5, fixed=6., screened=38.)
    assert [row['status'] for row in result['screened']] == ['scored', 'over_budget', *(['not_admitted'] * 4)]
    assert result['coverage']['paired'] == 1 and not result['complete']
    assert 'rmse_screened_minus_fixed' not in result['pairs'][1]


def test_bad_plan_or_untrusted_file_is_rejected_before_learning(train_asset, monkeypatch):
    root, asset = train_asset
    plan = _plan(train_sha256=asset.sha256)

    def no_fit(*args):
        pytest.fail('A fit was started on inadmissible data')

    monkeypatch.setattr(runner, '_fit', no_fit)
    with pytest.raises(ValueError, match='pinned recipe plan'):
        runner.run_on_train(root, asset, plan, '0' * 64)
    with pytest.raises(ValueError, match='pinned forecast'):
        runner.run_on_train(root, LocalAsset('different.npy', asset.sha256), plan, plan.key)
    wrong_length = replace(plan, train_length=90)
    with pytest.raises(ValueError, match='TRAIN length'):
        runner.run_on_train(root, asset, wrong_length, wrong_length.key)


def test_full_refit_has_a_fresh_optimizer_and_replays_schedule_on_entire_prefix(monkeypatch):
    from benchmark.industrial.experiments import paper_forecast_refit as training

    plan, history = _plan(), np.arange(60, dtype=float)
    created, applied = [], []

    def fresh(values, family, case, recipe, device, epochs):
        rates = dict(lr=recipe.learning_rate)
        created.append((values.copy(), rates, epochs))
        return SimpleNamespace(
            model=SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device=device)])),
            optimizer=SimpleNamespace(param_groups=[rates]),
            rows=len(values) - case.context - case.horizon + 1, batches=5,
            session=SimpleNamespace(run=lambda *, until_epoch: applied.append((until_epoch, rates['lr']))),
            predict=lambda x: np.array([[60., 61.]]))

    def select(first, visible, origins, case):
        assert visible is history and origins == (56, 58) and first.rows == 50
        assert case == plan
        return (.001, .0005), (1.3, .9, 1.1), 'plateau'

    monkeypatch.setattr(training, '_new_run', fresh)
    monkeypatch.setattr(training, '_select', select)
    forecast, trace = training.fit_full_prefix(history, plan, 'resnet', CONTROL)
    assert trace['device'] == 'cpu'
    assert [len(row[0]) for row in created] == [56, 60]
    assert created[0][1] is not created[1][1] and [row[2] for row in created] == [150, 2]
    assert applied == [(1, .001), (2, .0005)]
    assert trace['full_rows'] == 54 and trace['refit_optimizer_steps'] == 10
    np.testing.assert_array_equal(forecast, [60., 61.])


@pytest.mark.parametrize('family', list(ARCHITECTURES))
def test_architectures_supply_the_frozen_horizon_without_optimizing(family):
    import torch
    from benchmark.industrial.experiments import paper_forecast_refit as training

    plan = _plan()
    history = np.arange(60, dtype=float)
    run = training._new_run(history, family, plan, Recipe(1000, 16), torch.device('cpu'), 2)
    predictions = run.predict(np.stack([history[-plan.context:], history[:plan.context]]))
    assert predictions.shape == (2, plan.horizon) and np.isfinite(predictions).all()
    assert run.rows == 54 and run.batches == 4 and run.session.progress.completed_epochs == 0
    assert not run.optimizer.state


def test_epoch_selection_records_the_rate_actually_used_before_plateau_updates():
    import torch
    from benchmark.industrial.experiments import paper_forecast_refit as training

    plan, history, origins = _plan(), np.arange(60, dtype=float), (56, 58)
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=.001)
    target = np.stack([history[start:start + plan.horizon] for start in origins])
    epoch = [0]
    parts = SimpleNamespace(optimizer=optimizer,
                            session=SimpleNamespace(run=lambda *, until_epoch: epoch.__setitem__(0, until_epoch)),
                            predict=lambda x: target + (0.25 if epoch[0] >= 12 else 1.))
    rates, losses, stop = training._select(parts, history, origins, plan)
    assert len(rates) == 12 and rates[:9] == (.001,) * 9
    assert rates[9:] == (.0005,) * 3 and losses[11] == .25
    assert len(losses) >= 30 and stop == 'plateau'


def test_failed_training_still_consumes_its_part_of_the_budget(monkeypatch):
    clock = iter((0., 2.))
    monkeypatch.setattr(runner, 'perf_counter', lambda: next(clock))
    budget = runner._Budget(5.)

    def fail():
        raise ValueError('synthetic training failure')

    assert budget.run(fail) == dict(status='failed', reason='ValueError: synthetic training failure', seconds=2.)
    assert budget.spent == 2.
