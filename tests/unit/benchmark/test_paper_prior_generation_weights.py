from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from benchmark.industrial.experiments import paper_forecast_recipe_run, paper_forecast_refit as fit
from benchmark.industrial.experiments import paper_prior_generation_weights as warm
from benchmark.industrial.experiments.paper_exact_weights import ExactWeightStore, FitEvidence, IncompatibleWeights
from benchmark.industrial.protocols.paper_forecast_recipes import CONTROL, Plan, Recipe


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(5, 2)

    def forward(self, windows):
        return self.linear(windows[:, 0])


def _set(model, value):
    with torch.no_grad():
        for weight in model.parameters():
            weight.fill_(value)
    return model


@pytest.fixture
def trial(monkeypatch, tmp_path):
    plan = Plan('Synthetic', '1' * 64, '2' * 64, 90, 2, 4, 5, 42, 'cpu',
                (52, 56), (60, 69, 71, 73, 75, 80), 100.)
    monkeypatch.setattr(paper_forecast_recipe_run, '_runtime', lambda: plan.runtime_sha256)
    monkeypatch.setattr(fit, '_network', lambda *args: (_Tiny(), nn.MSELoss()))
    history = np.arange(75, dtype=np.float64)
    stores = []
    for name in ('donor', 'control', 'treatment'):
        path = tmp_path / name
        path.mkdir()
        stores.append(ExactWeightStore(path))
    return plan, history, *stores


def _key(plan, history, family='resnet', recipe=CONTROL, role='assessment'):
    return fit._weight_key(history, plan, family, recipe, role, torch.device('cpu'))


def _accepted(store, plan, key, *, generation=3, candidate='a', value=1.):
    rows = key.cutoff - key.context - key.horizon + 1
    steps = (rows + key.recipe.batch_size - 1) // key.recipe.batch_size
    evidence = FitEvidence(key.cutoff, rows, 1, steps, 12., 3., 20., 4.)
    store.publish(key, _set(_Tiny(), value), evidence)
    return warm.Donor(plan.key, generation, candidate, key, store.read(key).checksum, 5.)


def _fake_refit(monkeypatch, seen):
    def run(history, case, family, recipe, device, *, initialize=None):
        assert not history.flags.writeable
        model = _set(_Tiny(), .5)
        if initialize is not None:
            initialize(model)
            seen.append(float(model.linear.weight[0, 0].detach()))
            other = _Tiny()
            initialize(other)
            _set(model, 2.)
            assert torch.all(other.linear.weight == seen[-1])
        first_scale, second_scale = fit.Scale(5., 4.), fit.Scale(8., 2.)
        state = SimpleNamespace(model=model, x_scale=first_scale, y_scale=second_scale,
                                predict=lambda window: fit._point_forecast(
                                    model, window, first_scale, second_scale, False, device))
        rows = len(history) - case.context - case.horizon + 1
        steps = (rows + recipe.batch_size - 1) // recipe.batch_size
        return state, dict(route='fresh_full_refit', full_end=len(history), full_rows=rows, selected_epoch=1,
                           selection_optimizer_steps=3, refit_optimizer_steps=steps)

    monkeypatch.setattr(warm, '_fit_state', run)
    monkeypatch.setattr(fit, '_fit_state', run)


def _forecast(plan, history, store, *, catalog=None, donor_store=None, generation=4):
    if catalog is None:
        return warm.fit_generation_prefix(history, plan, plan.key, 'resnet', CONTROL,
                                          role='assessment', generation=generation, mode=warm.EXACT_ONLY, store=store)
    return warm.fit_generation_prefix(history, plan, plan.key, 'resnet', CONTROL,
                                      role='assessment', generation=generation, mode=warm.EXACT_PLUS_WARM, store=store,
                                      catalog=catalog, catalog_pin=catalog.digest, donor_store=donor_store)


def test_prior_generation_catalog_is_order_independent_and_same_generation_is_only_diagnostic(trial, monkeypatch):
    plan, history, donors, _, stores = trial
    older = _accepted(donors, plan, _key(plan, history[:60]), generation=2, candidate='old')
    shorter = _accepted(donors, plan, _key(plan, history[:69]), candidate='short')
    first = _accepted(donors, plan, _key(plan, history[:71]), candidate='a')
    equal = replace(first, candidate_id='b')
    current = replace(first, generation=4, candidate_id='current')
    candidates = (equal, shorter, older, first)
    catalog = warm.freeze_catalog(plan.key, 4, candidates, donors)
    assert catalog.digest == warm.freeze_catalog(plan.key, 4, reversed(candidates), donors).digest
    with pytest.raises(ValueError, match='completed earlier generations'):
        warm.DonorCatalog(plan.key, 4, (current,))
    with pytest.raises(ValueError, match='Duplicate'):
        warm.DonorCatalog(plan.key, 4, (first, first))

    seen = []
    _fake_refit(monkeypatch, seen)
    result = _forecast(plan, history, stores, catalog=catalog, donor_store=donors)
    assert seen == [1.] and result.trace['donor']['candidate_id'] == 'a'
    assert result.trace['route'] == 'warm_prior_generation'
    assert result.trace['donor_relation'] == 'previous_generation'
    assert not list(stores.directory.iterdir())
    report = warm.same_generation_candidates(result, history, plan, (current, first))
    assert report == (dict(candidate_id='current', cutoff=71, generation=4, relation='same_generation_diagnostic'),)


@pytest.mark.parametrize('bad', [
    'future', 'inside_validation', 'modified_prefix', 'wrong_role', 'different_recipe',
    'wrong_seed', 'runtime', 'input', 'unadmitted_origin', 'older_generation',
])
def test_incompatible_donor_is_not_used_and_control_path_still_works(trial, monkeypatch, bad):
    plan, history, donors, _, stores = trial
    key = _key(plan, history[:69])
    generation = 3
    if bad == 'future':
        key = _key(plan, np.arange(80, dtype=float))
    elif bad == 'inside_validation':
        key = _key(plan, history[:73])
    elif bad == 'modified_prefix':
        key = _key(plan, history[:69] + 1.)
    elif bad == 'wrong_role':
        key = _key(plan, history[:56], role='screening')
    elif bad == 'different_recipe':
        key = replace(key, recipe=Recipe(3000, 64))
    elif bad == 'wrong_seed':
        key = replace(key, seed=3)
    elif bad == 'runtime':
        key = replace(key, runtime_sha256='0' * 64)
    elif bad == 'input':
        key = replace(key, inputs_sha256='0' * 64)
    elif bad == 'unadmitted_origin':
        key = _key(plan, history[:68])
    else:
        generation = 2
    entry = _accepted(donors, plan, key, generation=generation)
    catalog = warm.freeze_catalog(plan.key, 4, (entry,), donors)
    seen = []
    _fake_refit(monkeypatch, seen)
    result = _forecast(plan, history, stores, catalog=catalog, donor_store=donors)
    assert not seen and result.trace['route'] == 'fresh_full_refit'
    assert len(list(stores.directory.iterdir())) == 1


def test_checkpoint_digest_and_plan_pin_are_required(trial, monkeypatch):
    plan, history, donors, _, stores = trial
    entry = _accepted(donors, plan, _key(plan, history[:69]))
    with pytest.raises(ValueError, match='same plan'):
        warm.DonorCatalog(plan.key, 4, (replace(entry, plan_sha256='0' * 64),))
    with pytest.raises(IncompatibleWeights, match='differs'):
        warm.freeze_catalog(plan.key, 4, (replace(entry, checkpoint_sha256='0' * 64),), donors)
    catalog = warm.freeze_catalog(plan.key, 4, (entry,), donors)
    with pytest.raises(ValueError, match='pinned donor catalog'):
        warm.fit_generation_prefix(history, plan, plan.key, 'resnet', CONTROL, role='assessment', generation=4,
                                   mode=warm.EXACT_PLUS_WARM, store=stores, catalog=catalog,
                                   catalog_pin='0' * 64, donor_store=donors)
    donors._path(entry.key).unlink()
    _fake_refit(monkeypatch, [])
    with pytest.raises(IncompatibleWeights, match='missing'):
        _forecast(plan, history, stores, catalog=catalog, donor_store=donors)
    assert not list(stores.directory.iterdir())


def test_failed_warm_refit_keeps_cost_and_donor_identity_without_publishing(trial, monkeypatch):
    plan, history, donors, _, stores = trial
    entry = _accepted(donors, plan, _key(plan, history[:69]))
    catalog = warm.freeze_catalog(plan.key, 4, (entry,), donors)
    failures = []

    def broken(*args, **kwargs):
        raise RuntimeError('optimizer refused the batch')

    monkeypatch.setattr(warm, '_fit_state', broken)
    with pytest.raises(RuntimeError, match='refused'):
        warm.fit_generation_prefix(history, plan, plan.key, 'resnet', CONTROL, role='assessment', generation=4,
                                   mode=warm.EXACT_PLUS_WARM, store=stores, catalog=catalog, catalog_pin=catalog.digest,
                                   donor_store=donors, on_failure=failures.append)
    receipt, = failures
    assert receipt['status'] == 'failed' and receipt['error_type'] == 'RuntimeError'
    assert receipt['donor']['checkpoint_sha256'] == entry.checkpoint_sha256
    assert receipt['elapsed_seconds'] >= 0. and not list(stores.directory.iterdir())


def test_control_and_warm_pair_charges_donor_and_leaves_donor_unchanged(trial, monkeypatch):
    plan, history, donors, control_store, treatment_store = trial
    seen = []
    _fake_refit(monkeypatch, seen)
    source = _forecast(plan, history[:69], donors, generation=3)
    entry = warm.accept_fresh_donor(source, 'source', donors)
    donor_file = donors._path(entry.key)
    original = donor_file.read_bytes()
    catalog = warm.freeze_catalog(plan.key, 4, (entry,), donors)
    control = _forecast(plan, history, control_store)
    treatment = _forecast(plan, history, treatment_store, catalog=catalog, donor_store=donors)
    result = warm.compare_generation_pair(control, treatment, control.prediction)
    assert result['paired'] and result['treatment_applied']
    assert result['rmse']['exact_only'] == 0. < result['rmse']['warm']
    assert result['wall_seconds']['donor_preparation'] == entry.preparation_seconds
    assert result['wall_seconds']['warm_total'] == (
        treatment.elapsed_seconds + entry.preparation_seconds + catalog.verification_seconds)
    assert donor_file.read_bytes() == original
    with pytest.raises(ValueError, match='Only a successful'):
        warm.accept_fresh_donor(treatment, 'treatment', treatment_store)


def test_exact_hit_has_priority_and_different_entry_cache_states_never_pair(trial, monkeypatch):
    plan, history, donors, store, _ = trial
    entry = _accepted(donors, plan, _key(plan, history[:69]))
    catalog = warm.freeze_catalog(plan.key, 4, (entry,), donors)
    _fake_refit(monkeypatch, [])
    fresh = _forecast(plan, history, store)

    def forbidden(*args, **kwargs):
        pytest.fail('A donor or optimizer was entered on an exact hit')

    monkeypatch.setattr(warm, '_warm_miss', forbidden)
    monkeypatch.setattr(torch.optim, 'AdamW', forbidden)
    exact = _forecast(plan, history, store, catalog=catalog, donor_store=donors)
    exact_control = _forecast(plan, history, store)
    assert exact.trace['refit_optimizer_steps'] == exact.trace['selection_optimizer_steps'] == 0
    assert exact.prediction == fresh.prediction
    assert not warm.compare_generation_pair(fresh, exact, fresh.prediction)['paired']
    assert warm.compare_generation_pair(exact_control, exact, fresh.prediction)['paired']
    changed = replace(exact, trace={**exact.trace, 'checkpoint_sha256': '0' * 64})
    assert not warm.compare_generation_pair(exact_control, changed, fresh.prediction)['paired']


def test_initializer_runs_on_two_fresh_networks_before_their_optimizers(trial, monkeypatch):
    plan, history, donors, _, _ = trial
    entry = _accepted(donors, plan, _key(plan, history[:69]))
    snapshot = donors.read(entry.key)
    created, optimizers = [], []
    adamw = torch.optim.AdamW

    def optimizer(params, **kwargs):
        params = tuple(params)
        assert all(torch.all(param == 1.) for param in params)
        fresh = adamw(params, **kwargs)
        optimizers.append(fresh)
        assert not fresh.state
        return fresh

    def initialize(model):
        created.append(model)
        snapshot.restore(model)

    monkeypatch.setattr(torch.optim, 'AdamW', optimizer)
    # Keep training simulated: exercise the real session construction and initialization order.
    monkeypatch.setattr(fit, 'TrainingSession', lambda *args: SimpleNamespace(run=lambda **kwargs: None))
    monkeypatch.setattr(fit, '_select', lambda *args: ((.001,), (1.,), 'synthetic'))
    _, trace = fit._fit_state(history, plan, 'resnet', CONTROL, torch.device('cpu'), initialize=initialize)
    assert len(created) == len(optimizers) == 2 and created[0] is not created[1]
    assert optimizers[0] is not optimizers[1] and trace['full_end'] == len(history)
