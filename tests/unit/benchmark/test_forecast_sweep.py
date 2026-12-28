from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmark.industrial.experiments import paper_forecast_recipe_run as runner
from benchmark.industrial.experiments.paper_ordered_windows import RecordedTraining
from benchmark.industrial.experiments.server_admission import sweep
from benchmark.industrial.protocols.paper_forecast_recipes import CONTROL, ORDERED_REPLAY, ORDERED_WINDOWS, Plan


def test_parallel_budget_drains_second_worker_and_blocks_unissued_work():
    submitted = []

    class Pool:
        def submit(self, fn, series, plan, family, recipe, origin):
            assert not np.shares_memory(series, source) and len(series) == origin + plan.horizon
            submitted.append(origin)
            future = Future()
            future.set_result((len(submitted), 1000, dict(status='scored', seconds=6.)))
            return future

    source = np.arange(60.)
    budget = runner._Budget(10)
    rows = sweep._batch(Pool(), source, SimpleNamespace(horizon=3),
                        [('inception', CONTROL, x) for x in (10, 20, 30)], budget)
    assert submitted == [10, 20] and budget.spent == 12
    assert [r['status'] for r in rows] == ['scored', 'over_budget', 'not_admitted']


def test_concurrent_verification_checks_charge_and_prediction_not_just_winners():
    plan = Plan('Y', '1' * 64, '2' * 64, 72, 6, 1, 24, 42, 'cuda:0', (54, 60), (66,), 900, ORDERED_WINDOWS)
    row = dict(worker=1, seconds=4., peak_bytes=512, forecast=[0.] * 6, rmse=.1, recipe={'batch_size': 16},
               training=dict(fit_profile=ORDERED_WINDOWS, selected_epoch=1, learning_rates=[.001]))
    data = dict(execution=dict(workers=2, profile=ORDERED_WINDOWS),
                total_seconds=dict(cap=900, fixed=4., screened=12.), screening=[row, dict(row, worker=2)],
                fixed=[row], screened=[row])
    sweep.verify(plan, data)
    with pytest.raises(ValueError, match='charge'):
        sweep.verify(plan, dict(data, total_seconds=dict(cap=900, fixed=4, screened=8)))
    with pytest.raises(ValueError, match='reproduce'):
        sweep.verify(plan, dict(data, screened=[dict(row, forecast=[1.] * 6)]))
    with pytest.raises(ValueError, match='concurrent profile'):
        sweep.verify(replace(plan, fit_profile=ORDERED_REPLAY), data)
    with pytest.raises(ValueError, match='CUDA-only'):
        replace(plan, device='cpu', fit_profile=ORDERED_REPLAY)


@pytest.mark.parametrize('fail', [False, True])
def test_capture_uses_private_inputs_and_restores_buffers_even_on_failure(monkeypatch, fail):
    sample = torch.ones(3, 5)
    model = torch.nn.BatchNorm1d(5)
    before = {name: value.clone() for name, value in model.named_buffers()}

    def capture(module, inputs):
        inputs[0].zero_()
        module(inputs[0])
        if fail:
            raise RuntimeError('capture failed')
        return module

    monkeypatch.setattr(torch.cuda, 'make_graphed_callables', capture)
    if fail:
        with pytest.raises(RuntimeError, match='capture failed'):
            RecordedTraining(model, sample)
    else:
        replay = RecordedTraining(model, sample)
    assert torch.all(sample == 1.)
    assert all(torch.equal(value, before[name]) for name, value in model.named_buffers())
    if not fail:
        assert replay(sample[:2]).shape == (2, 5)
        assert model.num_batches_tracked.item() == 1
