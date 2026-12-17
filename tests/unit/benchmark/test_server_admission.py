from dataclasses import asdict
from types import SimpleNamespace

import pytest

from benchmark.industrial.experiments.server_admission.forecast import (
    EXTERNAL, origins, select, validate_fit, verify_screen,
)
from benchmark.industrial.protocols.paper_m4 import frozen_panel
from benchmark.industrial.protocols.paper_forecast_recipes import ARCHITECTURES, CONTROL, Plan, grid


def test_forecast_selection_uses_horizon_and_rank_not_quality():
    assert origins(71, 6) is None
    assert origins(72, 6) == ((54, 60), (66,))
    assert origins(263, 48) is None
    assert origins(264, 48) == ((120, 168), (216,))
    assert select('Yearly', ['Y2', 'Y1'], {'Y1': 165, 'Y2': 72, EXTERNAL: 371}) == 'Y2'


def test_only_technical_yearly_allows_the_explicit_external_series():
    assert EXTERNAL not in frozen_panel()['Yearly']
    assert select('Yearly', ['Y1'], {'Y1': 55, EXTERNAL: 371}) == EXTERNAL
    with pytest.raises(ValueError, match='eligible'):
        select('Monthly', ['M1'], {'M1': 50, EXTERNAL: 371})


@pytest.mark.parametrize('bad', [
    {'device': 'cpu'}, {'selection_optimizer_steps': 0}, {'refit_optimizer_steps': 0}, {'full_end': 59},
])
def test_cuda_fit_requires_evidence_from_both_passes(bad):
    trace = dict(device='cuda:0', selection_optimizer_steps=1, refit_optimizer_steps=2, full_end=60)
    validate_fit(dict(status='scored', origin=60, training=trace))
    with pytest.raises(ValueError, match='CUDA'):
        validate_fit(dict(status='scored', origin=60, training={**trace, **bad}))


def test_shortened_screening_cannot_enter_timing_comparison():
    with pytest.raises(ValueError, match='Missing'):
        verify_screen(SimpleNamespace(key='plan'), dict(plan_sha256='plan', screening=[{}] * 35, complete=True))


def test_replay_checks_uniqueness_and_the_actual_choice():
    plan = Plan('Y15064', '1' * 64, '2' * 64, 72, 6, 1, 24, 42, 'cuda:0', (54, 60), (66,), 900)

    def measured(family, recipe, origin):
        return dict(family=family, origin=origin, recipe=asdict(recipe), seconds=1., rmse=1., status='scored',
                    training=dict(device='cuda:0', full_end=origin, selection_optimizer_steps=1, refit_optimizer_steps=1))

    screen = [measured(f, r, o) for f, r in grid() for o in plan.screening]
    assessment = [measured(f, CONTROL, 66) for f in ARCHITECTURES]
    report = dict(plan_sha256=plan.key, task=plan.task, complete=True, role='train_only', screening=screen,
                  fixed=assessment, screened=assessment,
                  recipe={family: dict(learning_rate=.001, batch_size=32) for family in ARCHITECTURES})
    assert len(verify_screen(plan, report)) == 64
    with pytest.raises(ValueError, match='exactly one'):
        verify_screen(plan, dict(report, screening=screen[:-1] + [screen[0]]))
    with pytest.raises(ValueError, match='assessment'):
        verify_screen(plan, dict(report, fixed=assessment[1:]))
    with pytest.raises(ValueError, match='selection'):
        verify_screen(plan, dict(report, recipe={}))
