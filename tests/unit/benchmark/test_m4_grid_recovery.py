from concurrent.futures import Future
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from benchmark.industrial.experiments import paper_forecast_recipe_run as runner
from benchmark.industrial.experiments.paper_series.grid_recovery import GridJournal
from benchmark.industrial.experiments.paper_series.locks import save
from benchmark.industrial.experiments.paper_series.worker_cache import isolate_child, verify_indexes, worker_caches
from benchmark.industrial.experiments.server_admission import sweep
from benchmark.industrial.experiments.server_admission.forecast import verify_screen
from benchmark.industrial.protocols.paper_forecast_recipes import (
    ARCHITECTURES, CONTROL, ORDERED_REPLAY, Plan, admission_origins, grid,
)


def test_separate_indexes_including_replacements(monkeypatch):
    monkeypatch.delenv('CACHE_PATH', raising=False)
    monkeypatch.setenv('CACHE_PATH', 'unused')
    with worker_caches() as root:
        import os
        paths = []
        for _ in range(3):
            isolate_child()
            paths.append(os.path.join(os.environ['CACHE_PATH'], 'index.sqlite3'))
        session = SimpleNamespace(client=SimpleNamespace(run=lambda _: dict(enumerate(paths))), max_workers=3)
        verify_indexes(session, root)
        paths[1] = paths[0]
        with pytest.raises(RuntimeError, match='independent'):
            verify_indexes(session, root)


def previous():
    x = np.arange(72.)
    plan = Plan('Y42', '1' * 64, '2' * 64, len(x), 6, 1, 24, 42,
                'cuda:0', *admission_origins(len(x), 6), None, ORDERED_REPLAY)
    old = replace(plan, runtime_sha256='3' * 64, total_seconds=900)

    def scored(f, recipe, t):
        start = max(48, t - 12)
        trace = dict(device='cuda:0', route='fresh_full_refit', full_end=t, selection_optimizer_steps=1,
                     refit_optimizer_steps=1, selection_end=start, validation_origins=list(range(start, t, 6)),
                     selected_epoch=1, learning_rates=[.001], fit_profile=plan.fit_profile)
        return dict(family=f, recipe=asdict(recipe), origin=t, status='scored', seconds=30., training=trace,
                    rmse=1., mase=1., mase_scale=1., forecast=(x[t:t + 6] + 1).tolist(), peak_bytes=64, worker=t % 5)

    screening = [scored(f, c, t) for f, c in grid() for t in plan.screening]
    for i, row in enumerate(screening):
        if i >= 30:
            screening[i] = dict(family=row['family'], recipe=row['recipe'], origin=row['origin'],
                                seconds=3. if i == 30 else 0., status='over_budget' if i == 30 else 'not_admitted',
                                reason='Full budget expired during this job' if i == 30 else 'Full budget exhausted')
    frozen, missing = runner.select_recipes(old, screening)
    fixed = [scored(f, CONTROL, 66) for f in ARCHITECTURES]
    screened = [dict(family=f, origin=66, recipe=asdict(c), seconds=0., status='not_admitted',
                     reason='Full budget exhausted') for f, c in frozen.choices]
    before = runner.report(old, screening, frozen, missing, fixed, screened,
                           runner._Budget(900, 903.), runner._Budget(900, 90.))
    before['execution'] = dict(workers=2, profile=old.fit_profile)
    return plan, old, x, before, scored


def test_partial_grid_does_not_issue_scored_windows(tmp_path, monkeypatch):
    plan, old, x, before, scored = previous()
    pin = save(tmp_path / 'prior-grid.json', before)
    journal = GridJournal(tmp_path, plan, x, dict(grid=pin, runtime=old.runtime_sha256))
    calls = []

    class Pool:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, fn, series, plan, f, c, t):
            calls.append((f, c, t))
            row = scored(f, c, t)
            future = Future()
            future.set_result((45, 64, {k: v for k, v in row.items()
                                        if k not in ('family', 'origin', 'recipe', 'peak_bytes', 'worker')}))
            return future

    monkeypatch.setattr(sweep, 'ProcessPoolExecutor', lambda **kwargs: Pool())
    monkeypatch.setattr(runner, 'load_train', lambda *args: x)
    report = sweep.run(None, None, plan, plan.key, journal=journal)
    verify_screen(plan, report)
    assert calls == [(f, c, t) for f, c in grid() for t in plan.screening][30:]
    assert report['recovery']['counts'] == dict(restored=33, computed=6, same_control=3)
    assert report['total_seconds']['cap'] is None and report['total_seconds']['screened'] > 900
    assert report['complete'] and len((tmp_path / 'grid-timing.jsonl').read_text().splitlines()) == 42


@pytest.mark.parametrize('bad', ['forecast', 'role', 'window', 'charge', 'runtime', 'recipe', 'status'])
def test_bad_previous_grid_never_trains(tmp_path, bad):
    plan, old, x, before, _ = previous()
    row = before['screening'][0]
    if bad == 'forecast':
        row['forecast'][0] += 5
    elif bad == 'role':
        before['role'] = 'other'
    elif bad == 'window':
        row['training']['selection_end'] += 1
    elif bad == 'charge':
        row['seconds'] += 2
    elif bad == 'runtime':
        old = replace(old, runtime_sha256='0' * 64)
    elif bad == 'recipe':
        row['recipe']['batch_size'] = 64
    else:
        row['status'] = 'failed'
    pin = save(tmp_path / 'prior-grid.json', before)
    with pytest.raises(ValueError):
        GridJournal(tmp_path, plan, x, dict(grid=pin, runtime=old.runtime_sha256))
    assert not (tmp_path / 'grid-timing.jsonl').exists()
