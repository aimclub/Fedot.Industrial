"""Split the ordered M4 grid from post-freeze predictions without changing the trainer."""

from dataclasses import asdict
from time import monotonic

import numpy as np

from ...protocols.paper_forecast_recipes import ARCHITECTURES, CONTROL, grid
from .. import paper_forecast_recipe_run as runner
from ..server_admission import sweep
from ..supervised_pilot.execution import write_record
from .budget import series_budget
from .forecast import recipe_for
from .grid_recovery import GridJournal, _validate_score


def _jobs(pool, segment, plan, jobs, journal, stage):
    if not jobs or len(segment) != max(t for _, _, t in jobs) + plan.horizon:
        raise ValueError('Forecast job crossed its stage boundary')
    rows = sweep._batch(pool, segment, plan, jobs, runner._Budget(plan.total_seconds),
                        stage=stage, journal=journal)
    for (family, recipe, t), row in zip(jobs, rows, strict=True):
        if (row['family'], row['recipe'], row['origin']) != (family, asdict(recipe), t):
            raise ValueError('Forecast receipt does not match the ordered job')
        if row['status'] != 'scored':
            raise ValueError(f"{family} at {t} failed: {row.get('reason')}")
        _validate_score(row, segment, plan)
        if row['seconds'] > series_budget().candidate_seconds:
            raise TimeoutError('Hourly training exceeded the M4 candidate budget')
    return rows


def calibrate(pool, x, plan, output):
    """Stop here: no S or V data in this operation, including the fixed control."""
    journal = GridJournal(output, plan, x)
    start = monotonic()
    jobs = [(f, r, t) for f, r in grid() for t in plan.screening]
    rows = _jobs(pool, x, plan, jobs, journal, 'screening')
    if len(rows) != 36 or len({r['worker'] for r in rows}) != sweep.WORKERS:
        raise ValueError('The full CUDA grid requires two workers')
    frozen, missing = runner.select_recipes(plan, rows)
    if missing or frozen is None:
        raise ValueError('Incomplete recipe grid')
    grid_report = dict(plan=asdict(plan), plan_sha256=plan.key, recipe=frozen.config(plan),
                       screening=rows, grid_wall=monotonic() - start, role='train_only')
    write_record(output / 'grid.json', grid_report)
    return grid_report, journal


def predict_neural(pool, x, plan, recipes, families, origins, journal, stage, *, replay=False):
    """Return no targets to the policy. Measurements are private training receipts."""
    if not families:
        return {}
    families = sorted(families)
    if replay:
        if origins[0] != plan.assessment[0] or set(families) != set(ARCHITECTURES):
            raise ValueError('Invalid fixed/control replay boundary')
        fixed = _jobs(pool, x[:origins[0] + plan.horizon].copy(), plan,
                      [(f, CONTROL, origins[0]) for f in families], journal, stage + '_fixed')
    jobs = [(f, recipe_for(recipes, f), t) for t in origins for f in families]
    selected = _jobs(pool, x, plan, jobs, journal, stage)
    if replay:
        for a, b in zip(fixed, selected[:len(families)], strict=True):
            if a['recipe'] != b['recipe']:
                continue
            if (any(a['training'][k] != b['training'][k] for k in ('selected_epoch', 'learning_rates'))
                    or not np.allclose(a['forecast'], b['forecast'], rtol=1e-5, atol=1e-6)
                    or not np.isclose(a['rmse'], b['rmse'], rtol=1e-5, atol=1e-6)):
                raise ValueError('Identical ordered CUDA fit did not replay')
    return {(r['family'], r['origin']): np.array(r['forecast']) for r in selected}
