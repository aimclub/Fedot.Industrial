"""Only verified, same-window TRAIN forecasts may cross the M4 budget migration."""
from collections import Counter
from dataclasses import replace
from math import isclose, isfinite
from time import time

import numpy as np

from ...protocols.paper_forecast_recipes import ARCHITECTURES, CONTROL, Recipe, grid
from ..paper_forecast_recipe_run import select_recipes
from ..paper_forecast_refit import _validation_origins
from ..server_admission.forecast import validate_fit
from ..supervised_pilot.data import canonical_bytes
from .locks import read


def _validate_score(row, x, plan):
    validate_fit(row)
    trace, origin = row['training'], row['origin']
    prediction = np.asarray(row['forecast'], dtype=float)
    if (trace['route'] != 'fresh_full_refit' or trace['fit_profile'] != plan.fit_profile
            or tuple(trace['validation_origins']) != _validation_origins(origin, plan)
            or trace['selection_end'] != trace['validation_origins'][0]
            or not 0 < row['peak_bytes'] <= 4096 * 2**20 or not isfinite(row['seconds'])
            or row['seconds'] <= 0 or prediction.shape != (plan.horizon,)
            or not np.isfinite(prediction).all() or type(row['worker']) is not int):
        raise ValueError('Invalid M4 fit or window evidence')
    errors = prediction - x[origin:origin + plan.horizon]
    scale = float(np.mean(np.abs(x[plan.season:origin] - x[:origin - plan.season])))
    if (not isclose(row['rmse'], float(np.sqrt(np.mean(errors ** 2))), rel_tol=1e-10)
            or not isclose(row['mase_scale'], scale, rel_tol=1e-10)
            or (row['mase'] is None) != (scale == 0)
            or (scale and not isclose(row['mase'], float(np.abs(errors).mean()) / scale, rel_tol=1e-10))):
        raise ValueError('Inconsistent saved TRAIN score')


def _validated(rows, expected, x, plan, *, fixed=False):
    for row, (family, recipe, origin) in zip(rows, expected, strict=True):
        if row['family'] != family or row['origin'] != origin:
            raise ValueError('M4 task order or origin changed')
        if recipe is None:
            if row['status'] != 'not_admitted' or 'recipe' in row:
                raise ValueError('Unselected assessment cannot be recovered')
            continue
        if Recipe(**row['recipe']) != recipe:
            raise ValueError('M4 recipe changed')
        if row['status'] == 'scored':
            _validate_score(row, x, plan)
            yield (family, recipe, origin), row
        elif (fixed or row['status'] not in ('not_admitted', 'over_budget')
              or row['reason'] not in ('Full budget expired during this job', 'Full budget exhausted')
              or 'forecast' in row):
            raise ValueError('Unexpected M4 failure, not a budget interruption')


def load_rows(report, x, plan, old_runtime):
    old = replace(plan, runtime_sha256=old_runtime, total_seconds=900)
    charged = report['total_seconds']
    if (plan.total_seconds is not None or report['task'] != plan.task or report['role'] != 'train_only'
            or report['complete'] is not False or report['plan_sha256'] != old.key
            or report['execution']['profile'] != old.fit_profile or report['execution']['workers'] != 2
            or charged['cap'] != 900 or not charged['screened'] > 900):
        raise ValueError('Incompatible M4 grid source or budget')
    for arm, rows in (('fixed', report['fixed']), ('screened', report['screening'] + report['screened'])):
        if not isclose(sum(r['seconds'] for r in rows), charged[arm], rel_tol=1e-10):
            raise ValueError('Inconsistent M4 cost accounting')
    jobs = [(f, recipe, t) for f, recipe in grid() for t in plan.screening]
    screening = dict(_validated(report['screening'], jobs, x, plan))
    selected, missing = select_recipes(old, report['screening'])
    if report['recipe'] != (selected.config(old) if selected else {}) or list(missing) != report['missing_architectures']:
        raise ValueError('M4 selection inconsistent with original TRAIN grid')
    control, assessment = [], []
    choices = dict(selected.choices) if selected else {}
    for t in plan.assessment:
        for f in ARCHITECTURES:
            control.append((f, CONTROL, t))
            assessment.append((f, choices.get(f), t))
    fixed = dict(_validated(report['fixed'], control, x, plan, fixed=True))
    screened = dict(_validated(report['screened'], assessment, x, plan))
    if screened and len(screening) != len(jobs):
        raise ValueError('Previously evaluated selection may change with the missing trials')
    return dict(screening=screening, fixed=fixed, screened=screened)


class GridJournal:
    """Only reuse prior successes. Keep real elapsed time distinct from restored costs."""

    def __init__(self, output, plan, series, source=None):
        self.path = output / 'grid-timing.jsonl'
        self.saved = {}
        self.source = source
        if source:
            report = read(output / 'prior-grid.json', source['grid'])
            self.saved = load_rows(report, series, plan, source['runtime'])
        self.counts = Counter()
        self.path.touch(exist_ok=False)

    def lookup(self, stage, family, recipe, origin):
        key = family, recipe, origin
        row = self.saved.get(stage, {}).get(key)
        source = 'restored'
        if row is None and stage == 'screened':
            # Identical deterministic refit, and only AFTER the full grid chose the recipe.
            row = self.saved.get('fixed', {}).get(key)
            source = 'same_control'
        if row is not None:
            self.record(stage, row, source)
        return row

    def record(self, stage, row, source='computed'):
        self.counts[source] += 1
        with self.path.open('ab') as stream:
            stream.write(canonical_bytes(dict(wall=time(), stage=stage, source=source, result=row)) + b'\n')

    def summary(self):
        if self.counts['restored'] != sum(map(len, self.saved.values())):
            raise ValueError('A successful M4 assessment was not reused')
        return dict(source=self.source, counts=dict(self.counts))
