"""Replay the frozen TSF recipe contrast on a declared TRAIN-only artifact."""

from dataclasses import asdict, dataclass
from io import BytesIO
from math import isfinite
from pathlib import PurePosixPath
from time import perf_counter

import numpy as np

from benchmark.industrial.protocols.assets import LocalAsset, read_checked_asset
from benchmark.industrial.protocols.paper_forecast_recipes import ARCHITECTURES, CONTROL, Plan, Trial, choose, grid


@dataclass
class _Budget:
    limit: float
    spent: float = 0.

    def run(self, action):
        if self.spent >= self.limit:
            return dict(status='not_admitted', reason='Full budget exhausted', seconds=0.)
        started = perf_counter()
        try:
            value = action()
        except (ValueError, RuntimeError, FloatingPointError, TimeoutError) as error:
            value = dict(status='failed', reason=f'{type(error).__name__}: {error}')
        duration = perf_counter() - started
        self.spent += duration
        if self.spent > self.limit:
            previous = value.get('reason')
            value = dict(status='over_budget', reason='Full budget expired during this job'
                         + (f'; job also failed: {previous}' if previous is not None else ''))
        return dict(**value, seconds=duration)


def _fit(prefix, plan, family, recipe):
    from .paper_forecast_refit import fit_full_prefix

    return fit_full_prefix(prefix, plan, family, recipe)


def _job(series, plan, family, recipe, origin):
    # Give the trainer its own allocation, not a view whose base contains future rows.
    prefix = series[:origin].copy()
    prefix.setflags(write=False)
    forecast, trace = _fit(prefix, plan, family, recipe)
    forecast = np.asarray(forecast, dtype=float)
    if forecast.shape != (plan.horizon,) or not np.isfinite(forecast).all():
        raise ValueError('Expected one finite point forecast per step of the locked horizon')
    if trace.get('route') != 'fresh_full_refit' or trace.get('full_end') != origin:
        raise ValueError('The forecast must come from a fresh refit on the complete prefix')
    target = series[origin:origin + plan.horizon]
    with np.errstate(over='raise', invalid='raise'):
        residual = forecast - target
        rmse = float(np.sqrt(np.mean(np.square(residual))))
        scale = (float(np.mean(np.abs(prefix[plan.season:] - prefix[:-plan.season])))
                 if origin > plan.season else 0.)
        mase = float(np.abs(residual).mean() / scale) if scale > 0 else None
    if not isfinite(rmse) or not isfinite(scale) or (mase is not None and not isfinite(mase)):
        raise ValueError('Forecast metrics are not finite')
    return dict(status='scored', rmse=rmse, mase=mase, mase_scale=scale,
                forecast=forecast.tolist(), training=trace)


def _evaluate(series, plan, family, recipe, origin, budget):
    outcome = budget.run(lambda: _job(series, plan, family, recipe, origin))
    return dict(family=family, origin=origin, recipe=asdict(recipe), **outcome)


def _report(plan, fixed, screened):
    pairs = []
    for left, right in zip(fixed, screened, strict=True):
        if (left['family'], left['origin']) != (right['family'], right['origin']):
            raise ValueError('Control and screened assessment rows do not match')
        paired = left['status'] == right['status'] == 'scored'
        pair = dict(family=left['family'], origin=left['origin'], paired=paired,
                    fixed_status=left['status'], screened_status=right['status'])
        if paired:
            pair['rmse_screened_minus_fixed'] = right['rmse'] - left['rmse']
            pair['mase_screened_minus_fixed'] = (right['mase'] - left['mase']
                                                 if left['mase'] is not None and right['mase'] is not None else None)
        pairs.append(pair)
    coverage = dict(expected=len(ARCHITECTURES) * len(plan.assessment), fixed=sum(
        row['status'] == 'scored' for row in fixed), screened=sum(row['status'] == 'scored' for row in screened),
        paired=sum(row['paired'] for row in pairs))
    return dict(pairs=pairs, coverage=coverage, complete=coverage['paired'] == coverage['expected'])


def _runtime():
    from .supervised_pilot.search_journal import runtime_revision

    return runtime_revision()


def run_on_train(root, asset, plan, pin):
    """Run only the pinned TRAIN contrast; caller authorization is required."""
    if not isinstance(plan, Plan) or plan.key != pin or _runtime() != plan.runtime_sha256:
        raise ValueError('Expected the independently pinned recipe plan and runtime')
    if (not isinstance(asset, LocalAsset) or PurePosixPath(asset.path).name != 'forecast-train.npy'
            or asset.sha256 != plan.train_sha256):
        raise ValueError('Expected the independently pinned forecast-train.npy asset')
    _, payload = read_checked_asset(root, asset)
    series = np.load(BytesIO(payload), allow_pickle=False)
    if not isinstance(series, np.ndarray):
        series.close()
        raise ValueError('Expected a single, not archived, TRAIN series array')
    if (series.shape != (plan.train_length,) or series.dtype.kind not in 'iuf' or not np.isfinite(series).all()):
        raise ValueError('TRAIN length or numeric contract differs from the frozen plan')
    series = series.astype(float)
    screen_budget, fixed_budget = (_Budget(plan.total_seconds), _Budget(plan.total_seconds))
    screening, trials = [], []
    for family, recipe in grid():
        for origin in plan.screening:
            row = _evaluate(series, plan, family, recipe, origin, screen_budget)
            screening.append(row)
            trials.append(Trial(family, recipe, origin, row['seconds'], row.get('rmse'), row.get('reason')))
    frozen, missing = choose(plan, trials)
    screened, fixed = [], []
    selection = {} if frozen is None else dict(frozen.choices)
    for origin in plan.assessment:
        for family in ARCHITECTURES:
            fixed.append(_evaluate(series, plan, family, CONTROL, origin, fixed_budget))
            if frozen is None:
                screened.append(dict(family=family, origin=origin, status='not_admitted',
                                     reason='A recipe could not be selected for each architecture'))
            else:
                screened.append(_evaluate(series, plan, family, selection[family], origin, screen_budget))
    return dict(question='Q-RECIPE', plan_sha256=pin, task=plan.task, role='train_only',
                screening=screening, recipe={} if frozen is None else frozen.config(plan),
                missing_architectures=missing, fixed=fixed, screened=screened,
                total_seconds=dict(cap=plan.total_seconds, screened=screen_budget.spent, fixed=fixed_budget.spent),
                **_report(plan, fixed, screened))
