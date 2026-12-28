"""Two spawned processes per TRAIN series; coordinator owns budgets and selection."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
from math import isclose, isfinite
from multiprocessing import get_context
from os import getpid
from time import perf_counter

import numpy as np

from benchmark.industrial.experiments import paper_forecast_recipe_run as runner
from benchmark.industrial.protocols.paper_forecast_recipes import ARCHITECTURES, CONTROL, grid


WORKERS = 2


def _fit(series, plan, family, recipe, origin):
    import torch

    torch.cuda.reset_peak_memory_stats()
    measured = runner.measure(lambda: runner._job(series, plan, family, recipe, origin))
    peak = torch.cuda.max_memory_reserved()
    if peak > 4096 * 2**20:
        raise MemoryError('M4 process exceeded its 4 GiB GPU reservation')
    return getpid(), peak, measured


def _batch(pool, series, plan, jobs, budget, *, stage=None, journal=None):
    # Results are ranked in grid order, never in completion order. Already issued
    # work is always drained and charged, even after an overrun by its peer.
    jobs = list(jobs)
    rows = [dict(family=f, recipe=asdict(r), origin=t, status='not_admitted',
                 seconds=0., reason='Full budget exhausted') for f, r, t in jobs]
    active, index = {}, 0
    while active or index < len(jobs):
        while index < len(jobs) and len(active) < WORKERS and budget.available:
            f, r, t = jobs[index]
            if journal is not None:
                saved = journal.lookup(stage, f, r, t)
                if saved is not None:
                    rows[index] = budget.charge(saved)
                    index += 1
                    continue
            future = pool.submit(_fit, series[:t + plan.horizon].copy(), plan, f, r, t)
            active[future] = index
            index += 1
        if not active:
            break
        ready, _ = wait(active, return_when=FIRST_COMPLETED)
        for future in sorted(ready, key=active.get):
            pid, peak, result = future.result()
            row = rows[active.pop(future)]
            del row['reason']
            row.update(budget.charge(result), worker=pid, peak_bytes=peak)
            if journal is not None:
                journal.record(stage, row)
            print(row['family'], row['origin'], row['status'], round(budget.spent, 3), flush=True)
    return rows


def run(root, asset, plan, pin, *, journal=None):
    if plan.fit_profile == 'native' or plan.device != 'cuda:0':
        raise ValueError('The concurrent admission requires the ordered CUDA profile')
    series = runner.load_train(root, asset, plan, pin)
    screen_budget, fixed_budget = runner._Budget(plan.total_seconds), runner._Budget(plan.total_seconds)
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=get_context('spawn')) as pool:
        jobs = ((f, r, t) for f, r in grid() for t in plan.screening)
        screening = _batch(pool, series, plan, jobs, screen_budget, stage='screening', journal=journal)
        grid_end = perf_counter()
        frozen, missing = runner.select_recipes(plan, screening)
        slots = [(family, t) for t in plan.assessment for family in ARCHITECTURES]
        fixed = _batch(pool, series, plan, [(f, CONTROL, t) for f, t in slots], fixed_budget,
                       stage='fixed', journal=journal)
        fixed_end = perf_counter()
        if frozen is None:
            screened = [dict(family=f, origin=t, status='not_admitted', seconds=0.,
                             reason='Incomplete architecture selection') for f, t in slots]
        else:
            choices = dict(frozen.choices)
            screened = _batch(pool, series, plan, [(f, choices[f], t) for f, t in slots], screen_budget,
                              stage='screened', journal=journal)
        selected_end = perf_counter()
    report = runner.report(plan, screening, frozen, missing, fixed, screened, screen_budget, fixed_budget)
    report['execution'] = dict(workers=WORKERS, profile=plan.fit_profile, grid_wall=grid_end - started,
                               fixed_wall=fixed_end - grid_end, selected_wall=selected_end - fixed_end,
                               wall=perf_counter() - started)
    if journal is not None:
        report['recovery'] = journal.summary()
    return report


def verify(plan, report):
    execution = report['execution']
    if (execution['workers'] != WORKERS or execution['profile'] != plan.fit_profile
            or report['total_seconds']['cap'] != plan.total_seconds):
        raise ValueError('Wrong concurrent profile or budget')
    workers = {r['worker'] for r in report['screening']}
    if 'recovery' in report:
        if plan.total_seconds is not None or len(workers) < WORKERS:
            raise ValueError('Invalid recovery profile or worker evidence')
    elif len(workers) != WORKERS:
        raise ValueError('Expected two distinct processes for the full sweep')
    for arm, rows in (('fixed', report['fixed']), ('screened', report['screening'] + report['screened'])):
        spent = 0.
        for r in rows:
            if (not isfinite(r['seconds']) or r['seconds'] <= 0 or r['training']['fit_profile'] != plan.fit_profile
                    or not 0 < r['peak_bytes'] <= 4096 * 2**20 or not isfinite(r['rmse'])
                    or np.shape(r['forecast']) != (plan.horizon,) or not np.isfinite(r['forecast']).all()):
                raise ValueError('Invalid concurrent measurement')
            spent += r['seconds']
        if ((plan.total_seconds is not None and spent > plan.total_seconds)
                or not isclose(spent, report['total_seconds'][arm], rel_tol=1e-12)):
            raise ValueError('Invalid charge for parallel work')
    for a, b in zip(report['fixed'], report['screened'], strict=True):
        if a['recipe'] != b['recipe']:
            continue
        x, y = a['training'], b['training']
        if (x['selected_epoch'] != y['selected_epoch'] or x['learning_rates'] != y['learning_rates']
                or not np.allclose(b['forecast'], a['forecast'], rtol=1e-5, atol=1e-6)
                or not np.isclose(b['rmse'], a['rmse'], rtol=1e-5, atol=1e-6)):
            raise ValueError('Identical ordered recipes did not reproduce on the assessment window')
