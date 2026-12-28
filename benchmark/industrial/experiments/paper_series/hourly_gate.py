"""MH100 TRAIN-only technical admission. No production series or external scoring path."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np

from ...evaluation.forecasting_protocols import reference_mase, reference_smape
from ...protocols.paper import identity
from ...protocols.paper_m4_controls import control_recipes
from ...protocols.paper_m4_hourly import ARM_IDS, GATE, HORIZON, SEASON, VERSION, gate_inputs
from ..paper_forecast_recipe_run import load_train
from ..server_admission.sweep import WORKERS
from ..supervised_pilot.execution import read_record, write_record
from ..supervised_pilot.search_journal import runtime_revision
from .budget import series_budget
from .hourly_controls import controls
from .hourly_history import build_history, history_errors, predict_stage
from .hourly_selection import combine, fit_ensemble, freeze_arms, rank_history, rmse


def _through(train, origins):
    return train[:origins[-1] + HORIZON].copy()


def _targets(train, origins):
    return np.stack([train[t:t + HORIZON] for t in origins])


def select(pool, data, calendar, early):
    origins = calendar.selection
    values = predict_stage(pool, data, early, origins, early.branches, 'selection', replay=True)
    errors = history_errors(early.members, values, _targets(data, origins))
    rules = rank_history(errors)
    write_record(early.path / 'ranking.json', dict(errors=errors, rules=rules))
    return {rule: entry['winner'] for rule, entry in rules.items()}


def fit_winners(pool, data, calendar, early, winners):
    origins = calendar.weights
    selected = {uid: early.members[uid] for uid in sorted(set(winners.values()))}
    keys = sorted({key for members in selected.values() for key in members})
    values = predict_stage(pool, data, early, origins, keys, 'weights')
    truth = _targets(data, origins)
    return {uid: fit_ensemble({k: values[k] for k in members}, truth) for uid, members in selected.items()}


def freeze(path, calendar, early, late, winners, fitted):
    arms = freeze_arms(winners, fitted, late.winner, late.members[late.winner])
    recipes = control_recipes()
    lock = dict(version=VERSION, series=early.plan.task, origins=asdict(calendar),
                early=early.plan.key, late=late.plan.key, arms=arms, fits=fitted,
                early_recipes=early.recipes, late_recipes=late.recipes,
                controls={k: recipes[k] for k in ('autoarima', 'hankel_ridge', 'naive2_local')},
                seasonal_lag=SEASON)
    pin = identity(lock)
    write_record(path, dict(pin=pin, decisions=lock))
    return pin


def thaw(path, pin, early, late):
    saved = read_record(path)
    lock = saved['decisions']
    if (saved['pin'] != pin or identity(lock) != pin or lock['early'] != early.plan.key
            or lock['late'] != late.plan.key or set(lock['arms']) != set(ARM_IDS)):
        raise ValueError('Hourly decisions changed after freeze')
    return lock['arms']


def validate_window(pool, data, t, early, late, decisions, control_python, stage):
    if len(data) != t + HORIZON:
        raise ValueError('Wrong validation boundary')
    old = predict_stage(pool, data, early, (t,), early.branches, stage)
    # The independent fixed/selected replay needs all three architectures at V1.
    replay = stage == 'v1'
    late_keys = late.branches if replay else late.members[late.winner]
    fresh = predict_stage(pool, data, late, (t,), late_keys, stage, replay=replay)
    tables = [{key: value[0] for key, value in forecasts.items()} for forecasts in (old, fresh)]
    predictions = {}
    for name, choice in decisions.items():
        if choice['failure']:
            if not name.endswith('-D') or choice['failure'] != 'zero_retained_mass':
                raise ValueError('Invalid missing prediction')
            continue
        history, table = (late, tables[1]) if name == 'LATE' else (early, tables[0])
        branches = history.members[choice['graph']]
        weights = choice['weights']
        if not set(weights).issubset(branches):
            raise ValueError('Weight refers to another graph')
        forecast = combine(weights, table)
        # Reconstruct independently, in original graph order, including dropped columns.
        check = sum(weights.get(k, 0.) * table[k] for k in branches)
        if not np.allclose(check, forecast, rtol=1e-8, atol=1e-9):
            raise ValueError('Invalid frozen weighted forecast')
        predictions[name] = forecast.tolist()
    references = controls(data[:t].copy(), control_python)
    return dict(origin=t, arms=predictions, controls=references)


def _internal_scores(train, windows, early):
    """Only invoked after BOTH forecast files are durable. Never print contrasts at admission."""
    result = []
    for label, saved in windows.items():
        t = saved['origin']
        y, prefix = train[t:t + HORIZON], train[:t]
        forecasts = {**saved['arms'], **saved['controls']['predictions']}
        archive = read_record(early.path / f'{label}.json')['predictions']
        errors = history_errors(early.members, archive, y[None, :])
        metrics = {}
        for name, pred in forecasts.items():
            p = np.asarray(pred)
            scale = np.mean(np.abs(prefix[SEASON:] - prefix[:-SEASON]))
            metrics[name] = dict(rmse=float(rmse(p, y)), smape=reference_smape(y, p),
                                 mase=reference_mase(prefix, y, p, SEASON) if scale > 0 else None)
        result.append(dict(origin=t, scores=metrics, equal_graph_rmse=errors))
    return result


def _device_receipts(output):
    details = []
    for segment in ('early', 'late'):
        rows = [json.loads(line)['result'] for line in
                (output / segment / 'grid-timing.jsonl').read_text(encoding='utf8').splitlines()]
        seconds = [r['seconds'] for r in rows]
        if (not rows or max(seconds) > series_budget().candidate_seconds or any(
                r['status'] != 'scored' or r['training']['device'] != 'cuda:0'
                or r['training']['full_end'] != r['origin'] for r in rows)):
            raise ValueError('Missing CUDA or prefix evidence')
        details.append(dict(segment=segment, cuda_fits=len(rows), max_seconds=max(seconds),
                            worker_seconds=sum(seconds), peak_bytes=max(r['peak_bytes'] for r in rows),
                            workers=sorted({r['worker'] for r in rows})))
    return details


def run(panel, series_id, output, control_python):
    start = monotonic()
    runtime = runtime_revision()
    asset, calendar, c_plan, w_plan = gate_inputs(series_id, runtime)
    train = load_train(panel, asset, c_plan, c_plan.key)
    output.mkdir(parents=True, exist_ok=False)
    write_record(output / 'inputs.json', dict(series=series_id, version=VERSION, runtime=runtime,
                                              calendar=asdict(calendar), source=asset.sha256))
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=get_context('spawn')) as pool:
        early = build_history(pool, _through(train, calendar.calibration), c_plan, output / 'early')
        winners = select(pool, _through(train, calendar.selection), calendar, early)
        started = monotonic()
        fitted = fit_winners(pool, _through(train, calendar.weights), calendar, early, winners)
        fit_seconds = monotonic() - started
        late = build_history(pool, _through(train, calendar.weights), w_plan, output / 'late')
        pin = freeze(output / 'lock.json', calendar, early, late, winners, fitted)
        print('Frozen', series_id, pin, flush=True)
        predictions = {}
        for stage, origin in zip(('v1', 'v2'), calendar.validation, strict=True):
            arms = thaw(output / 'lock.json', pin, early, late)
            row = validate_window(pool, _through(train, (origin,)), origin, early, late, arms, control_python, stage)
            write_record(output / f'{stage}.json', dict(pin=pin, **row))
            predictions[stage] = row
    if runtime_revision() != runtime:
        raise ValueError('Runtime changed during admission')
    write_record(output / 'sealed-scores.json', dict(pin=pin, windows=_internal_scores(train, predictions, early)))
    files = {str(f.relative_to(output)): sha256(f.read_bytes()).hexdigest()
             for f in output.rglob('*') if f.is_file()}
    receipt = dict(series=series_id, version=VERSION, runtime=runtime, pin=pin, train_only=True,
                   histories=[len(h.members) for h in (early, late)], grid_trials=[36, 36],
                   weights_stage_wall=fit_seconds, cuda=_device_receipts(output),
                   arm_counts=[len(r['arms']) for r in predictions.values()],
                   controls=[len(r['controls']['predictions']) for r in predictions.values()],
                   wall=monotonic() - start, files=files)
    write_record(output / 'admission.json', receipt)
    print('Technical admission complete', series_id, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--series', required=True, choices=tuple(GATE))
    parser.add_argument('--panel', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--control-python', required=True, type=Path)
    args = parser.parse_args()
    run(args.panel, args.series, args.output, args.control_python)


if __name__ == '__main__':
    main()
