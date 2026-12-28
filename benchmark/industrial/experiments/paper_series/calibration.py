"""Paper TSER calibration: no batch deadline, immutable inputs for partial recovery."""
from dataclasses import asdict
import json
from math import isclose, isfinite
from time import monotonic

from ..supervised_pilot import execution
from ..supervised_pilot.regression import score_regression
from ..supervised_pilot.runtime import evaluate
from .locks import read
from .tser_scaling import TserExecution


def check_training(row, job, profile):
    value = row['value']
    scores = []
    for fold, saved in zip(job.folds, value['folds'], strict=True):
        metrics = score_regression(fold.score, saved['keys'], saved['predictions'])
        trace, = saved['training']
        if (trace['device'] != job.device or trace['fit_profile'] != profile
                or trace['route'] != 'refit' or trace['optimizer_steps'] <= 0
                or not 0 < trace['selected_epoch'] <= trace['searched_epochs']
                or trace['fit_rows'] != fold.fit.rows.tolist()
                or trace['epoch_validation'] != list(fold.epoch_validation)
                or not isfinite(metrics['rmse']) or not isclose(saved['rmse'], metrics['rmse'], rel_tol=1e-10)):
            raise ValueError('Incompatible TSER calibration fold')
        scores.append(metrics['rmse'])
    if not scores or not isclose(value['loss'], sum(scores) / len(scores), rel_tol=1e-10):
        raise ValueError('Inconsistent TSER calibration loss')


def verified_successes(previous, spec, jobs, aliases, development, seed, profile):
    if (previous['development_sha256'] != development or previous['aliases'] != aliases
            or spec['seed'] != seed or spec['fit_profile'] != profile
            or [r['candidate_id'] for r in previous['results']] != list(jobs)):
        raise ValueError('Incompatible calibration grid or TRAIN inputs')
    kept = {}
    for row in previous['results']:
        key = row['candidate_id']
        if row['status'] == 'succeeded' and row['error'] is None:
            check_training(row, jobs[key], profile)
            kept[key] = row
        elif (row['status'] != 'timed_out' or row['value'] is not None
              or row['error']['message'] != 'Total evaluation deadline reached'):
            raise ValueError('Only a confirmed batch timeout can be resumed')
    if not kept or list(kept) != spec['reuse'] or [k for k in jobs if k not in kept] != spec['retry']:
        raise ValueError('Unexpected successful or outstanding calibration tasks')
    return kept


def calibrate_tser(session, data, output, budget, seed, receipt_sha256, *, accelerator, prior=None,
                   profile=TserExecution()):
    jobs, aliases = execution.calibration_jobs(data, receipt_sha256, device='cuda:0', regression=True,
                                               policy_for_sizes=profile.training_policy)
    kept, previous = {}, {}
    if prior is not None:
        previous = read(output / 'prior-calibration.json', prior['sha256'])
        if TserExecution(**previous.get('tser_execution', {})) != profile:
            raise ValueError('Different TSER execution profile in prior calibration')
        kept = verified_successes(previous, prior, jobs, aliases, receipt_sha256, seed, accelerator.fit_profile)
    pending = {key: job for key, job in jobs.items() if key not in kept}
    if not pending:
        raise ValueError('No remaining TSER calibration work')

    started = monotonic()
    with (output / 'calibration-timing.jsonl').open('x', encoding='utf-8') as stream:
        def record(stage):
            line = dict(elapsed_seconds=monotonic() - started, **asdict(stage))
            print(json.dumps(line, allow_nan=False), file=stream, flush=True)

        fresh = execution.calibration_batch(session, pending, budget, seed, None, evaluate, accelerator,
                                            on_stage=record)
    results = {**kept, **{row['candidate_id']: row for row in fresh['results']}}
    receipt = dict(development_sha256=receipt_sha256, aliases=aliases, seed=seed, prior=prior,
                   elapsed_seconds=monotonic() - started, results=[results[key] for key in jobs])
    for field in ('stages', 'attempts'):
        reused = [row for row in previous.get(field, ()) if row['candidate_id'] in kept]
        receipt[field] = reused + fresh[field]
    if profile != TserExecution():
        receipt['tser_execution'] = asdict(profile)
        if any(row['status'] != 'succeeded' for row in receipt['results']):
            execution.write_record(output / 'calibration.json', receipt)
            raise RuntimeError('Incomplete TSER calibration: no recipes released')
    return execution.finish_calibration(output, jobs, receipt)
