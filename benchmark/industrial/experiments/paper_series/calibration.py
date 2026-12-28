"""Paper TSER calibration: no batch deadline, immutable inputs for partial recovery."""
from contextlib import nullcontext
from dataclasses import asdict
import json
from math import isclose, isfinite
from time import monotonic

from ..supervised_pilot import execution
from ..supervised_pilot.data import digest
from ..supervised_pilot.regression import score_regression
from ..supervised_pilot.runtime import evaluate
from ..supervised_pilot.search_journal import SearchJournal
from .calibration_log import check_attempt, check_reentry, include_sessions, record_session, sessions_for
from .graph_deadlines import stage_seconds
from .locks import read
from .operator_stop import read_stop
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
                or list(trace['fit_rows']) != fold.fit.rows.tolist()
                or list(trace['epoch_validation']) != list(fold.epoch_validation)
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
    if not kept or not spec['retry'] or list(kept) != spec['reuse'] or [k for k in jobs if k not in kept] != spec['retry']:
        raise ValueError('Unexpected successful or outstanding calibration tasks')
    return kept


def _check_success(row, key, job, fit_profile):
    if (row['candidate_id'] != key or row['status'] != 'succeeded' or row['error'] is not None
            or type(row['duration_seconds']) not in (int, float)
            or not isfinite(row['duration_seconds']) or row['duration_seconds'] < 0):
        raise ValueError('Expected a completed calibration job')
    check_training(row, job, fit_profile)


def operator_successes(output, source, jobs, aliases, development, seed, profile, role_pin):
    name = next(iter(jobs.values())).folds[0].fit.dataset
    previous = read_stop(output / 'prior', source, name, seed)
    if (previous['schema'] != 'operator-stop.v1' or previous['roles_sha256'] != role_pin
            or previous['development_sha256'] != development or previous['aliases'] != aliases
            or previous['fit_profile'] != profile.accelerator().fit_profile
            or TserExecution(**previous.get('tser_execution', {})) != profile
            or previous['order'] != list(jobs)):
        raise ValueError('Operator stop differs from TSER TRAIN profile')
    rows = previous['results']
    kept = {row['candidate_id']: row for row in rows}
    if (not kept or len(rows) != len(kept) or list(kept) != previous['reuse']
            or list(kept) != [k for k in jobs if k in kept]
            or [k for k in jobs if k not in kept] != previous['outstanding']):
        raise ValueError('Invalid operator stop partition')
    for key, row in kept.items():
        _check_success(row, key, jobs[key], previous['fit_profile'])
    return kept, previous


def calibrate_tser(session, data, output, budget, seed, receipt_sha256, *, accelerator, prior=None,
                   profile=TserExecution(), runtime=None, role_pin=None, source=None, require_stage_times=False):
    jobs, aliases = execution.calibration_jobs(data, receipt_sha256, device='cuda:0', regression=True,
                                               policy_for_sizes=profile.training_policy)
    kept, previous = {}, {}
    if source is not None:
        if prior is not None or not runtime or not role_pin:
            raise ValueError('Manual recovery requires one pinned source and TRAIN roles')
        kept, previous = operator_successes(output, source, jobs, aliases, receipt_sha256, seed, profile, role_pin)
    elif prior is not None:
        previous = read(output / 'prior-calibration.json', prior['sha256'])
        if TserExecution(**previous.get('tser_execution', {})) != profile:
            raise ValueError('Different TSER execution profile in prior calibration')
        kept = verified_successes(previous, prior, jobs, aliases, receipt_sha256, seed, accelerator.fit_profile)
    journal = None
    guard = nullcontext()
    if runtime is not None:
        binding = dict(roles_sha256=role_pin, development_sha256=receipt_sha256, aliases=aliases, seed=seed,
                       order=list(jobs), accelerator=asdict(accelerator), execution=asdict(profile),
                       budget=asdict(budget), prior=prior, source=source)
        if require_stage_times:
            binding['require_stage_times'] = True
        journal = SearchJournal(output / 'calibration-checkpoint', runtime)
        guard = journal.session(binding)
    with guard:
        check_reentry(output)
        return _complete_grid(session, output, budget, seed, receipt_sha256, accelerator, profile,
                              jobs, aliases, kept, previous, prior, source, journal, require_stage_times)


def _complete_grid(session, output, budget, seed, receipt_sha256, accelerator, profile,
                   jobs, aliases, kept, previous, prior, source, journal, require_stage_times):
    def path(key):
        return journal.directory / (digest(key.encode()) + '.json')

    stages = [row for row in previous.get('stages', ()) if row['candidate_id'] in kept]
    history = sessions_for(journal, jobs) if journal else []
    if journal is not None:
        for key in jobs:
            if not path(key).exists():
                continue
            saved = execution.read_record(path(key))
            if key in kept or any(s['candidate_id'] != key for s in saved['stages']):
                raise ValueError('Conflicting calibration checkpoints')
            _check_success(saved['result'], key, jobs[key], accelerator.fit_profile)
            check_attempt(history, saved.get('session'), key)
            kept[key] = saved['result']
            stages.extend(saved['stages'])
    if require_stage_times:
        for key in kept:
            stage_seconds(stages, key)
    pending = {key: job for key, job in jobs.items() if key not in kept}
    fresh_stages = []

    def persist(result):
        key = result.candidate_id
        if key not in pending or path(key).exists():
            raise ValueError('Unexpected or duplicate calibration checkpoint')
        row = asdict(result)
        _check_success(row, key, pending[key], accelerator.fit_profile)
        events = [s for s in fresh_stages if s['candidate_id'] == key]
        check_attempt(history, len(history), key)
        execution.write_record(path(key), dict(result=row, stages=events, session=len(history)))

    fresh = dict(results=[], stages=[], attempts=[])
    started = monotonic()
    with (output / 'calibration-timing.jsonl').open('a' if journal else 'x', encoding='utf-8') as stream:
        def record(stage):
            line = dict(elapsed_seconds=monotonic() - started, **asdict(stage))
            if journal:
                line['session'] = len(history)
            fresh_stages.append(asdict(stage))
            print(json.dumps(line, allow_nan=False), file=stream, flush=True)

        if pending:
            with record_session(journal, history) if journal else nullcontext() as attempt:
                fresh = execution.calibration_batch(session, pending, budget, seed, None, evaluate, accelerator,
                                                    on_stage=record, on_success=persist if journal else None,
                                                    on_attempt=attempt)
    results = {**kept, **{row['candidate_id']: row for row in fresh['results']}}
    receipt = dict(development_sha256=receipt_sha256, aliases=aliases, seed=seed, prior=prior,
                   elapsed_seconds=monotonic() - started, results=[results[key] for key in jobs])
    receipt['stages'] = stages + fresh['stages']
    receipt['attempts'] = [r for r in previous.get('attempts', ()) if r['candidate_id'] in kept]
    if journal:
        include_sessions(receipt, history)
        receipt.update(operator_source=source, resumed=[key for key in jobs if key in kept])
    else:
        receipt['attempts'].extend(fresh['attempts'])
    if profile != TserExecution():
        receipt['tser_execution'] = asdict(profile)
    if any(row['status'] != 'succeeded' for row in receipt['results']):
        execution.write_record(output / 'calibration.json', receipt)
        raise RuntimeError('Incomplete TSER calibration: no recipes released')
    if require_stage_times:
        for key in pending:
            stage_seconds(fresh['stages'], key)
    return execution.finish_calibration(output, jobs, receipt)
