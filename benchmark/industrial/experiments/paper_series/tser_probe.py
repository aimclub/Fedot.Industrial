"""One-epoch AustraliaRainfall throughput check. Never produces calibration decisions."""
from dataclasses import asdict
from functools import partial
from math import ceil, sqrt
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from .locks import save
from .worker_cache import isolate_child, verify_indexes, worker_caches

if __name__ == '__mp_main__':
    isolate_child()

SEED = 42
CNN = 'cnn2d_regressor'


def _prepare(directory, pin, scratch):
    from ..supervised_pilot.execution import calibration_jobs
    from ..supervised_pilot.recurrence import RecurrenceTransform
    from .tser_scaling import TserExecution

    def grid(profile):
        return calibration_jobs(directory, pin, device='cuda:0', regression=True,
                                policy_for_sizes=profile.training_policy)[0]

    legacy = grid(TserExecution())
    adaptive = grid(TserExecution(adaptive_batches=True))
    fold = next(iter(adaptive.values())).folds[0]
    panel = fold.fit
    valid = np.isin(panel.rows, fold.epoch_validation)
    if (panel.dataset != 'AustraliaRainfall' or panel.features.shape != (59832, 3, 24)
            or valid.sum() != 11967 or set(panel.rows[~valid]) != set(fold.epoch_fit)
            or set(panel.rows[valid]) != set(fold.epoch_validation)):
        raise ValueError('Unexpected TRAIN split for the AustraliaRainfall probe')

    def recipes(jobs):
        return [(key, *next(iter(job.recipes.items()))) for key, job in jobs.items()]

    before = [row for row in recipes(legacy) if row[1] == CNN]
    after = [row for row in recipes(adaptive) if row[1] == CNN]
    mixed = [row for row in recipes(adaptive) if row[2].batch_size == 128 and row[2].learning_rate == .001]
    if len(before) != 6 or len(after) != 6 or len({r[1] for r in mixed}) != 3:
        raise ValueError('Expected two CNN grids and a three-family control')
    raw = np.asarray(panel.features, dtype=np.float32)
    np.save(scratch / 'series.npy', raw)
    np.save(scratch / 'valid.npy', valid)
    np.save(scratch / 'target.npy', panel.target)
    np.save(scratch / 'images.npy', RecurrenceTransform(True, 3, 24).transform(raw))
    return before, after, mixed


def _epoch(payload, *, reserve, warmup):
    import torch

    from ..supervised_pilot.regression import neural_regressor
    from ..supervised_pilot.training import _seed_training, _training_numerics
    from ...protocols.paper_forecast_recipes import ORDERED_WINDOWS

    scratch, family, recipe = payload
    params = dict(channels=3, length=24, device='cuda:0', fit_profile=ORDERED_WINDOWS,
                  seed=SEED, **asdict(recipe))
    learner = neural_regressor(family, params)
    name = 'images.npy' if family == CNN else 'series.npy'
    valid = np.load(scratch / 'valid.npy')
    raw = np.load(scratch / name)
    target = np.load(scratch / 'target.npy')
    if warmup:
        keep = np.r_[np.flatnonzero(~valid)[:256], np.flatnonzero(valid)[:128]]
        raw, target, valid = raw[keep], target[keep], valid[keep]
    x = learner._features(raw)
    y = learner._target(target.reshape(-1))
    device = learner.device
    numerics = _training_numerics(device)
    outputs = []

    def capture(module, inputs, prediction):
        if not module.training:
            outputs.append(prediction.detach())

    with torch.cuda.device(device), torch.random.fork_rng(devices=[device.index]):
        torch.cuda.reset_peak_memory_stats()
        _seed_training(SEED, device.index)
        validation = learner._loader(x[valid], y[valid], training=False)
        model, _, session = learner._session(x[~valid], y[~valid], epochs=1, validation=validation)
        torch.cuda.synchronize()
        start = monotonic()
        with model.register_forward_hook(capture):
            progress = session.run(until_epoch=1)
        torch.cuda.synchronize()
        stop = monotonic()
        peak = torch.cuda.max_memory_reserved() / 1024**2
        if peak > reserve or next(model.parameters()).device != device or numerics != _training_numerics(device):
            raise RuntimeError('GPU peak, device or numerical policy outside admission')
        predictions = torch.cat(outputs).cpu().numpy().reshape(-1)
    rmse = sqrt(progress.losses[-1].validation)
    reference = np.sqrt(np.mean(np.square(predictions.astype(float) - y[valid, 0])))
    if len(predictions) != int(valid.sum()) or not np.isfinite(rmse) or not np.isclose(rmse, reference, rtol=1e-5):
        raise ValueError('Incomplete validation or inconsistent RMSE')
    return dict(pid=os.getpid(), start=start, stop=stop, seconds=stop - start, device=str(device),
                peak_mib=peak, steps=ceil(int((~valid).sum()) / recipe.batch_size), rmse=rmse,
                predictions=predictions, numerics=numerics)


def _overlap(rows):
    points = sorted((row[edge], change) for row in rows for edge, change in [('start', 1), ('stop', -1)])
    active = maximum = 0
    elapsed = {}
    last = points[0][0]
    for instant, delta in points:
        elapsed[str(active)] = elapsed.get(str(active), 0.) + instant - last
        active += delta
        maximum = max(maximum, active)
        last = instant
    return maximum, elapsed


def _measure(session, scratch, cases, slots, baseline, *, warmup=False):
    from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask, ExecutionStatus
    from fedot_ind.core.optimizer.evaluation.dask_config import DaskEvaluationPlan
    from fedot_ind.core.optimizer.evaluation.dask_executor import execute_dask_plan
    from fedot_ind.core.optimizer.evaluation.dask_stages import EvaluationStage, DaskStages
    from ..server_admission.resources import observe
    from ..supervised_pilot.staged import _release_cuda_cache
    from .tser_scaling import TserExecution

    capacity = observe(scratch)
    if capacity.free_mib < 32768 or capacity.disk_gib < 48 or capacity.ram_gib < 96:
        raise RuntimeError(f'Cannot safely admit probe: {capacity}')
    accel = TserExecution(slots).accelerator()
    tasks = tuple(EvaluationTask(key, SEED) for key, _, _ in cases)
    plan = DaskEvaluationPlan(tasks, max_workers=session.max_workers)
    payloads = [(scratch, family, recipe) for _, family, recipe in cases]
    fit = partial(_epoch, reserve=accel.stage_mib, warmup=warmup)
    stage = EvaluationStage('neural', fit, accel.stage_mib, partial(_release_cuda_cache, 'cuda:0'))
    stages = DaskStages(((stage,),) * len(tasks), accel.budget)
    start = monotonic()
    results = execute_dask_plan(plan, payloads, fit, session=session, stages=stages)
    wall = monotonic() - start
    rows = []
    for task, result in zip(tasks, results, strict=True):
        if result.candidate_id != task.candidate_id or result.status != ExecutionStatus.SUCCEEDED:
            raise RuntimeError(f'{task.candidate_id}: {result.status} {result.error}')
        row = dict(result.value, candidate=task.candidate_id)
        predicted = row.pop('predictions')
        prior, rmse = baseline.setdefault(task.candidate_id, (predicted, row['rmse']))
        row['max_abs_delta'] = float(np.max(np.abs(predicted.astype(float) - prior)))
        row['match'] = bool(np.allclose(predicted, prior, rtol=1e-5, atol=1e-6)
                            and np.isclose(row['rmse'], rmse, rtol=1e-5, atol=1e-6))
        rows.append(row)
    peak, levels = _overlap(rows)
    return dict(slots=slots, overlap=peak, levels=levels, seconds=wall, capacity=asdict(capacity), rows=rows)


def run(directory, pin, output):
    from fedot_ind.core.optimizer.evaluation.dask_config import DaskExecutionConfig
    from fedot_ind.core.optimizer.evaluation.dask_executor import DaskEvaluationSession
    from ..supervised_pilot.search_journal import runtime_revision
    from .tser_scaling import WORKERS

    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    save(output / 'protocol.json', dict(runtime=runtime_revision(), development=pin, seed=SEED,
                                        fold=0, epochs=1, official_test_used=False))
    with TemporaryDirectory(dir=output) as temp, worker_caches() as cache:
        scratch = Path(temp)
        start = monotonic()
        before, after, mixed = _prepare(directory, pin, scratch)
        save(output / 'features.json', dict(seconds=monotonic() - start))
        with DaskEvaluationSession(WORKERS, DaskExecutionConfig(memory_limit=4 * 1024**3)) as session:
            verify_indexes(session, cache)
            warm = _measure(session, scratch, mixed, WORKERS, {}, warmup=True)
            save(output / 'warmup.json', warm)
            if len({r['pid'] for r in warm['rows']}) != WORKERS:
                raise RuntimeError('Not all workers warmed')
            baseline = {}
            packs = [('old', 1, before)]
            for index, order in enumerate(((1, 2, 3), (3, 2, 1))):
                for label, cases in (('cnn', after), ('mixed', mixed)):
                    packs.extend((f'{label}-{index}', slots, cases) for slots in order)
            for label, slots, cases in packs:
                print(f'Start {label} slots={slots}', flush=True)
                result = _measure(session, scratch, cases, slots, baseline)
                save(output / f'{label}-{slots}.json', result)
                print(label, slots, result['seconds'], result['overlap'], flush=True)
                if result['overlap'] != slots or not all(row['match'] for row in result['rows']):
                    raise RuntimeError('Invalid overlap or inconsistent predictions')


if __name__ == '__main__':
    development, receipt, destination = sys.argv[1:]
    run(Path(development).resolve(), receipt, Path(destination).resolve())
