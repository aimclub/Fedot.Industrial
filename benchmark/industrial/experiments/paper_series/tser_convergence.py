"""Paired AustraliaRainfall calibration and locked assessment on TRAIN only."""
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, pstdev
from subprocess import TimeoutExpired
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep, time

from .locks import read, save
from .worker_cache import isolate_child, verify_indexes, worker_caches

if __name__ == '__mp_main__':
    isolate_child()

DATASET = 'AustraliaRainfall'
DEVELOPMENT = '0a30fc2eba8a4cb8feee3dd71a8251ed2596083bda49917fc1aecb018860194d'
ROLES = 'a8ab288c1f5bb55c38af54edd70eaae0ffbfdffcd92e2efd9a8f56521c9522b0'
CAMPAIGN = 'b131d6984985edf8cf480de2f966d82313a0756bdb73ffe36c91ad92b1d6154c'
SEED = 42
SLOTS = 3
NUMERICS = (True, False, False, True, 'highest', False)
ORDER = {'cnn2d_regressor': ('large', 'small'), 'tser_resnet': ('small', 'large'),
         'tser_inception': ('large', 'small')}
GRIDS = {'small': (8, 16, 32), 'large': (64, 128, 256)}
LR = (.001, .003)
FOLDS = ('inner0', 'inner1', 'inner2')


def cases(family, grid):
    from .tser_convergence_worker import Trial

    return [Trial(family, grid, fold, lr, batch) for batch, lr, fold in product(GRIDS[grid], LR, FOLDS)]


def select(family, rows):
    """No holdout inputs, failed rows or partial comparisons in the decision."""
    expected = [trial for grid in GRIDS for trial in cases(family, grid)]
    if {t.key for t in expected} != rows.keys():
        raise ValueError('Both complete inner grids are required')
    scores = {}
    for trial in expected:
        row = rows[trial.key]
        if row['trial'] != asdict(trial) or not isfinite(row['rmse']) or row['rmse'] < 0:
            raise ValueError('Misidentified or invalid fold score')
        scores.setdefault((trial.grid, trial.learning_rate, trial.batch_size), []).append(row['rmse'])
    decisions = {}
    for grid in GRIDS:
        loss, lr, batch, spread = min((mean(values), rate, size, pstdev(values))
                                      for (arm, rate, size), values in scores.items() if arm == grid)
        decisions[grid] = dict(learning_rate=lr, batch_size=batch, mean_rmse=loss, sd_rmse=spread)
    return decisions


def wait_capacity(output):
    from ..server_admission.resources import observe

    while True:
        try:
            capacity = observe(output)
        except TimeoutExpired:
            print('Waiting for fresh GPU telemetry', flush=True)
            sleep(60)
            continue
        if capacity.free_mib >= 32768 and capacity.disk_gib >= 48 and capacity.ram_gib >= 96:
            return asdict(capacity)
        print('Waiting for free resources:', capacity, flush=True)
        sleep(60)


def inputs_for(directory):
    from ..supervised_pilot.data import read_development
    from ..supervised_pilot.execution import calibration_jobs
    from .tser_scaling import TserExecution

    roles = read(directory / 'roles.json', ROLES)
    data = directory / 'development'
    panel, meta = read_development(data, DEVELOPMENT)
    if (roles['development'] != DEVELOPMENT or meta['dataset'] != DATASET
            or roles['split'] != meta['split_sha256'] or roles['epoch_fit'] != panel.rows.tolist()
            or len(roles['epoch_validation']) != 22438 or len(panel.rows) != 89748
            or set(roles['epoch_validation']) & set(panel.rows)):
        raise ValueError('Unexpected AustraliaRainfall roles')
    jobs = {}
    for grid in GRIDS:
        profile = TserExecution(SLOTS, adaptive_batches=(grid == 'large'))
        current, _ = calibration_jobs(data, DEVELOPMENT, device='cuda:0', regression=True,
                                      policy_for_sizes=profile.training_policy)
        actual = set()
        for job in current.values():
            (family, recipe), = job.recipes.items()
            actual.add((family, recipe.learning_rate, recipe.batch_size))
            jobs.setdefault(family, job)
        if actual != set(product(ORDER, LR, GRIDS[grid])) or len(current) != 18:
            raise ValueError('Recipe grid changed')
    return panel, meta, roles, jobs


def _assessment(root, campaign, development, meta, roles):
    import numpy as np

    from ..supervised_pilot.runtime import ValidationFold
    from ...protocols.paper_tser import load_train

    pin = read(campaign / 'plan.json', CAMPAIGN)['tser'][DATASET]
    panel = load_train(root / 'inputs/tser-v2', DATASET, pin['receipt'], pin['sha256'])
    verify = panel.take(development.rows)
    if (not np.array_equal(verify.features, development.features)
            or not np.array_equal(verify.target, development.target)
            or sorted(roles['epoch_fit'] + roles['epoch_validation']) != panel.rows.tolist()):
        raise ValueError('Changed TRAIN release or incomplete partition')
    return ValidationFold(development, panel.take(roles['epoch_validation']),
                          tuple(meta['final_epoch_validation']), tuple(meta['final_epoch_fit']))


def prepare(folder, key, job, fold):
    import numpy as np

    from ..supervised_pilot.staged import _prepare_head, prediction_fold

    start = monotonic()
    head = _prepare_head(job.branches[0], prediction_fold(fold), None, job, SEED)
    directory = folder / key
    directory.mkdir()
    save(directory / 'params.json', head.params)
    # Both arms use the same features. Only fit labels are sent to the workers.
    for name in ('fit', 'target', 'score'):
        np.save(directory / f'{name}.npy', getattr(head, name), allow_pickle=False)
    return monotonic() - start


def measure(session, trials, inputs, output, panels, name):
    import numpy as np

    from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask, ExecutionStatus
    from fedot_ind.core.optimizer.evaluation.dask_config import DaskEvaluationPlan
    from fedot_ind.core.optimizer.evaluation.dask_executor import execute_dask_plan
    from fedot_ind.core.optimizer.evaluation.dask_stages import EvaluationStage, DaskStages
    from ..supervised_pilot.regression import score_regression
    from ..supervised_pilot.staged import _release_cuda_cache
    from .tser_convergence_worker import train_fold
    from .tser_probe import _overlap
    from .tser_scaling import TserExecution

    pending = {t.key: t for t in trials}
    tasks = tuple(EvaluationTask(t.key, SEED) for t in trials)
    plan = DaskEvaluationPlan(tasks, max_workers=SLOTS)
    accel = TserExecution(SLOTS).accelerator()
    fit = partial(train_fold, inputs=inputs, output=output, reserve=accel.stage_mib, numerics=NUMERICS)
    stage = EvaluationStage('neural', fit, accel.stage_mib, partial(_release_cuda_cache, 'cuda:0'))
    stages = DaskStages(((stage,),) * len(trials), accel.budget)
    rows = {}

    def record(result):
        trial = pending.pop(result.candidate_id)
        panel = panels[trial.split]
        row = dict(result.value)
        predictions = row.pop('predictions')
        metrics = score_regression(panel, panel.rows, predictions)
        dest = output / trial.key
        np.savez(dest / 'predictions.npz', rows=panel.rows, predictions=predictions)
        row.update(trial=asdict(trial), rmse=metrics['rmse'],
                   predictions_sha256=sha256((dest / 'predictions.npz').read_bytes()).hexdigest(),
                   epochs_sha256=sha256((dest / 'epochs.jsonl').read_bytes()).hexdigest())
        save(dest / 'done.json', row)
        rows[trial.key] = row
        print('Completed', trial.key, row['rmse'], row['fit_seconds'], flush=True)

    ready = wait_capacity(output)
    save(output / f'{name}-start.json', dict(keys=list(pending), wall=time(), capacity=ready))
    print('Start', output.name, name, len(tasks), flush=True)
    start = monotonic()
    results = execute_dask_plan(plan, trials, fit, session=session, stages=stages, on_success=record,
                                on_stage=_check_stage)
    seconds = monotonic() - start
    if pending or any(r.status != ExecutionStatus.SUCCEEDED for r in results):
        raise RuntimeError(f'Incomplete {name}: {list(pending)}')
    peak, levels = _overlap(rows.values())
    if peak != min(SLOTS, len(tasks)):
        raise RuntimeError('Missing concurrent GPU training')
    stats = dict(seconds=seconds, overlap=peak, overlap_seconds=levels, tasks=len(tasks))
    save(output / f'{name}-timing.json', stats)
    return rows, stats


def _check_stage(stage):
    if stage.status != 'succeeded':
        raise RuntimeError(f'Failed stage: {stage}')


def compare(session, campaign, development, meta, roles, job, family, output, scratch):
    from .tser_convergence_worker import Trial

    output.mkdir()
    panels = {key: fold.score for key, fold in zip(FOLDS, job.folds, strict=True)}
    preparation = {key: prepare(scratch, key, job, fold) for key, fold in zip(FOLDS, job.folds, strict=True)}
    save(output / 'preparation.json', preparation)
    rows, times = {}, {}
    for grid in ORDER[family]:
        results, timing = measure(session, cases(family, grid), scratch, output, panels, grid)
        rows.update(results)
        times[grid] = timing

    decisions = select(family, rows)
    decision = dict(family=family, development=DEVELOPMENT, choices=decisions, seed=SEED,
                    evidence={key: sha256((output / key / 'done.json').read_bytes()).hexdigest() for key in rows})
    pin = save(output / 'freeze.json', decision)
    choices = read(output / 'freeze.json', pin)['choices']
    final = [Trial(family, grid, 'assessment', row['learning_rate'], row['batch_size'])
             for grid, row in choices.items()]
    assessment = _assessment(campaign.parent, campaign, development, meta, roles)
    prep = prepare(scratch, 'assessment', job, assessment)
    scored, total = measure(session, final, scratch, output, {'assessment': assessment.score}, 'assessment')
    paired = {trial.grid: scored[trial.key] for trial in final}
    result = dict(family=family, choices=choices, times=times, assessment=paired, assessment_time=total,
                  grid_speedup=times['small']['seconds'] / times['large']['seconds'],
                  delta_rmse=paired['large']['rmse'] - paired['small']['rmse'],
                  selection_preparation=preparation, assessment_preparation=prep,
                  freeze_sha256=pin, official_test_used=False)
    save(output / 'paired.json', result)
    return result


def run(campaign, output, protocol):
    import torch

    from fedot_ind.core.optimizer.evaluation.dask_config import DaskExecutionConfig
    from fedot_ind.core.optimizer.evaluation.dask_executor import DaskEvaluationSession
    from ..supervised_pilot.search_journal import runtime_revision
    from ..supervised_pilot.training import training_policy
    from .tser_probe import _measure, _prepare

    output.mkdir(mode=0o700, exist_ok=False)
    directory = campaign / 'tser' / DATASET
    policy = training_policy()
    if (policy.min_epochs, policy.max_epochs, policy.stop_patience, policy.plateau_patience) != (30, 150, 24, 8):
        raise ValueError('Different epoch policy')
    save(output / 'protocol.json', dict(plan=protocol, development=DEVELOPMENT, roles=ROLES,
                                        runtime=runtime_revision(), training=asdict(policy), seed=SEED,
                                        order=ORDER, grids=GRIDS, slots=SLOTS, numerics=NUMERICS,
                                        torch_version=str(torch.__version__), official_test_used=False))
    wait_capacity(output)
    panel, meta, roles, jobs = inputs_for(directory)
    config = DaskExecutionConfig(memory_limit=8 * 1024**3)
    with worker_caches() as cache, DaskEvaluationSession(SLOTS, config) as session:
        verify_indexes(session, cache)
        with TemporaryDirectory(dir=output) as temp:
            scratch = Path(temp)
            _, _, mixed = _prepare(directory / 'development', DEVELOPMENT, scratch)
            warm = _measure(session, scratch, mixed, SLOTS, {}, warmup=True)
            if warm['overlap'] != SLOTS or any(tuple(row['numerics']) != NUMERICS for row in warm['rows']):
                raise RuntimeError('Unexpected GPU admission or numerical settings')
            save(output / 'warmup.json', warm)
        pairs = {}
        for family in ORDER:
            wait_capacity(output)
            with TemporaryDirectory(dir=output) as work:
                pairs[family] = compare(session, campaign, panel, meta, roles, jobs[family], family,
                                        output / family, Path(work))
            try:
                from .tser_convergence_report import render
                render(output / family)
            except (ImportError, OSError, RuntimeError) as error:
                print('Plot unavailable; paired.json retained:', error, flush=True)
    save(output / 'summary.json', pairs)


if __name__ == '__main__':
    source, destination, research_plan = sys.argv[1:]
    run(Path(source).resolve(), Path(destination).resolve(), research_plan)
