"""Supervised paper runs. The search paths accept only released TRAIN panels."""
from dataclasses import asdict
from hashlib import md5
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask
from fedot_ind.core.optimizer.evaluation.dask_config import DaskExecutionConfig
from fedot_ind.core.optimizer.evaluation.dask_executor import DaskEvaluationSession

from ...datasets.local_io import load_local_ts_cases
from ...protocols.paper_forecast_recipes import ORDERED_WINDOWS
from ...protocols.paper_tser import load_train
from ...protocols.paper_tser_catalog import ARCHIVE_MD5, ARCHIVE_NAME, ARCHIVE_SIZE, CORRECTIONS
from ..server_admission.resources import GIB
from ..supervised_pilot import execution, staged, tsc_v3_official as official
from ..supervised_pilot.data import Panel, _write_role, canonical_bytes, digest, read_assessment, read_development
from ..supervised_pilot.protocol import search_space_version
from .budget import tser_budget
from .tser_scaling import WORKERS, TserExecution
from ..supervised_pilot.regression import exact_series_evidence, regression_splits
from ..supervised_pilot.runtime import Job, ValidationFold
from ..supervised_pilot.space import parse_graph
from ..supervised_pilot.training import TrainingHyperparameters
from ..supervised_pilot.tsc_space_v3 import EVOLUTION_GENERATIONS
from ..supervised_pilot.tsc_v3_search import ADAPTIVE_BATCH_POLICY, run_on_development, tsc_recipes
from .gpu_profile import TscExecution
from .locks import read


ADMISSION = TscExecution().admission()
WORKER_MEMORY = 8 * GIB


def predict(task, job):
    # The worker payload has no score labels. Restore them only in finish_candidate.
    payload = staged._worker_payload((task, job))
    if any(branch.head in staged.NEURAL for branch in job.branches if isinstance(branch, staged.Branch)):
        receipt = staged.fit_heads(staged.prepare_candidate(payload), reservation_mib=ADMISSION.stage_mib,
                                   fit_profile=ORDERED_WINDOWS)
    else:
        receipt = staged._predict_classical(payload)
    return staged.finish_candidate(job, receipt, seed=task.seed)


def tsc_search(directory, entry, output, seed, *, profile=TscExecution(), source=None):
    from .tsc_recovery import TscPrefix
    if entry['method'] != 'evolution' or seed not in official.SEEDS:
        raise ValueError('Not an admitted TSC search')
    return run_on_development(directory / entry['dataset'] / 'development', entry['development'],
                              output / str(seed), profile.admission(), seed, EVOLUTION_GENERATIONS,
                              worker_memory=WORKER_MEMORY, fit_profile=ORDERED_WINDOWS,
                              adaptive_batches=profile.adaptive_batches,
                              prefix=TscPrefix(output / 'prior', source) if source else None)


def freeze_tsc(seal, name, output, runtime, *, profile=TscExecution(), directory=None, source=None):
    subset = dict(seal, datasets=[row for row in seal['datasets'] if row['dataset'] == name])
    entry, = subset['datasets']
    inner = ()
    adaptive = profile.adaptive_batches and entry['method'] == 'evolution'
    if adaptive:
        inner = read(directory / name / 'development' / 'receipt.json', entry['development'])['inner']
    expected = {key: asdict(value) for key, value in tsc_recipes(inner, adaptive).items()}

    def search(_, seed):
        result = execution.read_record(output / str(seed) / 'search.json')
        expected_source = source if source and source['seed'] == seed else None
        if (result['accelerator'] != asdict(profile.admission()) or result['fit_profile'] != ORDERED_WINDOWS
                or result.get('batch_policy') != (ADAPTIVE_BATCH_POLICY if profile.adaptive_batches else None)
                or result['recipes'] != expected
                or result.get('operator_source') != expected_source
                or result['worker_memory'] != WORKER_MEMORY or result['generations'] != EVOLUTION_GENERATIONS):
            raise ValueError('TSC execution profile changed')
        return result

    record = official.freeze_plan(subset, search, runtime)
    payload = official.checked_freeze(record, record['sha256'], subset, runtime)
    decision, = payload['decisions']
    if decision['method'] == 'evolution' and decision['choice'] is None:
        return None
    return decision


def score_tsc(directory, archive, decision, archive_hash):
    name = decision['dataset']
    panel, meta = read_development(directory / name / 'development', decision['development'])
    if official.hash_archive(archive) != archive_hash:
        raise ValueError('UCR release changed')
    predictions = {}

    def evaluate(task, job):
        value = predict(task, job)
        predictions.update(value['folds'][0])
        return value

    with ZipFile(archive) as source:
        report = official.score_locked(
            decision, panel, meta, lambda: official.load_test(source, name, meta['raw_length'], len(panel.rows)),
            evaluate=evaluate)
    return dict(report, output=predictions)


def regression_panel(root, name, pin):
    return load_train(root / 'inputs/tser-v2', name, pin['receipt'], pin['sha256'])


def regression_roles(root, panel, pin, temporal_seal):
    name = panel.dataset
    if name == 'AppliancesEnergy':
        row, = [item for item in temporal_seal['datasets'] if item['dataset'] == name]
        dev, meta = read_development(root / 'inputs/tser' / name / 'development', row['development'])
        val = read_assessment(root / 'inputs/chronology' / name / 'assessment', row['assessment'], dev, meta)
        if sorted([*dev.rows, *val.rows]) != panel.rows.tolist():
            raise ValueError('Incomplete chronology')
        for part in (dev, val):
            if (not np.array_equal(panel.features[part.rows], part.features)
                    or not np.array_equal(panel.target[part.rows], part.target)):
                raise ValueError('TSER v2 differs from the temporal release')
        fields = {k: meta[k] for k in ('development', 'inner', 'final_epoch_fit', 'final_epoch_validation',
                                       'split_sha256', 'sampling_sha256')}
        return fields, val.rows.tolist()
    evidence = exact_series_evidence(panel, pin['receipt']['train_sha256'])
    splits = regression_splits(panel, evidence)
    fields = asdict(splits)
    validation = fields.pop('assessment')
    fields.update(split_sha256=splits.identity, sampling_sha256=digest(canonical_bytes(asdict(evidence))))
    return fields, validation


def prepare_tser(root, name, pin, temporal_seal, output):
    panel = regression_panel(root, name, pin)
    fields, validation = regression_roles(root, panel, pin, temporal_seal)
    description = dict(fields, task='regression', role='development', classes=[],
                       train_sha256=pin['receipt']['train_sha256'])
    receipt = _write_role(output / 'development', panel.take(fields['development']), description)
    return dict(development=digest(canonical_bytes(receipt)), split=fields['split_sha256'],
                epoch_validation=list(validation), epoch_fit=list(fields['development']))


def tser_stage(output, role, action, *, prior=None, profile=TserExecution(), runtime=None, role_pin=None,
               source=None, limit_policy=None):
    from .worker_cache import verify_indexes, worker_caches

    budget = tser_budget(calibration=action == 'calibrate')
    accel = profile.accelerator()
    clock = None
    if action == 'search':
        recipes = execution.read_record(output / 'recipes.json')
        if TserExecution(**recipes.get('tser_execution', {})) != profile:
            raise ValueError('Different TSER execution profile in recipes')
        if limit_policy is not None:
            from .graph_deadlines import GraphClock
            calibration = execution.read_record(output / 'calibration.json')
            clock = GraphClock.from_train(limit_policy, recipes, calibration)
    config = DaskExecutionConfig(memory_limit=WORKER_MEMORY)
    with worker_caches() as cache_root, DaskEvaluationSession(WORKERS, config) as session:
        verify_indexes(session, cache_root)
        args = session, output / 'development', output, budget, 42, role['development']
        if action == 'calibrate':
            from .calibration import calibrate_tser
            return calibrate_tser(*args, accelerator=accel, prior=prior, profile=profile,
                                  runtime=runtime, role_pin=role_pin, source=source,
                                  require_stage_times=limit_policy is not None)
        if action != 'search':
            raise ValueError(action)
        from .search_recovery import tser_journal
        journal = tser_journal(output, role, recipes, prior)
        return execution.search(*args, recipes, regression=True, accelerator=accel, expanded=True,
                                journal=journal, on_stage=journal.log_stage, graph_clock=clock)


def freeze_tser(name, output, role):
    from .tser_evidence import verify_winner

    result = execution.read_record(output / 'search.json')
    recipes = execution.read_record(output / 'recipes.json')
    if (result['dataset'] != name or result['seed'] != 42 or result['official_test_used'] is not False
            or result['development_sha256'] != role['development']
            or recipes['development_sha256'] != role['development']
            or result['recipes_sha256'] != digest(canonical_bytes(recipes))):
        raise ValueError('Incompatible TSER result')
    if result['status'] == 'incomplete':
        return None
    verify_history(result)
    evidence = verify_winner(output, role, result)
    return dict(winner=result['winner'], role=role, recipes=recipes['recipes'],
                search_sha256=digest(canonical_bytes(result)), generations_sha256=evidence)


def verify_history(result):
    budget = tser_budget()
    if (result['status'] != 'complete' or result['objective'] != 'rmse'
            or result['search_space'] != search_space_version(regression=True, expanded=True)
            or len(result['generations']) != budget.generations + 1):
        raise ValueError('Different TSER search or incomplete history')
    for i, step in enumerate(result['generations']):
        kept = budget.elites if i else 0
        phase = 'tuning' if i in budget.tuning_generations else 'structure' if i else 'initial'
        if (step['index'] != i or step['carried'] != kept or step['phase'] != phase
                or not step['evaluated'] == step['candidates'] == budget.population - kept):
            raise ValueError('Incomplete TSER generation')


def tser_test(directory, panel, pin):
    import zipfile_deflate64

    archive = directory / ARCHIVE_NAME
    if archive.stat().st_size != ARCHIVE_SIZE:
        raise ValueError('Wrong TSER archive size')
    checksum = md5(usedforsecurity=False)
    with archive.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 ** 2), b''):
            checksum.update(chunk)
    if checksum.hexdigest() != ARCHIVE_MD5:
        raise ValueError('TSER release mismatch')
    member = pin['receipt']['test_member']
    with zipfile_deflate64.ZipFile(archive) as source:
        content = source.read(member)
    if panel.dataset in CORRECTIONS:
        ref = CORRECTIONS[panel.dataset].test
        if len(content) != ref.size or md5(content, usedforsecurity=False).hexdigest() != ref.md5:
            raise ValueError('Unverified corrected TSER member')
    cases, target, meta = load_local_ts_cases(Path(member), content=content)
    x = np.asarray(cases, dtype=float)
    y = np.asarray(target, dtype=float)
    if (not meta['uniform_channel_layout'] or x.shape[1:] != panel.features.shape[1:]
            or y.shape != (len(x),) or not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError('Incompatible TSER score panel')
    return Panel(panel.dataset, len(panel.rows) + np.arange(len(y)), x, y), digest(content)


def score_tser(root, name, pin, decision):
    panel = regression_panel(root, name, pin)
    graph = parse_graph(decision['winner']['graph'])
    recipes = {key: TrainingHyperparameters(**value) for key, value in decision['recipes'].items()}
    test, sha = tser_test(root / 'inputs/tser-v2', panel, pin)
    role = decision['role']
    fold = ValidationFold(panel, test, tuple(role['epoch_validation']), tuple(role['epoch_fit']))
    value = predict(EvaluationTask(graph.key, 42), Job(graph, (fold,), (), recipes, 'cuda:0'))
    return dict(test_sha256=sha, **value['folds'][0])
