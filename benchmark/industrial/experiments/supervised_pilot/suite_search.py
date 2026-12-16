"""Resume paired searches and measure the contribution of the winning graph."""

from dataclasses import asdict, replace
from time import monotonic, time

from fedot_ind.core.optimizer.evaluation.dask_config import DaskExecutionConfig
from fedot_ind.core.optimizer.evaluation.dask_executor import DaskCleanupError, DaskEvaluationSession
from fedot_ind.core.optimizer.evaluation.dask_stages import AcceleratorBudget

from .branch_cache import BranchCache
from .data import canonical_bytes, digest, read_assessment, read_development
from .execution import _batch, _folds, read_record, search, write_record
from .protocol import search_space_version, tsc_protocol
from .receipt_binding import require_binding, search_receipt_status
from .runtime import Job, ValidationFold, evaluate
from .search_journal import SearchJournal
from .space import NEURAL, parse_graph
from .staged import PilotAccelerator
from .training import TrainingHyperparameters, training_policy

SEEDS = (42, 123)
ARMS = ('control', 'expanded')
WORKERS = 3
ACCELERATOR = PilotAccelerator(AcceleratorBudget(2, 16384), 8192)


def budget():
    return replace(tsc_protocol().search, generations=1, tuning_generations=())


def recipes(case):
    profile = training_policy()
    recipe = TrainingHyperparameters(profile.learning_rates[0], profile.batches[1])
    return dict(development_sha256=case.development, recipes={name: asdict(recipe) for name in sorted(NEURAL)})


def model_jobs(case, development, description, score, models):
    fold = ValidationFold(development, score, tuple(description['final_epoch_validation']),
                          tuple(description['final_epoch_fit']))
    classes = tuple(description['classes'])
    fixed = {name: TrainingHyperparameters(**value) for name, value in recipes(case)['recipes'].items()}
    return tuple((label, Job(graph, (fold,), classes, fixed, 'cuda:0')) for label, graph in models)


def evaluated(jobs, seed):
    attempts, stages = [], []
    with DaskEvaluationSession(WORKERS, DaskExecutionConfig()) as session:
        rows = _batch(session, jobs, budget(), seed, time() + budget().search_seconds, evaluate, attempts,
                      accelerator=ACCELERATOR, stage_attempts=stages)
    return dict(results=[asdict(row) for row in rows], attempts=[asdict(row) for row in attempts],
                stages=[asdict(row) for row in stages])


def branch_scores(case, development, description, graph, seed):
    classes = tuple(description['classes'])
    fixed = {name: TrainingHyperparameters(**value) for name, value in recipes(case)['recipes'].items()}
    jobs = tuple((f'branch-{i}', Job(branch, _folds(development, description), classes, fixed, 'cuda:0'))
                 for i, branch in enumerate(graph.branches))
    return evaluated(jobs, seed)


def strongest_branch(graph, report):
    ordered = [(row['value']['loss'], i) for i, row in enumerate(report['results']) if row['status'] == 'succeeded']
    if len(ordered) != len(graph.branches):
        return None
    _, index = min(ordered)
    return graph.branches[index]


def search_one(case, path, arm, seed, revision, *, cache=True):
    """Reuse completed searches and keep incomplete attempts as terminal evidence."""
    path.mkdir(parents=True, exist_ok=True)
    result_path = path / 'search.json'
    start = monotonic()
    decision = recipes(case)
    if result_path.exists():
        row = read_record(result_path)
        expected = dict(dataset=case.dataset, seed=seed, development_sha256=case.development,
                        recipes_sha256=digest(canonical_bytes(decision)), official_test_used=False,
                        search_space=search_space_version(regression=case.regression, expanded=arm == 'expanded'))
        message = 'Saved search does not match the requested run'
        require_binding(row, expected, message)
        search_receipt_status(row, message)
        return row
    write_record(path / 'recipes.json', decision)
    with DaskEvaluationSession(WORKERS, DaskExecutionConfig()) as session:
        row = search(session, case.path('development'), path, budget(), seed, case.development, decision,
                     regression=case.regression, expanded=arm == 'expanded', accelerator=ACCELERATOR,
                     journal=SearchJournal(path / 'checkpoint', revision),
                     branch_cache=BranchCache(path / 'branch-cache', revision) if cache else None)
    write_record(path / 'elapsed.json', {'seconds': monotonic() - start, 'branch_cache': cache})
    return row


def assess_one(case, path, result):
    if search_receipt_status(result, 'Assessment requires a terminal search receipt') != 'complete':
        return None
    destination = path / 'assessment.json'
    if result['recipes_sha256'] != digest(canonical_bytes(recipes(case))) or (
            result['development_sha256'] != case.development or result['official_test_used'] is not False):
        raise ValueError('Assessment inputs differ from the frozen search')
    graph = parse_graph(result['winner']['graph'])
    if graph.key != result['winner']['graph_sha256']:
        raise ValueError('Assessment graph fingerprint differs from the frozen winner')
    if destination.exists():
        archived = read_record(destination)
        expected = dict(official_test_used=False, heldout_train_sha256=case.assessment, graph_sha256=graph.key)
        require_binding(archived, expected, 'Saved assessment differs from the frozen search or TRAIN holdout')
        return archived
    panel, receipt = read_development(case.path('development'), case.development)
    branch_path = path / 'branch-selection.json'
    measured = read_record(branch_path) if branch_path.exists() else branch_scores(case, panel, receipt, graph,
                                                                                   result['seed'])
    if not branch_path.exists():
        write_record(branch_path, measured)
    single = strongest_branch(graph, measured)
    holdout = read_assessment(case.path('assessment'), case.assessment, panel, receipt)
    models = [('winner', graph)]
    if single is not None and len(graph.branches) > 1:
        models.append(('strongest_branch', single))
    report = evaluated(model_jobs(case, panel, receipt, holdout, models), result['seed'])
    if len(graph.branches) == 1 and single is not None:
        winner, = report['results']
        report['results'].append({**winner, 'candidate_id': 'strongest_branch'})
    report.update(official_test_used=False, heldout_train_sha256=case.assessment, strongest=None if single is None
                  else asdict(single), graph_sha256=graph.key)
    write_record(destination, report)
    return report


def evaluate_train(cases, root, revision):
    for case in cases.values():
        for seed in SEEDS:
            for arm in ARMS if seed == SEEDS[0] else reversed(ARMS):
                path = root / 'quality' / case.dataset / str(seed) / arm
                try:
                    result = search_one(case, path, arm, seed, revision)
                    assess_one(case, path, result)
                    print(f'{case.dataset}/{seed}/{arm}: {result["status"]}', flush=True)
                except DaskCleanupError:
                    raise
                except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
                    path.mkdir(parents=True, exist_ok=True)
                    write_record(path / 'failure.json', dict(kind=type(exc).__name__, detail=str(exc)))
                    print(f'{case.dataset}/{seed}/{arm}: {type(exc).__name__}: {exc}', flush=True)
