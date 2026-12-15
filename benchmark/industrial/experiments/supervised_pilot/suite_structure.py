"""Matched classical searches for copied, shared and bypass graph topology."""

from dataclasses import asdict, dataclass, replace
from itertools import product
from random import Random
from time import monotonic, time

from sklearn.metrics import accuracy_score, balanced_accuracy_score

from fedot_ind.core.optimizer.evaluation.dask_config import DaskExecutionConfig
from fedot_ind.core.optimizer.evaluation.dask_executor import DaskCleanupError, DaskEvaluationSession

from .dag import parse_dag, shared_comparison_graph
from .dag_mutations import add_feature_path
from .dag_runtime import evaluate_dag
from .data import read_assessment, read_development
from .execution import _batch, _folds, write_record
from .late_fusion import probability_log_loss
from .regression import score_regression
from .runtime import ValidationFold, _evaluation_value
from .search_journal import SearchJournal
from .suite_search import SEEDS, WORKERS, budget
from .training import LabelCodec

MODES = ('tree', 'shared', 'bypass')


@dataclass(frozen=True)
class DagJob:
    graph: object
    folds: tuple
    classes: tuple


def _dag_task(task, job):
    results = []
    for fold in job.folds:
        result = evaluate_dag(job.graph, fold, job.classes, task.seed)
        p = result.prediction.data
        if job.classes:
            target = LabelCodec(job.classes).encode(fold.score.target)
            metrics = dict(accuracy=float(accuracy_score(target, p.argmax(axis=1))),
                           balanced_accuracy=float(balanced_accuracy_score(target, p.argmax(axis=1))),
                           log_loss=probability_log_loss(target, p, len(job.classes)))
        else:
            metrics = score_regression(fold.score, result.prediction.rows, p)
        results.append(dict(**metrics, keys=result.prediction.rows, predictions=p.tolist(),
                            node_visits=result.visits))
    return _evaluation_value(results, not job.classes)


def _candidate(regression, mode, a, b, skip_head):
    graph = shared_comparison_graph(regression=regression, shared=mode != 'tree')
    params = {'a': a, 'b': b}
    graph = replace(graph, nodes=tuple(replace(node, parameter=params[node.key]) if node.key in params else node
                                       for node in graph.nodes))
    if mode == 'bypass' and skip_head is not None:
        graph = add_feature_path(graph, skip_head, bypass=True)
    return graph


def _proposal_order(seed, parent=None):
    pairs = list(product(range(4), repeat=2))
    Random(seed).shuffle(pairs)
    if parent is not None:
        pairs.sort(key=lambda pair: sum(a != b for a, b in zip(parent, pair)))
    return pairs


def _round(session, graph_rows, class_map, folds, seed, deadline, checkpoint):
    jobs = tuple((graph.key, DagJob(graph, folds, class_map)) for _, graph in graph_rows)
    existing = {key: checkpoint.load(key) for key, _ in jobs}
    missing = tuple(job for job in jobs if existing[job[0]] is None)
    if missing:
        rows = _batch(session, missing, budget(), seed, deadline, _dag_task, [], on_success=checkpoint.record)
        existing.update((row.candidate_id, row) for row in rows)
    return [dict(params=pair, graph=graph.record(), **asdict(existing[graph.key])) for pair, graph in graph_rows]


def _history(path, generations, regression):
    from golem.core.optimisers.fitness.fitness import SingleObjFitness
    from golem.core.optimisers.objective.objective import ObjectiveInfo
    from golem.core.optimisers.opt_history_objects.individual import Individual
    from golem.core.optimisers.opt_history_objects.opt_history import OptHistory
    from ..cyclic_mutations.history import atomic_text

    history = OptHistory(ObjectiveInfo(metric_names=('rmse' if regression else 'balanced_accuracy_loss',)),
                         default_save_dir=path)
    for rows in generations:
        successful = [Individual(parse_dag(row['graph']).to_history_graph(), fitness=SingleObjFitness(
            row['value']['loss']), uid=row['candidate_id']) for row in rows if row['status'] == 'succeeded']
        if successful:
            history.add_to_history(successful)
            history.add_to_archive_history(sorted(successful, key=lambda member: member.fitness.value)[:1])
    atomic_text(path / 'opt_history.json', history.save())


def _measure(case, root, revision, seed, mode):
    panel, receipt = read_development(case.path('development'), case.development)
    folds = _folds(panel, receipt)
    classes = tuple(receipt['classes'])
    first = _proposal_order(seed)[:4]
    phases = []
    started = monotonic()
    deadline = time() + budget().search_seconds
    journal = SearchJournal(root / 'checkpoint', revision)
    with journal.session(dict(mode=mode, seed=seed, development=case.development, candidates=(4, 2))):
        with DaskEvaluationSession(WORKERS, DaskExecutionConfig()) as session:
            for index in range(2):
                if index:
                    good = [row for row in phases[-1] if row['status'] == 'succeeded']
                    parent = min(good, key=lambda row: (row['value']['loss'], row['params']))[
                        'params'] if good else None
                    pairs = [pair for pair in _proposal_order(seed + 1, parent) if pair not in first][:2]
                else:
                    pairs = first
                graph_rows = tuple((pair, _candidate(case.regression, mode, *pair,
                                   ('a', 'b')[i % 2] if index or i > 0 else None)) for i, pair in enumerate(pairs))
                rows = _round(session, graph_rows, classes, folds, seed, deadline,
                              journal.generation(index, tuple(graph for _, graph in graph_rows)))
                phases.append(rows)
                write_record(root / f'generation-{index:02d}.json', rows)
    candidates = [row for phase in phases for row in phase if row['status'] == 'succeeded']
    if candidates:
        _history(root, phases, case.regression)
    status = 'complete' if len(candidates) == 6 else 'incomplete'
    winner = min(candidates, key=lambda row: (row['value']['loss'], row['params'])) if candidates else None
    elapsed = monotonic() - started
    assessment = None
    if winner is not None and status == 'complete':
        holdout = read_assessment(case.path('assessment'), case.assessment, panel, receipt)
        from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask
        fold = ValidationFold(panel, holdout, tuple(receipt['final_epoch_validation']))
        assessment = _dag_task(EvaluationTask('winner', seed), DagJob(parse_dag(winner['graph']), (fold,), classes))
    visits = sum(len(fold['node_visits']) for row in candidates for fold in row['value']['folds'])
    write_record(root / 'result.json', dict(status=status, official_test_used=False, seed=seed, mode=mode,
                                            winner=winner, assessment=assessment, candidates=len(candidates),
                                            seconds=elapsed, node_visits=visits, train_sha256=case.development,
                                            heldout_train_sha256=case.assessment))


def compare_structure(cases, root, revision):
    for case in cases.values():
        for seed in SEEDS:
            for mode in MODES if seed == SEEDS[0] else reversed(MODES):
                target = root / 'structure' / case.dataset / str(seed) / mode
                if (target / 'result.json').exists():
                    continue
                target.mkdir(parents=True, exist_ok=True)
                try:
                    _measure(case, target, revision, seed, mode)
                    print(f'{case.dataset}/{seed}/{mode}: measured', flush=True)
                except DaskCleanupError:
                    raise
                except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
                    write_record(target / 'failure.json', dict(kind=type(exc).__name__, detail=str(exc)))
                    print(f'{case.dataset}/{seed}/{mode}: {type(exc).__name__}: {exc}', flush=True)


def compare_spd(cases, root):
    from ..tre_local import compare_charts

    output = root / 'spd'
    output.mkdir(exist_ok=True)
    for case in cases.values():
        path = output / f'{case.dataset}.json'
        if path.exists():
            continue
        panel, receipt = read_development(case.path('development'), case.development)
        classes = tuple(receipt['classes'])
        try:
            rows = [dict(fold=i, seed=seed, **compare_charts(fold, classes, seed=seed, test_local=False))
                    for i, fold in enumerate(_folds(panel, receipt)) for seed in SEEDS]
            row = dict(status='complete', rows=rows)
        except (ValueError, RuntimeError, OSError) as exc:
            row = dict(status='failed', reason=str(exc))
        write_record(path, dict(dataset=case.dataset, official_test_used=False, **row))
