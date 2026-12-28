"""Bounded TSC execution; workers receive only already verified fold payloads."""

from dataclasses import asdict
from functools import partial
import os
from pathlib import Path
from random import Random
from time import time

from ..cyclic_mutations.history import atomic_text
from ...protocols.json_io import parse_protocol_json
from ...protocols.schema import ProtocolError
from .data import canonical_bytes, digest, read_development
from benchmark.industrial.experiments.supervised_pilot.protocol import search_space_version
from .runtime import Job, ValidationFold, evaluate
from .space import initial, proposals, rank
from .split_keys import disjoint_keys, object_keys
from benchmark.industrial.experiments.supervised_pilot.training import (
    TrainingHyperparameters, learning_rate_batch_grid, training_policy,
)


def write_record(path, value):
    atomic_text(path, canonical_bytes(value).decode())


def read_record(path):
    return parse_protocol_json(Path(path).read_text(encoding='utf-8'))


def _evaluate_payload(evaluator, payload):
    return evaluator(*payload)


def _batch_options(accelerator, stages):
    return {} if accelerator is None else dict(accelerator=accelerator, stage_attempts=stages)


def _batch(session, jobs, budget, seed, deadline, evaluator, attempts, *, accelerator=None, stage_attempts=None,
           on_success=None):
    from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask
    from fedot_ind.core.optimizer.evaluation.dask_config import DaskEvaluationPlan
    from fedot_ind.core.optimizer.evaluation.dask_executor import execute_dask_plan

    tasks = tuple(EvaluationTask(key, seed) for key, _ in jobs)
    plan = DaskEvaluationPlan(tasks, max_workers=session.max_workers, candidate_timeout_seconds=budget.candidate_seconds,
                              total_timeout_seconds=max(.001, deadline - time()),
                              exclude_accelerator_queue=getattr(budget, 'exclude_accelerator_queue', False))
    payloads = tuple((task, job) for task, (_, job) in zip(tasks, jobs, strict=True))
    if accelerator is not None:
        from .staged import execute_pilot_stages
        if evaluator is not evaluate:
            raise ValueError('The split executor requires the admitted graph evaluator')
        return execute_pilot_stages(plan, payloads, session=session, accelerator=accelerator,
                                    on_attempt=attempts.append, on_stage=stage_attempts.append, on_success=on_success)
    return execute_dask_plan(plan, payloads, partial(_evaluate_payload, evaluator),
                             session=session, on_attempt=attempts.append, on_success=on_success)


def _restore_fold(panel, fold):
    fit, score = disjoint_keys(fold['fit'], fold['score'])
    epoch_validation = object_keys(fold['epoch_validation'], allow_empty=True)
    epoch_fit = object_keys(fold.get('epoch_fit', ()), allow_empty=True)
    if epoch_fit and epoch_validation:
        disjoint_keys(epoch_fit, epoch_validation)
    if not set((*epoch_fit, *epoch_validation)).issubset(fit):
        raise ProtocolError('Epoch selection object keys must belong to the fit role')
    return ValidationFold(panel.take(fit), panel.take(score), epoch_validation, epoch_fit)


def _folds(panel, receipt):
    return tuple(_restore_fold(panel, fold) for fold in receipt['inner'])


def _result_rows(graphs, results):
    return [dict(graph=asdict(graph), **asdict(result)) for graph, result in zip(graphs, results, strict=True)]


def cuda_admission(session, data, output, budget, seed, receipt_sha256, *, regression=False, accelerator=None):
    panel, description = read_development(data, receipt_sha256)
    folds = _folds(panel, description)[:1]
    policy = training_policy()
    recipe = TrainingHyperparameters(policy.learning_rates[0], policy.batches[1])
    graphs = tuple(graph for graph in initial(regression=regression) if graph.requires_cuda)
    jobs = tuple((graph.key, Job(graph, folds, tuple(description['classes']),
                                 {graph.branches[0].head: recipe}, 'cuda:0')) for graph in graphs)
    attempts, stages = [], []
    results = _batch(session, jobs, budget, seed, time() + budget.search_seconds, evaluate, attempts,
                     **_batch_options(accelerator, stages))
    write_record(output / 'cuda_admission.json', dict(results=_result_rows(graphs, results),
                                                      stages=[asdict(item) for item in stages],
                                                      attempts=[asdict(item) for item in attempts]))
    return all(result.status.value == 'succeeded' and result.value['folds'][0]['training']
               and all(row['device'] == 'cuda:0' for row in result.value['folds'][0]['training'])
               for result in results)


def calibrate(session, data, output, budget, seed, receipt_sha256, *, device='cuda:0', evaluator=evaluate,
              regression=False, accelerator=None):
    panel, description = read_development(data, receipt_sha256)
    folds = _folds(panel, description)
    training_sizes = [count for fold in folds for count in (len(fold.fit.rows),
                                                            len(fold.fit.rows) - len(fold.epoch_validation))]
    policy = training_policy()
    jobs, aliases, attempts, stages = {}, [], [], []
    for graph in initial(regression=regression):
        if not graph.requires_cuda:
            continue
        family = graph.branches[0].head
        for nominal, actual in learning_rate_batch_grid(policy, training_sizes):
            key = f'{family}-{actual.learning_rate}-{actual.batch_size}'
            aliases.append(dict(family=family, nominal=asdict(nominal), candidate=key))
            jobs.setdefault(key, Job(graph, folds, tuple(description['classes']), {family: actual}, device))
    deadline = float(os.environ.get('INDUSTRIAL_SEARCH_DEADLINE_UNIX', time() + budget.search_seconds))
    results = _batch(session, tuple(jobs.items()), budget, seed, deadline, evaluator, attempts,
                     **_batch_options(accelerator, stages))
    write_record(output / 'calibration.json', dict(development_sha256=receipt_sha256, aliases=aliases,
                                                   results=[asdict(result) for result in results],
                                                   stages=[asdict(item) for item in stages],
                                                   attempts=[asdict(item) for item in attempts]))
    successful = {}
    for job, result in zip(jobs.values(), results, strict=True):
        if result.status.value == 'succeeded':
            (family, recipe), = job.recipes.items()
            successful.setdefault(family, []).append((result.value['loss'], recipe.learning_rate, recipe.batch_size))
    families = {family for job in jobs.values() for family in job.recipes}
    if successful.keys() != families:
        raise RuntimeError('At least one architecture has no successful recipe')
    decision = dict(development_sha256=receipt_sha256,
                    recipes={family: asdict(TrainingHyperparameters(*min(rows)[1:]))
                             for family, rows in successful.items()})
    write_record(output / 'recipes.json', decision)
    return decision


def search(session, data, output, budget, seed, receipt_sha256, recipe_decision, *,
           device='cuda:0', evaluator=evaluate, regression=False, accelerator=None, journal=None, branch_cache=None,
           expanded=False):
    from contextlib import nullcontext

    scheduler = asdict(session.config) if journal is not None else None
    binding = dict(search_space=search_space_version(regression=regression, expanded=expanded), seed=seed, device=device,
                   development_sha256=receipt_sha256, recipes=recipe_decision, budget=asdict(budget),
                   scheduler=scheduler, workers=session.max_workers if journal is not None else None,
                   accelerator=asdict(accelerator) if accelerator is not None else None)
    with nullcontext() if journal is None else journal.session(binding):
        return _search(session, data, output, budget, seed, receipt_sha256, recipe_decision,
                       device=device, evaluator=evaluator, regression=regression, accelerator=accelerator,
                       journal=journal, branch_cache=branch_cache, expanded=expanded)


def _search(session, data, output, budget, seed, receipt_sha256, recipe_decision, *,
            device, evaluator, regression, accelerator, journal, branch_cache, expanded):
    from golem.core.optimisers.fitness.fitness import SingleObjFitness
    from golem.core.optimisers.objective.objective import ObjectiveInfo
    from golem.core.optimisers.opt_history_objects.individual import Individual
    from golem.core.optimisers.opt_history_objects.opt_history import OptHistory

    if recipe_decision['development_sha256'] != receipt_sha256:
        raise ValueError('Recipes are not bound to the admitted development data')
    recipes = {family: TrainingHyperparameters(**row) for family, row in recipe_decision['recipes'].items()}
    panel, description = read_development(data, receipt_sha256)
    folds = _folds(panel, description)
    objective = 'rmse' if regression else 'balanced_accuracy_loss'
    history = OptHistory(ObjectiveInfo(metric_names=(objective,)), default_save_dir=output)
    deadline = float(os.environ.get('INDUSTRIAL_SEARCH_DEADLINE_UNIX', time() + budget.search_seconds))
    rng, seen, attempts, evaluated, generation_records = Random(seed), set(), [], {}, []
    stages = []
    native = {}
    population = ()
    for generation in range(budget.generations + 1):
        if time() >= deadline:
            break
        tuning = generation in budget.tuning_generations
        kept = population[:budget.elites]
        sources = tuple(graph for graph, _ in rank(evaluated.items())) if tuning else tuple(g for g, _ in kept)
        expected = budget.population - len(kept)
        graphs = (initial(regression=regression, expanded=expanded) if not generation else
                  proposals(sources, seen, expected, tune=tuning, rng=rng, regression=regression, expanded=expanded))
        if len(graphs) != expected:
            generation_records.append(dict(index=generation, status='insufficient_unique_proposals'))
            break
        reuse_scope = receipt_sha256 if regression or branch_cache is not None else None
        jobs = tuple((graph.key, Job(graph, folds, tuple(description['classes']), recipes, device, reuse_scope,
                                     branch_cache))
                     for graph in graphs)
        options = _batch_options(accelerator, stages)
        if journal is None:
            results = _batch(session, jobs, budget, seed, deadline, evaluator, attempts, **options)
        else:
            checkpoint = journal.generation(generation, graphs)
            cache = {key: checkpoint.load(key) for key, _ in jobs}
            missing = tuple(job for job in jobs if cache[job[0]] is None)
            if missing:
                resumed = _batch(session, missing, budget, seed, deadline, evaluator, attempts,
                                 on_success=checkpoint.record, **options)
                cache.update((result.candidate_id, result) for result in resumed)
            results = tuple(cache[key] for key, _ in jobs)
        write_record(output / f'generation-{generation:02d}.json', _result_rows(graphs, results))
        current = tuple((graph, result.value['loss']) for graph, result in zip(graphs, results, strict=True)
                        if result.status.value == 'succeeded')
        for graph, loss in current:
            native[graph] = Individual(graph.to_history_graph(), fitness=SingleObjFitness(loss), uid=graph.key)
        seen.update(graph.key for graph in graphs)
        evaluated.update(current)
        population = rank((*kept, *current))
        row = dict(index=generation, phase='tuning' if tuning else 'structure' if generation else 'initial',
                   candidates=len(graphs), evaluated=len(current), carried=len(kept))
        generation_records.append(row)
        if population:
            history.add_to_history([native[graph] for graph, _ in population], generation_metadata=row)
            history.add_to_archive_history([native[graph] for graph, _ in rank(evaluated.items())[:budget.elites]])
            atomic_text(output / 'opt_history.json', history.save())
        if len(current) != expected:
            break
    complete = len(generation_records) == budget.generations + 1 and all(
        row.get('candidates') == row.get('evaluated') and 'candidates' in row for row in generation_records)
    winner = None
    if evaluated:
        graph, loss = rank(evaluated.items())[0]
        winner = dict(graph=asdict(graph), graph_sha256=graph.key, loss=loss)
    result = dict(status='complete' if complete else 'incomplete', dataset=panel.dataset, seed=seed,
                  objective=objective, search_space=search_space_version(regression=regression, expanded=expanded),
                  official_test_used=False, development_sha256=receipt_sha256, generations=generation_records,
                  attempts=[asdict(item) for item in attempts], winner=winner,
                  stages=[asdict(item) for item in stages],
                  recipes_sha256=digest(canonical_bytes(recipe_decision)))
    write_record(output / 'search.json', result)
    return result
