"""One resumable v3 TSC search; actions receive only a sealed TRAIN panel."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from time import monotonic, perf_counter_ns

import numpy as np

from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask, ExecutionError, ExecutionResult, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_config import DaskEvaluationPlan, DaskExecutionConfig
from fedot_ind.core.optimizer.evaluation.dask_executor import DaskEvaluationSession
from fedot_ind.core.optimizer.evaluation.dask_stages import AcceleratorBudget

from ..cyclic_mutations.history import atomic_text
from ...protocols.paper_scalar_reference import CLOCK_VERSION, SCALAR_OBJECTIVE
from .dag import SupervisedDag
from .data import canonical_bytes, digest, read_development
from .execution import _folds, read_record, write_record
from .search_journal import SearchJournal, runtime_revision
from .staged import PilotAccelerator, execute_pilot_stages
from .training import TrainingHyperparameters, training_policy
from .tsc_runtime_v3 import TscJob
from .tsc_space_v3 import ELITES, EVOLUTION_GENERATIONS, POPULATION, VERSION, TscMutation, TscSpace, propose
from .tsc_v3_admission import GpuAdmission
from .tsc_work_cache import TscWorkCache
from .tsc_work_dispatch import TscDaskMode, execute_tsc_work, plan_tsc_work, validate_shared_cuda
from .tsc_work_timings import TscWorkTimings


def _loss(result):
    value = result.value['loss']
    if type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError('TSC objective must be a finite balanced-accuracy loss')
    return value


def _evaluate_generation(checkpoint, planned, batch):
    keys = tuple(item.graph.key for item in planned)
    results = {key: checkpoint.load(key) for key in keys}
    missing = tuple(item.graph for item in planned if results[item.graph.key] is None)

    def persist(result):
        if result.status is ExecutionStatus.SUCCEEDED:
            _loss(result)
            checkpoint.record(result)

    if missing:
        fresh = batch(missing, persist)
        if tuple(x.candidate_id for x in fresh) != tuple(graph.key for graph in missing):
            raise ValueError('Evaluation results differ from the registered generation')
        for result in fresh:
            persist(result)
            results[result.candidate_id] = result
    return tuple(results[key] for key in keys), len(keys) - len(missing)


def _proposals(space, index, seed, population, all_scored, seen):
    if index == 0:
        return tuple(TscMutation('initial', graph, None) for graph in space.initial())
    parents = [graph for graph, _ in population]
    if not any(any(isinstance(part, SupervisedDag) for part in graph.components) for graph in parents):
        eligible = ((value, graph.key, graph) for graph, value in all_scored.items()
                    if any(isinstance(part, SupervisedDag) for part in graph.components))
        anchor = min(eligible, default=None)
        if anchor is not None:
            parents.append(anchor[2])
    return propose(space, tuple(parents), seen, seed=(seed << 16) ^ index, count=POPULATION - len(population))


def _rank(values):
    return sorted(values, key=lambda item: (item[1], item[0].key))


def _record_generation(output, index, planned, results):
    rows = [dict(**asdict(result), graph=item.graph.record(), mutation=item.family, parent=item.parent)
            for item, result in zip(planned, results, strict=True)]
    write_record(output / f'generation-{index:02d}.json', rows)
    return rows


def _append_event(path, kind, event):
    row = dict(timestamp=datetime.now(timezone.utc).isoformat(), type=kind, **asdict(event))
    with path.open('ab') as stream:
        stream.write(canonical_bytes(row) + b'\n')


def search_profile(space, seed, binding, budget):
    return dict(**binding, seed=seed, graph_version=VERSION, space=asdict(space), generations=budget,
                population=POPULATION, elites=ELITES)


def run_search(space, output, journal, *, seed, binding, batch, budget=EVOLUTION_GENERATIONS,
               capture_scalar_clock=False, clock_ns=perf_counter_ns):
    """Replay only successful checkpoints; a failed generation cannot produce descendants."""
    from golem.core.optimisers.fitness.fitness import SingleObjFitness
    from golem.core.optimisers.objective.objective import ObjectiveInfo
    from golem.core.optimisers.opt_history_objects.individual import Individual
    from golem.core.optimisers.opt_history_objects.opt_history import OptHistory
    from golem.core.optimisers.opt_history_objects.parent_operator import ParentOperator

    if type(budget) is not int or budget < 1:
        raise ValueError('Expected at least one evolutionary generation')
    EvaluationTask('seed-validation', seed)
    profile = search_profile(space, seed, binding, budget)
    output.mkdir(parents=True, exist_ok=True)
    terminal = output / 'search.json'
    packets = []
    started = clock_ns() if capture_scalar_clock else None
    journal_profile = dict(profile, scalar_capture_version=CLOCK_VERSION) if capture_scalar_clock else profile
    with journal.session(journal_profile, fresh=capture_scalar_clock):
        if capture_scalar_clock and (terminal.exists() or any(output.glob('generation-*.json'))):
            raise ValueError('Scalar wall-clock capture requires a fresh output directory')
        if terminal.is_file():
            previous = read_record(terminal)
            same_profile = all(canonical_bytes(previous.get(key)) == canonical_bytes(value)
                               for key, value in profile.items())
            if previous.get('runtime_sha256') != journal.revision or not same_profile:
                raise ValueError('The saved search result does not match its checkpoint binding')
            if previous['status'] == 'complete':
                return previous
        history = OptHistory(ObjectiveInfo(metric_names=(SCALAR_OBJECTIVE,)), default_save_dir=output)
        all_scored, individuals, groups, seen = {}, {}, [], set()
        survivors = ()
        for index in range(budget + 1):
            planned = _proposals(space, index, seed, survivors, all_scored, seen)
            expected = POPULATION - len(survivors)
            if len(planned) != expected:
                groups.append(dict(index=index, status='insufficient_unique_proposals'))
                break
            checkpoint = journal.generation(index, tuple(item.graph for item in planned))
            results, reused = _evaluate_generation(checkpoint, planned, batch)
            available_ns = clock_ns() - started if capture_scalar_clock else None
            rows = _record_generation(output, index, planned, results)
            if capture_scalar_clock:
                packets.append(dict(index=index, available_ns=available_ns,
                                    generation_sha256=digest(canonical_bytes(rows))))
            current = []
            for item, result in zip(planned, results, strict=True):
                if result.status is not ExecutionStatus.SUCCEEDED:
                    continue
                graph, loss = item.graph, _loss(result)
                current.append((graph, loss))
                parent = None if item.parent is None else ParentOperator(
                    'mutation', (item.family,), (individuals[item.parent],))
                individuals[graph.key] = Individual(graph.to_history_graph(), parent_operator=parent,
                                                    fitness=SingleObjFitness(loss), uid=graph.key)
            step = dict(index=index, status='complete' if len(current) == expected else 'incomplete',
                        evaluated=len(current), candidates=expected, carried=len(survivors), reused=reused)
            groups.append(step)
            if step['status'] == 'incomplete':
                break
            all_scored.update(current)
            seen.update(item.graph.key for item in planned)
            population = _rank((*survivors, *current))
            survivors = tuple(population[:ELITES])
            history.add_to_history([individuals[g.key] for g, _ in population], generation_metadata=step)
            history.add_to_archive_history([individuals[g.key] for g, _ in _rank(all_scored.items())[:ELITES]])
            atomic_text(output / 'opt_history.json', history.save())
        completed = len(groups) == budget + 1 and all(row['status'] == 'complete' for row in groups)
        best = _rank(all_scored.items())[0] if all_scored else None
        winner = dict(graph=best[0].record(), graph_sha256=best[0].key, loss=best[1]) if best else None
        summary = dict(**profile, runtime_sha256=journal.revision, official_test_used=False,
                       status='complete' if completed else 'incomplete', steps=groups, winner=winner)
        if capture_scalar_clock:
            summary['scalar_clock'] = dict(version=CLOCK_VERSION, objective=SCALAR_OBJECTIVE,
                                           wall_ns=clock_ns() - started, packets=packets)
        write_record(terminal, summary)
        return read_record(terminal)


ADAPTIVE_BATCH_POLICY = 'smallest-epoch-fit-32-batches@1'


def tsc_recipes(inner, adaptive_batches=False):
    if not isinstance(adaptive_batches, bool):
        raise ValueError('Expected a boolean batch policy')
    policy = training_policy()
    batch = policy.batches[1]
    if adaptive_batches:
        smallest = min(len(fold['epoch_fit']) if fold.get('epoch_fit')
                       else len(fold['fit']) - len(fold['epoch_validation']) for fold in inner)
        if smallest < 1:
            raise ValueError('No epoch-fit examples')
        batch = max((b for b in (32, 64, 128, 256) if b * 32 <= smallest), default=batch)
    recipe = TrainingHyperparameters(policy.learning_rates[0], batch)
    return {name: recipe for name in ('cnn2d_classifier', 'tsc_inception', 'tsc_resnet')}


def run_on_development(development, receipt, output, config, seed, generations, *, dask_mode=TscDaskMode.CANDIDATE,
                       capture_scalar_clock=False, worker_memory=None, fit_profile='native', adaptive_batches=False,
                       prefix=None):
    if not isinstance(dask_mode, TscDaskMode):
        raise ValueError('Expected an explicit TSC Dask mode')
    shared = dask_mode is TscDaskMode.SHARED_CUDA_DETERMINISTIC
    accelerator = PilotAccelerator(AcceleratorBudget(config.slots, config.memory_mib), config.stage_mib,
                                   fit_profile=fit_profile)
    if shared:
        validate_shared_cuda(workers=config.workers, accelerator=accelerator)
    panel, metadata = read_development(development, receipt)
    folds, classes = _folds(panel, metadata), tuple(metadata['classes'])

    def trainable_fusion(fold):
        _, counts = np.unique(fold.fit.target, return_counts=True)
        return len(counts) == len(classes) and int(counts.min()) >= 4

    space = TscSpace(*panel.features.shape[1:], learned_fusion=all(map(trainable_fusion, folds)))
    recipes = tsc_recipes(metadata['inner'] if adaptive_batches else (), adaptive_batches)
    binding = dict(dataset=panel.dataset, development_sha256=receipt, train_sha256=metadata['train_sha256'],
                   classes=classes, recipes={name: asdict(item) for name, item in recipes.items()},
                   accelerator=asdict(config))
    if adaptive_batches:
        binding['batch_policy'] = ADAPTIVE_BATCH_POLICY
    if shared:
        binding['dask_mode'] = dask_mode.value
        binding['cpu_plan'] = 'shared-prefix-and-short-batches@1'
    if worker_memory is not None or fit_profile != 'native':
        binding.update(worker_memory=worker_memory, fit_profile=fit_profile)
    revision = runtime_revision()
    journal = SearchJournal(output / 'checkpoint', revision)
    if prefix is not None:
        if capture_scalar_clock:
            raise ValueError('Scalar wall-clock capture requires a fresh attempt')
        profile = search_profile(space, seed, binding, generations)
        prefix.restore(journal, profile, folds)
        binding['operator_source'] = prefix.source
    deadline = None if config.total_seconds is None else monotonic() + config.total_seconds
    cache, timings = (TscWorkCache(), TscWorkTimings()) if shared else (None, None)
    with ExitStack() as resources:
        session = None

        def expired(tasks):
            return tuple(ExecutionResult(task.candidate_id, ExecutionStatus.TIMED_OUT, 0.,
                                         error=ExecutionError('AttemptExpired', 'Search attempt budget elapsed'))
                         for task in tasks)

        def batch(graphs, persist):
            nonlocal session
            tasks = tuple(EvaluationTask(graph.key, seed) for graph in graphs)
            remaining = None if deadline is None else deadline - monotonic()
            if remaining is not None and remaining <= 0:
                return expired(tasks)
            if session is None:
                settings = (DaskExecutionConfig() if worker_memory is None
                            else DaskExecutionConfig(memory_limit=worker_memory))
                startup = settings.startup_timeout_seconds
                if remaining is not None:
                    startup = min(remaining, startup)
                try:
                    session = resources.enter_context(
                        DaskEvaluationSession(config.workers, settings, startup_timeout=startup))
                except TimeoutError:
                    if deadline is not None and monotonic() >= deadline:
                        return expired(tasks)
                    raise
                remaining = None if deadline is None else deadline - monotonic()
                if remaining is not None and remaining <= 0:
                    return expired(tasks)
            packet_seconds = remaining
            if shared and remaining is not None:
                packet_seconds = min(remaining, config.candidate_seconds)
            plan = DaskEvaluationPlan(tasks, max_workers=config.workers, total_timeout_seconds=packet_seconds,
                                      candidate_timeout_seconds=config.candidate_seconds)
            jobs = tuple((task, TscJob(graph, folds, classes, recipes, config.device))
                         for task, graph in zip(tasks, graphs, strict=True))
            events = output / 'dask-events.jsonl'
            observers = dict(on_success=persist,
                             on_attempt=lambda item: _append_event(events, 'attempt', item),
                             on_stage=lambda item: _append_event(events, 'stage', item),
                             )
            if shared:
                return execute_tsc_work(plan, plan_tsc_work(jobs), session=session, accelerator=accelerator,
                                        mode=dask_mode, cache=cache, timings=timings, optimize_cpu=True,
                                        on_dispatch=lambda item: _append_event(events, 'dispatch', item),
                                        on_reuse=lambda item: _append_event(events, 'reuse', item), **observers)
            return execute_pilot_stages(plan, jobs, session=session, accelerator=accelerator, **observers)

        return run_search(space, output, journal, seed=seed, binding=binding,
                          batch=batch, budget=generations, capture_scalar_clock=capture_scalar_clock)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', type=Path, required=True)
    parser.add_argument('--development-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--generations', type=int, default=EVOLUTION_GENERATIONS)
    parser.add_argument('--dask-mode', choices=tuple(mode.value for mode in TscDaskMode),
                        default=TscDaskMode.CANDIDATE.value)
    for name in ('workers', 'slots', 'memory-mib', 'stage-mib'):
        parser.add_argument(f'--{name}', required=True, type=int)
    for name in ('candidate-seconds', 'total-seconds'):
        parser.add_argument(f'--{name}', type=int)
    parser.add_argument('--unbounded', action='store_true')
    parser.add_argument('--capture-scalar-clock', action='store_true')
    args = parser.parse_args(argv)
    deadlines = (args.candidate_seconds, args.total_seconds)
    if (args.unbounded and deadlines != (None, None)) or (not args.unbounded and None in deadlines):
        parser.error('Supply both deadlines, or explicitly select --unbounded')
    config = GpuAdmission(**{name: getattr(args, name) for name in GpuAdmission.__dataclass_fields__})
    result = run_on_development(args.development, args.development_sha256, args.output, config,
                                args.seed, args.generations, dask_mode=TscDaskMode(args.dask_mode),
                                capture_scalar_clock=args.capture_scalar_clock)
    return 0 if result['status'] == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
