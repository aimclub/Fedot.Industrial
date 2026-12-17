"""Opt-in generation planning with shared components on fixed TSC folds."""

from collections import defaultdict
from dataclasses import dataclass, replace
from enum import Enum
from functools import partial
from time import monotonic

from fedot_ind.core.optimizer.evaluation.contracts import ExecutionError, EvaluationTask, ExecutionResult, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_executor import execute_dask_plan
from fedot_ind.core.optimizer.evaluation.dask_stages import DaskStages, EvaluationStage
from fedot_ind.core.optimizer.evaluation.executors import _invoke

from .dag import SupervisedDag
from .dag_runtime import evaluate_shared_dags
from .data import canonical_bytes
from .runtime import ValidationFold, _evaluation_value, _manifest, fold_groups, score_group
from .space import LEARNED_FUSIONS, NEURAL, Branch
from .staged import PreparedCandidate, _prepare_head, _release_cuda_cache, fit_heads, prediction_fold
from .training import LabelCodec
from .tsc_cpu_packing import CpuBatch, CpuPackingPolicy, dispatch_counts, pack_cpu_work
from .tsc_feature_prefix import fit_prefix, fit_prefix_head, quantile_prefix
from .tsc_runtime_v3 import TscJob, _dag_prediction, classical_dag_output, linear_output, validate_job
from .tsc_space_v3 import _component_key
from .tsc_work_cache import ReuseCounts, fold_key, work_key


class TscDaskMode(str, Enum):
    CANDIDATE = 'candidate'
    SHARED_CUDA_DETERMINISTIC = 'shared-cuda-deterministic'


def validate_shared_cuda(*, workers, accelerator):
    if (workers < 2 or accelerator.budget.slots != 2
            or 2 * accelerator.stage_mib > accelerator.budget.memory_mib):
        raise ValueError('Shared deterministic CUDA requires two GPU slots, two workers and memory for both stages')


@dataclass(frozen=True)
class ComponentRef:
    work_id: str
    index: int


@dataclass(frozen=True)
class _Member:
    part: Branch | SupervisedDag
    job: TscJob


@dataclass(frozen=True)
class _Work:
    task: EvaluationTask
    fold: ValidationFold
    members: tuple[_Member, ...]

    @property
    def neural(self):
        part = self.members[0].part
        return isinstance(part, Branch) and part.head in NEURAL

    @property
    def priority(self):
        # A coarse ordering only. It never changes evaluation or the budget.
        part = self.members[0].part
        cost = (100 if self.neural else 80 if isinstance(part, Branch) and
                'quantile_extractor_torch' in part.operations else 1 + len(self.members))
        return cost * len(self.fold.fit.rows)


def _worker_payload(payload):
    task, item = payload
    if isinstance(item, CpuBatch):
        fold = prediction_fold(item.units[0].fold)
        return task, replace(item, units=tuple(replace(unit, fold=fold) for unit in item.units))
    return task, replace(item, fold=prediction_fold(item.fold))


@dataclass(frozen=True)
class _ScoreGroup:
    folds: tuple[ValidationFold, ...]
    references: tuple[tuple[ComponentRef, ...], ...]


@dataclass(frozen=True)
class _Candidate:
    task: EvaluationTask
    job: TscJob
    groups: tuple[_ScoreGroup, ...]


@dataclass(frozen=True)
class TscWorkPlan:
    work: tuple[_Work, ...]
    candidates: tuple[_Candidate, ...]

    @property
    def component_requests(self):
        return sum(len(refs) for row in self.candidates for group in row.groups for refs in group.references)

    @property
    def unique_components(self):
        return sum(len(unit.members) for unit in self.work)


def plan_tsc_work(payloads):
    """Share only a single immutable set of TRAIN folds, seed and base recipes."""
    if not payloads:
        raise ValueError('A TSC work plan requires fixed candidates')
    first_task, first = payloads[0]
    if first_task.seed is None:
        raise ValueError('A TSC work plan requires a fixed seed')
    for task, job in payloads:
        if not isinstance(job, TscJob):
            raise ValueError('Only TSC v3 jobs can share this work plan')
        validate_job(job)
        if (job.folds is not first.folds or job.classes != first.classes or job.device != first.device
                or job.recipes != first.recipes or task.seed != first_task.seed):
            raise ValueError('A TSC work plan requires the same folds, seed, device, classes and base recipes')

    split_groups, work, candidates = {}, {}, []

    def request(job, part, address, fold):
        identity = _component_key(part), canonical_bytes(job.settings(part))
        key = (address, 'dag') if isinstance(part, SupervisedDag) else (address, identity)
        if key not in work:
            task = replace(first_task, candidate_id=f'component-{len(work):04d}')
            work[key] = (task, fold, {})
        task, _, members = work[key]
        if identity not in members:
            members[identity] = (len(members), _Member(part, job))
        return ComponentRef(task.candidate_id, members[identity][0])

    for task, job in payloads:
        learned = job.fusion in LEARNED_FUSIONS
        if learned not in split_groups:
            split_groups[learned] = fold_groups(job, task.seed)
        component_job = replace(job, folds=())
        groups = []
        for outer, folds in enumerate(split_groups[learned]):
            references = tuple(tuple(request(component_job, part, (outer, index - len(folds)), fold)
                                     for part in job.branches) for index, fold in enumerate(folds))
            groups.append(_ScoreGroup(folds, references))
        candidates.append(_Candidate(task, job, tuple(groups)))
    units = (_Work(task, fold, tuple(member for _, member in members.values()))
             for task, fold, members in work.values())
    return TscWorkPlan(tuple(sorted(units, key=lambda unit: (-unit.priority, unit.task.candidate_id))),
                       tuple(candidates))


@dataclass(frozen=True)
class _Outputs:
    items: tuple
    peak_reserved_mib: float | None = None
    dag_visits: int = 0


def _classical(payload, *, prefix_store=None, reuse_dag_nodes=True):
    from fedot.extensions import extension_scope
    from fedot_ind.integration.fedot.extensions import industrial_extension_scope

    task, unit = payload
    first = unit.members[0]
    codec = LabelCodec(first.job.classes)
    with industrial_extension_scope(), extension_scope(_manifest()):
        if isinstance(first.part, Branch):
            prefix = None if prefix_store is None else quantile_prefix(first.part, first.job)
            if prefix is not None:
                if prefix not in prefix_store:
                    prefix_store[prefix] = fit_prefix(first, unit.fold, codec, task.seed)
                return _Outputs((fit_prefix_head(first, unit.fold, codec, task.seed, prefix_store[prefix]),))
            return _Outputs((linear_output(first.part, first.job, unit.fold, codec, task.seed),))
        try:
            override = {} if reuse_dag_nodes else {'reuse': False}
            predictions, visits = evaluate_shared_dags(
                tuple(member.part for member in unit.members), unit.fold, first.job.classes, task.seed,
                settings=tuple(member.job.settings(member.part) for member in unit.members), **override,
            )
            return _Outputs(tuple(_dag_prediction(prediction, unit.fold, codec) for prediction in predictions),
                            dag_visits=len(visits))
        except Exception:
            if len(unit.members) == 1:
                raise
            # Retry isolated roots only after a failed shared run. One bad root need not block the rest.
            results = tuple(_invoke(task, member, lambda item: classical_dag_output(
                item.part, item.job, unit.fold, codec, task.seed)) for member in unit.members)
            return _Outputs(tuple(row.value if row.status is ExecutionStatus.SUCCEEDED else row for row in results))


def _classical_batch(payload, *, reuse_dag_nodes=True):
    _, batch = payload
    options = {} if reuse_dag_nodes else {'reuse_dag_nodes': False}
    if batch.shared_prefix:
        options['prefix_store'] = {}
    evaluate = partial(_classical, **options) if options else _classical
    return tuple(_invoke(unit.task, (unit.task, unit), evaluate) for unit in batch.units)


def _expand_receipt(item, receipt):
    if not isinstance(item, CpuBatch):
        return (receipt,)
    keys = tuple(unit.task.candidate_id for unit in item.units)
    if receipt.status is not ExecutionStatus.SUCCEEDED:
        return tuple(replace(receipt, candidate_id=key) for key in keys)
    if tuple(result.candidate_id for result in receipt.value) != keys:
        raise ValueError('Returned CPU batch does not match the admitted logical tasks')
    return receipt.value


def _prepare(payload):
    task, unit = payload
    member, = unit.members
    head = _prepare_head(member.part, unit.fold, LabelCodec(member.job.classes), member.job, task.seed)
    return PreparedCandidate(False, (((head,),),), member.job.device)


def _neural(prepared, *, reserve, deterministic_cuda):
    receipt = fit_heads(prepared, reservation_mib=reserve, deterministic_cuda=deterministic_cuda)
    return _Outputs(receipt.folds[0][0], receipt.peak_reserved_mib)


def _references(candidate):
    return tuple(dict.fromkeys(ref for group in candidate.groups for row in group.references for ref in row))


def _dependencies(candidate):
    return tuple(dict.fromkeys(ref.work_id for ref in _references(candidate)))


def _assemble(candidate, results, elapsed):
    required = _dependencies(candidate)
    for item in required:
        result = results[item]
        if result.status is not ExecutionStatus.SUCCEEDED:
            return replace(result, candidate_id=candidate.task.candidate_id, duration_seconds=elapsed)
    codec = LabelCodec(candidate.job.classes)
    scores = []
    for group in candidate.groups:
        predictions = tuple(tuple(results[ref.work_id].value.items[ref.index] for ref in row)
                            for row in group.references)
        failure = next((item for row in predictions for item in row if isinstance(item, ExecutionResult)), None)
        if failure is not None:
            return replace(failure, candidate_id=candidate.task.candidate_id, duration_seconds=elapsed)
        scores.append(score_group(candidate.job, codec, group.folds, predictions))
    peaks = (results[item].value.peak_reserved_mib for item in required)
    value = _evaluation_value(scores, regression=False)
    value['peak_reserved_mib'] = max((peak for peak in peaks if peak is not None), default=None)
    return ExecutionResult(candidate.task.candidate_id, ExecutionStatus.SUCCEEDED, elapsed, value)


def _timeout(task, started):
    return ExecutionResult(task.candidate_id, ExecutionStatus.TIMED_OUT, monotonic() - started,
                           error=ExecutionError('PacketDeadline', 'Shared TSC packet deadline elapsed'))


def _finish(candidate, available, started, deadline):
    now = monotonic()
    if deadline is not None and now >= deadline:
        return _timeout(candidate.task, started)
    try:
        result = _assemble(candidate, available, now - started)
    except Exception as error:
        return ExecutionResult(candidate.task.candidate_id, ExecutionStatus.FAILED, monotonic() - started,
                               error=ExecutionError(type(error).__name__, str(error)))
    if deadline is not None and monotonic() >= deadline:
        return _timeout(candidate.task, started)
    return replace(result, duration_seconds=monotonic() - started)


def _success_observer(candidates, publish, started, deadline):
    finished, available, references = {}, {}, {}
    by_work = defaultdict(list)
    for candidate in candidates:
        key = candidate.task.candidate_id
        references[key] = _references(candidate)
        for item in _dependencies(candidate):
            by_work[item].append(candidate)

    def pending(ref):
        row = available.get(ref.work_id)
        return row is None or (row.status is ExecutionStatus.SUCCEEDED and row.value.items[ref.index] is None)

    def receive(row):
        available[row.candidate_id] = row
        for candidate in by_work[row.candidate_id]:
            key = candidate.task.candidate_id
            if any(map(pending, references[key])):
                continue
            if key in finished and row.status is ExecutionStatus.SUCCEEDED:
                continue
            result = _finish(candidate, available, started, deadline)
            if publish is not None and result.status is ExecutionStatus.SUCCEEDED:
                publish(result)
            finished[key] = result

    return receive, finished


@dataclass(frozen=True)
class _CachedUnit:
    keys: tuple[str, ...]
    cached: tuple

    def restore(self, fresh, cache=None):
        iterator = iter(fresh)
        outputs = []
        for key, prediction in zip(self.keys, self.cached, strict=True):
            if prediction is None:
                item = next(iterator)
                if cache is not None and not isinstance(item, ExecutionResult):
                    cache.put(key, item[0])
            else:
                item = (prediction, None, False)
            outputs.append(item)
        if next(iterator, None) is not None:
            raise ValueError('Too many results for the requested classical components')
        return _Outputs(tuple(outputs))

    def complete(self, row):
        if row.status is ExecutionStatus.SUCCEEDED:
            return replace(row, value=self.restore(row.value.items))
        if any(value is not None for value in self.cached):
            missing = (row for value in self.cached if value is None)
            return ExecutionResult(row.candidate_id, ExecutionStatus.SUCCEEDED, row.duration_seconds,
                                   self.restore(missing))
        return row

    def ready(self, key):
        if not any(value is not None for value in self.cached):
            return None
        values = tuple(None if value is None else (value, None, False) for value in self.cached)
        return ExecutionResult(key, ExecutionStatus.SUCCEEDED, 0., _Outputs(values))

    def remember(self, row, cache):
        if row.status is ExecutionStatus.SUCCEEDED:
            for key, previous, item in zip(self.keys, self.cached, row.value.items, strict=True):
                if previous is None and not isinstance(item, ExecutionResult):
                    cache.put(key, item[0])


def _partition_reuse(units, cache):
    pending, cache_map, hits, folds = [], {}, {}, {}
    requested = reused = 0
    for unit in units:
        if unit.neural or cache is None:
            pending.append(unit)
            continue
        fold_id = id(unit.fold)
        if fold_id not in folds:
            folds[fold_id] = fold_key(unit.fold)
        keys = tuple(work_key(folds[fold_id], unit.task.seed, member) for member in unit.members)
        values = tuple(map(cache.get, keys))
        missing = tuple(member for member, value in zip(unit.members, values, strict=True) if value is None)
        requested += len(values)
        reused += len(values) - len(missing)
        receipt = _CachedUnit(keys, values)
        if missing:
            cache_map[unit.task.candidate_id] = receipt
            pending.append(replace(unit, members=missing))
        else:
            hits[unit.task.candidate_id] = ExecutionResult(
                unit.task.candidate_id, ExecutionStatus.SUCCEEDED, 0., receipt.restore((), cache))
    return tuple(pending), cache_map, hits, ReuseCounts(requested, reused, requested - reused)


def execute_tsc_work(plan, work, *, session, accelerator, on_stage=None, on_attempt=None, on_success=None,
                     mode=None, experimental_cuda_split=False, cache=None, timings=None, on_reuse=None,
                     optimize_cpu=False, on_dispatch=None, packing=None, prioritize_measured=True,
                     reuse_dag_nodes=True, on_dag_visits=None, cancellation=None):
    """Run one generation packet without sharing predictions across distinct TRAIN splits."""
    if tuple(item.task for item in work.candidates) != plan.tasks:
        raise ValueError('Dask tasks do not match the fixed TSC candidates')
    if plan.candidate_timeout_seconds is not None and (
            plan.total_timeout_seconds is None or plan.total_timeout_seconds > plan.candidate_timeout_seconds):
        raise ValueError('Shared work requires a packet deadline no longer than the candidate deadline')
    deterministic = mode is TscDaskMode.SHARED_CUDA_DETERMINISTIC
    if mode is not None and (not deterministic or experimental_cuda_split):
        raise ValueError('Invalid policy for shared TSC work')
    if deterministic:
        validate_shared_cuda(workers=plan.max_workers, accelerator=accelerator)
        if any(candidate.job.device == 'cpu' for candidate in work.candidates):
            raise ValueError('Shared deterministic CUDA requires a CUDA device')
    if any(unit.neural for unit in work.work) and not deterministic and experimental_cuda_split is not True:
        raise ValueError('CUDA fold splitting requires an explicit shared CUDA mode')
    if on_reuse is not None and not callable(on_reuse):
        raise TypeError('Reuse observer must be callable')
    if on_dispatch is not None and not callable(on_dispatch):
        raise TypeError('Dispatch observer must be callable')
    if type(prioritize_measured) is not bool or (optimize_cpu and packing is not None):
        raise ValueError('Specify either legacy CPU optimization or an explicit packing policy')
    if type(reuse_dag_nodes) is not bool or (on_dag_visits is not None and not callable(on_dag_visits)):
        raise ValueError('DAG reuse and its visit observer must be explicit')
    if packing is None:
        packing = CpuPackingPolicy.combined if optimize_cpu else CpuPackingPolicy.disabled
    packing = CpuPackingPolicy(packing)
    started = monotonic()
    deadline = None if plan.total_timeout_seconds is None else started + plan.total_timeout_seconds
    units, cached, results, reuse = _partition_reuse(work.work, cache)
    if on_reuse is not None:
        on_reuse(reuse)
    if timings is not None and prioritize_measured:
        units = timings.order(units)
    scheduled = pack_cpu_work(units, timings, workers=plan.max_workers, policy=packing)
    if on_dispatch is not None:
        on_dispatch(dispatch_counts(units, scheduled))
    payloads = tuple((item.task, item) for item in scheduled)
    reserve = accelerator.stage_mib
    fit = partial(_neural, reserve=reserve, deterministic_cuda=deterministic)
    classical = _classical if reuse_dag_nodes else partial(_classical, reuse_dag_nodes=False)
    batched = _classical_batch if reuse_dag_nodes else partial(_classical_batch, reuse_dag_nodes=False)

    def stages_for(item):
        if item.neural:
            cleanup = partial(_release_cuda_cache, item.members[0].job.device)
            return EvaluationStage('prepare', _prepare), EvaluationStage('neural', fit, reserve, cleanup)
        return (EvaluationStage('classical', batched if isinstance(item, CpuBatch) else classical),)

    chains = tuple(map(stages_for, scheduled))
    receive, published = _success_observer(work.candidates, on_success, started, deadline)
    for row in results.values():
        receive(row)
    for key, entry in cached.items():
        row = entry.ready(key)
        if row is not None:
            receive(row)

    def complete(row):
        entry = cached.get(row.candidate_id)
        if entry is not None:
            row = entry.complete(row)
        results[row.candidate_id] = row
        receive(row)

    durations = defaultdict(float)
    observed = set()
    by_id = {item.task.candidate_id: item for item in scheduled}

    def received(row):
        item = by_id[row.candidate_id]
        for result in _expand_receipt(item, row):
            if (on_dag_visits is not None and result.status is ExecutionStatus.SUCCEEDED
                    and result.value.dag_visits):
                on_dag_visits(result.value.dag_visits)
            complete(result)
        observed.add(row.candidate_id)

    def observe(event):
        if timings is not None and event.status is ExecutionStatus.SUCCEEDED:
            durations[event.candidate_id] += event.execution_seconds
        if on_stage is not None:
            on_stage(event)

    remaining = None if deadline is None else deadline - monotonic()
    if scheduled and remaining is not None and remaining <= 0:
        for item in scheduled:
            received(_timeout(item.task, started))
    elif scheduled:
        derived = replace(plan, tasks=tuple(task for task, _ in payloads), total_timeout_seconds=remaining)
        rows = execute_dask_plan(derived, payloads, classical, session=session, on_stage=observe,
                                 on_attempt=on_attempt, on_success=received, cancellation=cancellation,
                                 stages=DaskStages(chains, accelerator.budget, worker_payload=_worker_payload))
        for row in rows:
            item = by_id[row.candidate_id]
            if row.candidate_id not in observed or row.status is not ExecutionStatus.SUCCEEDED:
                received(row)
            if timings is not None and row.status is ExecutionStatus.SUCCEEDED:
                if not isinstance(item, CpuBatch):
                    timings.observe(item, durations[row.candidate_id])
                elif not item.shared_prefix:
                    for unit, result in zip(item.units, row.value, strict=True):
                        if result.status is ExecutionStatus.SUCCEEDED:
                            timings.observe(unit, result.duration_seconds)
    outcomes = tuple(published[candidate.task.candidate_id] if candidate.task.candidate_id in published
                     else _finish(candidate, results, started, deadline) for candidate in work.candidates)
    if deadline is None or monotonic() < deadline:
        for key, entry in cached.items():
            entry.remember(results[key], cache)
    return outcomes
