"""Explicit owned Dask execution; no global/default client and no delayed graph.

One candidate stage is pinned to one single-thread worker. A deadline kills
that owned worker, not just its Future. Scheduler loss retries are disabled; only
this coordinator may request a bounded infrastructure retry.
"""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from uuid import uuid4

import cloudpickle
import psutil

from fedot_ind.core.optimizer.evaluation.contracts import ExecutionError, ExecutionResult, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_config import DaskEvaluationPlan, DaskExecutionConfig
from fedot_ind.core.optimizer.evaluation.dask_stages import (
    DaskStages, EvaluationStage, LocalStageInput, PendingStage, StageAttempt, StageCleanupError, next_ready,
)
from fedot_ind.core.optimizer.evaluation.dask_transitions import FlightAction, flight_action
from fedot_ind.core.optimizer.evaluation.executors import CancellationToken, _stop_reason


@dataclass(frozen=True)
class DaskAttempt:
    candidate_id: str
    number: int
    worker: str
    status: ExecutionStatus
    error: ExecutionError | None = None


@dataclass(frozen=True)
class _Flight:
    work: PendingStage
    future: object
    worker: str
    started: float
    submitted: float
    result_path: Path

    @property
    def task(self):
        return self.work.task


@dataclass(frozen=True)
class _Finalization:
    flight: _Flight
    receipt: ExecutionResult


@dataclass(frozen=True)
class DaskShutdownReport:
    client_closed: bool
    cluster_closed: bool
    inventory_complete: bool
    workers: tuple[tuple[int, float], ...]
    unconfirmed_workers: tuple[tuple[int, float], ...]

    @property
    def confirmed(self):
        return self.client_closed and self.cluster_closed and self.inventory_complete and not self.unconfirmed_workers


@dataclass(frozen=True)
class DaskWorkerInterruption:
    address: str
    old_worker: tuple[int, float]
    replacement_acknowledged: bool


class DaskCleanupError(RuntimeError):
    """Resource ownership cannot be confirmed; the caller must stop the job."""

    def __init__(self, message, *, shutdown=None):
        super().__init__(message)
        self.shutdown = shutdown


@contextmanager
def _result_directory():
    directory = TemporaryDirectory(prefix="industrial-dask-")
    try:
        yield Path(directory.name)
    finally:
        try:
            directory.cleanup()
        except Exception as error:
            # Never mask an inner fatal resource error as a recoverable batch
            # failure when outer temporary-file cleanup also fails.
            raise DaskCleanupError("Could not confirm Dask result directory cleanup") from error


def retry_worker_failure(result, attempt, limit):
    """Only explicit infrastructure loss is retryable, never a model exception."""
    return (result.status is ExecutionStatus.WORKER_FAILED and attempt < limit
            and result.error.error_type in {"KilledWorker", "CommClosedError", "WorkerLost"})


def _failed(task, status, started, error_type, message):
    return ExecutionResult(task.candidate_id, status, max(0., monotonic() - started),
                           error=ExecutionError(error_type, message))


def _catalog_snapshot():
    from fedot_ind.integration.fedot.extensions.catalog import load_industrial_extension_catalog

    catalog = load_industrial_extension_catalog()
    payload = catalog.to_dict()
    payload.pop("digest")
    return catalog.digest, json.dumps(payload, sort_keys=True, allow_nan=False)


class DaskEvaluationSession:
    """Own only the private LocalCluster and Client created by this instance."""

    def __init__(self, max_workers, config, *, startup_timeout=None, cancellation=None):
        self.max_workers, self.config = max_workers, config
        self.startup_timeout = config.startup_timeout_seconds if startup_timeout is None else startup_timeout
        self.client = self.cluster = None
        self.startup_seconds = None
        self.cleanup_seconds = 0.
        self.worker_pids = set()
        self.worker_processes = {}
        self._worker_identities = set()
        self.shutdown_report = None
        self.interruptions = []
        self.digest = None
        self._verified = set()
        self.worker_addresses = set()
        self.cancellation = CancellationToken() if cancellation is None else cancellation

    def __enter__(self):
        startup_started = monotonic()
        from distributed import Client, LocalCluster
        from distributed.system import MEMORY_LIMIT
        from .dask_bootstrap import IndustrialWorkerBootstrap

        try:
            from distributed.exceptions import WorkerStartTimeoutError
        except ImportError:
            WorkerStartTimeoutError = TimeoutError

        try:
            self.digest, catalog_json = _catalog_snapshot()
            memory_limit = (max(1, MEMORY_LIMIT // self.max_workers) if self.config.memory_limit == "auto"
                            else self.config.memory_limit)
            started = monotonic()
            # Start empty so a bounded wait owns every partially started resource.
            self.cluster = LocalCluster(
                n_workers=0, threads_per_worker=1, processes=True,
                host="127.0.0.1",
                dashboard_address=None, worker_dashboard_address=None,
                silence_logs=logging.ERROR,
                scheduler_kwargs={"allowed_failures": 0, "dashboard_address": "127.0.0.1:0"},
                death_timeout=self.startup_timeout, memory_limit=memory_limit)
            self.client = Client(self.cluster, set_as_default=False, timeout=self.startup_timeout)
            self.client.register_plugin(IndustrialWorkerBootstrap(catalog_json))
            self.cluster.scale(self.max_workers)
            while True:
                if self.cancellation.cancelled:
                    raise InterruptedError("Dask startup cancelled")
                remaining = self.startup_timeout - (monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("Dask worker startup deadline reached")
                try:
                    self.client.wait_for_workers(self.max_workers, timeout=min(.2, remaining))
                except (TimeoutError, WorkerStartTimeoutError):
                    continue
                workers = self.available_workers(())
                remaining = self.startup_timeout - (monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("Dask worker startup deadline reached")
                if len(workers) >= self.max_workers:
                    break
                sleep(min(self.config.poll_interval_seconds, remaining))
            self.startup_seconds = monotonic() - startup_started
            return self
        except BaseException:
            self.startup_seconds = monotonic() - startup_started
            self.close()
            raise

    def available_workers(self, busy):
        from .dask_bootstrap import worker_resources

        info = self.client.scheduler_info()["workers"]
        self.worker_addresses = set(info)
        unchecked = sorted(set(info) - self._verified)
        if unchecked:
            resources = self.client.run(worker_resources, workers=unchecked, on_error="return")
            for address, resource in resources.items():
                if isinstance(resource, Exception):
                    # A newly discovered worker may disappear before its probe.
                    continue
                if resource.get("bootstrap_error") is not None:
                    raise ValueError(f'Worker bootstrap failed: {resource["bootstrap_error"]}')
                # The scheduler can list a worker before its bootstrap has finished.
                if resource["digest"] is None:
                    continue
                if (resource["digest"] != self.digest or resource["threads"] != 1
                        or resource["memory_limit"] <= 0 or not info[address].get("nanny")):
                    raise ValueError("Worker resources or manifest are not suitable for Industrial evaluation")
                identity = resource['pid'], resource['create_time']
                self.worker_pids.add(identity[0])
                self._worker_identities.add(identity)
                if not _worker_process_alive(identity):
                    continue
                self.worker_processes[address] = identity
                self._verified.add(address)
        return sorted((set(info) & self._verified) - set(busy))

    def interrupt_worker(self, address, future):
        identity = self.worker_processes.get(address)
        if identity is None:
            raise RuntimeError('Cannot interrupt an unverified worker process')
        self.client.cancel(future, force=True)
        try:
            reply = self.client.restart_workers(
                [address], timeout=self.config.restart_timeout_seconds, raise_for_error=False)
        except Exception as error:
            if _worker_process_alive(identity):
                raise RuntimeError('Cannot confirm interruption of an owned Dask worker') from error
            reply = {address: type(error).__name__}
        finally:
            self._verified.discard(address)
        if _worker_process_alive(identity):
            raise RuntimeError('Owned Dask worker process is still alive after interruption')
        replacement_acknowledged = reply.get(address) == 'OK'
        self.interruptions.append(DaskWorkerInterruption(address, identity, replacement_acknowledged))
        if not replacement_acknowledged:
            logging.getLogger(__name__).warning(
                'Old worker %s terminated; replacement readiness was not confirmed: %s', address, reply)

    def _snapshot_workers(self):
        self._worker_identities.update(self.worker_processes.values())
        if self.cluster is None:
            return
        # Include replacements not yet registered with the scheduler.
        for nanny in self.cluster.workers.copy().values():
            pid = nanny.pid
            if pid is not None and nanny.is_alive():
                try:
                    self._worker_identities.add((pid, psutil.Process(pid).create_time()))
                except psutil.NoSuchProcess:
                    pass

    def close(self):
        # Attempt both even if one cleanup fails. Never close an ambient client.
        started = monotonic()
        errors = []
        inventory_complete = self.shutdown_report is None or self.shutdown_report.inventory_complete
        try:
            self._snapshot_workers()
        except Exception as error:
            errors.append(error)
            inventory_complete = False
        for name in ("client", "cluster"):
            resource = getattr(self, name)
            if resource is not None:
                try:
                    resource.close(timeout=self.config.restart_timeout_seconds)
                    if getattr(resource.status, 'name', resource.status) != 'closed':
                        raise RuntimeError(f'Owned Dask {name} did not reach closed status')
                except Exception as error:
                    errors.append(error)
                else:
                    setattr(self, name, None)
        unconfirmed = []
        for identity in sorted(self._worker_identities):
            try:
                if _worker_process_alive(identity):
                    unconfirmed.append(identity)
            except psutil.Error as error:
                errors.append(error)
                unconfirmed.append(identity)
        self.shutdown_report = DaskShutdownReport(
            self.client is None, self.cluster is None, inventory_complete,
            tuple(sorted(self._worker_identities)), tuple(unconfirmed))
        self.cleanup_seconds += monotonic() - started
        if not self.shutdown_report.confirmed:
            raise DaskCleanupError('Could not confirm Dask resource cleanup', shutdown=self.shutdown_report) from (
                errors[0] if errors else None)

    def __exit__(self, exc_type, error, traceback):
        self.close()
        if isinstance(error, DaskCleanupError) and error.shutdown is None:
            error.shutdown = self.shutdown_report


def _receive(flight):
    try:
        status = flight.future.status
        if flight.result_path.exists():
            result = cloudpickle.loads(flight.result_path.read_bytes())
            if not isinstance(result, ExecutionResult) or result.candidate_id != flight.task.candidate_id:
                raise ValueError("Dask worker returned a mismatched execution result")
            if (not flight.work.final and result.status is ExecutionStatus.SUCCEEDED
                    and (not isinstance(result.value, LocalStageInput)
                         or result.value != LocalStageInput(int(flight.result_path.stem)))):
                raise ValueError("Dask worker returned a mismatched local stage reference")
            return replace(result, duration_seconds=monotonic() - flight.started)
        if status == "finished":
            return _failed(flight.task, ExecutionStatus.WORKER_FAILED, flight.started,
                           "MissingDurableResult", "Dask receipt has no persisted execution result")
        if status in ("error", "cancelled"):
            # Never gather a potentially lost computed value. Even exception
            # retrieval must yield periodically to cancellation and deadlines.
            error = flight.future.exception(timeout=.1)
            return _failed(flight.task, ExecutionStatus.WORKER_FAILED, flight.started,
                           type(error).__name__, str(error))
        return None
    except TimeoutError:
        return None
    except Exception as error:
        return _failed(flight.task, ExecutionStatus.WORKER_FAILED, flight.started, type(error).__name__, str(error))


def _discard_stage_input(payload, directory):
    if isinstance(payload, LocalStageInput):
        try:
            payload.path(directory).unlink(missing_ok=True)
        except OSError as error:
            raise DaskCleanupError('Cannot remove a local Dask stage input') from error


def _discard_stage_files(flight, *, keep_input, keep_output):
    directory = flight.result_path.parent
    if not keep_input:
        _discard_stage_input(flight.work.payload, directory)
    if not flight.work.final and not keep_output:
        output = LocalStageInput(int(flight.result_path.stem))
        _discard_stage_input(output, directory)
        try:
            output.path(directory).with_suffix('.stage.partial').unlink(missing_ok=True)
        except OSError as error:
            raise DaskCleanupError('Cannot remove a partial Dask stage input') from error


class _WorkerInterruptions:
    """Bounded owned restart threads; polling other candidates must not wait for a nanny."""

    def __init__(self, session, workers):
        self.session = session
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='industrial-dask-restart')
        self.pending = {}
        self.reservations = {}
        self.after = {}

    def __enter__(self):
        return self

    def submit(self, flight, *, discard=None):
        if flight.worker in self.pending:
            raise DaskCleanupError('An owned worker is already being interrupted')

        def interrupt():
            self.session.interrupt_worker(flight.worker, flight.future)
            if discard is not None:
                discard()

        self.pending[flight.worker] = self.pool.submit(interrupt)
        work = getattr(flight, 'work', None)
        self.reservations[flight.worker] = work.stage.accelerator_mib if work is not None else 0

    def after_worker_stops(self, worker, callback):
        if worker in self.pending:
            self.after.setdefault(worker, []).append(callback)
        else:
            callback()

    def poll(self):
        for address, future in tuple(self.pending.items()):
            if future.done():
                try:
                    future.result()
                    for callback in self.after.pop(address, ()):
                        callback()
                except Exception as error:
                    raise DaskCleanupError('Cannot confirm asynchronous Dask interruption') from error
                del self.pending[address]
                del self.reservations[address]

    def __exit__(self, *args):
        self.pool.shutdown(wait=True)
        self.poll()


def _log_discarded_finalization(uid, future):
    if not future.cancelled() and (error := future.exception()) is not None:
        logging.getLogger(__name__).error('Discarded finalizer for candidate %s failed', uid, exc_info=error)


class _CoordinatorFinalizer:
    """Own one invocation at a time; the coordinator holds the admission queue."""

    def __init__(self, finalize):
        self.finalize = finalize
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='industrial-dask-finalize')
        self.running: tuple[str, Future] | None = None

    def __enter__(self):
        return self

    def start(self, uid, source, value, stop):
        def assemble():
            if not stop():
                return self.finalize(source, value)

        self.running = uid, self.pool.submit(assemble)

    def take_ready(self):
        if self.running is not None and self.running[1].done():
            ready, self.running = self.running, None
            return ready
        return None

    def cancel_if_not_started(self):
        if self.running is not None:
            self.running[1].cancel()

    def __exit__(self, *args):
        self.pool.shutdown(wait=True, cancel_futures=True)
        ready = self.take_ready()
        if ready is not None:
            _log_discarded_finalization(*ready)


def _run(session, plan, payloads, evaluate, token, deadline, config, on_attempt, directory, *,
         interrupt_active=False, stages=None, on_stage=None, finalizer=None, on_success=None):
    with _WorkerInterruptions(session, plan.max_workers) as interruptions:
        return _run_loop(session, plan, payloads, evaluate, token, deadline, config, on_attempt, directory,
                         interruptions, interrupt_active=interrupt_active, stages=stages, on_stage=on_stage,
                         finalizer=finalizer, on_success=on_success)


def _run_loop(session, plan, payloads, evaluate, token, deadline, config, on_attempt, directory,
              interruptions, *, interrupt_active, stages, on_stage, finalizer, on_success):
    from fedot_ind.core.optimizer.evaluation.dask_bootstrap import evaluate_on_worker

    chains = stages.chains if stages is not None else ((EvaluationStage('evaluate', evaluate),),) * len(plan.tasks)
    budget = stages.accelerator if stages is not None else None
    gpu_tasks = {task.candidate_id for task, chain in zip(plan.tasks, chains, strict=True)
                 if any(stage.accelerator_mib for stage in chain)}
    project = stages.worker_payload if stages is not None else None
    worker_payloads = payloads if project is None else map(project, payloads)
    queued_at = monotonic()
    pending = deque(PendingStage(task, payload, chain, queued_at)
                    for task, payload, chain in zip(plan.tasks, worker_payloads, chains))
    sources = {task.candidate_id: payload for task, payload in zip(plan.tasks, payloads, strict=True)}
    active, finalizing, results, first_started = {}, {}, {}, {}
    # Keep wall timestamps for receipts. Only the candidate clock can pause between stages.
    budget_started = {}
    last_worker = {}
    run_id = uuid4().hex
    ordinal = 0
    no_workers_since = None

    def record_stage(flight, status):
        if on_stage is not None:
            work = flight.work
            on_stage(StageAttempt(work.task.candidate_id, work.stage.name, work.attempt + 1,
                                  flight.worker, status, flight.submitted - work.ready,
                                  monotonic() - flight.submitted, work.stage.accelerator_mib))

    def pause_for_gpu(work):
        return plan.exclude_accelerator_queue and work.stage.accelerator_mib > 0

    def candidate_expired(uid, now):
        return (plan.candidate_timeout_seconds is not None
                and now - budget_started[uid] >= plan.candidate_timeout_seconds)

    def stop_pending(work, reason):
        uid = work.task.candidate_id
        started = first_started.get(uid, monotonic())
        results[uid] = _failed(work.task, reason[0], started, *reason[1:])
        worker = last_worker.get(uid)
        if isinstance(work.payload, LocalStageInput):
            interruptions.after_worker_stops(worker, partial(_discard_stage_input, work.payload, directory))
        if on_attempt is not None and worker is not None:
            on_attempt(DaskAttempt(uid, work.attempt + 1, worker, reason[0], results[uid].error))

    def finalization_stop(uid):
        reason = _stop_reason(token, deadline)
        if reason is None and candidate_expired(uid, monotonic()):
            return (ExecutionStatus.TIMED_OUT, 'EvaluationTimeout', 'Dask candidate deadline reached in finalization')
        return reason

    def complete_attempt(flight, result, *, retry=False):
        work = flight.work
        uid = work.task.candidate_id
        if on_attempt is not None:
            on_attempt(DaskAttempt(uid, work.attempt + 1, flight.worker, result.status, result.error))
        if retry:
            pending.appendleft(work.retry(monotonic()))
            return
        if result.status is ExecutionStatus.SUCCEEDED:
            reason = finalization_stop(uid)
            if reason is not None:
                result = _failed(flight.task, reason[0], flight.started, *reason[1:])
            elif on_success is not None:
                on_success(result)
        results[uid] = result

    def record_finalization(uid, result):
        item = finalizing.pop(uid)
        complete_attempt(item.flight, result)

    def poll_finalizer():
        ready = finalizer.take_ready()
        if ready is not None:
            uid, future = ready
            item = finalizing.get(uid)
            if item is None:
                _log_discarded_finalization(uid, future)
            else:
                flight = item.flight
                reason = finalization_stop(uid)
                if reason is None:
                    try:
                        value = future.result()
                        result = replace(item.receipt, value=value, duration_seconds=monotonic() - flight.started)
                    except Exception as error:
                        result = _failed(flight.task, ExecutionStatus.FAILED, flight.started,
                                         type(error).__name__, str(error))
                    reason = finalization_stop(uid)
                if reason is not None:
                    _log_discarded_finalization(uid, future)
                    result = _failed(flight.task, reason[0], flight.started, *reason[1:])
                record_finalization(uid, result)
        for uid, item in tuple(finalizing.items()):
            flight = item.flight
            reason = finalization_stop(uid)
            if reason is not None:
                record_finalization(uid, _failed(flight.task, reason[0], flight.started, *reason[1:]))
        if finalizing and finalizer.running is None:
            uid, item = next(iter(finalizing.items()))
            finalizer.start(uid, sources[uid], item.receipt.value, partial(finalization_stop, uid))

    try:
        while pending or active or finalizing:
            interruptions.poll()
            if finalizer is not None:
                poll_finalizer()
            reason = _stop_reason(token, deadline)
            if reason:
                for work in pending:
                    stop_pending(work, reason)
                for uid, flight in active.items():
                    results[uid] = _failed(flight.task, reason[0], flight.started, *reason[1:])
                    record_stage(flight, reason[0])
                    if on_attempt is not None:
                        on_attempt(DaskAttempt(uid, flight.work.attempt + 1,
                                   flight.worker, reason[0], results[uid].error))
                for uid, item in tuple(finalizing.items()):
                    flight = item.flight
                    record_finalization(uid, _failed(flight.task, reason[0], flight.started, *reason[1:]))
                break
            if stages is not None and plan.candidate_timeout_seconds is not None:
                for _ in range(len(pending)):
                    work = pending.popleft()
                    uid = work.task.candidate_id
                    now = work.ready if pause_for_gpu(work) else monotonic()
                    if uid in first_started and candidate_expired(uid, now):
                        stop_pending(work, (ExecutionStatus.TIMED_OUT, 'EvaluationTimeout',
                                            'Dask candidate deadline reached before the next stage'))
                    else:
                        pending.append(work)
            if not pending and not active:
                if finalizing:
                    sleep(config.poll_interval_seconds)
                continue
            busy = [flight.worker for flight in active.values()] + list(interruptions.pending)
            session.available_workers(busy)
            for uid, flight in tuple(active.items()):
                cleanup_failed = False
                now = monotonic()
                expired = candidate_expired(uid, now)
                action = flight_action(
                    now=now, started=budget_started[uid], timeout=plan.candidate_timeout_seconds,
                    result_ready=not expired and (flight.result_path.exists() or flight.future.done()),
                    worker_available=flight.worker in session.worker_addresses)
                if action is FlightAction.TIMEOUT:
                    result = _failed(flight.task, ExecutionStatus.TIMED_OUT, flight.started,
                                     "EvaluationTimeout", "Dask candidate deadline reached")
                elif action is FlightAction.RECEIVE:
                    result = _receive(flight)
                    if result is None:
                        if flight.worker in session.worker_addresses:
                            continue
                        session.client.cancel(flight.future, force=True)
                        result = _failed(flight.task, ExecutionStatus.WORKER_FAILED, flight.started,
                                         "WorkerLost", "Computed Dask receipt was lost before delivery")
                    stage_status = result.status
                    cleanup_failed = (result.error is not None
                                      and result.error.error_type == StageCleanupError.__name__)
                    reason = _stop_reason(token, deadline)
                    if reason:
                        result = _failed(flight.task, reason[0], flight.started, *reason[1:])
                    elif candidate_expired(uid, monotonic()):
                        result = _failed(flight.task, ExecutionStatus.TIMED_OUT, flight.started,
                                         "EvaluationTimeout", "Result arrived after the Dask candidate deadline")
                elif action is FlightAction.WORKER_LOST:
                    # A pinned task lost before execution may remain pending in
                    # Dask rather than failing as KilledWorker. Bound it here too.
                    session.client.cancel(flight.future, force=True)
                    result = _failed(flight.task, ExecutionStatus.WORKER_FAILED, flight.started,
                                     "WorkerLost", "Assigned Dask worker disappeared")
                else:
                    continue
                work = flight.work
                interrupt = action is FlightAction.TIMEOUT or (work.stage.accelerator_mib and cleanup_failed)
                if (not interrupt and result.status is ExecutionStatus.WORKER_FAILED
                        and flight.worker not in session.worker_addresses
                        and (work.stage.accelerator_mib or isinstance(work.payload, LocalStageInput) or not work.final)):
                    identity = session.worker_processes.get(flight.worker)
                    interrupt = identity is not None and _worker_process_alive(identity)
                advance = result.status is ExecutionStatus.SUCCEEDED and not work.final
                retry = retry_worker_failure(result, work.attempt, config.retries)
                record_stage(flight, stage_status if action is FlightAction.RECEIVE else result.status)
                discard = partial(_discard_stage_files, flight, keep_input=retry, keep_output=advance)
                if interrupt:
                    interruptions.submit(flight, discard=discard)
                del active[uid]
                try:
                    flight.future.release()
                except Exception as error:
                    raise DaskCleanupError('Cannot release a completed Dask evaluation') from error
                if not interrupt:
                    discard()
                if advance:
                    pending.append(work.advance(result.value, monotonic()))
                elif result.status is ExecutionStatus.SUCCEEDED and finalizer is not None:
                    finalizing[uid] = _Finalization(flight, result)
                else:
                    complete_attempt(flight, result, retry=retry)
            busy = [flight.worker for flight in active.values()] + list(interruptions.pending)
            workers = session.available_workers(busy)
            if pending and not workers and not active:
                no_workers_since = monotonic() if no_workers_since is None else no_workers_since
                if monotonic() - no_workers_since >= config.startup_timeout_seconds:
                    raise TimeoutError("No verified Dask worker became available")
            else:
                no_workers_since = None
            while pending and workers and len(active) < plan.max_workers and not _stop_reason(token, deadline):
                started_ids = first_started.keys() - results.keys()
                reservations = [flight.work.stage.accelerator_mib for flight in active.values()]
                reservations.extend(interruptions.reservations.values())
                index = next_ready(pending, reservations, budget, started_ids,
                                   2 * plan.max_workers, gpu_tasks=gpu_tasks)
                if index is None:
                    break
                work = pending[index]
                del pending[index]
                task = work.task
                submitted = monotonic()
                uid = task.candidate_id
                started = first_started.setdefault(uid, submitted)
                if uid in budget_started and pause_for_gpu(work):
                    budget_started[uid] += submitted - work.ready
                else:
                    budget_started.setdefault(uid, started)
                if candidate_expired(uid, submitted):
                    stop_pending(work, (ExecutionStatus.TIMED_OUT, 'EvaluationTimeout',
                                        'Dask candidate deadline reached before the next stage'))
                    continue
                worker = workers.pop(0)
                result_path = directory / f"{ordinal}.result"
                worker_options = {} if work.final else {'defer_output': True}
                if work.stage.cleanup is not None:
                    worker_options['cleanup'] = work.stage.cleanup
                try:
                    future = session.client.submit(
                        evaluate_on_worker, task, work.payload, work.stage.evaluate, session.digest, str(result_path),
                        key=f"industrial-evaluation-{run_id}-{ordinal}", pure=False, retries=0,
                        workers=[worker], allow_other_workers=False, **worker_options)
                except Exception as error:
                    results[task.candidate_id] = _failed(
                        task, ExecutionStatus.FAILED, started, type(error).__name__, str(error))
                    _discard_stage_input(work.payload, directory)
                    if on_attempt is not None:
                        on_attempt(DaskAttempt(task.candidate_id, work.attempt + 1, worker,
                                               ExecutionStatus.FAILED, results[task.candidate_id].error))
                    workers.append(worker)
                    ordinal += 1
                    continue
                ordinal += 1
                last_worker[task.candidate_id] = worker
                active[task.candidate_id] = _Flight(work, future, worker, started, submitted, result_path)
            if pending or active or finalizing:
                sleep(config.poll_interval_seconds)
    except DaskCleanupError:
        raise
    except Exception as error:
        for task in plan.tasks:
            if task.candidate_id not in results:
                results[task.candidate_id] = _failed(
                    task, ExecutionStatus.WORKER_FAILED, first_started.get(task.candidate_id, monotonic()),
                    type(error).__name__, str(error))
    finally:
        if finalizer is not None:
            finalizer.cancel_if_not_started()
        _cleanup_flights(session, active.values(), interrupt_active=interrupt_active)
    return tuple(results[task.candidate_id] for task in plan.tasks)


def execute_dask_plan(plan, payloads, evaluate, *, config=None, cancellation=None, on_attempt=None,
                      session=None, on_session=None, stages=None, on_stage=None, on_success=None):
    """Run an explicit private cluster; return one terminal result per task.

    Infrastructure retries are bounded and opt-in. Model exceptions are never
    retried. Startup counts against the total budget; candidate budgets start at
    first submission and never reset between attempts. Optional accelerator
    queue exclusions never extend the total deadline. All payloads are trusted
    local Python objects, not untrusted network requests.

    An attempt is reported before accepting its successful result. Cancellation
    and deadlines are checked again before calling the success observer.
    Deadlines bound result acceptance, not teardown. Workers are cleaned up
    before joining any still-running coordinator finalizer.
    """
    if not isinstance(plan, DaskEvaluationPlan):
        raise TypeError("Dask execution requires DaskEvaluationPlan")
    if session is not None:
        if not isinstance(session, DaskEvaluationSession) or session.client is None:
            raise ValueError('A caller-owned session must be entered before evaluation')
        if session.max_workers < plan.max_workers:
            raise ValueError('The caller-owned session has too few workers')
    config = (session.config if session is not None else DaskExecutionConfig()) if config is None else config
    if not isinstance(config, DaskExecutionConfig):
        raise TypeError("config must be DaskExecutionConfig")
    if session is not None and config != session.config:
        raise ValueError('Session and evaluation Dask settings must match')
    if on_session is not None and not callable(on_session):
        raise TypeError('Session observer must be a context-manager factory')
    if on_success is not None and not callable(on_success):
        raise TypeError('Success observer must be callable')
    payloads = tuple(payloads)
    if len(payloads) != len(plan.tasks):
        raise ValueError("Each planned task requires exactly one payload")
    if stages is not None and (not isinstance(stages, DaskStages) or len(stages.chains) != len(plan.tasks)):
        raise ValueError('Each planned task requires exactly one stage chain')
    if not plan.tasks:
        return ()
    token = CancellationToken() if cancellation is None else cancellation
    started = monotonic()
    deadline = None if plan.total_timeout_seconds is None else started + plan.total_timeout_seconds
    reason = _stop_reason(token, deadline)
    if reason:
        return tuple(_failed(task, reason[0], started, *reason[1:]) for task in plan.tasks)
    startup = config.startup_timeout_seconds
    if deadline is not None:
        startup = min(startup, max(0.001, deadline - monotonic()))
    try:
        with _result_directory() as directory:
            scope = (DaskEvaluationSession(plan.max_workers, config, startup_timeout=startup, cancellation=token)
                     if session is None else nullcontext(session))
            finalizers = (_CoordinatorFinalizer(stages.finalize)
                          if stages is not None and stages.finalize is not None else nullcontext())
            with finalizers as finalizer, scope as active_session:
                observation = nullcontext() if on_session is None else on_session(active_session)
                with observation:
                    return _run(active_session, plan, payloads, evaluate, token, deadline, config,
                                on_attempt, directory, interrupt_active=session is not None,
                                stages=stages, on_stage=on_stage, finalizer=finalizer, on_success=on_success)
    except DaskCleanupError:
        raise
    except Exception as error:
        # Startup failure has no successful model result. Cleanup failure must not
        # turn an unconfirmed teardown into a successful execution either.
        reason = _stop_reason(token, deadline)
        if reason:
            return tuple(_failed(task, reason[0], started, *reason[1:]) for task in plan.tasks)
        return tuple(_failed(task, ExecutionStatus.WORKER_FAILED, started,
                             type(error).__name__, str(error)) for task in plan.tasks)


def _worker_process_alive(identity):
    pid, born = identity
    try:
        process = psutil.Process(pid)
        return (process.is_running() and process.create_time() == born
                and process.status() != psutil.STATUS_ZOMBIE)
    except psutil.NoSuchProcess:
        return False


def _cleanup_flights(session, flights, *, interrupt_active):
    flights = tuple(flights)
    cleanup_errors = []
    # Shutdown workers concurrently. Waiting for replacement imports must not
    # serialize cleanup of unrelated running fits at the search deadline.
    pool = ThreadPoolExecutor(max_workers=max(1, len(flights))) if interrupt_active and flights else None
    interruptions = []
    for flight in flights:
        try:
            if interrupt_active:
                interruptions.append(pool.submit(session.interrupt_worker, flight.worker, flight.future))
            else:
                session.client.cancel(flight.future, force=True)
        except Exception as error:
            cleanup_errors.append(error)
        finally:
            try:
                flight.future.release()
            except Exception as error:
                cleanup_errors.append(error)
    if pool is not None:
        pool.shutdown(wait=True)
        for future in interruptions:
            try:
                future.result()
            except Exception as error:
                cleanup_errors.append(error)
    if cleanup_errors:
        raise DaskCleanupError('Cannot confirm interruption of every active Dask evaluation') from cleanup_errors[0]
