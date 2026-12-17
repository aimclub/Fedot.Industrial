"""Opt-in, owned-session replay of sealed TSC development packets."""

from dataclasses import asdict, dataclass
from math import isfinite
from time import monotonic

from fedot_ind.core.optimizer.evaluation.contracts import ExecutionError, EvaluationTask, ExecutionResult, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_config import DaskEvaluationPlan
from fedot_ind.core.optimizer.evaluation.dask_executor import DaskEvaluationSession

from .data import canonical_bytes, digest, read_development
from .execution import _folds
from .paper_dask_replay import ARMS, TEMPERATURES, Plan
from .search_journal import runtime_revision
from .space import NEURAL, Branch
from .tsc_cpu_packing import CpuPackingPolicy, DispatchCounts
from .tsc_runtime_v3 import TscJob
from .tsc_space_v3 import TscGraph
from .tsc_work_cache import ReuseCounts, TscWorkCache
from .tsc_work_dispatch import TscDaskMode, execute_tsc_work, plan_tsc_work, validate_shared_cuda


def input_pins(config, accelerator, recipes, hints):
    """Compute the three independently stored digests before authorizing a replay."""
    records = (dict(dask=config.to_record(), accelerator=asdict(accelerator)),
               {key: asdict(recipe) for key, recipe in recipes.items()}, hints)
    keys = ('settings_sha256', 'recipes_sha256', 'hints_sha256')
    return {key: digest(canonical_bytes(record)) for key, record in zip(keys, records, strict=True)}


@dataclass(frozen=True)
class _Hints:
    seconds: dict

    def measured_cost(self, unit):
        return self.seconds.get(unit.task.candidate_id)

    def observe(self, unit, seconds):
        # Replay measurements cannot retrain the scheduler for later arms.
        pass


def _prepare(plan, development, packets, recipes, config, accelerator, hints):
    if any(getattr(plan, key) != value for key, value in input_pins(config, accelerator, recipes, hints).items()):
        raise ValueError('Runtime settings, recipes or timing hints differ from the frozen replay')
    if (len(packets) != len(plan.packets) or any(not isinstance(graph, TscGraph) for packet in packets for graph in packet)
            or tuple(tuple(graph.key for graph in packet) for packet in packets) != plan.packets):
        raise ValueError('The graph packets or their order differ from the frozen replay')
    types = [isinstance(part, Branch) and part.head in NEURAL
             for packet in packets for graph in packet for part in graph.components]
    if (plan.device == 'cpu' and any(types)) or (plan.device != 'cpu' and not (any(types) and not all(types))):
        raise ValueError('Use separate CPU-only and mixed CPU/CUDA workloads')
    if plan.device != 'cpu':
        validate_shared_cuda(workers=plan.workers, accelerator=accelerator)
    panel, receipt = read_development(development, plan.development_sha256)
    if (panel.dataset, receipt.get('train_sha256'), receipt.get('split_sha256')) != (
            plan.dataset, plan.train_sha256, plan.split_sha256):
        raise ValueError('Sealed TRAIN data differ from the frozen replay')
    folds, classes = _folds(panel, receipt), tuple(receipt['classes'])
    work = tuple(plan_tsc_work(tuple((EvaluationTask(graph.key, plan.seed),
                                      TscJob(graph, folds, classes, recipes, plan.device)) for graph in packet))
                 for packet in packets)
    if len(hints) != len(work):
        raise ValueError('Expected one frozen hint table per packet')
    for hint, packet in zip(hints, work, strict=True):
        known = {unit.task.candidate_id for unit in packet.work if not unit.neural}
        if (set(hint) - known or any(type(value) not in (int, float) or not isfinite(value) or value <= 0
                                     for value in hint.values())):
            raise ValueError('Timing hints must describe positive durations of classical logical tasks')
    return work, classes


def _packet(plan, work, *, session, accelerator, arm, hints, cache):
    tasks = tuple(row.task for row in work.candidates)
    replay = DaskEvaluationPlan(tasks, max_workers=plan.workers, candidate_timeout_seconds=plan.packet_seconds,
                                total_timeout_seconds=plan.packet_seconds)
    mode = None if plan.device == 'cpu' else TscDaskMode.SHARED_CUDA_DETERMINISTIC
    stages, attempts, dispatch, reuse, visits = [], [], [], [], []
    started = monotonic()
    if session.cancellation.cancelled:
        error = ExecutionError('Cancelled', 'Evaluation cancelled by coordinator before the packet')
        outcomes = tuple(ExecutionResult(task.candidate_id, ExecutionStatus.CANCELLED, 0., error=error)
                         for task in tasks)
    else:
        outcomes = execute_tsc_work(
            replay, work, session=session, accelerator=accelerator, mode=mode, cache=cache,
            timings=_Hints(hints) if arm.pack_cpu else None, prioritize_measured=False,
            packing=CpuPackingPolicy.short_only if arm.pack_cpu else CpuPackingPolicy.disabled,
            reuse_dag_nodes=arm.nodes, on_dag_visits=visits.append,
            on_stage=stages.append, on_attempt=attempts.append, on_dispatch=dispatch.append, on_reuse=reuse.append,
            cancellation=session.cancellation,
        )
    seconds = monotonic() - started
    gpu = [event for event in stages if event.accelerator_mib]
    return dict(seconds=seconds, dag_visits=sum(visits),
                gpu_stage_queue_seconds=sum(event.queue_seconds for event in gpu),
                gpu_stage_execution_seconds=sum(event.execution_seconds for event in gpu),
                dispatch=asdict(dispatch[0] if dispatch else DispatchCounts(0, 0, 0, 0)),
                reuse=asdict(reuse[0] if reuse else ReuseCounts(0, 0, 0)),
                stages=[asdict(item) for item in stages], attempts=[asdict(item) for item in attempts],
                results=[asdict(item) for item in outcomes])


def _replay(plan, work, hints, *, session, accelerator, arm, cache):
    return [_packet(plan, packet, session=session, accelerator=accelerator, arm=arm, hints=cost, cache=cache)
            for packet, cost in zip(work, hints, strict=True)]


def run_on_development(plan, pin, development, packets, recipes, config, accelerator, hints, *, arm,
                       temperature, repetition):
    """Run one arm with a fresh owned session. Nothing is started before admission."""
    if not isinstance(plan, Plan) or plan.key != pin or runtime_revision() != plan.runtime_sha256:
        raise ValueError('The replay plan or runtime differs from its independent pin')
    if arm not in ARMS or temperature not in TEMPERATURES:
        raise ValueError('Unknown frozen replay arm or temperature')
    order_index = plan.order(repetition).index(arm)
    started = monotonic()
    work, classes = _prepare(plan, development, packets, recipes, config, accelerator, hints)
    planning_seconds = monotonic() - started
    cache = TscWorkCache() if ARMS[arm].cache else None
    options = dict(accelerator=accelerator, arm=ARMS[arm], cache=cache)
    with DaskEvaluationSession(plan.workers, config) as session:
        priming = (_replay(plan, work, hints, session=session, **options) if temperature == 'warm' else [])
        results = _replay(plan, work, hints, session=session, **options)
    return dict(plan_sha256=pin, arm=arm, temperature=temperature, repetition=repetition, order_index=order_index,
                hardware=plan.hardware, classes=classes, planning_seconds=planning_seconds,
                startup_seconds=session.startup_seconds,
                cleanup_confirmed=session.shutdown_report.confirmed, cleanup_seconds=session.cleanup_seconds,
                priming_succeeded=all(row['status'] is ExecutionStatus.SUCCEEDED
                                      for packet in priming for row in packet['results']),
                priming=priming, packets=results)
