"""Co-locate common quantile prefixes and batch measured short CPU tasks."""

from dataclasses import dataclass, replace
from enum import Enum
from itertools import chain

from .tsc_feature_prefix import quantile_prefix


_SHORT_SECONDS = 1.
_PACK_SECONDS = 2.
_PACK_LIMIT = 3


class CpuPackingPolicy(str, Enum):
    disabled = 'disabled'
    prefix_only = 'prefix-only'
    short_only = 'short-only'
    combined = 'combined'


@dataclass(frozen=True)
class CpuBatch:
    units: tuple
    shared_prefix: bool

    def __post_init__(self):
        if len(self.units) < 2:
            raise ValueError('A CPU batch needs at least two logical tasks')
        first = self.units[0]
        if any(unit.neural or unit.fold is not first.fold or unit.task.seed != first.task.seed
               for unit in self.units):
            raise ValueError('A CPU batch needs classical tasks on the same fold and seed')

    @property
    def task(self):
        first = self.units[0].task
        return replace(first, candidate_id=f'packed-{first.candidate_id}')

    @property
    def neural(self):
        return False


@dataclass(frozen=True)
class DispatchCounts:
    logical_tasks: int
    submitted_tasks: int
    prefix_batches: int
    short_batches: int


def _batches(units, timings, workers, policy):
    prefixes, short = {}, {}
    for unit in units:
        if unit.neural:
            continue
        fold = id(unit.fold)
        if policy in (CpuPackingPolicy.prefix_only, CpuPackingPolicy.combined) and len(unit.members) == 1:
            member, = unit.members
            prefix = quantile_prefix(member.part, member.job)
            if prefix is not None:
                prefixes.setdefault((fold, prefix), []).append(unit)
                continue
        if policy not in (CpuPackingPolicy.short_only, CpuPackingPolicy.combined):
            continue
        estimate = None if timings is None or len(units) <= workers else timings.measured_cost(unit)
        if estimate is not None and estimate <= _SHORT_SECONDS:
            short.setdefault(fold, []).append((unit, estimate))

    def pack_short(items):
        packet, total = [], 0.
        for unit, estimate in items:
            if len(packet) >= _PACK_LIMIT or total + estimate > _PACK_SECONDS:
                if len(packet) > 1:
                    yield CpuBatch(tuple(packet), False)
                packet, total = [], 0.
            packet.append(unit)
            total += estimate
        if len(packet) > 1:
            yield CpuBatch(tuple(packet), False)

    return chain((CpuBatch(tuple(group), True) for group in prefixes.values() if len(group) > 1),
                 (batch for group in short.values() for batch in pack_short(group)))


def pack_cpu_work(units, timings, *, workers=1, policy=CpuPackingPolicy.combined):
    policy = CpuPackingPolicy(policy)
    if policy is CpuPackingPolicy.disabled:
        return tuple(units)
    groups = {unit.task.candidate_id: batch for batch in _batches(units, timings, workers, policy)
              for unit in batch.units}
    scheduled, handled = [], set()
    for unit in units:
        group = groups.get(unit.task.candidate_id)
        if group is None:
            scheduled.append(unit)
        elif group.task.candidate_id not in handled:
            scheduled.append(group)
            handled.add(group.task.candidate_id)
    return tuple(scheduled)


def dispatch_counts(units, scheduled):
    batches = [item for item in scheduled if isinstance(item, CpuBatch)]
    prefixes = sum(batch.shared_prefix for batch in batches)
    return DispatchCounts(len(units), len(scheduled), prefixes, len(batches) - prefixes)
