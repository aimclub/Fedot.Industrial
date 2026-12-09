"""Admission rules for stage chains in one owned Dask session."""

from dataclasses import dataclass, replace
from typing import Callable

from .contracts import EvaluationTask, ExecutionStatus


@dataclass(frozen=True)
class EvaluationStage:
    name: str
    evaluate: Callable
    accelerator_mib: int = 0

    def __post_init__(self):
        if (not self.name or not callable(self.evaluate) or type(self.accelerator_mib) is not int
                or self.accelerator_mib < 0):
            raise ValueError('Invalid evaluation stage')


@dataclass(frozen=True)
class AcceleratorBudget:
    slots: int
    memory_mib: int

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.slots, self.memory_mib)):
            raise ValueError('Accelerator slots and memory must be positive integers')

    def admits(self, requested, active):
        used = tuple(value for value in active if value > 0)
        return requested == 0 or (len(used) < self.slots and sum(used) + requested <= self.memory_mib)


@dataclass(frozen=True)
class DaskStages:
    """Project initial worker inputs and optionally assemble results in the coordinator.

    Finalizers run serially off the scheduling loop. They must only assemble a
    value from read-only inputs, not publish anything or use session resources.
    A running finalizer cannot be killed; execution waits for it on teardown.
    """

    chains: tuple[tuple[EvaluationStage, ...], ...]
    accelerator: AcceleratorBudget | None = None
    finalize: Callable[[object, object], object] | None = None
    worker_payload: Callable[[object], object] | None = None

    def __post_init__(self):
        if not isinstance(self.chains, tuple) or any(
                not isinstance(chain, tuple) or not chain
                or any(not isinstance(stage, EvaluationStage) for stage in chain) for chain in self.chains):
            raise ValueError('Each candidate requires a nonempty tuple of stages')
        if self.accelerator is not None and not isinstance(self.accelerator, AcceleratorBudget):
            raise ValueError('Invalid accelerator budget')
        if self.finalize is not None and not callable(self.finalize):
            raise ValueError('Invalid coordinator finalizer')
        if self.worker_payload is not None and not callable(self.worker_payload):
            raise ValueError('Invalid initial worker payload projection')
        if any(stage.accelerator_mib and (self.accelerator is None
                                          or stage.accelerator_mib > self.accelerator.memory_mib)
               for chain in self.chains for stage in chain):
            raise ValueError('An evaluation stage cannot fit the accelerator budget')


@dataclass(frozen=True)
class StageAttempt:
    candidate_id: str
    stage: str
    attempt: int
    worker: str
    status: ExecutionStatus
    queue_seconds: float
    execution_seconds: float
    accelerator_mib: int


@dataclass(frozen=True)
class PendingStage:
    task: EvaluationTask
    payload: object
    chain: tuple[EvaluationStage, ...]
    ready: float
    index: int = 0
    attempt: int = 0

    @property
    def stage(self):
        return self.chain[self.index]

    @property
    def final(self):
        return self.index + 1 == len(self.chain)

    def advance(self, payload, ready):
        return replace(self, payload=payload, ready=ready, index=self.index + 1)

    def retry(self, ready):
        return replace(self, ready=ready, attempt=self.attempt + 1)


def next_ready(pending, reservations, budget, started, max_started):
    """Pick the oldest admissible continuation, then a new candidate."""
    for continuation in (True, False):
        for index, item in enumerate(pending):
            running = item.task.candidate_id in started
            if running != continuation or (not running and len(started) >= max_started):
                continue
            if budget is None or budget.admits(item.stage.accelerator_mib, reservations):
                return index
    return None
