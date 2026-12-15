"""Admission rules for stage chains in one owned Dask session."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask, ExecutionStatus


@dataclass(frozen=True)
class LocalStageInput:
    """Reference to one value in the owned local batch directory."""

    ordinal: int

    def path(self, directory: Path) -> Path:
        if type(self.ordinal) is not int or self.ordinal < 0:
            raise ValueError(f'Invalid local stage input ordinal: {self.ordinal!r}; expected a nonnegative integer')
        return directory / f'{self.ordinal}.stage'


class StageCleanupError(RuntimeError):
    """The worker cannot confirm release of a stage's accelerator memory."""


@dataclass(frozen=True)
class EvaluationStage:
    name: str
    evaluate: Callable
    accelerator_mib: int = 0
    cleanup: Callable[[], None] | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f'Stage name {self.name!r} must be a nonempty string')
        if not callable(self.evaluate):
            raise ValueError(f'Stage {self.name!r} evaluator {self.evaluate!r} must be callable')
        if type(self.accelerator_mib) is not int or self.accelerator_mib < 0:
            raise ValueError(
                f'Stage {self.name!r} reservation {self.accelerator_mib!r} MiB must be a nonnegative integer')
        if self.cleanup is not None and (not callable(self.cleanup) or not self.accelerator_mib):
            raise ValueError(f'Stage {self.name!r} cleanup {self.cleanup!r} requires a callable and a GPU reservation')


@dataclass(frozen=True)
class AcceleratorBudget:
    slots: int
    memory_mib: int

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.slots, self.memory_mib)):
            raise ValueError(
                f'Accelerator slots={self.slots!r} and memory_mib={self.memory_mib!r} must be positive integers')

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
            raise ValueError(f'Expected a tuple of nonempty stage chains; got {self.chains!r}')
        if self.accelerator is not None and not isinstance(self.accelerator, AcceleratorBudget):
            raise ValueError(f'Accelerator budget {self.accelerator!r} must be an AcceleratorBudget or None')
        if self.finalize is not None and not callable(self.finalize):
            raise ValueError(f'Coordinator finalizer {self.finalize!r} must be callable or None')
        if self.worker_payload is not None and not callable(self.worker_payload):
            raise ValueError(f'Initial worker payload projection {self.worker_payload!r} must be callable or None')
        available = self.accelerator.memory_mib if self.accelerator is not None else 0
        for chain in self.chains:
            for stage in chain:
                if stage.accelerator_mib > available:
                    raise ValueError(f'Stage {stage.name!r} with {stage.accelerator_mib} MiB cannot fit the '
                                     f'{available} MiB accelerator budget')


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


def next_ready(pending, reservations, budget, started, max_gpu_started, *, gpu_tasks):
    """Pick the oldest admissible continuation, then a new candidate."""
    backlog_full = len(started & gpu_tasks) >= max_gpu_started
    for continuation in (True, False):
        for index, item in enumerate(pending):
            uid = item.task.candidate_id
            running = uid in started
            if running != continuation or (not running and backlog_full and uid in gpu_tasks):
                continue
            if budget is None or budget.admits(item.stage.accelerator_mib, reservations):
                return index
    return None
