"""Pure configuration and execution plans for the opt-in Dask executor."""

from dataclasses import dataclass
from enum import Enum
from typing import Mapping

from .contracts import EvaluationTask, positive_seconds


class DaskLifecycle(str, Enum):
    BATCH = 'batch'
    SEARCH = 'search'


@dataclass(frozen=True)
class DaskConfigViolation:
    code: str
    path: str
    message: str
    value: object = None


class DaskConfigError(ValueError):
    def __init__(self, violations: tuple[DaskConfigViolation, ...]):
        self.violations = violations
        super().__init__("; ".join(f"{item.path}: {item.message}" for item in violations))


def _validate_options(options: Mapping) -> tuple[DaskConfigViolation, ...]:
    violations = []
    for name, value in options.items():
        message = None
        if name == 'lifecycle':
            if value not in ('batch', 'search'):
                message = 'must be batch or search'
        elif name == "retries":
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 3:
                message = "must be an integer between 0 and 3"
        elif name == "memory_limit":
            if not (isinstance(value, str) and value == "auto") and (
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
            ):
                message = "must be 'auto' or positive integer bytes"
        else:
            try:
                positive_seconds(value, name)
            except (ValueError, OverflowError):
                message = "must be finite positive seconds"
            if value is None:
                message = "must be finite positive seconds"
        if message is not None:
            violations.append(DaskConfigViolation("invalid_value", name, message, value))
    return tuple(violations)


@dataclass(frozen=True)
class DaskExecutionConfig:
    retries: int = 0
    startup_timeout_seconds: float = 60
    restart_timeout_seconds: float = 30
    poll_interval_seconds: float = .05
    memory_limit: str | int = "auto"
    lifecycle: DaskLifecycle = DaskLifecycle.BATCH

    def __post_init__(self):
        if not isinstance(self.lifecycle, DaskLifecycle):
            raise DaskConfigError((DaskConfigViolation('invalid_value', 'lifecycle', 'must be DaskLifecycle'),))
        violations = _validate_options(self.to_record())
        if violations:
            raise DaskConfigError(violations)

    def to_record(self) -> dict[str, object]:
        return {
            "retries": self.retries,
            "startup_timeout_seconds": self.startup_timeout_seconds,
            "restart_timeout_seconds": self.restart_timeout_seconds,
            "poll_interval_seconds": self.poll_interval_seconds,
            "memory_limit": self.memory_limit,
            'lifecycle': self.lifecycle.value,
        }


def parse_dask_config(payload: Mapping[str, object]) -> DaskExecutionConfig:
    """Reject unknown keys and report all independent option violations."""
    if not isinstance(payload, Mapping):
        raise DaskConfigError((DaskConfigViolation("invalid_section", "", "must be an object", payload),))
    allowed = DaskExecutionConfig().to_record()
    violations = [
        DaskConfigViolation("unknown_field", str(name), "is not supported", payload[name])
        for name in sorted(set(payload) - set(allowed), key=str)
    ]
    options = {name: payload[name] for name in allowed if name in payload}
    violations.extend(_validate_options(options))
    if violations:
        raise DaskConfigError(tuple(violations))
    if 'lifecycle' in options:
        options['lifecycle'] = DaskLifecycle(options['lifecycle'])
    return DaskExecutionConfig(**options)


@dataclass(frozen=True)
class DaskEvaluationPlan:
    tasks: tuple[EvaluationTask, ...]
    max_workers: int = 1
    candidate_timeout_seconds: float | None = None
    total_timeout_seconds: float | None = None
    exclude_accelerator_queue: bool = False
    task_timeout_seconds: tuple[float, ...] = ()

    def __post_init__(self):
        if not isinstance(self.tasks, tuple) or not all(isinstance(task, EvaluationTask) for task in self.tasks):
            raise ValueError("tasks must be a tuple of EvaluationTask")
        if len({task.candidate_id for task in self.tasks}) != len(self.tasks):
            raise ValueError("candidate ids must be unique within a plan")
        if isinstance(self.max_workers, bool) or not isinstance(self.max_workers, int) or self.max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        if not isinstance(self.exclude_accelerator_queue, bool):
            raise ValueError("exclude_accelerator_queue must be a bool")
        positive_seconds(self.candidate_timeout_seconds, "candidate_timeout_seconds")
        positive_seconds(self.total_timeout_seconds, "total_timeout_seconds")
        if not isinstance(self.task_timeout_seconds, tuple) or (
                self.task_timeout_seconds and len(self.task_timeout_seconds) != len(self.tasks)):
            raise ValueError("task_timeout_seconds must be empty or aligned with tasks")
        for seconds in self.task_timeout_seconds:
            if seconds is None:
                raise ValueError("task_timeout_seconds cannot disable a candidate clock")
            positive_seconds(seconds, "task_timeout_seconds")

    def candidate_clocks(self):
        limits = self.task_timeout_seconds or (self.candidate_timeout_seconds,) * len(self.tasks)
        return {task.candidate_id: limit for task, limit in zip(self.tasks, limits, strict=True)}
