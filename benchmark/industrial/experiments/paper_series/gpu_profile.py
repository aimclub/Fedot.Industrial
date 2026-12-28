"""GPU reservations are shared within a queue, not multiplied by worker count."""
from dataclasses import dataclass

from ..supervised_pilot.tsc_v3_admission import GpuAdmission

WORKERS = 3
GPU_MIB = 8192


@dataclass(frozen=True)
class SupervisedExecution:
    slots: int = 1
    adaptive_batches: bool = False

    def __post_init__(self):
        if type(self.slots) is not int or not 1 <= self.slots <= WORKERS:
            raise ValueError('Expected one to three GPU slots')
        if not isinstance(self.adaptive_batches, bool):
            raise ValueError('adaptive_batches must be a boolean')

    @property
    def stage_mib(self):
        return GPU_MIB // self.slots


@dataclass(frozen=True)
class TscExecution(SupervisedExecution):
    def admission(self):
        return GpuAdmission('cuda:0', WORKERS, self.slots, GPU_MIB, self.stage_mib, None, None)
