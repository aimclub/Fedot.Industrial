"""One immutable TSER profile shared by calibration and evolution."""
from dataclasses import dataclass, replace

from fedot_ind.core.optimizer.evaluation.dask_stages import AcceleratorBudget

from ...protocols.paper_forecast_recipes import ORDERED_WINDOWS
from ..supervised_pilot.staged import PilotAccelerator

WORKERS = 3
GPU_MIB = 8192
LARGE_BATCHES = (64, 128, 256)
MIN_EPOCH_ROWS = 32 * max(LARGE_BATCHES)


@dataclass(frozen=True)
class TserExecution:
    slots: int = 1
    adaptive_batches: bool = False

    def __post_init__(self):
        if isinstance(self.slots, bool) or not isinstance(self.slots, int) or not 1 <= self.slots <= WORKERS:
            raise ValueError('TSER requires one to three GPU slots')
        if not isinstance(self.adaptive_batches, bool):
            raise ValueError('adaptive_batches must be a boolean')

    def training_policy(self, policy, training_sizes):
        if self.adaptive_batches and min(training_sizes) >= MIN_EPOCH_ROWS:
            return replace(policy, batches=LARGE_BATCHES)
        return policy

    def accelerator(self):
        return PilotAccelerator(AcceleratorBudget(self.slots, GPU_MIB), GPU_MIB // self.slots,
                                fit_profile=ORDERED_WINDOWS)
