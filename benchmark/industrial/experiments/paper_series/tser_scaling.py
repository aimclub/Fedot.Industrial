"""One immutable TSER profile shared by calibration and evolution."""
from dataclasses import dataclass, replace

from fedot_ind.core.optimizer.evaluation.dask_stages import AcceleratorBudget

from ...protocols.paper_forecast_recipes import ORDERED_WINDOWS
from ..supervised_pilot.staged import PilotAccelerator
from .gpu_profile import GPU_MIB, WORKERS as WORKERS, SupervisedExecution

LARGE_BATCHES = (64, 128, 256)
MIN_EPOCH_ROWS = 32 * max(LARGE_BATCHES)


@dataclass(frozen=True)
class TserExecution(SupervisedExecution):
    def training_policy(self, policy, training_sizes):
        if self.adaptive_batches and min(training_sizes) >= MIN_EPOCH_ROWS:
            return replace(policy, batches=LARGE_BATCHES)
        return policy

    def accelerator(self):
        return PilotAccelerator(AcceleratorBudget(self.slots, GPU_MIB), self.stage_mib,
                                fit_profile=ORDERED_WINDOWS)
