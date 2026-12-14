import pytest

from benchmark.industrial.experiments.supervised_pilot.stage_capacity import _summary
from fedot_ind.core.optimizer.evaluation.contracts import ExecutionStatus


def test_capacity_summary_distinguishes_wall_time_completed_work_and_timeout():
    summary = _summary(dict(
        workers=3, seconds=30., startup_seconds=4., shutdown_seconds=1.,
        candidates=[
            dict(status=ExecutionStatus.SUCCEEDED, value={'peak_reserved_mib': 100}),
            dict(status=ExecutionStatus.TIMED_OUT, value=None),
        ],
        stages=[
            dict(stage='classical', queue_seconds=2.),
            dict(stage='classical', queue_seconds=4.),
            dict(stage='neural', queue_seconds=99.),
        ],
    ))
    assert summary['total_seconds'] == 35.
    assert summary['successful_per_minute'] == 2.
    assert summary['statuses'] == {'succeeded': 1, 'timed_out': 1}
    assert summary['classical_queue_p90'] == pytest.approx(3.8)
    assert summary['gpu_peak_reserved_mib'] == 100
