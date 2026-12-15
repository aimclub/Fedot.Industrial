from contextlib import nullcontext
from unittest.mock import Mock

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import tsc_v3_search
from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.runtime import ValidationFold
from benchmark.industrial.experiments.supervised_pilot.tsc_space_v3 import TscGraph, feature_component
from benchmark.industrial.experiments.supervised_pilot.tsc_v3_admission import GpuAdmission
from fedot_ind.core.optimizer.evaluation.contracts import ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_executor import DaskCleanupError


@pytest.mark.parametrize(('startup_seconds', 'error'), [
    (8., None), (21., None), (21., TimeoutError), (8., TimeoutError), (21., DaskCleanupError),
])
def test_startup_is_part_of_the_attempt_budget(tmp_path, monkeypatch, startup_seconds, error):
    features = np.arange(8 * 12, dtype=float).reshape(8, 1, 12)
    panel = Panel('Synthetic', np.arange(8), features, np.tile(['a', 'b'], 4))
    fold = ValidationFold(panel.take((0, 1, 2, 3)), panel.take((7, 5, 6, 4)), (2, 3), (0, 1))
    graph = TscGraph.of((feature_component('recurrence_rqa', 'logreg'),))
    monkeypatch.setattr(tsc_v3_search, 'read_development', lambda *_: (
        panel, {'classes': ['a', 'b'], 'train_sha256': 'train-digest'}))
    monkeypatch.setattr(tsc_v3_search, '_folds', lambda *_: (fold,))
    monkeypatch.setattr(tsc_v3_search, 'runtime_revision', lambda: 'runtime-digest')
    monkeypatch.setattr(tsc_v3_search, 'run_search', lambda *args, batch, **kwargs: batch((graph,), None))
    clock = [0.]
    monkeypatch.setattr(tsc_v3_search, 'monotonic', lambda: clock[0])

    def session(*args, startup_timeout=None):
        clock[0] += startup_seconds
        if error is not None:
            raise error('session failure')
        return nullcontext('mock-session')

    startup = Mock(side_effect=session)
    worker = Mock(side_effect=lambda plan, *args, **kwargs: plan.total_timeout_seconds)
    monkeypatch.setattr(tsc_v3_search, 'DaskEvaluationSession', startup)
    monkeypatch.setattr(tsc_v3_search, 'execute_pilot_stages', worker)
    config = GpuAdmission('cuda:0', 2, 2, 200, 100, 10, 20)
    args = (tmp_path, 'receipt', tmp_path, config, 42, 30)

    if error is DaskCleanupError or (error is TimeoutError and startup_seconds < 20.):
        with pytest.raises(error, match='session failure'):
            tsc_v3_search.run_on_development(*args)
        worker.assert_not_called()
    else:
        outcome = tsc_v3_search.run_on_development(*args)
        if startup_seconds > 20.:
            worker.assert_not_called()
            assert outcome[0].status is ExecutionStatus.TIMED_OUT
        else:
            worker.assert_called_once()
            assert outcome == 12.
    assert startup.call_args.kwargs['startup_timeout'] == 20.
