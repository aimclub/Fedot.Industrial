"""Replay the exact graph stream, including a partial tuning generation, without training."""
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from benchmark.industrial.experiments.paper_series import campaign, search_recovery, supervised
from benchmark.industrial.experiments.paper_series.budget import tser_budget, series_budget
from benchmark.industrial.experiments.paper_series.locks import save
from benchmark.industrial.experiments.supervised_pilot import execution
from benchmark.industrial.experiments.supervised_pilot.data import canonical_bytes, digest
from benchmark.industrial.experiments.supervised_pilot.protocol import search_space_version
from benchmark.industrial.experiments.supervised_pilot.space import initial
from fedot_ind.core.optimizer.evaluation.contracts import ExecutionResult, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_config import DaskExecutionConfig


def test_tser_time_limits_independent_from_forecast(tmp_path, monkeypatch):
    budget = tser_budget()
    assert budget.candidate_seconds == 720 and budget.exclude_accelerator_queue
    assert budget.search_seconds is budget.process_seconds is None
    assert (series_budget().search_seconds, series_budget().process_seconds) == (900, 1200)
    run = Mock()
    monkeypatch.setattr(campaign.subprocess, 'run', run)
    monkeypatch.setattr(supervised, 'prepare_tser', lambda *args: dict(split='s'))
    monkeypatch.setattr(supervised, 'freeze_tser', lambda *args: None)
    plan = dict(tser={'data': {}}, splits={'data': 's'}, chronology={},
                profile=dict(tser_search=asdict(budget), tser_calibration=dict(process_seconds=None)))
    campaign.tser_search(tmp_path, 'pin', 'data', tmp_path, plan)
    assert [c.kwargs['timeout'] for c in run.call_args_list] == [None, None]


def test_replay_preserves_partial_tuning_and_the_winner(tmp_path, monkeypatch):
    session = SimpleNamespace(config=DaskExecutionConfig(), max_workers=3)
    panel = SimpleNamespace(dataset='synthetic')
    monkeypatch.setattr(execution, 'read_development', lambda *a: (panel, dict(classes=[], inner=[])))
    monkeypatch.setenv('INDUSTRIAL_SEARCH_DEADLINE_UNIX', '1')
    calls = []

    def batch(_session, jobs, budget, seed, deadline, evaluator, attempts, *, on_success=None, **options):
        assert deadline is None
        calls.append([key for key, _ in jobs])
        results = []
        for key, _ in jobs:
            value = dict(loss=int(key[:8], 16) / 2**32)
            item = ExecutionResult(key, ExecutionStatus.SUCCEEDED, 3., value)
            if on_success:
                on_success(item)
            results.append(item)
        return tuple(results)

    monkeypatch.setattr(execution, '_batch', batch)
    baseline, restored = tmp_path / 'base', tmp_path / 'restored'
    baseline.mkdir()
    restored.mkdir()
    recipes = dict(development_sha256='train', recipes={})

    def run(output, journal=None):
        return execution.search(session, 'train', output, tser_budget(), 42, 'train', recipes,
                                regression=True, expanded=True, journal=journal)

    uninterrupted = run(baseline)
    prefix = tuple(execution.read_record(baseline / f'generation-{i:02d}.json') for i in range(5))
    earlier = list(calls)
    for i, row in enumerate(prefix[-1]):
        if i != 1:
            row.update(status='timed_out', value=None)
    calls.clear()
    journal = search_recovery.TserJournal(restored / 'checkpoint', '0' * 64, prefix)
    result = run(restored, journal)
    assert result['status'] == uninterrupted['status'] == 'complete'
    assert result['generations'] == uninterrupted['generations']
    assert result['winner'] == uninterrupted['winner']
    assert calls == [[earlier[4][0], *earlier[4][2:]], *earlier[5:]]
    assert sum(map(len, calls)) == 39
    calls.clear()
    assert run(restored, journal)['winner'] == result['winner']
    assert not calls
    prefix[0].reverse()
    with pytest.raises(ValueError, match='proposal order'):
        run(restored, journal)
    assert not calls


@pytest.mark.parametrize('bad', ['none', 'split', 'score', 'seed', 'retry', 'prediction', 'ordering', 'official',
                                 'lock', 'unapproved_lock', 'other_lock'])
def test_validate_pinned_history_before_replay(bad, monkeypatch, tmp_path):
    panel = SimpleNamespace(dataset='sample')
    fold = SimpleNamespace(score=SimpleNamespace(rows=np.array([5, 6]), target=np.array([1., 3.])))
    monkeypatch.setattr(search_recovery, 'read_development', lambda *_: (panel, {}))
    monkeypatch.setattr(search_recovery, '_folds', lambda *_: (fold,))
    graphs = initial(regression=True, expanded=True)
    records = [dict(graph=asdict(g), candidate_id=g.key, status='timed_out', duration_seconds=0.,
                    error=dict(message='Total evaluation deadline reached'), value=None) for g in graphs]
    saved = dict(keys=[5, 6], predictions=[2., 2.], rmse=1.)
    records[0].update(status='succeeded', value=dict(folds=[saved], loss=1.), error=None)
    recipes = dict(development_sha256='train', recipes={})
    summary = dict(dataset='sample', objective='rmse', seed=42, development_sha256='train',
                   recipes_sha256=digest(canonical_bytes(recipes)), official_test_used=False, status='incomplete',
                   search_space=search_space_version(regression=True, expanded=True),
                   generations=[dict(index=0, carried=0, phase='initial', evaluated=1, candidates=10)])
    if bad == 'split':
        saved['keys'].reverse()
    elif bad == 'score':
        records[0]['value']['loss'] = 0.
    elif bad == 'seed':
        summary['seed'] = 123
    elif bad == 'retry':
        records[1]['error']['message'] = 'another error'
    elif bad == 'prediction':
        saved['predictions'][0] = 9.
    elif bad == 'ordering':
        records.reverse()
    elif bad == 'official':
        summary['official_test_used'] = True
    elif bad.endswith('lock'):
        message = ('Error creating TensorData for source_type=ndarray on backend=cpu: '
                   'OperationalError: database is locked')
        for row in records[1:]:
            row.update(status='failed', error=dict(error_type='ValueError', message=message))
        if bad == 'other_lock':
            records[1]['error']['message'] = 'database is locked'
    folder = tmp_path / 'prior-search'
    folder.mkdir()
    source = dict(history=save(folder / 'search.json', summary),
                  generations=[save(folder / 'generation-00.json', records)],
                  reuse=[graphs[0].key], retry=[g.key for g in graphs[1:]])

    def restore():
        return search_recovery.load_prefix(tmp_path, dict(development='train'), recipes, source)

    if bad in ('lock', 'other_lock'):
        source['cause'] = 'tensor_cache_lock'
    if bad in ('none', 'lock'):
        assert canonical_bytes(restore()) == canonical_bytes([records])
    else:
        with pytest.raises(ValueError):
            restore()
