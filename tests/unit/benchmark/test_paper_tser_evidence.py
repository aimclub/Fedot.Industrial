"""Verify the frozen winner against the actual search writer, without fitting any estimators."""
from shutil import copytree

import numpy as np
import pytest

from benchmark.industrial.experiments.paper_series import campaign, supervised
from benchmark.industrial.experiments.supervised_pilot import execution, search_journal
from benchmark.industrial.experiments.supervised_pilot.data import Panel, _write_role, canonical_bytes, digest
from benchmark.industrial.experiments.supervised_pilot.protocol import tsc_protocol
from fedot_ind.core.optimizer.evaluation.contracts import ExecutionResult, ExecutionStatus


@pytest.fixture(scope='module')
def archive(tmp_path_factory):
    path = tmp_path_factory.mktemp('synthetic-search')
    panel = Panel('example', np.arange(6), np.zeros((6, 1, 16)), np.zeros(6))
    inner = [dict(fit=[0, 1, 2, 3], score=[4, 5], epoch_validation=[3]),
             dict(fit=[2, 3, 4, 5], score=[0, 1], epoch_validation=[2])]
    meta = _write_role(path / 'development', panel, dict(role='development', classes=[], inner=inner,
                                                          development=list(range(6)), split_sha256='s'))
    role = dict(development=digest(canonical_bytes(meta)), split='s')
    recipes = dict(development_sha256=role['development'], recipes={})
    execution.write_record(path / 'recipes.json', recipes)
    issued = []

    def synthetic_batch(session, jobs, *args, **kwargs):
        results = []
        for key, job in jobs:
            # The first two candidates tie for the minimum; later batches cannot win.
            loss = 1. if len(issued) < 2 else 2.
            issued.append(key)
            folds = [dict(keys=f.score.rows.tolist(), predictions=[loss, loss], rmse=loss) for f in job.folds]
            results.append(ExecutionResult(key, ExecutionStatus.SUCCEEDED, 1., dict(loss=loss, folds=folds)))
        return results

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(execution, '_batch', synthetic_batch)
        execution.search(None, path / 'development', path, tsc_protocol().search, 42,
                         role['development'], recipes, regression=True, expanded=True)
    return path, role, sorted(issued[:2])


@pytest.fixture
def saved(archive, tmp_path):
    source, role, tied = archive
    return copytree(source, tmp_path / 'evidence'), role, tied


def test_replay_preserves_early_minimum_and_tie_break(saved):
    path, role, tied = saved
    decision = supervised.freeze_tser('example', path, role)
    assert decision['winner']['graph_sha256'] == tied[0]
    assert decision['winner']['loss'] == 1.
    assert supervised.freeze_tser('example', path, role) == decision


@pytest.mark.parametrize('bad', ['negative', 'bool', 'runner_up', 'tie', 'missing', 'duplicate', 'swapped',
                                 'wrong_graph', 'failed', 'bad_keys', 'prediction', 'rmse', 'loss', 'fold'])
def test_summary_cannot_override_train_evidence(saved, bad):
    path, role, tied = saved
    summary = execution.read_record(path / 'search.json')
    packet = path / 'generation-00.json'
    rows = execution.read_record(packet)
    candidate = rows[3]
    fold = candidate['value']['folds'][0]
    if bad in ('negative', 'bool'):
        summary['winner']['loss'] = -1. if bad == 'negative' else True
    elif bad in ('runner_up', 'tie'):
        other = candidate if bad == 'runner_up' else next(row for row in rows if row['candidate_id'] == tied[1])
        summary['winner'] = dict(graph=other['graph'], graph_sha256=other['candidate_id'], loss=other['value']['loss'])
    elif bad == 'missing':
        (path / 'generation-03.json').rename(path / 'absent')
    elif bad == 'duplicate':
        rows[3] = rows[2]
    elif bad == 'swapped':
        rows.reverse()
    elif bad == 'wrong_graph':
        candidate['graph'] = rows[2]['graph']
    elif bad == 'failed':
        candidate['status'] = 'failed'
    elif bad == 'bad_keys':
        fold['keys'].reverse()
    elif bad == 'prediction':
        fold['predictions'][0] = 42.
    elif bad == 'rmse':
        fold['rmse'] = 1.
    elif bad == 'loss':
        candidate['value']['loss'] = 0.
    else:
        candidate['value']['folds'].pop()
    execution.write_record(packet, rows)
    execution.write_record(path / 'search.json', summary)
    with pytest.raises((ValueError, FileNotFoundError)):
        supervised.freeze_tser('example', path, role)


def test_scoring_rechecks_even_nonwinning_rows_before_reservation(saved, monkeypatch):
    path, role, _ = saved
    decision = supervised.freeze_tser('example', path, role)
    output = path.parent / 'tser' / 'example'
    copytree(path, output)
    token = campaign.bind(path.parent, 'pin', 'tser', 'example', decision)
    packet = output / 'generation-00.json'
    rows = execution.read_record(packet)
    rows[3]['duration_seconds'] += 1
    execution.write_record(packet, rows)
    monkeypatch.setattr(search_journal, 'runtime_revision', lambda: 'runtime')
    monkeypatch.setattr(supervised, 'score_tser', lambda *args: pytest.fail('Scoring must not start'))
    with pytest.raises(ValueError, match='evidence'):
        campaign.score(path.parent, 'pin', dict(inputs={}, runtime='runtime', tser={'example': {}}),
                       'tser', 'example', token)
    assert not (output / 'score-start.json').exists()
