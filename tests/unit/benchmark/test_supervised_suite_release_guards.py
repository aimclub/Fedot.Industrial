from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmark.industrial.experiments.supervised_pilot import suite_report, suite_search
from benchmark.industrial.experiments.supervised_pilot.execution import write_record
from fedot_ind.core.optimizer.evaluation.dask_executor import DaskCleanupError


def test_joint_search_stops_after_unconfirmed_cleanup(tmp_path, monkeypatch):
    cases = {name: SimpleNamespace(dataset=name) for name in ('first', 'second')}
    failed = Mock(side_effect=DaskCleanupError('unconfirmed'))
    monkeypatch.setattr(suite_search, 'search_one', failed)
    with pytest.raises(DaskCleanupError, match='unconfirmed'):
        suite_search.evaluate_train(cases, tmp_path, 'revision')
    failed.assert_called_once()
    assert not list(tmp_path.rglob('failure.json'))

    failed.side_effect = ValueError('bad candidate')
    failed.reset_mock()
    suite_search.evaluate_train(cases, tmp_path, 'revision')
    assert failed.call_count == len(cases) * len(suite_search.SEEDS) * len(suite_search.ARMS)
    assert len(list(tmp_path.rglob('failure.json'))) == failed.call_count


@pytest.mark.parametrize('missing', [False, True])
def test_invalid_tser_reference_does_not_change_existing_report(tmp_path, missing):
    output = tmp_path / 'report'
    output.mkdir()
    existing = output / 'paired-train.csv'
    existing.write_bytes(b'old report')
    unbound = tmp_path / 'unbound.json'
    if not missing:
        write_record(unbound, {'freeze_sha256': 'wrong'})

    with pytest.raises(FileNotFoundError if missing else ValueError,
                       match=None if missing else 'reference verification differs'):
        suite_report.render(tmp_path, output, None, aeon_verification=unbound)

    assert list(output.iterdir()) == [existing]
    assert existing.read_bytes() == b'old report'
