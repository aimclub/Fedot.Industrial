from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot import suite_tser_reference
from benchmark.industrial.experiments.supervised_pilot.execution import read_record, write_record
from benchmark.industrial.experiments.supervised_pilot.suite_data import combine_official_train
from benchmark.industrial.experiments.supervised_pilot.suite_delivery import export_report, export_test
from benchmark.industrial.experiments.supervised_pilot.suite_official import _read_freeze, _read_model
from benchmark.industrial.experiments.supervised_pilot.suite_structure import _candidate, _proposal_order


def test_official_train_recovery_preserves_original_order():
    full = Panel('synthetic', np.arange(6), np.arange(12).reshape(6, 1, 2), np.arange(6))
    actual = combine_official_train(full.take((0, 3, 5)), full.take((1, 2, 4)))
    np.testing.assert_array_equal(actual.features, full.features)
    np.testing.assert_array_equal(actual.target, full.target)
    with pytest.raises(ValueError, match='complete official TRAIN'):
        combine_official_train(full.take((0, 3, 5)), full.take((0, 2, 4)))


def test_tree_and_shared_structure_have_same_schedule_but_different_feature_visits():
    assert _proposal_order(42) == _proposal_order(42)
    assert len(set(_proposal_order(42))) == 16
    tree = _candidate(True, 'tree', 2, 1, None)
    shared = _candidate(True, 'shared', 2, 1, None)
    bypass = _candidate(True, 'bypass', 2, 1, 'a')
    assert sum(node.operation == 'recurrence_rqa' for node in tree.nodes) == 2
    assert sum(node.operation == 'recurrence_rqa' for node in shared.nodes) == 1
    assert any(node.operation == 'feature_join' for node in bypass.nodes)
    assert len({tree.key, shared.key, bypass.key}) == 3


def test_official_reader_rejects_missing_freeze_and_tampered_graph(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        _read_freeze(tmp_path, 'revision')
    with pytest.raises(ValueError, match='frozen graph'):
        _read_model(dict(graph={'branches': []}, sha256='wrong', kind='graph'))


def test_test_export_checks_freeze_before_touching_archive(tmp_path):
    freeze = tmp_path / 'freeze.json'
    write_record(freeze, dict(sha256='bad', payload=dict(version='stale')))
    with pytest.raises(ValueError, match='before accessing'):
        export_test(freeze, tmp_path / 'missing.zip', tmp_path / 'missing', tmp_path / 'not-created')
    assert not (tmp_path / 'not-created').exists()


def test_archive_omits_raw_test_targets_and_training_cache(tmp_path):
    receipts, html = tmp_path / 'receipts', tmp_path / 'html'
    official = receipts / 'official' / 'Coffee'
    cache = receipts / 'quality' / 'checkpoint'
    official.mkdir(parents=True)
    cache.mkdir(parents=True)
    html.mkdir()
    (html / 'index.html').write_text('<html></html>', encoding='utf-8')
    write_record(official / 'expanded.json', dict(test_target=['0', '1'], graph={'kind': 'example'}))
    write_record(cache / 'result.json', dict(prediction=[1]))
    result = tmp_path / 'report.zip'
    export_report(receipts, html, result)
    with ZipFile(result) as content:
        assert sorted(content.namelist()) == ['index.html', 'receipts/official/Coffee/expanded.json']
        extracted = tmp_path / 'receipt.json'
        extracted.write_bytes(content.read('receipts/official/Coffee/expanded.json'))
    assert read_record(extracted) == dict(graph={'kind': 'example'})


def test_tser_reference_uses_the_named_default_resample_and_exact_dataset(tmp_path, monkeypatch):
    data = (
        b'Resamples:,1,0,2\r\n'
        b'FloodModeling2,9,0.12,8\r\n'
        b'FloodModeling2_eq,90,900,80\r\n'
        b'BoronConcentration,4,0.5,3\r\n'
    )
    monkeypatch.setattr(suite_tser_reference, 'METHODS', ('DrCIF',))
    monkeypatch.setattr(suite_tser_reference, '_read', lambda url, limit: data)
    path = tmp_path / 'reference.json'
    suite_tser_reference.collect(path)
    result = read_record(path)
    assert not result['failures']
    assert {row['dataset']: row['rmse'] for row in result['rows']} == {
        'FloodModeling2': 0.12, 'BoronConcentration': 0.5,
    }
