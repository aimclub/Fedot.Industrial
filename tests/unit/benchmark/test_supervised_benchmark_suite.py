from pathlib import Path

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.suite_data import combine_official_train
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
