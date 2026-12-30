import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot.data import Panel, _partition_pair, canonical_bytes, digest
from benchmark.industrial.experiments.supervised_pilot.execution import _folds
from benchmark.industrial.experiments.supervised_pilot.late_fusion import BranchView
from benchmark.industrial.protocols.schema import ProtocolError


@pytest.mark.parametrize('dataset', ['TSC', 'TSER'])
def test_restoring_fold_preserves_panel_order_and_receipt(dataset):
    panel = Panel(dataset, np.array([4, 9, 0, 5, 2]), np.arange(5)[:, None], np.arange(5))
    receipt = {'inner': [{'fit': [9, 2, 5], 'score': [0, 4], 'epoch_fit': [9], 'epoch_validation': [5, 2]}]}
    identity = digest(canonical_bytes(receipt))

    fold, = _folds(panel, receipt)

    assert tuple(fold.fit.rows) == (9, 2, 5)
    assert fold.fit.target.tolist() == [1, 4, 3]
    assert tuple(fold.score.rows) == (0, 4)
    assert (fold.epoch_fit, fold.epoch_validation) == ((9,), (5, 2))
    assert digest(canonical_bytes(receipt)) == identity


@pytest.mark.parametrize('fit,score,message', [
    ([0, 0], [1], 'unique'), ([0], [0, 1], 'disjoint'),
    ([False], [1], 'integer'), ([0.0], [1], 'integer'), ('0', [1], 'integer'), (0, [1], 'integer'),
    ([0], [], 'nonempty'),
])
def test_fold_and_fusion_reject_the_same_invalid_roles(fit, score, message):
    panel = Panel('synthetic', np.arange(3), np.zeros((3, 1)), np.arange(3))
    with pytest.raises(ProtocolError, match=message):
        _folds(panel, {'inner': [{'fit': fit, 'score': score, 'epoch_validation': []}]})
    with pytest.raises(ProtocolError, match=message):
        BranchView('ridge', (), fit, score, np.zeros(len(score)))


@pytest.mark.parametrize('fit,score', [
    ([0, 1], [1, 2]), ([0, 1], [3]),
])
def test_generated_partition_cannot_overlap_or_replace_a_key(fit, score):
    with pytest.raises(ProtocolError, match='overlap, omit or repeat'):
        _partition_pair(fit, score, np.arange(3))


def test_legacy_fold_without_epoch_fit_is_still_supported():
    panel = Panel('synthetic', np.arange(3), np.zeros((3, 1)), np.arange(3))
    fold, = _folds(panel, {'inner': [{'fit': [1, 0], 'score': [2], 'epoch_validation': [0]}]})
    assert fold.epoch_fit == ()


@pytest.mark.parametrize('epoch_fit,epoch_validation,message', [
    ([0], [0], 'disjoint'),
    ([2], [1], 'belong to the fit role'),
    ([], [2], 'belong to the fit role'),
    ('', [], 'ordered sequence'),
    ({0, 1}, [], 'ordered sequence'),
])
def test_restored_epochs_cannot_include_score_rows_or_unordered_keys(epoch_fit, epoch_validation, message):
    panel = Panel('synthetic', np.arange(3), np.zeros((3, 1)), np.arange(3))
    inner = dict(fit=[1, 0], score=[2], epoch_fit=epoch_fit, epoch_validation=epoch_validation)
    with pytest.raises(ProtocolError, match=message):
        _folds(panel, {'inner': [inner]})
