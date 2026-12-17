import json
from hashlib import sha256

import numpy as np
import pytest

from benchmark.industrial.protocols import paper_fusion
from benchmark.industrial.protocols.assets import AssetCorrupt, LocalAsset
from benchmark.industrial.protocols.paper import identity
from benchmark.industrial.protocols.paper_fusion_artifact import ARTIFACT_VERSION, PLAN_VERSION
from benchmark.industrial.protocols.schema import ProtocolError


def _case(task):
    branches = [dict(id='strong', graph_sha256='1' * 64), dict(id='weak', graph_sha256='2' * 64)]
    classes = ['b', 'a'] if task == 'tsc' else []
    if task == 'tsf':
        tuning, assessment = [dict(origin=4), dict(origin=6)], dict(origin=8)
    else:
        tuning = [dict(fit=[0, 1, 2, 3], keys=[4, 5, 6, 7]), dict(fit=[4, 5, 6, 7], keys=[0, 1, 2, 3])]
        assessment = dict(fit=list(range(8)), keys=[9, 8, 11, 10])
    plan = dict(version=PLAN_VERSION, role='train_only', task=task, dataset='Synthetic',
                train_sha256='a' * 64, split_sha256='b' * 64, producer_sha256='c' * 64,
                branches=branches, classes=classes, tuning=tuning, assessment=assessment,
                horizon=2 if task == 'tsf' else None, train_length=10 if task == 'tsf' else None)

    def block(row):
        if task == 'tsf':
            fit, keys = row['origin'], list(range(row['origin'], row['origin'] + 2))
        else:
            fit, keys = row['fit'][:], row['keys'][:]
        if classes:
            target = [classes[key % 2] for key in keys]
            strong = [[.1, .9] if key % 2 else [.9, .1] for key in keys]
            weak = [values[::-1] for values in strong]
        else:
            target = strong = [float(key) for key in keys]
            weak = [1.] * len(keys)
        views = [dict(**branch, fit=fit[:] if isinstance(fit, list) else fit, keys=keys[:], classes=classes[:],
                      values=values) for branch, values in zip(branches, (strong, weak), strict=True)]
        return dict(target=dict(keys=keys[:], values=target[:]), predictions=views)

    artifact = dict(version=ARTIFACT_VERSION, role='train_only', plan_sha256=identity(plan),
                    tuning=list(map(block, tuning)), assessment=block(assessment))
    return plan, artifact


def _compare(plan, artifact):
    return paper_fusion.compare(plan, identity(plan), artifact)


def test_classification_pairs_all_combiners_and_hand_computed_loss():
    plan, artifact = _case('tsc')
    report = _compare(plan, artifact)
    methods = report['methods']
    assert tuple(methods) == ('mean', 'log_pool', 'weighted_mean', 'logistic')
    assert report['classes'] == ('b', 'a')
    assert report['assessment_keys'] == (9, 8, 11, 10)
    assert report['paired_rows'] == 4
    assert methods['mean']['metrics'] == pytest.approx(dict(accuracy=.5, balanced_accuracy=.5, log_loss=-np.log(.5)))
    assert methods['weighted_mean']['metrics']['log_loss'] == pytest.approx(-np.log(.9))
    assert methods['weighted_mean']['delta_vs_mean']['log_loss'] == pytest.approx(np.log(.5 / .9))
    assert methods['weighted_mean']['selected_params']['weights'] == [1, 0]
    np.testing.assert_array_equal(np.argmax(methods['logistic']['predictions'], axis=1), [1, 0, 1, 0])
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize('task', ['tsc', 'tser', 'tsf'])
def test_score_targets_can_change_metrics_but_not_predictions_or_combiner_params(task):
    plan, artifact = _case(task)
    result = _compare(plan, artifact)
    target = artifact['assessment']['target']
    target['values'] = ([{'a': 'b', 'b': 'a'}[label] for label in target['values']]
                        if task == 'tsc' else [value + 10 for value in target['values']])
    changed = _compare(plan, artifact)
    for method, row in result['methods'].items():
        other = changed['methods'][method]
        assert row['predictions'] == other['predictions']
        assert row['selected_params'] == other['selected_params']
    learned = 'logistic' if task == 'tsc' else 'ridge'
    assert result['methods'][learned]['metrics'] != changed['methods'][learned]['metrics']


def test_regression_keeps_rmse_and_mae_separate():
    plan, artifact = _case('tser')
    report = _compare(plan, artifact)
    methods = report['methods']
    expected_error = (np.array((9, 8, 11, 10)) - 1) / 2
    assert tuple(methods) == ('mean', 'weighted_mean', 'ridge')
    assert methods['mean']['metrics'] == pytest.approx(
        dict(rmse=np.sqrt(np.mean(expected_error**2)), mae=expected_error.mean()))
    assert methods['weighted_mean']['metrics'] == {'rmse': 0., 'mae': 0.}


def test_forecast_fit_uses_only_completed_previous_windows_and_same_horizon():
    plan, artifact = _case('tsf')
    report = _compare(plan, artifact)
    assert report['tuning_keys'] == ((4, 5), (6, 7))
    assert report['assessment_keys'] == (8, 9)
    methods = report['methods']
    assert tuple(methods) == ('mean', 'ridge')
    assert methods['mean']['absolute_error_by_step'] == [3.5, 4]
    assert methods['ridge']['selected_params'] == {'alpha': 1.}
    assert methods['ridge']['delta_vs_mean']['rmse'] < 0


@pytest.mark.parametrize(('defect', 'message'), [
    ('class_order', 'class order'), ('class_missing', 'exactly the frozen classes'),
    ('unknown_class', 'exactly the frozen classes'), ('probability', 'normalized'),
    ('probability_nan', 'finite scalar'), ('probability_short', 'probability row'),
    ('target_order', 'Target keys'), ('branch_order', 'Branch IDs'),
    ('row_order', 'prediction key order'), ('graph', 'graph digest'),
    ('missing_branch', 'every frozen branch'), ('missing_fold', 'every frozen tuning block'),
    ('wrong_fit', 'fit scope'), ('wrong_role', 'TRAIN-only'), ('wrong_parent', 'pinned TRAIN-only'),
])
def test_invalid_artifact_does_not_call_combiner(defect, message, monkeypatch):
    plan, artifact = _case('tsc')
    block = artifact['tuning'][0]
    branch = block['predictions'][0]
    if defect == 'class_order':
        branch['classes'].reverse()
    elif defect == 'class_missing':
        block['target']['values'] = ['a'] * 4
    elif defect == 'unknown_class':
        block['target']['values'][0] = 'x'
    elif defect == 'probability':
        branch['values'][0] = [1.01, -.01]
    elif defect == 'probability_nan':
        branch['values'][0] = [float('nan'), 0]
    elif defect == 'probability_short':
        branch['values'].pop()
    elif defect == 'target_order':
        block['target']['keys'].reverse()
    elif defect == 'branch_order':
        block['predictions'].reverse()
    elif defect == 'row_order':
        branch['keys'].reverse()
    elif defect == 'graph':
        branch['graph_sha256'] = '9' * 64
    elif defect == 'missing_branch':
        block['predictions'].pop()
    elif defect == 'missing_fold':
        artifact['tuning'].pop()
    elif defect == 'wrong_fit':
        branch['fit'] = [0, 1, 2, 5]
    elif defect == 'wrong_role':
        artifact['role'] = 'official_test'
    else:
        artifact['plan_sha256'] = '0' * 64

    def unexpected(*args, **kwargs):
        pytest.fail('A combiner received an invalid artifact')

    monkeypatch.setattr(paper_fusion, 'combine_predictions', unexpected)
    with pytest.raises(ProtocolError, match=message):
        _compare(plan, artifact)


@pytest.mark.parametrize(('defect', 'task', 'message'), [
    ('double_oof', 'tsc', 'exactly once'),
    ('missing_oof', 'tser', 'include every'),
    ('overlap', 'tser', 'must be disjoint'),
    ('future_window', 'tsf', 'known before'),
    ('too_short', 'tsf', 'at least two previous'),
    ('past_train', 'tsf', 'exceeds the frozen TRAIN length'),
    ('future_fit', 'tsf', 'fit scope'),
    ('horizon', 'tsf', 'shape or horizon'),
])
def test_heldout_and_future_roles_are_rejected(defect, task, message):
    plan, artifact = _case(task)
    if defect == 'double_oof':
        plan['tuning'][1] = plan['tuning'][0]
    elif defect in ('missing_oof', 'too_short'):
        plan['tuning'].pop()
    elif defect == 'overlap':
        plan['assessment']['keys'][0] = 3
    elif defect == 'future_window':
        plan['tuning'][1]['origin'] = 7
    elif defect == 'past_train':
        plan['train_length'] = 9
    elif defect == 'future_fit':
        artifact['assessment']['predictions'][1]['fit'] = 9
    else:
        artifact['assessment']['predictions'][1]['values'].append(10.)
    artifact['plan_sha256'] = identity(plan)
    with pytest.raises(ProtocolError, match=message):
        _compare(plan, artifact)


def test_saved_comparison_requires_the_independent_plan_and_byte_pins(tmp_path, monkeypatch):
    plan, artifact = _case('tser')
    payload = json.dumps(artifact, allow_nan=False).encode()
    path = tmp_path / 'fusion-oof.json'
    path.write_bytes(payload)
    pin = identity(plan)
    asset = LocalAsset(path.name, sha256(payload).hexdigest())
    report = paper_fusion.compare_saved(tmp_path, asset, plan, pin)
    assert report['sources']['file_sha256'] == asset.sha256
    assert report['artifact_sha256'] == identity(artifact)
    assert report['plan_sha256'] == pin
    path.write_bytes(payload + b' ')
    with pytest.raises(AssetCorrupt, match='does not match'):
        paper_fusion.compare_saved(tmp_path, asset, plan, pin)

    def unexpected(*args, **kwargs):
        pytest.fail('An unpinned plan or unsupported artifact name attempted an I/O')

    monkeypatch.setattr(paper_fusion, 'read_checked_asset', unexpected)
    with pytest.raises(ProtocolError, match='independent pin'):
        paper_fusion.compare_saved(tmp_path, asset, plan, '0' * 64)
    with pytest.raises(ProtocolError, match='fusion-oof.json'):
        paper_fusion.compare_saved(tmp_path, LocalAsset('different.json', '0' * 64), plan, pin)


def test_saved_comparison_rejects_duplicate_fields_with_a_matching_checksum(tmp_path):
    plan, _ = _case('tsc')
    payload = b'{"role":"official_test","role":"train_only"}'
    path = tmp_path / 'fusion-oof.json'
    path.write_bytes(payload)
    with pytest.raises(ProtocolError, match='duplicate'):
        paper_fusion.compare_saved(tmp_path, LocalAsset(path.name, sha256(payload).hexdigest()), plan, identity(plan))
