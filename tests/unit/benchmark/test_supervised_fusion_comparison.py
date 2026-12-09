import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import fusion_comparison as comparison
from benchmark.industrial.experiments.supervised_pilot.data import Panel, _write_role, canonical_bytes, digest
from benchmark.industrial.experiments.supervised_pilot.protocol import TSC_VERSION, TSER_VERSION
from benchmark.industrial.protocols.schema import ProtocolError


@pytest.fixture
def sealed_case(tmp_path, monkeypatch):
    def prepare(regression, *, receipt_dataset='Synthetic'):
        rows = np.arange(12)
        targets = rows.astype(float) if regression else np.array(['b', 'a'] * 6)
        panel = Panel(receipt_dataset, rows, rows[:, None, None], targets)
        bundle = tmp_path / 'bundle'
        origin = bundle / 'Synthetic'
        origin.mkdir(parents=True)
        protocol = TSER_VERSION if regression else TSC_VERSION
        development, assessment = tuple(range(8)), (11, 8, 10, 9)
        classes = () if regression else ('b', 'a')
        # A temporal profile need not predict the first development rows out of fold.
        score = (4, 5, 6, 7)
        folds = [dict(fit=(0, 1, 2, 3), score=score, epoch_validation=(2, 3))]
        if not regression:
            folds.append(dict(fit=score, score=(0, 1, 2, 3), epoch_validation=(6, 7)))
        reference = dict(classes=classes, train_sha256='train', split_sha256='split')
        dev_receipt = _write_role(origin / 'development', panel.take(development),
                                  dict(reference, role='development', development=development, inner=folds,
                                       final_epoch_validation=(2, 3)))
        score_receipt = _write_role(origin / 'assessment', panel.take(assessment),
                                    dict(reference, role='assessment', assessment=assessment))
        hashes = dict(dataset='Synthetic', development=digest(canonical_bytes(dev_receipt)),
                      assessment=digest(canonical_bytes(score_receipt)))
        comparison.write_record(bundle / 'seal.json', dict(protocol=protocol, official_test_used=False,
                                                           datasets=[hashes]))

        calls = []

        def fake_evaluate(task, job):
            fold, = job.folds
            calls.append((tuple(fold.fit.rows), tuple(fold.score.rows)))
            strength = .8 if len(calls) % 2 else .6
            if regression:
                field, values = 'predictions', fold.score.target + strength
            else:
                field = 'probabilities'
                values = np.array([[strength, 1 - strength] if label == 'b' else [1 - strength, strength]
                                   for label in fold.score.target])
            return dict(folds=[{'keys': fold.score.rows.tolist(), field: values.tolist()}])

        monkeypatch.setattr(comparison, 'evaluate', fake_evaluate)
        return bundle, calls, assessment

    return prepare


@pytest.mark.parametrize('reuse', [False, True])
def test_rejects_receipts_for_another_dataset_before_evaluating_or_replaying(reuse, sealed_case, tmp_path):
    bundle, calls, _ = sealed_case(False, receipt_dataset='Other')
    output = tmp_path / 'rejected.json'
    saved = tmp_path / 'unused.json' if reuse else None

    with pytest.raises(ProtocolError, match="Development receipt names 'Other', expected 'Synthetic'"):
        comparison.compare(bundle, 'Synthetic', output, reuse_predictions=saved)

    assert not calls
    assert not output.exists()


@pytest.mark.parametrize('regression', [False, True])
def test_cli_replays_same_predictions_without_calling_branches(regression, sealed_case, tmp_path, monkeypatch):
    bundle, calls, assessment = sealed_case(regression)
    original, replay = tmp_path / 'first.json', tmp_path / 'replay.json'
    base = ['--bundle', str(bundle), '--dataset', 'Synthetic']
    assert comparison.main([*base, '--output', str(original)]) == 0
    assert len(calls) == (4 if regression else 6)
    assert calls[-1] == (tuple(range(8)), assessment)

    def fail_evaluate(*args):
        pytest.fail('Replaying saved predictions must not call a branch')

    monkeypatch.setattr(comparison, 'evaluate', fail_evaluate)
    assert comparison.main([*base, '--output', str(replay), '--reuse-predictions', str(original)]) == 0
    source, result = map(comparison.read_record, (original, replay))
    assert not source.pop('reused_branch_predictions')
    assert result.pop('reused_branch_predictions')
    assert result['assessment_keys'] == list(assessment)
    assert result['tuning_keys'] == ([4, 5, 6, 7] if regression else [4, 5, 6, 7, 0, 1, 2, 3])
    assert not result['official_test_used']
    for report in (source, result):
        for method in report['methods']:
            assert method.pop('seconds') >= 0
    assert result == source


@pytest.mark.parametrize(('corruption', 'message'), [
    ('receipt', 'TRAIN comparison inputs'),
    ('checksum', 'invalid prediction checksum'),
    ('missing_predictions', 'Missing saved branch predictions'),
    ('fold_roles', 'fold roles'),
    ('row_order', 'object order'),
    ('fold_count', 'sealed inner folds'),
])
def test_replay_rejects_mismatched_saved_predictions(corruption, message, sealed_case, tmp_path):
    bundle, calls, _ = sealed_case(False)
    output = tmp_path / 'rejected.json'
    original, modified = tmp_path / 'first.json', tmp_path / 'modified.json'
    comparison.compare(bundle, 'Synthetic', original)
    report = comparison.read_record(original)
    payload = report['branch_predictions']
    if corruption == 'receipt':
        report['development_sha256'] = 'another-receipt'
    elif corruption == 'checksum':
        payload['oof'][0][0]['values'][0].reverse()
    elif corruption == 'missing_predictions':
        del report['branch_predictions']
    else:
        if corruption == 'fold_roles':
            for view in payload['oof'][0]:
                view['fitted'].pop()
        elif corruption == 'row_order':
            for view in payload['assessment']:
                view['predicted'].reverse()
                view['values'].reverse()
        else:
            payload['oof'].pop()
        report['branch_predictions_sha256'] = digest(canonical_bytes(payload))
    comparison.write_record(modified, report)
    with pytest.raises(ValueError, match=message):
        comparison.compare(bundle, 'Synthetic', output, reuse_predictions=modified)
    assert len(calls) == 6
    assert not output.exists()
