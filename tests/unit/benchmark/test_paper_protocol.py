import csv
from hashlib import sha256
import json

import pytest

from benchmark.industrial.protocols.paper import LOCK_VERSION, PLAN_VERSION, RECEIPT_VERSION, audit, identity, main
from benchmark.industrial.protocols.paper_archive import read_historical_ucr
from benchmark.industrial.protocols.paper_scores import recompute
from benchmark.industrial.protocols.schema import ProtocolError


@pytest.fixture
def protocol():
    trial = dict(id='one', task='tsc', dataset='Synthetic', source='fixture', release='v1', train_sha256='1' * 64,
                 split_sha256='2' * 64, exposure='unseen', exposure_evidence='fixture is generated',
                 method='typed-dag', method_revision='v1', method_kind='graph', config_sha256='3' * 64,
                 environment_sha256='4' * 64, seed=42, budget={'candidate_limit': 10, 'search_seconds': None})
    plan = dict(version=PLAN_VERSION, cohort='confirmatory', score_role='official_test', trials=[trial])
    return plan, identity(plan)


@pytest.fixture
def score(protocol):
    plan, fingerprint = protocol
    source, prediction = vectors()
    lock = dict(decision_sha256='5' * 64, graph_sha256='6' * 64, score_source_sha256=identity(source))
    locks = dict(version=LOCK_VERSION, plan_sha256=fingerprint, decisions={'one': lock})
    row = dict(version=RECEIPT_VERSION, trial_id='one', plan_sha256=fingerprint,
               trial_sha256=identity(plan['trials'][0]), status='scored', **lock,
               score_role='official_test', predictions_sha256=identity(prediction), metrics={'accuracy': 0.75})
    return row, locks


def vectors():
    return (dict(keys=[0, 1, 2, 3], classes=['a', 'b'], values=['a', 'b', 'b', 'b']),
            dict(keys=[0, 1, 2, 3], classes=['a', 'b'], values=[[1, 0], [0, 1], [.6, .4], [.2, .8]]))


def replay(plan, row, locks, evidence=None, pin=None):
    if evidence is None:
        evidence = {'one': dict(zip(('source', 'prediction'), vectors()))}
    return audit(plan, identity(plan), [row], locks=locks, locks_sha256=identity(locks),
                 evidence=evidence, results_sha256=pin or identity(dict(receipts=[row], evidence=evidence)))


def test_missing_timeout_and_success_are_distinct(protocol, score):
    plan, fingerprint = protocol
    row, locks = score
    assert audit(plan, fingerprint)['coverage']['missing'] == 1
    timed_out = {k: row[k] for k in ('version', 'trial_id', 'plan_sha256', 'trial_sha256')}
    timed_out.update(status='timed_out', reason='candidate budget exhausted')
    assert audit(plan, fingerprint, [timed_out])['coverage']['timed_out'] == 1
    result = replay(plan, row, locks)
    assert result['trials'] == {'one': 'scored'}
    assert result['coverage']['scored'] == 1


@pytest.mark.parametrize('key,wrong,pattern', [
    ('decision_sha256', 'a' * 64, 'locked decision'), ('graph_sha256', 'a' * 64, 'locked decision'),
    ('score_source_sha256', 'a' * 64, 'score source'), ('trial_sha256', 'a' * 64, 'trial binding'),
    ('score_role', 'train_holdout', 'score role'), ('plan_sha256', 'a' * 64, 'receipt version or plan'),
    ('predictions_sha256', None, 'predictions_sha256'), ('metrics', {'accuracy': True}, 'finite and numeric'),
    ('metrics', {'accuracy': -(10 ** 400)}, 'finite and numeric'),
])
def test_refuses_a_mismatched_score(protocol, score, key, wrong, pattern):
    plan, fingerprint = protocol
    row, locks = score
    with pytest.raises(ProtocolError, match=pattern):
        audit(plan, fingerprint, [{**row, key: wrong}], locks=locks, locks_sha256=identity(locks))


def test_requires_independent_pins_and_unique_receipts(protocol, score):
    plan, fingerprint = protocol
    row, locks = score
    with pytest.raises(ProtocolError, match='locked decision'):
        audit(plan, fingerprint, [row])
    with pytest.raises(ProtocolError, match='trusted digest'):
        audit(plan, fingerprint, [row], locks=locks, locks_sha256='0' * 64)
    with pytest.raises(ProtocolError, match='repeated trial'):
        audit(plan, fingerprint, [row, row], locks=locks, locks_sha256=identity(locks))


@pytest.mark.parametrize('exposure', ['seen', 'unknown'])
def test_confirmatory_panel_cannot_upgrade_exposure(protocol, exposure):
    plan, _ = protocol
    plan['trials'][0]['exposure'] = exposure
    with pytest.raises(ProtocolError, match='confirmatory'):
        audit(plan, identity(plan))


def test_repeated_trial_with_new_id_is_not_new_evidence(protocol):
    plan, _ = protocol
    plan['trials'].append(dict(plan['trials'][0], id='renamed'))
    with pytest.raises(ProtocolError, match='Duplicate trial'):
        audit(plan, identity(plan))


@pytest.mark.parametrize('trial_changes,match', [
    ({'task': 'detection'}, 'plan.trials.*task'),
    ({'task': 'tser', 'method_kind': 'fallback_1nn'}, 'classification procedure'),
    ({'budget': {'candidate_limit': 10, 'search_seconds': 0}}, 'search_seconds must be positive'),
    ({'budget': {'candidate_limit': None, 'search_seconds': None}}, 'requires a declared budget'),
])
def test_rejects_incompatible_trial_contract(protocol, trial_changes, match):
    plan, _ = protocol
    plan['trials'][0].update(trial_changes)
    with pytest.raises(ProtocolError, match=match):
        audit(plan, identity(plan))


def test_rejects_paired_methods_on_different_splits(protocol):
    plan, _ = protocol
    other = dict(plan['trials'][0], id='two', method='control', split_sha256='9' * 64)
    plan['trials'].append(other)
    with pytest.raises(ProtocolError, match='Inconsistent dataset binding'):
        audit(plan, identity(plan))


@pytest.mark.parametrize('lock_change,message', [
    ({'plan_sha256': '0' * 64}, 'do not belong'),
    ({'decisions': {'unknown': {}}}, 'Lock for unknown trial'),
])
def test_pinned_locks_cannot_change_plan_or_trial(protocol, score, lock_change, message):
    plan, fingerprint = protocol
    row, locks = score
    locks.update(lock_change)
    with pytest.raises(ProtocolError, match=message):
        audit(plan, fingerprint, [row], locks=locks, locks_sha256=identity(locks))


def test_baseline_requires_explicit_null_graph(protocol, score):
    plan, _ = protocol
    plan['trials'][0]['method_kind'] = 'baseline'
    fingerprint = identity(plan)
    row, locks = score
    locks['plan_sha256'] = fingerprint
    locks['decisions']['one']['graph_sha256'] = None
    row.update(plan_sha256=fingerprint, trial_sha256=identity(plan['trials'][0]))
    del row['graph_sha256']
    with pytest.raises(ProtocolError, match='must be explicit'):
        audit(plan, fingerprint, [row], locks=locks, locks_sha256=identity(locks))
    row['graph_sha256'] = None
    assert replay(plan, row, locks)['coverage']['scored'] == 1


def test_rejects_changed_metric_even_if_copied_export_was_repinned(protocol, score):
    plan, _ = protocol
    row, locks = score
    row['metrics']['accuracy'] = .85
    with pytest.raises(ProtocolError, match='recomputed'):
        replay(plan, row, locks)


def test_requires_original_scores_and_rejects_substituted_probabilities(protocol, score):
    plan, fingerprint = protocol
    row, locks = score
    with pytest.raises(ProtocolError, match='evidence'):
        audit(plan, fingerprint, [row], locks=locks, locks_sha256=identity(locks))
    source, prediction = vectors()
    evidence = {'one': dict(source=source, prediction=prediction)}
    pin = identity(dict(receipts=[row], evidence=evidence))
    prediction['values'][0] = [.99, .01]
    with pytest.raises(ProtocolError, match='prediction digest'):
        replay(plan, row, locks, evidence)
    row['predictions_sha256'] = identity(prediction)
    with pytest.raises(ProtocolError, match='trusted digest'):
        replay(plan, row, locks, evidence, pin)


def test_replay_recreates_identical_table_without_models(protocol, score, tmp_path, capsys):
    plan, fingerprint = protocol
    row, locks = score
    evidence = {'one': dict(zip(('source', 'prediction'), vectors()))}
    pin = identity(dict(receipts=[row], evidence=evidence))
    for name, payload in dict(plan=plan, locks=locks, receipts=[row], evidence=evidence).items():
        (tmp_path / name).write_text(json.dumps(payload), encoding='utf8')
    args = ['check', str(tmp_path / 'plan'), '--plan-sha256', fingerprint, '--locks', str(tmp_path / 'locks'),
            '--locks-sha256', identity(locks), '--receipts', str(tmp_path / 'receipts'),
            '--evidence', str(tmp_path / 'evidence'), '--results-sha256', pin]
    main(args)
    text = capsys.readouterr().out
    assert json.loads(text)['verified_metrics'] == {'one': {'accuracy': .75}}
    main(args)
    assert capsys.readouterr().out == text
    row['metrics']['accuracy'] = .85
    (tmp_path / 'receipts').write_text(json.dumps([row]), encoding='utf8')
    with pytest.raises(SystemExit):
        main(args)
    assert not capsys.readouterr().out

    row['metrics']['accuracy'] = 10 ** 400
    (tmp_path / 'receipts').write_text(json.dumps([row]), encoding='utf8')
    args[-1] = identity(dict(receipts=[row], evidence=evidence))
    with pytest.raises(SystemExit) as error:
        main(args)
    captured = capsys.readouterr()
    assert error.value.code == 2 and not captured.out
    assert 'finite and numeric' in captured.err


@pytest.mark.parametrize('change', [
    {'keys': [1, 0, 2, 3]}, {'keys': [0, 1, 1, 3]}, {'keys': [0, False, 2, 3]},
    {'classes': ['b', 'a']}, {'values': [[.3, .5]] * 4}, {'values': [[1.1, -.1]] * 4},
    {'values': [[float('nan'), 0]] * 4}, {'values': [[1, 0]]},
])
def test_replay_rejects_misaligned_or_invalid_probabilities(change):
    source, prediction = vectors()
    with pytest.raises(ProtocolError):
        recompute('tsc', source, {**prediction, **change})


def test_reproduces_secondary_metrics_and_point_errors():
    values = recompute('tsc', *vectors())
    assert values['balanced_accuracy'] == pytest.approx(5 / 6)
    assert values['log_loss'] == pytest.approx(0.2848585707970912)
    source = dict(keys=[1, 2], values=[3, 4])
    prediction = dict(keys=[1, 2], values=[0, 0])
    assert recompute('tser', source, prediction) == {'rmse': pytest.approx(12.5 ** .5)}
    assert recompute('tsf', source, prediction)['mae'] == 3.5


def test_locks_bind_source_and_results_cover_exactly_the_successes(protocol, score):
    plan, _ = protocol
    row, locks = score
    with pytest.raises(ProtocolError, match='exactly'):
        replay(plan, row, locks, {})
    source, prediction = vectors()
    source['values'][0] = 'b'
    with pytest.raises(ProtocolError, match='source digest'):
        replay(plan, row, locks, {'one': dict(source=source, prediction=prediction)})


def test_cli_checks_pinned_plan_and_refuses_changed_bytes(tmp_path, protocol, capsys):
    plan, fingerprint = protocol
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(plan), encoding='utf-8')
    args = ['check', str(path), '--plan-sha256', fingerprint]
    main(args)
    assert json.loads(capsys.readouterr().out)['trials'] == {'one': 'missing'}

    plan['trials'][0]['seed'] = 123
    path.write_text(json.dumps(plan), encoding='utf-8')
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    assert 'trusted digest' in capsys.readouterr().err


def test_unscored_receipt_cannot_contribute_metrics(protocol, score):
    plan, fingerprint = protocol
    row, _ = score
    failed = {key: row[key] for key in ('version', 'trial_id', 'plan_sha256', 'trial_sha256')}
    failed.update(status='failed')
    with pytest.raises(ProtocolError, match='reason'):
        audit(plan, fingerprint, [failed])
    failed.update(reason='synthetic failure', metrics={'accuracy': 0.75})
    with pytest.raises(ProtocolError, match='cannot contribute metrics'):
        audit(plan, fingerprint, [failed])


@pytest.mark.parametrize('index,value,match', [
    (0, 'not a dataset ID', 'dataset ID'),
    (1, 'TRAIN', 'split or receipt origin'),
    (2, 'n/a', 'accuracy or object count'),
    (2, 'NaN', 'accuracy or object count'),
    (3, '0', 'accuracy or object count'),
    (4, 'unknown', 'split or receipt origin'),
    (5, 'not a digest', 'fingerprint'),
    (6, '', 'missing or surplus field'),
])
def test_archive_rejects_invalid_rows_even_when_file_is_pinned(tmp_path, index, value, match):
    path = tmp_path / 'report.csv'
    row = ['Synthetic', 'official_TEST', '0.75', '12', 'prior', '1' * 64, '2' * 64]
    row[index] = value
    header = 'dataset,split,accuracy,test_objects,test_source,graph_sha256,test_sha256\n'
    payload = (header + ','.join(row) + '\n').encode()
    path.write_bytes(payload)
    with pytest.raises(ProtocolError, match=match):
        read_historical_ucr(path, sha256(payload).hexdigest())


def test_archive_rejects_duplicate_rows_even_with_a_trusted_file_digest(tmp_path):
    path = tmp_path / 'report.csv'
    header = 'dataset,split,accuracy,test_objects,test_source,graph_sha256,test_sha256\n'
    row = f"Synthetic,official_TEST,0.75,12,prior,{'1' * 64},{'2' * 64}\n"
    payload = (header + row + row).encode()
    path.write_bytes(payload)
    with pytest.raises(ProtocolError, match='unique dataset rows'):
        read_historical_ucr(path, sha256(payload).hexdigest())


def test_two_historical_contexts_are_read_without_any_data_loader(tmp_path, capsys):
    path = tmp_path / 'report.csv'
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['dataset', 'split', 'accuracy', 'test_objects', 'test_source', 'graph_sha256', 'test_sha256'])
        for n in range(78):
            writer.writerow([f'Synthetic{n}', 'official_TEST', 0.75, 12, 'prior' if n < 20 else 'new',
                             '1' * 64, '2' * 64])
    expected = sha256(path.read_bytes()).hexdigest()

    main(['archive', str(path), '--sha256', expected])

    assert '"prior": 20' in capsys.readouterr().out
    assert len(read_historical_ucr(path, expected)) == 78
    path.write_bytes(path.read_bytes().replace(b'0.75', b'0.76', 1))
    with pytest.raises(ProtocolError, match='trusted digest'):
        read_historical_ucr(path, expected)
