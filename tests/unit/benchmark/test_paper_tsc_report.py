import csv
from hashlib import sha256
import json
from math import log

import pytest

from benchmark.industrial.protocols.paper import LOCK_VERSION, PLAN_VERSION, RECEIPT_VERSION, identity
from benchmark.industrial.protocols.paper_archive import HistoricalUcrRow
from benchmark.industrial.protocols.paper_tsc_controls import (
    FALLBACK_METHOD, GRAPH, LOCAL_MANTIS, PAPER_TABLES, PUBLISHED_MANTIS, local_controls,
)
from benchmark.industrial.protocols.paper_tsc_report import EVIDENCE_VERSION, build_report, main, published_mantis
from benchmark.industrial.protocols.paper_ucr import FALLBACK, PREPROCESSING, VARIABLE_LENGTH
from benchmark.industrial.protocols.paper_ucr_catalog import (
    HISTORICAL_EXPOSURE, UCR2018_DATASETS, UCR2018_TS_ARCHIVE_SHA256,
)
from benchmark.industrial.protocols.schema import ProtocolError


@pytest.fixture
def seal():
    return dict(official_test_used=False, archive_sha256=UCR2018_TS_ARCHIVE_SHA256,
                preprocessing=PREPROCESSING, variable_length=VARIABLE_LENGTH, datasets=[
                    dict(dataset=name, method='1nn_euclidean' if name in FALLBACK else 'evolution',
                         development='d' * 64, train_sha256=identity(name), source_rows=6,
                         processed_length=VARIABLE_LENGTH, classes={'2': 2, '10': 2, '1': 2})
                    for name in sorted(UCR2018_DATASETS)
                ])


def _trial(name, method, seed=42):
    control = local_controls().get(method)
    graph = method == GRAPH
    return dict(id=f'{name}:{method}:{seed}', task='tsc', source='ucr', release='UCR2018', dataset=name,
                method=method, method_kind='graph' if graph else control['kind'], seed=seed,
                exposure='seen' if name in HISTORICAL_EXPOSURE else 'unknown', exposure_evidence='frozen inventory',
                method_revision='graph-v1' if graph else control['revision'],
                config_sha256='3' * 64 if graph else control['config_sha256'],
                train_sha256=identity(name), split_sha256='2' * 64, environment_sha256='4' * 64,
                budget=dict(candidate_limit=10 if graph else None, search_seconds=None))


def _envelope(trials, values, *, class_order=('1', '10', '2'), tamper_lock=None):
    plan = dict(version=PLAN_VERSION, cohort='exploratory', score_role='official_test', trials=trials)
    plan_pin = identity(plan)
    locks, rows, evidence = {}, [], {}
    for trial, value in zip(trials, values, strict=True):
        trial_id = trial['id']
        if value is None:
            continue
        receipt = dict(version=RECEIPT_VERSION, trial_id=trial_id, plan_sha256=plan_pin,
                       trial_sha256=identity(trial), status='scored')
        if value == 'timeout':
            rows.append(dict(receipt=dict(receipt, status='timed_out', reason='fixed budget'), classes=None))
            continue
        graph_sha = '6' * 64 if trial['method_kind'] == 'graph' else None
        metrics = value if isinstance(value, dict) else {'accuracy': value}
        offset = tamper_lock(trial) if tamper_lock else 0
        keys = list(range(offset, offset + 10))
        targets = [0] * 8 + [1, 2]
        source = dict(keys=keys, classes=list(class_order), values=[class_order[i] for i in targets])
        guesses = [label if i < round(10 * metrics['accuracy']) else (label + 1) % 3
                   for i, label in enumerate(targets)]
        prediction = dict(keys=keys, classes=list(class_order),
                          values=[[.8 if i == guess else .1 for i in range(3)] for guess in guesses])
        evidence[trial_id] = dict(source=source, prediction=prediction)
        lock = dict(graph_sha256=graph_sha, decision_sha256='5' * 64, score_source_sha256=identity(source))
        locks[trial_id] = lock
        rows.append(dict(receipt=dict(receipt, **lock, score_role='official_test',
                                      predictions_sha256=identity(prediction), metrics=metrics), classes=list(class_order)))
    return dict(version=EVIDENCE_VERSION, plan=plan, locks=dict(version=LOCK_VERSION, plan_sha256=plan_pin,
                                                                decisions=locks), rows=rows, evidence=evidence)


def _report(seal, envelope=None, *, historical=None):
    pins = None if envelope is None else dict(evidence=identity(envelope), plan=identity(envelope['plan']),
                                              locks=identity(envelope['locks']))
    return build_report(seal, identity(seal), {'ACSF1': .7, 'Adiac': .8, 'Fungi': 1.0},
                        evidence=envelope, pins=pins, historical=historical)


def test_published_mantis_does_not_substitute_local_reproduction(seal):
    report = _report(seal)
    a, b = (report['procedures'][key] for key in ('graph_only', 'with_fallback'))
    assert (a[PUBLISHED_MANTIS]['expected'], b[PUBLISHED_MANTIS]['expected']) == (124, 128)
    assert (a[PUBLISHED_MANTIS]['control_covered'], b[PUBLISHED_MANTIS]['control_covered']) == (2, 3)
    assert b['local_controls'][LOCAL_MANTIS]['accuracy']['control_covered'] == 0
    assert b['local_controls'][LOCAL_MANTIS]['accuracy']['mean_delta'] is None


def test_pair_equal_weights_and_distinct_secondary_metrics(seal):
    trials = [_trial(name, method) for name in ('ACSF1', 'Adiac') for method in (GRAPH, LOCAL_MANTIS)]
    envelope = _envelope(trials, [{'accuracy': .9, 'balanced_accuracy': 2 / 3, 'log_loss': -.9 * log(.8) - .1 * log(.1)},
                                  {'accuracy': .8, 'balanced_accuracy': 1 / 3,
                                      'log_loss': -.8 * log(.8) - .2 * log(.1)},
                                  .3, .5])
    report = _report(seal, envelope)['procedures']['graph_only']
    local = report['local_controls'][LOCAL_MANTIS]
    assert report[PUBLISHED_MANTIS]['mean_delta'] == pytest.approx(-15)
    assert local['accuracy']['mean_delta'] == pytest.approx(-5)
    assert local['accuracy']['bootstrap_interval_95'] == pytest.approx([-20, 10])
    assert local['accuracy']['wins'] == local['accuracy']['losses'] == 1
    assert local['balanced_accuracy']['paired'] == local['log_loss']['paired'] == 1
    assert local['log_loss']['wins'] == 1
    assert local['log_loss']['delta_unit'] == 'raw'
    assert local['log_loss']['bootstrap_interval_95'] is None


def test_repeats_must_be_complete_and_match_and_fallback_stays_separate(seal):
    trials = [_trial('ACSF1', GRAPH), _trial('ACSF1', GRAPH, 123), _trial('ACSF1', LOCAL_MANTIS),
              _trial('Adiac', GRAPH), _trial('Adiac', LOCAL_MANTIS, 123),
              _trial('Fungi', FALLBACK_METHOD), _trial('Fungi', LOCAL_MANTIS),
              _trial('Fungi', LOCAL_MANTIS, 123), _trial('Coffee', GRAPH)]
    result = _report(seal, _envelope(trials, [.9, 'timeout', .8, .7, .6, .9, .8, .6, None]))
    a, b = [result['procedures'][key]['local_controls'][LOCAL_MANTIS]['accuracy']
            for key in ('graph_only', 'with_fallback')]
    assert a['paired'] == 0
    assert a['control_only'] == ['ACSF1']
    assert a['incompatible_repeats'] == ['Adiac']
    assert b['paired'] == 1
    assert b['control_mean'] == pytest.approx(.7)
    assert result['local_trial_status'][GRAPH]['ACSF1'][123] == dict(status='timed_out', reason='fixed budget')
    assert result['local_trial_status'][GRAPH]['Coffee'][42] == dict(status='missing')


@pytest.mark.parametrize('trial_changes,match', [
    ({'train_sha256': '9' * 64}, 'sealed UCR'),
    ({'method_revision': 'a' * 40}, 'frozen recipe'),
    ({'config_sha256': 'a' * 64}, 'frozen recipe'),
    ({'method_kind': 'graph', 'budget': dict(candidate_limit=10, search_seconds=None)}, 'frozen recipe'),
    ({'method': PUBLISHED_MANTIS}, 'frozen recipe'),
    ({'method': FALLBACK_METHOD}, 'fallback policy'),
])
def test_rejects_mismatched_trials(seal, trial_changes, match):
    trial = dict(_trial('ACSF1', LOCAL_MANTIS), **trial_changes)
    with pytest.raises(ProtocolError, match=match):
        _report(seal, _envelope([trial], [.8]))


@pytest.mark.parametrize('order,tamper,match', [
    (('1', '2', '10'), None, 'class order'),
    (('1', '10', '2'), lambda row: int(row['method'] == GRAPH), 'evaluation sources'),
])
def test_rejects_incompatible_score_sources(seal, order, tamper, match):
    trials = [_trial('ACSF1', GRAPH), _trial('ACSF1', LOCAL_MANTIS)]
    with pytest.raises(ProtocolError, match=match):
        _report(seal, _envelope(trials, [.8, .9], class_order=order, tamper_lock=tamper))


def test_rejects_mismatched_repeats_and_extra_fallback_repeats(seal):
    graph = _trial('ACSF1', GRAPH)
    differing_repeat = dict(_trial('ACSF1', GRAPH, 123), config_sha256='a' * 64)
    with pytest.raises(ProtocolError, match='different recipes'):
        _report(seal, _envelope([graph, differing_repeat], [.8, .7]))
    with pytest.raises(ProtocolError, match='single deterministic score'):
        _report(seal, _envelope([_trial('Fungi', FALLBACK_METHOD, seed) for seed in (42, 123)], [.8, .7]))


@pytest.mark.parametrize('which', ['evidence', 'plan', 'locks'])
def test_local_evidence_uses_independent_pins(seal, which):
    evidence = _envelope([_trial('ACSF1', GRAPH)], [.8])
    pins = dict(evidence=identity(evidence), plan=identity(evidence['plan']), locks=identity(evidence['locks']))
    pins[which] = '0' * 64
    with pytest.raises(ProtocolError, match='trusted digest'):
        build_report(seal, identity(seal), {}, evidence=evidence, pins=pins)


@pytest.mark.parametrize('metrics,match', [
    ({'accuracy': 1.1}, 'accuracy differs from recomputed'),
    ({'accuracy': .9, 'balanced_accuracy': -0.1}, 'balanced_accuracy differs from recomputed'),
    ({'accuracy': .9, 'log_loss': -0.1}, 'log_loss differs from recomputed'),
])
def test_invalid_metric_ranges_fail_admission(seal, metrics, match):
    with pytest.raises(ProtocolError, match=match):
        _report(seal, _envelope([_trial('ACSF1', GRAPH)], [metrics]))


def test_historical_pair_does_not_change_fresh_coverage(seal):
    historical = [HistoricalUcrRow(name, .8, 24, 'prior', '0' * 64, '1' * 64) for name in HISTORICAL_EXPOSURE]
    result = _report(seal, historical=historical)
    assert result['retrospective']['accuracy']['industrial_covered'] == 78
    assert result['retrospective']['accuracy']['paired'] == 2
    assert result['procedures']['graph_only'][PUBLISHED_MANTIS]['industrial_covered'] == 0
    with pytest.raises(ProtocolError, match='exposure inventory'):
        _report(seal, historical=historical[:-1])


def test_edited_score_cannot_enter_a_comparison_even_in_a_repinned_envelope(seal):
    envelope = _envelope([_trial('Adiac', GRAPH), _trial('Adiac', LOCAL_MANTIS)], [.7, .8])
    envelope['rows'][0]['receipt']['metrics']['accuracy'] = .9
    with pytest.raises(ProtocolError, match='recomputed'):
        _report(seal, envelope)


@pytest.fixture
def published(tmp_path):
    path = tmp_path / 'export.csv'
    header = ('dataset_name', 'model_name', 'metric_name', 'metric_value',
              'split_protocol', 'paper_table', 'source_url')

    def write(*rows):
        with path.open('w', newline='', encoding='utf-8') as output:
            writer = csv.writer(output)
            writer.writerow(header)
            writer.writerows(rows)
        return path, sha256(path.read_bytes()).hexdigest()

    return write


def _published(model='Mantis', value='0.8', source=PAPER_TABLES['18']):
    return ('ACSF1', model, 'accuracy', value, 'standard_ucr', '18', source)


def test_published_export_pin_and_exact_model_name(published):
    path, pin = published(_published(), _published(model='SE-Mantis', value='0.1'))
    assert published_mantis(path, pin) == {'ACSF1': .8}
    with pytest.raises(ProtocolError, match='trusted digest'):
        published_mantis(path, '1' * 64)


@pytest.mark.parametrize('rows', [
    [_published(), _published()], [_published(value='nan')], [_published(source=PAPER_TABLES['19'])],
])
def test_rejects_duplicate_or_invalid_published_rows(published, rows):
    with pytest.raises(ProtocolError, match='incompatible published'):
        published_mantis(*published(*rows))


def test_markdown_cli_requires_all_pins_with_local_evidence(seal, published, tmp_path, capsys):
    seal_file = tmp_path / 'seal.json'
    seal_file.write_text(json.dumps(seal), encoding='utf-8')
    path, pin = published(_published())
    argv = ['--seal', str(seal_file), '--seal-sha256', identity(seal), '--published', str(path),
            '--published-sha256', pin, '--format', 'markdown']
    main(argv)
    report = capsys.readouterr().out
    assert 'Mantis (published reference) | 0/124 | 1/124 | 0 | n/a' in report
    assert 'Local reproduction of the Mantis ICML recipe | 0/128 | 0/128 | 0 | n/a' in report
    with pytest.raises(SystemExit) as exc:
        main([*argv, '--local-evidence', 'not-read.json'])
    assert exc.value.code == 2
