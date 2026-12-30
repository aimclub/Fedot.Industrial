from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmark.industrial.experiments.supervised_pilot import suite_official, suite_report, suite_search
from benchmark.industrial.experiments.supervised_pilot.data import canonical_bytes, digest
from benchmark.industrial.experiments.supervised_pilot.execution import write_record
from benchmark.industrial.experiments.supervised_pilot.protocol import search_space_version
from benchmark.industrial.experiments.supervised_pilot.receipt_binding import require_binding
from benchmark.industrial.experiments.supervised_pilot.space import Branch, Graph, QUANTILE_RIDGE


@pytest.mark.parametrize('bad', [
    {'seed': True, 'graph': {'ops': ['ridge']}},
    {'seed': 1, 'graph': {'ops': ['rf']}},
    {'seed': 1},
    [],
])
def test_binding_rejects_mismatches_without_coercion(bad):
    with pytest.raises(ValueError, match='not bound'):
        require_binding(bad, {'seed': 1, 'graph': {'ops': ['ridge']}}, 'not bound')


def test_binding_accepts_json_round_trip_and_extra_fields():
    require_binding({'graph': {'ops': ['ridge']}, 'status': 'complete'},
                    {'graph': {'ops': ('ridge',)}}, 'not bound')


def test_binding_rejects_non_finite_data():
    with pytest.raises(ValueError, match='not bound'):
        require_binding({'config': {'C': float('nan')}}, {'config': {'C': 1.0}}, 'not bound')


@pytest.fixture
def suite_receipt(monkeypatch):
    case = SimpleNamespace(dataset='synthetic', development='frozen-dev', regression=True)
    decision = {'recipes': {}}
    monkeypatch.setattr(suite_search, 'recipes', lambda _: decision)
    session = Mock(side_effect=AssertionError('An archived attempt must not start a search'))
    monkeypatch.setattr(suite_search, 'DaskEvaluationSession', session)
    receipt = dict(dataset=case.dataset, seed=42, development_sha256=case.development,
                   search_space=search_space_version(regression=True, expanded=True),
                   official_test_used=False, recipes_sha256=digest(canonical_bytes(decision)))
    return case, receipt


@pytest.mark.parametrize('status', ['complete', 'incomplete'])
def test_bound_attempt_is_preserved_without_starting_search(tmp_path, suite_receipt, status):
    case, receipt = suite_receipt
    expected = dict(receipt, status=status)
    write_record(tmp_path / 'search.json', expected)

    assert suite_search.search_one(case, tmp_path, 'expanded', 42, 'unused') == expected


@pytest.mark.parametrize('changes', [
    {'seed': 123}, {'development_sha256': 'other'}, {'recipes_sha256': 'other'},
    {'search_space': 'other'}, {'official_test_used': 0}, {'status': 'running'},
])
def test_search_rejects_wrong_binding_or_status(tmp_path, suite_receipt, changes):
    case, receipt = suite_receipt
    write_record(tmp_path / 'search.json', {**receipt, 'status': 'complete', **changes})

    with pytest.raises(ValueError, match='Saved search does not match'):
        suite_search.search_one(case, tmp_path, 'expanded', 42, 'unused')


def test_incomplete_search_does_not_reuse_an_old_assessment(tmp_path):
    write_record(tmp_path / 'assessment.json', {'result': 'stale'})
    assert suite_search.assess_one(None, tmp_path, {'status': 'incomplete'}) is None


@pytest.mark.parametrize('status,expected_score', [('incomplete', None), ('complete', 0.75)])
def test_report_uses_holdout_assessment_only_for_a_complete_search(tmp_path, status, expected_score, monkeypatch):
    monkeypatch.setattr(suite_report, 'DATASETS', ('synthetic',))
    path = tmp_path / 'quality' / 'synthetic' / '42' / 'control'
    path.mkdir(parents=True)
    write_record(path / 'search.json', {'status': status, 'generations': [{'evaluated': 3}]})
    write_record(path / 'assessment.json', {
        'results': [{'candidate_id': 'winner', 'status': 'succeeded',
                     'value': {'folds': [{'balanced_accuracy': 0.75, 'log_loss': 0.25}]}}],
    })

    paired, _, _ = suite_report._experiment(tmp_path)
    row, = (item for item in paired if (item['seed'], item['arm']) == (42, 'control'))
    assert row['status'] == status
    assert row['evaluated'] == 3
    assert row['heldout_metric'] == expected_score
    assert row['heldout_secondary'] == (None if expected_score is None else 0.25)


def test_cached_assessment_is_bound_to_winner_and_holdout(tmp_path, suite_receipt):
    case, receipt = suite_receipt
    case.assessment = 'frozen-holdout'
    graph = Graph.of([Branch(QUANTILE_RIDGE)])
    result = dict(receipt, status='complete', winner=dict(graph=asdict(graph), graph_sha256=graph.key))
    cached = dict(graph_sha256=graph.key, official_test_used=False, heldout_train_sha256=case.assessment)
    path = tmp_path / 'assessment.json'
    write_record(path, cached)
    assert suite_search.assess_one(case, tmp_path, result) == cached

    write_record(path, dict(cached, heldout_train_sha256='another-holdout'))
    with pytest.raises(ValueError, match='Saved assessment differs'):
        suite_search.assess_one(case, tmp_path, result)


def test_official_failed_result_is_terminal_but_must_match_test_and_graph():
    spec = dict(model='ridge', kind='branch', graph={'operations': ('ridge',)}, sha256='winner', seed=42)
    row = dict(spec, result={'status': 'failed'}, freeze_sha256='freeze', test_sha256='test',
               official_test_used=True)
    suite_official.check_score_receipt(row, spec, 'freeze', 'test')
    for changed in (dict(row, result={'status': 'pending'}), dict(row, test_sha256='other'),
                    dict(row, graph={'operations': ['rf']})):
        with pytest.raises(ValueError, match='Official result'):
            suite_official.check_score_receipt(changed, spec, 'freeze', 'test')
    with pytest.raises(ValueError, match='Official result'):
        suite_official.check_score_receipt(row, None, 'freeze', 'test')
