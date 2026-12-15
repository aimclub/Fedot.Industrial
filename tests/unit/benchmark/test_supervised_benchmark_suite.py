from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot.data import Panel, canonical_bytes, digest
from benchmark.industrial.experiments.supervised_pilot import suite_official, suite_report, suite_tser_reference
from benchmark.industrial.experiments.supervised_pilot import fold_parallelism
from benchmark.industrial.experiments.supervised_pilot.execution import read_record, write_record
from benchmark.industrial.experiments.supervised_pilot.suite_data import Case, combine_official_train, open_official_test
from benchmark.industrial.experiments.supervised_pilot.suite_delivery import export_report, export_test
from benchmark.industrial.experiments.supervised_pilot.suite_official import _read_freeze, _read_model
from benchmark.industrial.experiments.supervised_pilot.suite_structure import _candidate, _proposal_order
from benchmark.industrial.experiments.supervised_pilot.space import Branch, Graph, QUANTILE_LOGREG, RQA_LOGREG
from fedot_ind.core.optimizer.evaluation.contracts import ExecutionStatus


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


def test_tser_scoring_and_reference_parse_the_same_regression_panel(tmp_path):
    name = 'FloodModeling2'
    path = tmp_path / name / f'{name}_TEST.ts'
    path.parent.mkdir()
    raw = b'@timestamps true\n@targetlabel true\n@data\n(1,2),(2,3):4.5\n(1,4),(2,5):6.5\n'
    path.write_bytes(raw)
    panel, source = open_official_test(Case(name, tmp_path, '', ''), tmp_path, (), offset=10)
    assert source == digest(raw)
    np.testing.assert_array_equal(panel.rows, [10, 11])
    np.testing.assert_array_equal(panel.features, [[[2, 3]], [[4, 5]]])
    np.testing.assert_array_equal(panel.target, [4.5, 6.5])
    assert suite_tser_reference._same_ts(name, path, raw, raw)
    assert not suite_tser_reference._same_ts(name, path, raw, raw.replace(b':4.5', b':9.5'))


def test_frozen_strongest_branch_is_bound_to_the_actual_winner_and_holdout():
    first, second = Branch(QUANTILE_LOGREG), Branch(RQA_LOGREG)
    graph = Graph.of((first, second))
    assessment = dict(graph_sha256=graph.key, heldout_train_sha256='holdout',
                      strongest=asdict(second), official_test_used=False)
    assert suite_official._strongest_branch(assessment, graph, 'holdout') == second
    with pytest.raises(ValueError, match='not match'):
        suite_official._strongest_branch(dict(assessment, heldout_train_sha256='stale'), graph, 'holdout')
    stale = dict(assessment, strongest=asdict(Branch(RQA_LOGREG, parameter=1)))
    with pytest.raises(ValueError, match='absent'):
        suite_official._strongest_branch(stale, graph, 'holdout')


@pytest.mark.parametrize(('field', 'value'), [('seed', 123), ('test_sha256', 'other'), ('sha256', 'wrong-graph')])
def test_score_resume_and_rank_reject_mixed_receipts(tmp_path, monkeypatch, field, value):
    case = SimpleNamespace(dataset='Coffee', development='train', assessment='holdout')
    spec = suite_official._model('quantile', 'branch', Branch(QUANTILE_LOGREG), 42)
    frozen_case = dict(dataset='Coffee', development='train', assessment='holdout', recipes={}, models=[spec])
    frozen = dict(cases=[frozen_case])
    sha = digest(canonical_bytes(frozen))
    cache = tmp_path / 'official' / 'Coffee'
    cache.mkdir(parents=True)
    source = tmp_path / 'test-sources.json'
    write_record(source, dict(freeze_sha256=sha, assets={'Coffee': {'sha256': 'test'}}))
    write_record(tmp_path / 'frozen-candidates.json', dict(payload=frozen, sha256=sha))
    row = dict(**spec, freeze_sha256=sha, test_sha256='test', test_rows=2, official_test_used=True,
               result=dict(status='succeeded'))
    write_record(cache / 'quantile.json', {**row, field: value})
    monkeypatch.setattr(suite_official, 'recipes', lambda _: {})
    monkeypatch.setattr(suite_official, 'read_development', lambda *args: pytest.fail('must not fetch data'))
    with pytest.raises(ValueError, match='frozen model'):
        suite_official._score_models(case, frozen_case, tmp_path, cache, sha, {'sha256': 'test'})
    with pytest.raises(ValueError, match='frozen model'):
        suite_report.render(tmp_path, tmp_path / 'report', None, test_sources=source)
    assert not (tmp_path / 'report').exists()


def test_reference_does_not_certify_replaced_train_before_reading_any_test(tmp_path, monkeypatch):
    name = 'FloodModeling2'
    source = tmp_path / name
    source.mkdir()
    (source / f'{name}_TRAIN.ts').write_bytes(b'replacement')
    frozen = dict(version='supervised-suite-freeze@1', cases=[
        dict(dataset=name, train_asset_sha256=digest(b'original')),
    ])
    sha = digest(canonical_bytes(frozen))
    freeze = tmp_path / 'freeze.json'
    write_record(freeze, dict(sha256=sha, payload=frozen))
    write_record(tmp_path / 'test-sources.json', dict(freeze_sha256=sha, assets={
        name: dict(official_train_match=True, path='missing-test.ts', sha256='old'),
    }))
    monkeypatch.setattr(suite_tser_reference, 'TSER', (name,))
    monkeypatch.setattr(suite_tser_reference, '_read', lambda *args: pytest.fail('must not open archive'))
    output = tmp_path / 'verified.json'
    suite_tser_reference.verify(freeze, tmp_path, tmp_path, output)
    row, = read_record(output)['rows']
    assert row['compatible'] is False
    assert 'TRAIN bytes' in row['reason']


def test_fold_parity_checks_objective_even_when_predictions_match():
    def run(loss):
        return dict(candidates=[dict(candidate_id='a', status=ExecutionStatus.SUCCEEDED, graph=dict(branches=[]),
                                     value=dict(loss=loss, folds=[
                                         dict(keys=[1], predictions=[0.], training=[]),
                                         dict(keys=[2], predictions=[0.], training=[]),
                                     ]))])

    assert fold_parallelism.compare(run(0.), run(0.))['equivalent']
    drift = fold_parallelism.compare(run(0.), run(.0009))
    assert drift['predictions_match'] == [True]
    assert not drift['equivalent']
