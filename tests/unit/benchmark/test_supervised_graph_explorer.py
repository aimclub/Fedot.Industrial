import json

import pytest

from benchmark.industrial.experiments.supervised_pilot.dag import shared_comparison_graph
from benchmark.industrial.experiments.supervised_pilot.data import canonical_bytes, digest
from benchmark.industrial.experiments.supervised_pilot.space import Branch, Graph, QUANTILE_LOGREG
from benchmark.industrial.experiments.supervised_pilot.suite_explorer import (
    _candidate, _finalist, _generations, _graph_images, main, render,
)
from fedot_ind.tools.supervised_graph_report import PORTABLE_REPORT, main as render_portable


def _history(pools, archives):
    return {'_generations': [{'generation_num': i, 'data': pool} for i, pool in enumerate(pools)],
            'archive_history': archives}


def test_transfer_requires_membership_of_both_generations():
    history = _history([['retain', 'archive-only'], ['retain', 'new']], [['archive-only'], ['archive-only']])
    candidates = {key: {'loss': 0.1} for key in ('retain', 'archive-only', 'new')}
    candidates['failed'] = {'loss': None}
    early, late = _generations(history, [['retain', 'archive-only'], ['new', 'failed']], candidates)
    assert early['advances'] == ['retain']
    assert late['carried'] == ['retain']
    assert late['active'] == ['retain', 'new']
    assert late['archive'] == ['archive-only']
    assert late['advances'] is None


def test_history_cannot_skip_a_successful_new_assessment():
    with pytest.raises(ValueError, match='Inconsistent membership'):
        list(_generations(_history([['first']], [[]]), [['first', 'second']],
                          {key: {'loss': 0.1} for key in ('first', 'second')}))


def test_dag_edges_are_preserved_and_payloads_are_allow_listed():
    graph = shared_comparison_graph()
    row = {'graph': graph.record(), 'candidate_id': graph.key, 'duration_seconds': 0.1,
           'status': 'succeeded', 'value': {'loss': 0.2, 'folds': [{'prediction': [1234]}]}}
    parsed = _candidate(row, structural=True)
    assert parsed == {'graph': graph.record(), 'loss': 0.2, 'seconds': 0.1, 'status': 'succeeded'}
    row['candidate_id'] = 'mismatched-id'
    with pytest.raises(ValueError, match='Graph digest mismatch'):
        _candidate(row, structural=True)


def test_finalist_reads_only_metric_and_verifies_freeze(tmp_path):
    graph = Graph.of([Branch(QUANTILE_LOGREG)])
    record = {'branches': [{'operations': list(QUANTILE_LOGREG), 'parameter': 0}], 'fusion': 'mean'}
    spec = {'model': 'expanded', 'kind': 'graph', 'seed': 42, 'graph': record,
            'sha256': digest(canonical_bytes(record))}
    output = tmp_path / 'official' / 'Coffee' / 'expanded.json'
    output.parent.mkdir(parents=True)
    receipt = {**spec, 'freeze_sha256': 'freeze', 'official_test_used': True, 'test_target': [752],
               'result': {'status': 'succeeded', 'value': {'folds': [{'accuracy': 0.8, 'prediction': [753]}]}}}
    output.write_text(json.dumps(receipt), encoding='utf-8')
    runs = {'expanded': {'42': {'winner': graph.key}}}
    finalist = _finalist(tmp_path, 'Coffee', False, spec, 'freeze', runs)
    assert finalist == {'id': graph.key, 'mode': 'expanded', 'seed': 42, 'metric': 'accuracy',
                        'score': 0.8, 'status': 'succeeded', 'sha256': spec['sha256']}
    with pytest.raises(ValueError, match='does not match the freeze'):
        _finalist(tmp_path, 'Coffee', False, spec, 'different', runs)


def test_embedded_json_cannot_close_the_script_element(tmp_path, monkeypatch):
    data = {'datasets': {}, 'revisions': {'example': '</script>'}, 'freeze': 'sample'}
    monkeypatch.setattr('benchmark.industrial.experiments.supervised_pilot.suite_explorer.build_payload',
                        lambda _: data)
    out = tmp_path / 'evolution.html'
    render(tmp_path, out)
    payload = out.read_text(encoding='utf-8').split('id="evidence">')[1].split('</script>')[0]
    assert '<' not in payload
    assert json.loads(payload) == dict(data, images={}, version=PORTABLE_REPORT)


def test_portable_report_can_be_rebuilt_without_benchmark_receipts(tmp_path, monkeypatch):
    data = {'datasets': {}, 'revisions': {'revision': 'sample'}, 'freeze': 'sample'}
    monkeypatch.setattr('benchmark.industrial.experiments.supervised_pilot.suite_explorer.build_payload',
                        lambda _: dict(data))
    payload = tmp_path / 'evolution.json'
    main(['--receipts', str(tmp_path), '--export-payload', str(payload)])
    direct, portable = tmp_path / 'direct.html', tmp_path / 'portable.html'
    render(tmp_path, direct)
    render_portable(['--payload', str(payload), '--output', str(portable)])
    assert portable.read_bytes() == direct.read_bytes()


def test_render_once_for_a_candidate_seen_across_multiple_runs(monkeypatch):
    graph = shared_comparison_graph()
    run = {'candidates': {graph.key: {'graph': graph.record()}}}
    datasets = {'Coffee': {'runs': {'shared': {'42': run, '123': run}}}}
    seen = []

    def draw(graph, *, dpi):
        seen.append((len(graph.nodes), dpi))
        return b'png'

    monkeypatch.setattr('benchmark.industrial.experiments.supervised_pilot.suite_explorer.render_fedot_graph', draw)
    assert _graph_images(datasets) == {graph.key: 'cG5n'}
    assert seen == [(len(graph.nodes), 90)]
