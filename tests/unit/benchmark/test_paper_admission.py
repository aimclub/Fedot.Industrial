from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import paper_admission as gate
from benchmark.industrial.experiments.supervised_pilot import paper_controls
from benchmark.industrial.experiments.supervised_pilot.data import InnerFold, Panel
from benchmark.industrial.protocols.paper import identity
from benchmark.industrial.protocols.schema import ProtocolError


def test_train_only_inventory_and_graphs_do_not_admit_minirocket():
    cases = gate.sources()
    assert list(cases) == ['ACSF1', 'ECG200', 'ArrowHead', 'GunPoint']
    for name, case in cases.items():
        assert case.asset.path.endswith(f'/{name}_TRAIN.tsv')
        fit = SimpleNamespace(features=np.empty(case.shape), target=np.arange(case.shape[0]) % case.classes)
        graphs = gate.admission_graphs(gate.admission_space(SimpleNamespace(fit=fit), range(case.classes)), 42)
        assert [g.requires_cuda for g in graphs] == [True, True, False]
        assert all('minirocket' not in str(g.record()).lower() for g in graphs)
    assert sum(map(len, gate.BATCHES.values())) * len(cases) == 28


@pytest.mark.parametrize('change', [
    dict(keys=[2, 1]), dict(training=[]), dict(training=[dict(device='cpu', optimizer_steps=1)]),
    dict(training=[dict(device='cuda:0', optimizer_steps=0)]), dict(accuracy=.8),
    dict(probabilities=[[1, 1], [0, 1]]), dict(probabilities=[[1, 0], [np.nan, 1]]),
])
def test_bad_worker_trace_predictions_or_score_fail(change):
    source = dict(keys=[1, 2], values=['0', '1'], classes=['0', '1'])
    row = dict(keys=source['keys'], probabilities=[[.8, .2], [.2, .8]], accuracy=1., balanced_accuracy=1.,
               log_loss=-np.log(.8), training=[dict(device='cuda:0', optimizer_steps=1)])
    graph = SimpleNamespace(key='candidate', requires_cuda=True)
    result = SimpleNamespace(candidate_id=graph.key, status=SimpleNamespace(value='succeeded'),
                             duration_seconds=.4, value=dict(folds=[row]))
    assert gate._graph_output(graph, result, source)[0]['keys'] == [1, 2]
    row.update(change)
    with pytest.raises(ProtocolError):
        gate._graph_output(graph, result, source)


def test_control_column_order_must_match_class_names(monkeypatch):
    monkeypatch.setattr('fedot_ind.integration.fedot.extensions.industrial_extension_scope', nullcontext)
    fake = SimpleNamespace(classes_=['1', '0'], fit=lambda x, y: None)
    monkeypatch.setattr(paper_controls, '_check_version', lambda *args: None)
    monkeypatch.setattr(paper_controls, '_legacy', lambda config: fake)
    with pytest.raises(ProtocolError, match='column order'):
        paper_controls.control_predictions('legacy_industrial', SimpleNamespace(features=[], target=[]),
                                           [], ('0', '1'), 42)


@pytest.mark.parametrize('reason', ['operation_unavailable:ValueError', 'budget_exceeded', None])
def test_legacy_records_only_preset_budget_replacements_inside_extension_scope(monkeypatch, reason):
    events = []

    @contextmanager
    def scope():
        events.append('register')
        try:
            yield
        finally:
            events.append('unregister')

    generator = SimpleNamespace(
        name='tabular', fallback_generator_=object() if reason else None,
        budget_diagnostics_=dict(skip_reason=reason, blocked_reasons=('max_samples',), fallback_generator='light'))
    fake = SimpleNamespace(classes_=['0', '1'], generators_=[generator], fit=lambda x, y: events.append('fit'),
                           predict_proba=lambda x: events.append('predict'))
    monkeypatch.setattr('fedot_ind.integration.fedot.extensions.industrial_extension_scope', scope)
    monkeypatch.setattr(paper_controls, '_check_version', lambda *args: None)
    monkeypatch.setattr(paper_controls, '_legacy', lambda config: fake)
    trace = {}
    failure = reason == 'operation_unavailable:ValueError'
    with pytest.raises(ProtocolError, match='Unexpected MKL') if failure else nullcontext():
        paper_controls.control_predictions('legacy_industrial', SimpleNamespace(features=[], target=[]),
                                           [], ('0', '1'), 42, trace=trace)
    if failure:
        assert events == ['register', 'fit', 'unregister'] and not trace
    else:
        assert events == ['register', 'fit', 'predict', 'unregister']
        assert trace['budget_fallbacks'] == (dict(tabular=dict(replacement='light', reasons=['max_samples']))
                                              if reason else {})


def test_retry_scope_does_not_recompute_successful_methods():
    assert gate._methods('controls', 'legacy_industrial') == ('legacy_industrial',)
    assert len(gate._methods('controls', None)) == 3
    with pytest.raises(ProtocolError):
        gate._methods('graphs', 'legacy_industrial')


@pytest.mark.parametrize('failed', [True, False])
def test_export_replay_cannot_train_or_replace_failures(tmp_path, monkeypatch, failed):
    case = gate.sources()['ECG200']
    panel = Panel(case.name, np.arange(6), np.zeros((6, 1, 96)), np.array(['a', 'b'] * 3))
    fold = InnerFold((0, 1, 2, 3), (4, 5), (0, 1), (2, 3))
    item = SimpleNamespace(source=case, panel=panel, classes=('a', 'b'), splits=SimpleNamespace(inner=[fold]))
    monkeypatch.setattr(gate, 'prepare_tsc', lambda *args: item)

    def predict(method, fit, score_features, classes, seed, **kwargs):
        assert tuple(fit.rows) == fold.fit and score_features.shape == (2, 1, 96)
        if failed:
            raise RuntimeError('missing control')
        return [[1, 0], [0, 1]]

    monkeypatch.setattr(gate, 'control_predictions', predict)
    directory = tmp_path / 'case'
    assert gate.run_case(None, directory, case, 'hive', None, {'revision': 'synthetic'}) == (not failed)
    monkeypatch.setattr(gate, 'control_predictions', lambda *args: pytest.fail('unexpected fit during replay'))
    records = {k: gate.read_record(directory / f'{k}.json') for k in ('plan', 'locks', 'receipts', 'evidence')}
    pins = dict(plan=identity(records.pop('plan')), locks=identity(records.pop('locks')), results=identity(records))
    assert gate.replay(directory, pins)['coverage']['failed'] == int(failed)
    records['receipts'][0]['metrics'] = {'accuracy': .9}
    gate.write_record(directory / 'receipts.json', records['receipts'])
    with pytest.raises(ProtocolError):
        gate.replay(directory, pins)
