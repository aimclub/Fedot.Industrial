import json
from dataclasses import replace

import numpy as np
import pytest

from benchmark.industrial.protocols.paper import identity
from benchmark.industrial.protocols.paper_c50 import C50Profile, C50Receipt, measure_c50, raw_batch_key
from benchmark.industrial.protocols.paper_scalar_reference import (
    CLOCK_VERSION, SCALAR_OBJECTIVE, ReferencePolicy, read_scalar_history, scalar_reference,
)
from benchmark.industrial.protocols.schema import ProtocolError


REVISION = 'c' * 64


def _profile(batch, *, device='cpu'):
    return C50Profile(device, REVISION, raw_batch_key(batch), len(batch), 1, 2)


def _batch():
    return np.arange(6, dtype=np.float32).reshape(2, 1, 3)


def test_c50_times_raw_to_host_predictions_after_warmup_and_cuda_sync():
    batch = _batch()
    events, now = [], 0
    runtimes = iter((18, 6, 9))

    def clock():
        events.append('clock')
        return now

    def sync(device):
        nonlocal now
        assert device == 'cuda:2'
        events.append('sync')
        now += 1

    def predict(raw):
        nonlocal now
        events.append('predict')
        np.testing.assert_array_equal(raw, batch)
        assert not raw.flags.writeable
        now += next(runtimes)
        return raw.sum(axis=2)

    profile = _profile(batch, device='cuda:2')
    receipt = measure_c50(profile, batch, predict, history_sha256='a' * 64, graph_sha256='b' * 64,
                          clock=clock, synchronize=sync)
    assert events == ['clock'] + ['sync', 'clock', 'predict', 'sync', 'clock'] * 3 + ['clock']
    assert receipt.samples_ns == (7, 10)
    assert receipt.c50_ns == 8.5
    assert receipt.charge_ns == 39
    assert receipt.profile_sha256 == profile.key


def test_c50_rejects_mismatched_batch_before_prediction_and_invalid_output():
    batch = _batch()
    profile = _profile(batch)

    def unexpected(_):
        pytest.fail('must pin the raw input first')

    args = dict(history_sha256='a' * 64, graph_sha256='b' * 64)
    for wrong in (batch + 1, batch.astype('float64'), batch.reshape(2, 3), batch[:1]):
        with pytest.raises(ProtocolError, match='frozen C50 profile'):
            measure_c50(profile, wrong, unexpected, **args)
    with pytest.raises(ProtocolError, match='sample axis'):
        measure_c50(profile, batch, lambda _: np.zeros((1, 2)), **args)
    with pytest.raises(ProtocolError, match='went backwards'):
        measure_c50(profile, batch, lambda raw: raw, clock=iter((2, 1)).__next__, **args)
    with pytest.raises(ProtocolError, match='sum of its samples'):
        C50Receipt('a' * 64, 'b' * 64, profile.key, (2, 3), 4)


def _write(directory, name, value):
    (directory / name).write_text(json.dumps(value), encoding='utf-8')


def _saved_history(directory):
    batches = (
        (('fast', .20), ('equal-1', .15), ('equal-2', .15), ('dominated', .25), ('elite', .10)),
        (('partial-success', .05), ('timeout', None)),
    )
    ids, steps, packets = {}, [], []
    for index, batch in enumerate(batches):
        rows = []
        for label, loss in batch:
            graph = {'graph': label}
            ids[label] = identity(graph)
            rows.append(dict(graph=graph, candidate_id=ids[label], status='succeeded' if loss is not None else 'timed_out',
                             value=dict(loss=loss) if loss is not None else None, duration_seconds=10_000))
        steps.append(dict(index=index, candidates=len(rows), evaluated=len(rows) - index,
                          status='incomplete' if index else 'complete'))
        packets.append(dict(index=index, available_ns=10 + index * 6, generation_sha256=identity(rows)))
        _write(directory, f'generation-{index:02d}.json', rows)
    summary = dict(official_test_used=False, generations=4, status='incomplete', steps=steps,
                   development_sha256='d' * 64, train_sha256='e' * 64, runtime_sha256=REVISION,
                   winner={'graph_sha256': ids['elite']},
                   scalar_clock=dict(version=CLOCK_VERSION, objective=SCALAR_OBJECTIVE, wall_ns=25, packets=packets))
    _write(directory, 'search.json', summary)
    # Deliberately limited archive. The reference does not use this file.
    _write(directory, 'opt_history.json', {'archive_history': [ids['elite']]})
    return summary, ids


def _receipts(history, profile, ids):
    return {name: C50Receipt(history.key, ids[name], profile.key, (latency,) * 2, 2 * latency + 1)
            for name, latency in (
                ('fast', 1), ('equal-1', 2), ('equal-2', 2), ('dominated', 2), ('elite', 4), ('partial-success', 3),
    )}


def test_scalar_reference_uses_full_history_with_ties_and_respects_horizon(tmp_path):
    summary, ids = _saved_history(tmp_path)
    history = read_scalar_history(tmp_path, identity(summary))
    profile = _profile(_batch())
    receipts = _receipts(history, profile, ids)
    policy = ReferencePolicy(horizon_ns=28, max_loss=.20, max_c50_ns=2, profile=profile)
    report = scalar_reference(history, policy, policy.key, reversed(tuple(receipts.values())))
    equal_ids = sorted((ids['equal-1'], ids['equal-2']))
    assert [point.graph_sha256 for point in report.front] == [ids['fast'], *equal_ids]
    assert [point.charged_available_ns for point in report.charged_points] == [13, 18, 23, 28]
    assert report.winner.graph_sha256 == equal_ids[0]
    assert report.standalone_winner.graph_sha256 == ids['elite']
    assert report.archive_scores_in_budget == 6 and report.standalone_scores_in_budget == 5
    assert report.standalone_wall_ns == 25 and report.search_status == 'incomplete'
    assert dict(report.counts_by_status) == {'succeeded': 6, 'timed_out': 1}

    late = replace(policy, horizon_ns=50, max_c50_ns=3)
    report = scalar_reference(history, late, late.key, receipts.values())
    assert report.winner.graph_sha256 == ids['partial-success']
    assert report.standalone_winner.graph_sha256 == ids['elite']


def test_missing_probe_is_not_an_empty_feasible_set_and_post_budget_probe_is_optional(tmp_path):
    summary, ids = _saved_history(tmp_path)
    history = read_scalar_history(tmp_path, identity(summary))
    profile = _profile(_batch())
    receipts = _receipts(history, profile, ids)
    policy = ReferencePolicy(horizon_ns=18, max_loss=0, max_c50_ns=1, profile=profile)
    report = scalar_reference(history, policy, policy.key, (receipts['fast'],))
    assert report.missing_c50_for == ids['equal-1'] and report.front is None and report.winner is None
    report = scalar_reference(history, policy, policy.key, (receipts['equal-1'], receipts['fast']))
    assert report.front == () and report.missing_c50_for is None
    zero = replace(policy, horizon_ns=10)
    report = scalar_reference(history, zero, zero.key, ())
    assert report.front == () and report.archive_scores_in_budget == 5


@pytest.mark.parametrize('bad_receipt', ['profile_sha256', 'history_sha256', 'graph_sha256', 'samples_ns', 'duplicate'])
def test_reference_does_not_mix_receipts(tmp_path, bad_receipt):
    summary, ids = _saved_history(tmp_path)
    history = read_scalar_history(tmp_path, identity(summary))
    profile = _profile(_batch())
    policy = ReferencePolicy(horizon_ns=30, max_loss=.2, max_c50_ns=2, profile=profile)
    receipt = _receipts(history, profile, ids)['fast']
    with pytest.raises(ProtocolError, match='independent pin'):
        scalar_reference(history, policy, 'bad pin', (receipt,))
    receipts = (receipt, receipt) if bad_receipt == 'duplicate' else (
        replace(receipt, **{bad_receipt: (1,) if bad_receipt == 'samples_ns' else 'f' * 64}),)
    with pytest.raises(ProtocolError, match='one matching C50 receipt'):
        scalar_reference(history, policy, policy.key, receipts)


@pytest.mark.parametrize(('damage', 'message'), [
    ('remove-clock', 'recorded scalar wall clock'),
    ('backwards-clock', 'ordered within the attempt'),
    ('different-graph', 'differs from the terminal receipt'),
    ('extra-packet', 'unaccounted packets'),
    ('missing-packet-clock', 'Missing packet clock'),
    ('wrong-count', 'do not cover'),
])
def test_history_rejects_incompatible_or_incomplete_evidence(tmp_path, damage, message):
    summary, _ = _saved_history(tmp_path)
    if damage == 'remove-clock':
        summary.pop('scalar_clock')
    elif damage == 'backwards-clock':
        summary['scalar_clock']['packets'][1]['available_ns'] = 1
    elif damage == 'different-graph':
        _write(tmp_path, 'generation-00.json', [{'graph': 'tampered'}])
    elif damage == 'extra-packet':
        _write(tmp_path, 'generation-02.json', [])
    elif damage == 'missing-packet-clock':
        summary['scalar_clock']['packets'].pop()
    else:
        summary['steps'][0]['evaluated'] = 2
    _write(tmp_path, 'search.json', summary)
    with pytest.raises(ProtocolError, match=message):
        read_scalar_history(tmp_path, identity(summary))


def test_scalar_search_saves_clock_and_all_synthetic_batch_outcomes(tmp_path):
    from benchmark.industrial.experiments.supervised_pilot.search_journal import SearchJournal
    from benchmark.industrial.experiments.supervised_pilot.tsc_space_v3 import TscSpace
    from benchmark.industrial.experiments.supervised_pilot.tsc_v3_search import run_search
    from fedot_ind.core.optimizer.evaluation.contracts import ExecutionError, ExecutionResult, ExecutionStatus

    space = TscSpace(1, 24)
    journal = SearchJournal(tmp_path / 'checkpoint', REVISION)
    profile = dict(development_sha256='d' * 64, train_sha256='e' * 64)

    def batch(graphs, persist):
        results = [ExecutionResult(graph.key, ExecutionStatus.SUCCEEDED, 0., {'loss': .25}) for graph in graphs[1:]]
        for result in results:
            persist(result)
        failure = ExecutionResult(graphs[0].key, ExecutionStatus.TIMED_OUT, 0., error=ExecutionError('Fake', 'Timeout'))
        return (failure, *results)

    args = dict(seed=42, binding=profile, batch=batch, budget=1, capture_scalar_clock=True)
    summary = run_search(space, tmp_path, journal, **args, clock_ns=iter((100, 130, 165)).__next__)
    saved = read_scalar_history(tmp_path, identity(summary))
    assert summary['winner'] is None and len(saved.outcomes) == len(space.initial())
    assert sum(row.loss is not None for row in saved.outcomes) == len(space.initial()) - 1
    assert saved.wall_ns == 65 and {row.available_ns for row in saved.outcomes} == {30}
    with pytest.raises(ValueError, match='fresh, uninterrupted'):
        run_search(space, tmp_path, journal, **args)
    with pytest.raises(ValueError, match='Checkpoint is incompatible'):
        run_search(space, tmp_path, journal, **dict(args, capture_scalar_clock=False))
    assert read_scalar_history(tmp_path, identity(summary)) == saved
