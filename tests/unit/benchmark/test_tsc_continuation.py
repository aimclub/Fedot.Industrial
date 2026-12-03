from copy import deepcopy
from hashlib import sha256

import pytest

from benchmark.industrial.experiments.supervised_pilot import tsc_continuation as continuation
from benchmark.industrial.experiments.supervised_pilot.execution import read_record, write_record
from benchmark.industrial.experiments.supervised_pilot.search_journal import SearchJournal
from benchmark.industrial.experiments.supervised_pilot.tsc_space_v3 import TscSpace
from benchmark.industrial.experiments.supervised_pilot.tsc_v3_search import run_search
from fedot_ind.core.optimizer.evaluation.contracts import ExecutionError, ExecutionResult, ExecutionStatus

OLD = 'a' * 64
NEW = 'b' * 64
BINDING = dict(dataset='Fixture', development_sha256='e' * 64, train_sha256='d' * 64,
               classes=['up', 'down'], recipes={}, accelerator={})
SPACE = TscSpace(1, 24)


def execute(output, *, budget, runtime=OLD, fail_call=None):
    log = []

    def batch(graphs, persist):
        outputs = []
        for graph in graphs:
            log.append(graph.key)
            if len(log) == fail_call:
                row = ExecutionResult(graph.key, ExecutionStatus.TIMED_OUT, 1.,
                                      error=ExecutionError('Timeout', 'injected test failure'))
            else:
                value = int(sha256(graph.key.encode()).hexdigest()[:10], 16) / 16**10
                row = ExecutionResult(graph.key, ExecutionStatus.SUCCEEDED, 0., {'loss': value})
                persist(row)
            outputs.append(row)
        return tuple(outputs)
    journal = SearchJournal(output / 'checkpoint', runtime)
    return run_search(SPACE, output, journal, seed=42, binding=BINDING, batch=batch, budget=budget), log


def source_plan(source, count):
    snapshot = continuation.export_prefix(source, runtime=OLD, commit=continuation.LEGACY_COMMIT)
    return continuation.plan_continuation(snapshot, snapshot['sha256'], count, NEW, legacy_runtime=OLD,
                                          development_sha256=BINDING['development_sha256'],
                                          train_sha256=BINDING['train_sha256'])


def contents(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}


def test_extension_is_the_same_as_a_fresh_40_generation_search(tmp_path):
    source = tmp_path / 'old'
    assert len(execute(source, budget=30)[1]) == 250
    original = contents(source)
    target, control = tmp_path / 'new', tmp_path / 'control'
    prefix, plan = source_plan(source, 10)
    assert plan['payload']['first_new_generation'] == 31
    assert plan['payload']['reused'] == 250
    assert plan['payload']['new_evaluations'] == 80
    continuation.initialize_continuation(target, prefix, plan)
    result, calls = execute(target, budget=40, runtime=NEW)
    reference, reference_calls = execute(control, budget=40)
    assert calls == reference_calls[250:]
    assert result['status'] == reference['status'] == 'complete'
    assert result['winner'] == reference['winner']
    for generation in range(41):
        name = f'generation-{generation:02d}.json'
        assert contents_for(target / name) == contents_for(control / name)
    continuation.initialize_continuation(target, prefix, plan)
    assert execute(target, budget=40, runtime=NEW)[1] == []
    assert contents(source) == original


def contents_for(path):
    return read_record(path)


def test_retry_retains_both_inherited_and_new_checkpoints(tmp_path):
    source, target = tmp_path / 'old', tmp_path / 'new'
    execute(source, budget=2)
    prefix, plan = source_plan(source, 2)
    continuation.initialize_continuation(target, prefix, plan)
    failed, first = execute(target, budget=4, runtime=NEW, fail_call=3)
    assert failed['status'] == 'incomplete'
    continuation.initialize_continuation(target, prefix, plan)
    complete, again = execute(target, budget=4, runtime=NEW)
    assert complete['status'] == 'complete'
    assert again[0] == first[2]
    assert not set(first[:2]) & set(again)
    assert not set(row['candidate_id'] for group in prefix.generations for row in group) & set(again)


def test_invalid_transition_or_tampered_prefix_is_rejected(tmp_path):
    source = tmp_path / 'old'
    execute(source, budget=1)
    with pytest.raises(ValueError, match='pinned legacy'):
        continuation.export_prefix(source, runtime=OLD, commit='wrong')
    with pytest.raises(ValueError, match='checkpoint binding'):
        continuation.export_prefix(source, runtime=NEW, commit=continuation.LEGACY_COMMIT)
    snapshot = continuation.export_prefix(source, runtime=OLD, commit=continuation.LEGACY_COMMIT)
    with pytest.raises(ValueError, match='not the saved search input'):
        continuation.plan_continuation(snapshot, snapshot['sha256'], 1, NEW, legacy_runtime=OLD,
                                       development_sha256=BINDING['development_sha256'], train_sha256='wrong')
    with pytest.raises(ValueError, match='dependency environment'):
        continuation.plan_continuation(snapshot, snapshot['sha256'], 1, NEW, legacy_runtime=NEW,
                                       development_sha256=BINDING['development_sha256'],
                                       train_sha256=BINDING['train_sha256'])
    corrupted = deepcopy(snapshot['payload'])
    corrupted['generations'][1][0]['parent'] = 'wrong'
    resealed = continuation.seal_record(corrupted)
    with pytest.raises(ValueError, match='graph or parent'):
        continuation.plan_continuation(resealed, resealed['sha256'], 1, NEW, legacy_runtime=OLD,
                                       development_sha256=BINDING['development_sha256'],
                                       train_sha256=BINDING['train_sha256'])
    prefix, plan = source_plan(source, 1)
    with pytest.raises(ValueError, match='outside an existing search'):
        continuation.initialize_continuation(source / 'new', prefix, plan)
    path = (source / 'checkpoint' / 'generation-01'
            / (prefix.generations[1][0]['candidate_id'] + '.json'))
    write_record(path, dict(read_record(path), duration_seconds=10.))
    with pytest.raises(ValueError, match='Legacy checkpoint differs'):
        source_plan(source, 1)


def test_source_fingerprint_rejects_an_unreviewed_evaluator():
    changed = f'{continuation.PILOT_PATH}/runtime.py'

    def git(action, *args):
        if action == 'diff':
            return changed
        return continuation.RUNTIME_FILES[args[0].rsplit('/', 1)[1]]

    continuation.verify_replay_code(git)
    changed = 'fedot_ind/core/other.py'
    with pytest.raises(ValueError, match='outside the attested'):
        continuation.verify_replay_code(git)
