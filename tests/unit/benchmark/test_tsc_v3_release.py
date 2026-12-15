from copy import deepcopy
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot.data import Panel, _write_role, canonical_bytes, digest
from benchmark.industrial.experiments.supervised_pilot.execution import write_record
from benchmark.industrial.experiments.supervised_pilot.search_journal import SearchJournal
from benchmark.industrial.experiments.supervised_pilot.tsc_v3_campaign import campaign_plan
from benchmark.industrial.experiments.supervised_pilot.tsc_space_v3 import (
    EVOLUTION_GENERATIONS, VERSION, TscGraph, TscSpace, feature_component,
)
from benchmark.industrial.experiments.supervised_pilot.tsc_v3_official import (
    ARCHIVE_ALLOWLIST, SINGLE_SEED_FREEZE, checked_freeze, compare_accuracy, freeze_plan, score_archive, score_locked,
)
from benchmark.industrial.experiments.supervised_pilot.tsc_v3_search import _append_event, run_search
from benchmark.industrial.experiments.supervised_pilot.tsc_v3_ucr import (
    FALLBACK, PREPROCESSING, VARIABLE_LENGTH, hash_archive, load_test,
)
from fedot_ind.core.optimizer.evaluation.contracts import ExecutionError, ExecutionResult, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_stages import StageAttempt

REVISION = 'c' * 64


def test_stage_log_appends_complete_events(tmp_path):
    path = tmp_path / 'dask-events.jsonl'
    stage = StageAttempt('candidate', 'neural', 1, 'worker', ExecutionStatus.SUCCEEDED, .5, 2.5, 8192)
    _append_event(path, 'stage', stage)
    _append_event(path, 'stage', stage)
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    assert len(rows) == 2
    assert all(row['type'] == 'stage' and row['status'] == 'succeeded' and row['queue_seconds'] == .5
               and row['execution_seconds'] == 2.5 and row['accelerator_mib'] == 8192 for row in rows)


def test_run_resumes_only_missing_evaluations_and_records_real_parents(tmp_path):
    from golem.core.optimisers.opt_history_objects.opt_history import OptHistory

    space = TscSpace(1, 24)
    journal = SearchJournal(tmp_path / 'checkpoints', REVISION)
    output = tmp_path / 'run'
    binding = {'development_sha256': 'f' * 64}
    calls = []

    def batch(graphs, persist):
        results = []
        for graph in graphs:
            calls.append(graph.key)
            if len(calls) == 5:
                result = ExecutionResult(graph.key, ExecutionStatus.TIMED_OUT, 1.,
                                         error=ExecutionError('Timeout', 'controlled failure'))
            else:
                result = ExecutionResult(graph.key, ExecutionStatus.SUCCEEDED, 0.,
                                         {'loss': int(graph.key[:6], 16) / 16**6})
                persist(result)
            results.append(result)
        return tuple(results)

    incomplete = run_search(space, output, journal, seed=42, binding=binding, batch=batch)
    assert incomplete['status'] == 'incomplete'
    assert len(incomplete['steps']) == 1
    retry = calls[4]
    result = run_search(space, output, journal, seed=42, binding=binding, batch=batch)
    assert result['status'] == 'complete'
    assert len(result['steps']) == 31
    assert result['steps'][0]['reused'] == 9
    assert calls[10] == retry and len(calls) == 251 and len(set(calls)) == 250
    history = OptHistory.load(output / 'opt_history.json')
    assert len(history.generations) == 31
    mutated = [individual for individual in history.generations[1].data if individual.parent_operator]
    assert mutated and all(item.parent_operator.parent_individuals[0].uid
                           in {parent.uid for parent in history.generations[0].data} for item in mutated)

    def unexpected(*args):
        raise AssertionError('A completed search called the evaluator')

    assert run_search(space, output, journal, seed=42, binding=binding, batch=unexpected) == result
    with pytest.raises(ValueError, match='Checkpoint is incompatible'):
        run_search(space, output, journal, seed=42, binding={'development_sha256': 'wrong'}, batch=unexpected)


def _locked_candidate(graph, seed, loss):
    steps = [dict(index=i, status='complete', carried=2 if i else 0,
                  candidates=8 if i else 10, evaluated=8 if i else 10) for i in range(EVOLUTION_GENERATIONS + 1)]
    return dict(dataset='ECG200', seed=seed, graph_version=VERSION, development_sha256='dev',
                train_sha256='train', official_test_used=False, runtime_sha256=REVISION,
                status='complete', generations=EVOLUTION_GENERATIONS, steps=steps,
                winner=dict(graph=graph.record(), graph_sha256=graph.key, loss=loss),
                accelerator={'device': 'cpu'}, recipes={}, classes=['a', 'b'])


def _seal():
    return dict(official_test_used=False, preprocessing=PREPROCESSING, variable_length=VARIABLE_LENGTH,
                archive_sha256='expected_archive',
                datasets=[dict(dataset='ECG200', method='evolution', development='dev',
                               train_sha256='train', source_rows=16)])


def test_campaign_plans_248_unique_train_only_jobs():
    seal = _seal()
    names = sorted(FALLBACK) + [f'Data{i}' for i in range(124)]
    seal['datasets'] = [dict(dataset=name, development='f' * 64,
                             method='1nn_euclidean' if name in FALLBACK else 'evolution') for name in names]
    plan = campaign_plan(seal)
    assert len({(row['dataset'], row['seed']) for row in plan['jobs']}) == 248
    assert not {row['dataset'] for row in plan['jobs']} & FALLBACK
    assert plan['generations'] == 30 and plan['population'] == 10 and plan['official_test_used'] is False


def test_freeze_uses_train_loss_and_rejects_incomplete_or_tampered_runs(tmp_path):
    graph = TscGraph.of((feature_component('riemann_torch_tangent_mdm', 'logreg'),))
    rows = {42: _locked_candidate(graph, 42, .3), 123: _locked_candidate(graph, 123, .1)}
    lock = freeze_plan(_seal(), lambda _, seed: rows[seed], REVISION)
    assert checked_freeze(lock, lock['sha256'], _seal(), REVISION)['decisions'][0]['choice']['seed'] == 123
    tampered = deepcopy(lock)
    tampered['payload']['decisions'][0]['choice']['seed'] = 42
    with pytest.raises(ValueError, match='approved pre-TEST freeze'):
        score_archive(tmp_path, tmp_path, Path('unread-test.zip'), tampered, lock['sha256'], _seal(), REVISION)
    rows[123]['steps'] = rows[123]['steps'][:-1]
    with pytest.raises(ValueError, match='completed search protocol'):
        freeze_plan(_seal(), lambda _, seed: rows[seed], REVISION)
    rows[123]['status'] = 'incomplete'
    assert freeze_plan(_seal(), lambda _, seed: rows[seed], REVISION)['payload']['decisions'][0]['choice']['seed'] == 42


def test_seed42_archive_requires_approved_receipt_and_does_not_change_default_policy(tmp_path):
    graph = TscGraph.of((feature_component('riemann_torch_tangent_mdm', 'logreg'),))
    legacy = 'd' * 64
    row = dict(_locked_candidate(graph, 42, .3), runtime_sha256=legacy)
    seal = _seal()
    seal['datasets'].append(dict(seal['datasets'][0], dataset='ArrowHead'))
    allowlist = dict(version=ARCHIVE_ALLOWLIST, seal_sha256=digest(canonical_bytes(seal)),
                     runtime_sha256=REVISION, receipts={'ECG200': dict(
                         receipt_sha256=digest(canonical_bytes(row)), search_runtime_sha256=legacy)})
    approval = digest(canonical_bytes(allowlist))
    calls = []

    def archived(name, seed):
        calls.append((name, seed))
        return row

    with pytest.raises(ValueError, match='fixed seeds'):
        freeze_plan(seal, archived, REVISION)
    assert calls == [('ECG200', 42), ('ECG200', 123)]
    calls.clear()
    options = dict(archive_allowlist=allowlist, allowlist_sha256=approval)
    freeze = freeze_plan(seal, archived, REVISION, **options)
    assert calls == [('ECG200', 42)]
    payload = checked_freeze(freeze, freeze['sha256'], seal, REVISION)
    assert payload['version'] == SINGLE_SEED_FREEZE and payload['archive_allowlist_sha256'] == approval
    approved, omitted = payload['decisions']
    assert approved['choice']['seed'] == 42 and approved['choice']['graph_sha256'] == graph.key
    assert omitted['choice'] is None and omitted['reason'] == 'not_in_approved_archive'
    assert score_locked(omitted, None, None, None)['official_test_used'] is False

    with pytest.raises(ValueError, match='approved receipt'):
        freeze_plan(seal, lambda _, __: dict(row, generations=0), REVISION, **options)
    with pytest.raises(ValueError, match='allowlist does not match'):
        freeze_plan(seal, archived, REVISION, archive_allowlist=allowlist, allowlist_sha256='0' * 64)
    tampered = deepcopy(freeze)
    tampered['payload']['archive_allowlist_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='approved pre-TEST freeze'):
        score_archive(tmp_path, tmp_path, Path('unread-test.zip'), tampered, freeze['sha256'], seal, REVISION)


def test_locked_graph_reads_synthetic_test_once_and_compares_official_accuracy(tmp_path):
    graph = TscGraph.of((feature_component('riemann_torch_tangent_mdm', 'logreg'),))
    lock = freeze_plan(_seal(), lambda _, seed: _locked_candidate(graph, seed, .1), REVISION)
    decision, = checked_freeze(lock, lock['sha256'], _seal(), REVISION)['decisions']
    x = np.random.default_rng(42).normal(size=(16, 1, 8))
    train = Panel('ECG200', np.arange(16), x, np.tile(['a', 'b'], 8))
    metadata = dict(train_sha256='train', classes=['a', 'b'], final_epoch_validation=[0, 1],
                    final_epoch_fit=list(range(2, 16)))
    archive_path = tmp_path / 'synthetic.zip'
    with ZipFile(archive_path, 'w') as archive:
        archive.writestr('ECG200/ECG200_TEST.ts',
                         '@problemName ECG200\n@timestamps false\n@univariate true\n@classLabel true a b\n'
                         '@data\n0,1,2,3,4,5,6,7:a\n7,4,2,1,8,0,3,2:b\n')
    calls = []
    with ZipFile(archive_path) as archive:
        def read_test():
            calls.append('test')
            return load_test(archive, 'ECG200', 8, 16)

        receipt = score_locked(decision, train, metadata, read_test)
    assert calls == ['test'] and receipt['test_objects'] == 2 and receipt['graph_id'] == graph.key
    assert receipt['seed'] == 42
    reference = tmp_path / 'reference.csv'
    reference.write_text('dataset_name,metric_name,split_protocol,paper_table,model_name,metric_value\n'
                         'ECG200,accuracy,standard_ucr,18,Mantis,0.7\n'
                         'ECG200,accuracy,standard_ucr,18,Other,0.8\n'
                         'ECG200,balanced_accuracy,standard_ucr,18,Ignored,1\n', encoding='ascii')
    row, = compare_accuracy([receipt], reference)
    assert row['mantis'] == .7 and row['best_in_article'] == .8
    assert row['delta_best'] == pytest.approx(receipt['metrics']['accuracy'] - .8)


def test_verified_archive_score_is_reused_without_parsing_test_again(tmp_path, monkeypatch):
    bundle = tmp_path / 'bundle'
    development = bundle / 'ECG200' / 'development'
    development.parent.mkdir(parents=True)
    panel = Panel('ECG200', np.arange(16), np.random.default_rng(42).normal(size=(16, 1, 8)), np.tile(['a', 'b'], 8))
    _write_role(development, panel, dict(role='development', train_sha256='train', development=panel.rows.tolist(),
                                         classes=['a', 'b'], raw_length=8,
                                         final_epoch_validation=[0, 1], final_epoch_fit=list(range(2, 16))))
    path = tmp_path / 'synthetic.zip'
    with ZipFile(path, 'w') as archive:
        archive.writestr('ECG200/ECG200_TEST.ts',
                         '@problemName ECG200\n@timestamps false\n@univariate true\n@classLabel true a b\n'
                         '@data\n0,1,2,3,4,5,6,7:a\n7,4,2,1,8,0,3,2:b\n')
    receipt_sha = digest((development / 'receipt.json').read_bytes())
    seal = _seal()
    seal['archive_sha256'] = hash_archive(path)
    seal['datasets'][0]['development'] = receipt_sha
    graph = TscGraph.of((feature_component('riemann_torch_tangent', 'logreg'),))

    def search(_, seed):
        return dict(_locked_candidate(graph, seed, .25), development_sha256=receipt_sha)

    lock = freeze_plan(seal, search, REVISION)
    result, = score_archive(bundle, tmp_path, path, lock, lock['sha256'], seal, REVISION)
    assert result['status'] == 'scored'

    def unexpected(*args):
        raise AssertionError('A completed score parsed or evaluated TEST again')

    monkeypatch.setattr('benchmark.industrial.experiments.supervised_pilot.tsc_v3_official.load_test', unexpected)
    assert score_archive(bundle, tmp_path, path, lock, lock['sha256'], seal, REVISION) == [result]
    cached = tmp_path / 'official_test' / 'ECG200.json'
    substituted = {**result, 'test_sha256': digest(b'a different official TEST member')}
    write_record(cached, substituted)
    with pytest.raises(ValueError, match='TEST member'):
        score_archive(bundle, tmp_path, path, lock, lock['sha256'], seal, REVISION)
    assert json.loads(cached.read_text(encoding='utf-8')) == substituted

    monkeypatch.setattr('benchmark.industrial.experiments.supervised_pilot.tsc_v3_official.hash_archive', unexpected)
    for changed in (
        dict(seed=123), dict(graph_id='0' * 64), dict(method='1nn_euclidean'),
        dict(official_test_used=False), dict(metrics={'accuracy': 1.}),
    ):
        write_record(cached, {**result, **changed})
        with pytest.raises(ValueError, match='frozen winner'):
            score_archive(bundle, tmp_path, path, lock, lock['sha256'], seal, REVISION)
