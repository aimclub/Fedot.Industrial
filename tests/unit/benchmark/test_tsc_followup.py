import csv
from copy import deepcopy
from zipfile import ZipFile

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import tsc_followup as followup
from benchmark.industrial.experiments.supervised_pilot.data import Panel, _write_role, digest
from benchmark.industrial.experiments.supervised_pilot.execution import read_record, write_record
from benchmark.industrial.experiments.supervised_pilot.runtime import ValidationFold
from benchmark.industrial.experiments.supervised_pilot.space import Branch, QUANTILE_LOGREG, RQA_LOGREG
from benchmark.industrial.experiments.supervised_pilot.tsc_followup_trials import (
    PredictionTimer, TrialPolicy, _masked_cuda_peak,
)
from benchmark.industrial.experiments.supervised_pilot.tsc_pruning import PruningPolicy
from benchmark.industrial.experiments.supervised_pilot.tsc_runtime_v3 import TscJob, evaluate_tsc
from benchmark.industrial.experiments.supervised_pilot.tsc_space_v3 import VERSION, TscGraph
from benchmark.industrial.experiments.supervised_pilot.tsc_v3_ucr import PREPROCESSING, VARIABLE_LENGTH, hash_archive
from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask


@pytest.fixture
def protocol(tmp_path, monkeypatch):
    root = tmp_path / 'bundle'
    development = root / 'Fixture' / 'development'
    development.parent.mkdir(parents=True)
    labels = ['a', 'b']
    keys, train_hash = list(range(12)), 'a' * 64
    panel = Panel('Fixture', np.arange(12), np.random.default_rng(42).normal(size=(12, 1, 24)), np.tile(labels, 6))
    _write_role(development, panel, dict(
        role='development', train_sha256=train_hash, development=keys, classes=labels, raw_length=24,
        final_epoch_validation=[0, 1], final_epoch_fit=keys[2:],
        inner=[dict(fit=keys[:8], score=keys[8:], epoch_validation=[0, 1], epoch_fit=keys[2:8])]))
    dev_hash = digest((development / 'receipt.json').read_bytes())
    archive_path = tmp_path / 'synthetic.zip'
    with ZipFile(archive_path, 'w') as archive:
        rows = ','.join(map(str, range(24)))
        archive.writestr('Fixture/Fixture_TEST.ts',
                         '@problemName Fixture\n@timestamps false\n@univariate true\n@classLabel true a b\n'
                         f'@data\n{rows}:a\n{rows}:b\n')
    graph = TscGraph.of((Branch(QUANTILE_LOGREG), Branch(RQA_LOGREG)))
    seal = dict(official_test_used=False, preprocessing=PREPROCESSING, variable_length=VARIABLE_LENGTH,
                archive_sha256=hash_archive(archive_path), datasets=[dict(
                    dataset='Fixture', method='evolution', development=dev_hash, train_sha256=train_hash,
                    source_rows=len(keys))])
    monkeypatch.setattr(followup, 'APPROVED_CONFIRMATORY_COHORTS', {seal['archive_sha256']: frozenset({'Fixture'})})
    receipt = dict(dataset='Fixture', seed=42, status='complete', official_test_used=False,
                   graph_version=VERSION, development_sha256=dev_hash, train_sha256=train_hash, generations=30,
                   runtime_sha256='e' * 64, classes=labels, accelerator={'device': 'cpu'}, recipes={},
                   winner=dict(graph=graph.record(), graph_sha256=graph.key, loss=.3), steps=[
                       dict(index=i, carried=2 if i else 0, candidates=8 if i else 10,
                            evaluated=8 if i else 10, status='complete') for i in range(31)])
    write_record(tmp_path / 'search.json', receipt)
    manifest = dict(version=followup.MANIFEST, mode='confirmatory', cases=[dict(
        dataset='Fixture', search='search.json', search_sha256=followup._key(receipt))], excluded_test_datasets=[],
        policy=dict(pruning=dict(max_trials=2, mean_drop=.01, fold_drop=.03, latency_noise=.05),
                    tuning_trials=2, warmups=1, repeats=3))
    output = tmp_path / 'experiment'
    output.mkdir()
    return manifest, seal, root, output, archive_path


def _measure(job, _seed, _policy):
    assert all(fold.fit.dataset == fold.score.dataset == 'Fixture' for fold in job.folds)
    assert max(max(fold.score.rows) for fold in job.folds) < 12
    score = .8 if job.recipe.overrides else .72
    return dict(status='succeeded', fold_quality=[score], prediction_seconds=.01 * len(job.branches),
                prediction_objects_per_second=400 / len(job.branches),
                evaluation_seconds=1., peak_cuda_reserved_mib=None)


def test_manifest_and_freeze_are_train_only_and_test_is_scored_once(protocol, tmp_path, monkeypatch):
    manifest, seal, bundle, output, archive = protocol
    test_reads, jobs = [], []
    actual_loader = followup.load_test

    def observe(*args):
        test_reads.append(args[1])
        return actual_loader(*args)

    def evaluate(_task, job):
        jobs.append((job.graph.key, job.recipe.key))
        assert job.folds[0].fit.rows.tolist() == list(range(12))
        assert job.folds[0].score.rows.tolist() == [12, 13]
        return {'folds': [dict(keys=[12, 13], training=[], accuracy=1., balanced_accuracy=1., f1_macro=1.,
                               log_loss=.3 if job.recipe.overrides else .5)]}

    monkeypatch.setattr(followup, 'load_test', observe)
    plan = followup.build_plan(manifest, tmp_path, seal, 'f' * 64)
    record = plan['payload']
    results = followup.run_train(record, plan['sha256'], bundle, output, measure=_measure)
    assert len(results) == 1 and not test_reads
    rows = results[0]['variants']
    assert rows['A']['graph_sha256'] == rows['C']['graph_sha256']
    assert rows['B']['graph_sha256'] == rows['D']['graph_sha256'] != rows['A']['graph_sha256']
    assert rows['A']['recipe_sha256'] != rows['C']['recipe_sha256']
    assert rows['B']['recipe_sha256'] != rows['D']['recipe_sha256']
    frozen = followup.build_freeze(record, plan['sha256'], output)
    assert not test_reads and not jobs
    bad = deepcopy(frozen)
    bad['payload']['decisions'][0]['variants']['C']['recipe_sha256'] = 'wrong'
    with pytest.raises(ValueError, match='authorized digest'):
        followup.score_test(record, plan['sha256'], bad, frozen['sha256'], bundle, output, archive, evaluator=evaluate)
    assert not test_reads

    def score():
        return followup.score_test(record, plan['sha256'], frozen, frozen['sha256'], bundle, output,
                                   archive, evaluator=evaluate)

    first = score()
    assert first == score() and test_reads == ['Fixture'] and len(jobs) == 4
    followup.write_comparison(output, first)
    with (output / 'test-comparison.csv').open() as stream:
        table = list(csv.DictReader(stream))
    assert {row['variant'] for row in table} == set(followup.VARIANTS)
    assert {row['status'] for row in table} == {'scored'}
    by_variant = {row['variant']: row for row in table}
    assert float(by_variant['A']['log_loss']) == .5
    assert float(by_variant['C']['log_loss_delta_A']) == pytest.approx(-.2)
    assert float(by_variant['B']['prediction_objects_per_second']) == 400
    assert by_variant['A']['parameter_count'] == 'not_measured'
    pairs = read_record(output / 'paired-summary.json')['pairs']
    assert len(pairs) == 5
    contrasts = {(row['treatment'], row['control']): row for row in pairs}
    assert contrasts['C', 'A']['log_loss_delta'] == pytest.approx(-.2)
    assert contrasts['B', 'A']['prediction_delta_objects_per_second'] == 200
    abandoned = next((output / 'official').glob('*.json'))
    saved = read_record(abandoned)
    write_record(abandoned, dict(saved, test_sha256='a' * 64))
    with pytest.raises(ValueError, match='official TEST member'):
        score()
    assert test_reads == ['Fixture'] and len(jobs) == 4
    write_record(abandoned, dict(saved, status='started'))
    with pytest.raises(ValueError, match='attempt was interrupted'):
        score()
    assert test_reads == ['Fixture'] and len(jobs) == 4


def test_technical_cohort_cannot_be_frozen_and_exclusions_are_enforced(protocol, tmp_path):
    manifest, seal, _, output, _ = protocol
    manifest['mode'] = 'technical'
    technical = followup.build_plan(manifest, tmp_path, seal, 'f' * 64)
    with pytest.raises(ValueError, match='cannot authorize'):
        followup.build_freeze(technical['payload'], technical['sha256'], output)
    manifest['mode'], manifest['excluded_test_datasets'] = 'confirmatory', ['Fixture']
    with pytest.raises(ValueError, match='known TEST'):
        followup.build_plan(manifest, tmp_path, seal, 'f' * 64)


def test_confirmatory_requires_release_admission_even_with_an_empty_exclusion_list(protocol, tmp_path, monkeypatch):
    manifest, seal, _, output, _ = protocol
    approved = followup.build_plan(manifest, tmp_path, seal, 'f' * 64)
    monkeypatch.setattr(followup, 'APPROVED_CONFIRMATORY_COHORTS', {})
    with pytest.raises(ValueError, match='approved confirmatory cohort'):
        followup.build_plan(manifest, tmp_path, seal, 'f' * 64)
    with pytest.raises(ValueError, match='approved confirmatory cohort'):
        followup.build_freeze(approved['payload'], approved['sha256'], output)
    manifest['mode'] = 'technical'
    assert followup.build_plan(manifest, tmp_path, seal, 'f' * 64)['payload']['mode'] == 'technical'


def test_trial_retry_preserves_success_and_retries_only_transient_failure(protocol, tmp_path):
    manifest, seal, bundle, output, _ = protocol
    plan = followup.build_plan(manifest, tmp_path, seal, 'f' * 64)
    calls = []

    def measure(job, seed, policy):
        calls.append(job.recipe.key)
        if len(calls) == 1:
            raise TimeoutError('transient')
        return _measure(job, seed, policy)

    def run():
        return followup.run_train(plan['payload'], plan['sha256'], bundle, output, measure=measure)[0]

    assert run()['status'] == 'incomplete'
    assert run()['status'] == 'complete'
    assert calls.count(calls[0]) == 2
    before = len(calls)
    assert run()['status'] == 'complete' and len(calls) == before


def test_followup_rejects_relabelled_fallback(protocol, tmp_path):
    manifest, seal, _, _, _ = protocol
    manifest['cases'][0]['dataset'] = seal['datasets'][0]['dataset'] = 'Fungi'
    with pytest.raises(ValueError, match='four fixed datasets'):
        followup.build_plan(manifest, tmp_path, seal, 'f' * 64)


def test_followup_requires_proof_for_the_exact_extended_receipt(protocol, tmp_path):
    manifest, seal, *_ = protocol
    requested = manifest['cases'][0]
    original = dict(read_record(tmp_path / 'search.json'), space={}, population=10, elites=2)
    write_record(tmp_path / 'search.json', original)
    requested['search_sha256'] = followup._key(original)
    folder = tmp_path / 'extension'
    folder.mkdir()
    link = followup.seal_record(dict(
        version=followup.CONTINUATION_PLAN, dataset='Fixture', from_generation=30, through_generation=40,
        prefix_sha256='0' * 64, source_receipt_sha256=requested['search_sha256'],
        source_runtime=original['runtime_sha256'], runtime='f' * 64, reused=250, new_evaluations=80))
    write_record(folder / 'continuation.json', link)
    steps = [dict(index=i, carried=2 if i else 0, candidates=8 if i else 10,
                  evaluated=8 if i else 10, reused=(8 if i else 10) if i <= 30 else 0,
                  status='complete') for i in range(41)]
    extended = dict(original, generations=40, runtime_sha256='f' * 64, steps=steps)
    write_record(folder / 'search.json', extended)
    requested.update(continued='extension/search.json', continued_sha256=followup._key(extended),
                     continuation='extension/continuation.json', continuation_sha256=link['sha256'])
    with pytest.raises(ValueError, match='no matching continuation proof'):
        followup.build_plan(manifest, tmp_path, seal, 'f' * 64)
    proof = followup.continuation_result(link['payload'], link['sha256'], extended)
    write_record(folder / 'continuation-result.json', proof)
    assert 'continued' in followup.build_plan(manifest, tmp_path, seal, 'f' * 64)['payload']['cases'][0]
    extended['steps'][0]['reused'] = 0
    write_record(folder / 'search.json', extended)
    requested['continued_sha256'] = followup._key(extended)
    with pytest.raises(ValueError, match='did not restore'):
        followup.build_plan(manifest, tmp_path, seal, 'f' * 64)


def test_peak_memory_initializes_the_cuda_allocator_before_reset(monkeypatch):
    import torch

    events = []
    monkeypatch.setattr(torch.cuda, 'init', lambda: events.append('init'))
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda device: events.append(('reset', device)))
    monkeypatch.setattr(torch.cuda, 'max_memory_reserved', lambda device: 1024**2)
    assert _masked_cuda_peak('cpu')() is None and not events
    assert _masked_cuda_peak('cuda:1')() == 1
    assert events == ['init', ('reset', 'cuda:1')]


def test_prediction_timer_warms_up_and_synchronizes_at_measurement_boundaries():
    policy = TrialPolicy(PruningPolicy(max_trials=1), 1, 1, 3)
    ticks = iter((0., 1., 1., 3., 3., 9., 9., 11., 11., 14., 14., 15.))
    device_calls, predictions = [], []
    timer = PredictionTimer(policy, clock=lambda: next(ticks), sync=device_calls.append)

    def predict():
        predictions.append(True)
        return len(predictions)

    assert timer(predict, device='cuda:0') == 4
    assert timer(predict) == 8
    assert device_calls == ['cuda:0'] * 6 + ['cpu'] * 6
    assert timer.seconds == 5.


def test_real_prediction_timing_does_not_change_probabilities():
    x = np.random.default_rng(42).normal(size=(12, 1, 24)).astype(np.float32)
    labels = ('a', 'b')
    split = ValidationFold(Panel('Fixture', np.arange(8), x[:8], np.array(labels * 4)),
                           Panel('Fixture', np.arange(8, 12), x[8:], np.array(labels * 2)), ())
    graph = TscGraph.of((Branch(QUANTILE_LOGREG), Branch(RQA_LOGREG)), 'log_pool')
    task, job = EvaluationTask(graph.key, 42), TscJob(graph, (split,), labels, {}, 'cpu')
    baseline, = evaluate_tsc(task, job)['folds']
    policy = TrialPolicy(PruningPolicy(max_trials=1), 1, 1, 3)
    measured, = evaluate_tsc(task, job, prediction_timer=lambda: PredictionTimer(policy))['folds']
    assert measured['prediction_seconds'] > 0
    assert measured['keys'] == baseline['keys']
    np.testing.assert_array_equal(measured['probabilities'], baseline['probabilities'])
