from pathlib import Path

import pytest

from benchmark.industrial.experiments.supervised_pilot import tsc_v3_continue_campaign as continuation
from benchmark.industrial.experiments.supervised_pilot.execution import read_record, write_record
from benchmark.industrial.experiments.supervised_pilot.tsc_space_v3 import TscGraph, feature_component
from benchmark.industrial.experiments.supervised_pilot.tsc_v3_campaign import campaign_plan
from benchmark.industrial.experiments.supervised_pilot.tsc_v3_ucr import FALLBACK, PREPROCESSING, VARIABLE_LENGTH


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    source, bundle, output = (tmp_path / name for name in ('source', 'bundle', 'successor'))
    source.mkdir()
    bundle.mkdir()
    names = [f'Data{i:03}' for i in range(124)] + sorted(FALLBACK)
    seal = dict(official_test_used=False, preprocessing=PREPROCESSING, variable_length=VARIABLE_LENGTH,
                datasets=[dict(dataset=name, method='1nn_euclidean' if name in FALLBACK else 'evolution',
                               development='d' * 64, train_sha256='e' * 64) for name in names])
    write_record(bundle / 'seal.json', seal)
    initial = campaign_plan(seal)
    plan = dict(version=continuation.SOURCE_VERSION, original_plan_sha256=continuation._identity(initial),
                runtime_sha256='b' * 64, official_test_used=False, seed=42, generations=30, population=10,
                fallback=initial['fallback'], jobs=[job for job in initial['jobs'] if job['seed'] == 42],
                gpu=dict(device='cuda:0', workers=3, slots=2, memory_mib=16384, stage_mib=8192,
                         candidate_seconds=7200, total_seconds=172800))
    plan_hash = continuation._identity(plan)
    write_record(source / 'seed42-campaign-plan.json', dict(plan=plan, sha256=plan_hash))
    (source / 'seed42-exit.txt').write_text('130\n', encoding='ascii')
    graph = TscGraph.of((feature_component('recurrence_rqa', 'logreg'),))
    original = source / 'search' / 'Data000' / '42' / 'search.json'
    original.parent.mkdir(parents=True)
    winner = dict(graph=graph.record(), graph_sha256=graph.key, loss=.5)
    steps = [dict(index=i, status='complete', carried=2 if i else 0,
                  candidates=8 if i else 10, evaluated=8 if i else 10) for i in range(31)]
    receipt = dict(**plan['jobs'][0], official_test_used=False, train_sha256='e' * 64,
                   accelerator=plan['gpu'], runtime_sha256=plan['runtime_sha256'], generations=30,
                   population=10, elites=2, graph_version=continuation.VERSION,
                   status='complete', steps=steps, winner=winner)
    write_record(original, receipt)
    (source / 'search' / 'Data001' / '42' / 'checkpoint').mkdir(parents=True)
    monkeypatch.setattr(continuation, 'runtime_revision', lambda: 'a' * 64)
    arguments = ['--bundle', str(bundle), '--source', str(source), '--output', str(output),
                 '--source-plan-sha256', plan_hash]
    return arguments, bundle, source, output, original


def test_prepare_only_seals_pending_and_completed(campaign, monkeypatch):
    args, _, _, output, original = campaign
    before = original.read_bytes()
    monkeypatch.setattr(continuation, '_run', lambda *_: pytest.fail('prepare/check should not launch work'))
    assert continuation.main(['prepare', *args]) == 0
    receipt = read_record(output / 'continuation-plan.json')
    plan = receipt['plan']
    assert len(plan['carried']) == 1 and len(plan['pending']) == 123
    assert plan['carried'][0]['dataset'] == 'Data000'
    assert plan['pending'][0]['dataset'] == 'Data001'
    assert plan['pending'][0]['start'] == 'fresh-with-archived-partial'
    assert all(row['start'] == 'fresh' for row in plan['pending'][1:])
    assert plan['gpu']['candidate_seconds'] is None and plan['gpu']['total_seconds'] is None
    assert plan['official_test_used'] is False
    assert continuation.main(['check', *args, '--plan-sha256', receipt['sha256']]) == 0
    assert original.read_bytes() == before and not (output / 'search').exists()


def test_source_receipt_mutation_or_unapproved_partial_cannot_start(campaign, monkeypatch):
    args, _, _, output, original = campaign
    monkeypatch.setattr(continuation, '_run', lambda *_: pytest.fail('unsafe request should not launch work'))
    continuation.main(['prepare', *args])
    identity = read_record(output / 'continuation-plan.json')['sha256']
    with pytest.raises(SystemExit) as error:
        continuation.main(['run', *args, '--plan-sha256', identity])
    assert error.value.code == 2
    receipt = read_record(original)
    receipt['winner']['loss'] = .4
    write_record(original, receipt)
    with pytest.raises(SystemExit) as changed:
        continuation.main(['check', *args, '--plan-sha256', identity])
    assert changed.value.code == 2


def test_source_plan_seal_and_output_are_checked(campaign):
    args, _, source, _, _ = campaign
    with pytest.raises(SystemExit):
        continuation.main(['prepare', *args, '--output', str(source / 'misplaced')])
    with pytest.raises(ValueError, match='authorized digest'):
        continuation.main(['prepare', *args, '--source-plan-sha256', '1' * 64])
    (source / 'seed42-exit.txt').write_text('0\n', encoding='ascii')
    with pytest.raises(ValueError, match='explicitly stopped'):
        continuation.main(['prepare', *args])


def test_run_uses_only_new_output_and_explicit_shared_profile(campaign, monkeypatch):
    args, bundle, _, output, _ = campaign
    continuation.main(['prepare', *args])
    receipt = read_record(output / 'continuation-plan.json')
    invoked = []

    def fake_search(development, digest, path, config, seed, generations, *, dask_mode):
        assert Path(development).is_relative_to(bundle)
        assert Path(path).is_relative_to(output)
        assert dask_mode is continuation.MODE
        assert config.slots == 2 and config.total_seconds is config.candidate_seconds is None
        assert seed == 42 and generations == 30
        invoked.append(path.parent.name)
        return {'status': 'complete'}

    monkeypatch.setattr(continuation, 'run_on_development', fake_search)
    assert continuation.main(['run', *args, '--plan-sha256', receipt['sha256'], '--restart-archived-partial']) == 0
    assert invoked == [f'Data{i:03}' for i in range(1, 124)]
