from copy import deepcopy
from hashlib import sha256
import json
import os
import subprocess
from types import SimpleNamespace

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


def execute(output, *, budget, runtime=OLD, fail_call=None, binding=BINDING):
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
    return run_search(SPACE, output, journal, seed=42, binding=binding, batch=batch, budget=budget), log


def export(source, *, runtime=OLD, commit=continuation.LEGACY_COMMIT):
    return continuation.export_prefix(source, runtime=runtime, commit=commit,
                                      legacy_pywavelets=continuation._wavelet_runtime()['version'])


def source_plan(source, count):
    snapshot = export(source)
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
    proof = continuation.continuation_result(plan['payload'], plan['sha256'], result)['payload']
    assert proof['plan_sha256'] == plan['sha256'] and proof['reused_evaluations'] == 250
    with pytest.raises(ValueError, match='did not restore'):
        continuation.continuation_result(plan['payload'], plan['sha256'], dict(reference, runtime_sha256=NEW))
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
        export(source, commit='wrong')
    with pytest.raises(ValueError, match='checkpoint binding'):
        export(source, runtime=NEW)
    with pytest.raises(ValueError, match='Installed PyWavelets'):
        continuation.export_prefix(source, runtime=OLD, commit=continuation.LEGACY_COMMIT,
                                   legacy_pywavelets='0.0')
    snapshot = export(source)
    with pytest.raises(ValueError, match='not the saved search input'):
        continuation.plan_continuation(snapshot, snapshot['sha256'], 1, NEW, legacy_runtime=OLD,
                                       development_sha256=BINDING['development_sha256'], train_sha256='wrong')
    with pytest.raises(ValueError, match='dependency environment'):
        continuation.plan_continuation(snapshot, snapshot['sha256'], 1, NEW, legacy_runtime=NEW,
                                       development_sha256=BINDING['development_sha256'],
                                       train_sha256=BINDING['train_sha256'])
    corrupted = deepcopy(snapshot['payload'])
    with pytest.raises(ValueError, match='PyWavelets provenance'):
        changed = continuation.seal_record(dict(corrupted, pywavelets={'version': '0.0'}))
        continuation.plan_continuation(changed, changed['sha256'], 1, NEW, legacy_runtime=OLD,
                                       development_sha256=BINDING['development_sha256'],
                                       train_sha256=BINDING['train_sha256'])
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


@pytest.fixture
def replay_checkout(tmp_path):
    def git(*args):
        return subprocess.check_output(
            ('git', '-C', str(tmp_path), '-c', 'user.name=Replay Test', '-c', 'user.email=replay@example.invalid',
             '-c', 'commit.gpgsign=false', *args), encoding='utf-8').strip()

    git('init', '-q')
    source = tmp_path / 'fedot_ind' / 'evaluator.py'
    source.parent.mkdir()
    source.write_text('MODEL_THREADS = 1\n', encoding='utf-8')
    git('add', '--', 'fedot_ind')
    git('commit', '-qm', 'Fixture runtime')
    expected = continuation.replay_tree_sha256(git)
    catalogue = tmp_path / continuation.REPLAY_CATALOG
    catalogue.parent.mkdir(parents=True)
    write_record(catalogue, dict(legacy_commit=continuation.LEGACY_COMMIT, candidate_trees={'fixture': expected}))
    git('add', '--', continuation.REPLAY_CATALOG)
    git('commit', '-qm', 'Approve fixture')
    return git, source


def test_replay_profile_accepts_identical_tree_after_commit_rewriting(replay_checkout):
    git, _ = replay_checkout
    old_head = git('rev-parse', 'HEAD')
    continuation.verify_replay_code(git)
    git('commit', '--allow-empty', '-qm', 'Same runtime under a different revision')
    assert git('rev-parse', 'HEAD') != old_head
    continuation.verify_replay_code(git)


@pytest.mark.parametrize('change', ('edit', 'add', 'delete'))
def test_replay_profile_rejects_unknown_runtime_changes(replay_checkout, change):
    git, source = replay_checkout
    if change == 'edit':
        source.write_text('MODEL_THREADS = 7\n', encoding='utf-8')
    elif change == 'add':
        source.with_name('new_module.py').write_text('pass\n', encoding='utf-8')
    else:
        source.unlink()
    with pytest.raises(ValueError, match='committed runtime'):
        continuation.verify_replay_code(git)
    git('add', '-A')
    git('commit', '-qm', 'Unreviewed runtime')
    with pytest.raises(ValueError, match='does not support this runtime tree'):
        continuation.verify_replay_code(git)


def test_replay_catalogue_must_attest_the_pinned_source(replay_checkout):
    git, source = replay_checkout
    catalogue = source.parents[1] / continuation.REPLAY_CATALOG
    write_record(catalogue, dict(legacy_commit='unknown', candidate_trees={'fixture': 'a' * 64}))
    git('add', '--', continuation.REPLAY_CATALOG)
    git('commit', '-qm', 'Invalid replay catalogue')
    with pytest.raises(ValueError, match='Invalid legacy continuation profile'):
        continuation.verify_replay_code(git)


def test_candidate_checkout_uses_the_release_catalogue_and_absolute_paths(replay_checkout, tmp_path, monkeypatch):
    git, source = replay_checkout
    trusted = git('show', f'HEAD:{continuation.REPLAY_CATALOG}')
    real_run = subprocess.run
    calls = []

    def observe(command, **kwargs):
        if command[0] == 'git':
            return real_run(command, **kwargs)
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, 'run', observe)
    monkeypatch.chdir(tmp_path.parent)
    args = SimpleNamespace(action='run', candidate_checkout=tmp_path, snapshot=source.relative_to(tmp_path.parent),
                           snapshot_sha256=OLD, development=source.parent.relative_to(tmp_path.parent),
                           development_sha256=NEW, extra_generations=2, output=tmp_path / 'output',
                           plan_sha256=NEW)
    assert continuation._run_candidate_checkout(args, catalogue_git=lambda *_: trusted) == 0
    command, opts = calls[0]
    assert opts['cwd'] == tmp_path.resolve()
    assert opts['env']['PYTHONPATH'].split(os.pathsep)[0] == str(tmp_path.resolve())
    assert command[command.index('--snapshot') + 1] == str(source.resolve())
    assert '--candidate-checkout' not in command

    shadow = tmp_path / 'fedot.py'
    shadow.write_text('SHADOW = True\n', encoding='utf-8')
    with pytest.raises(ValueError, match='clean Git worktree'):
        continuation._run_candidate_checkout(args, catalogue_git=lambda *_: trusted)
    shadow.unlink()

    source.write_text('MODEL_THREADS = 7\n', encoding='utf-8')
    git('add', '--', 'fedot_ind')
    git('commit', '-qm', 'Modified runtime')
    catalogue = tmp_path / continuation.REPLAY_CATALOG
    write_record(catalogue, dict(legacy_commit=continuation.LEGACY_COMMIT,
                                 candidate_trees={'unreviewed': continuation.replay_tree_sha256(git)}))
    git('add', '--', continuation.REPLAY_CATALOG)
    git('commit', '-qm', 'Self-attested runtime')
    with pytest.raises(ValueError, match='does not support this runtime tree'):
        continuation._run_candidate_checkout(args, catalogue_git=lambda *_: trusted)
    assert len(calls) == 1


def test_legacy_cli_keeps_candidate_backend_on_shared_work_branch(tmp_path, monkeypatch, capsys):
    from benchmark.industrial.experiments.supervised_pilot.tsc_work_dispatch import TscDaskMode

    source, target = tmp_path / 'old', tmp_path / 'continued'
    binding = dict(BINDING, accelerator=dict(device='cuda:0', workers=3, slots=2, memory_mib=200, stage_mib=100,
                                             candidate_seconds=90, total_seconds=900))
    execute(source, budget=2, binding=binding)
    original = contents(source)
    snapshot = export(source)
    snapshot_path = tmp_path / 'prefix.json'
    write_record(snapshot_path, snapshot)
    monkeypatch.setattr(continuation.search_journal, 'runtime_revision', lambda *, source_commit=None:
                        OLD if source_commit == continuation.LEGACY_COMMIT else NEW)
    monkeypatch.setattr(continuation, 'verify_replay_code', lambda: None)
    monkeypatch.setattr(continuation, 'read_development', lambda *_: (None, {'train_sha256': binding['train_sha256']}))
    calls = []

    def run(development, receipt, output, config, seed, generations, *, dask_mode):
        assert dask_mode is TscDaskMode.CANDIDATE
        assert development == tmp_path / 'train'
        assert (receipt, output, seed, generations) == (binding['development_sha256'], target, 42, 4)
        assert config.device == 'cuda:0' and config.candidate_seconds == 90
        result, submitted = execute(output, budget=generations, runtime=NEW, binding=binding)
        calls.extend(submitted)
        return result

    monkeypatch.setattr(continuation, 'run_on_development', run)
    flags = ['--snapshot', str(snapshot_path), '--snapshot-sha256', snapshot['sha256'],
             '--development', str(tmp_path / 'train'), '--development-sha256', binding['development_sha256'],
             '--extra-generations', '2']
    continuation.main(['plan', *flags])
    plan = json.loads(capsys.readouterr().out)
    assert not target.exists() and not calls
    assert plan['payload']['reused'] == 26 and plan['payload']['first_new_generation'] == 3
    assert continuation.main(['run', *flags, '--output', str(target), '--plan-sha256', plan['sha256']]) == 0
    proof = read_record(target / 'continuation-result.json')['payload']
    assert proof['plan_sha256'] == plan['sha256'] and proof['reused_evaluations'] == 26
    _, uninterrupted_calls = execute(tmp_path / 'reference', budget=4, binding=binding)
    assert calls == uninterrupted_calls[26:]
    assert contents(source) == original
