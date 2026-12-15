"""Export an audited TSC v3 search and extend it without re-evaluating its prefix."""

import argparse
from dataclasses import asdict, dataclass
from importlib.metadata import distribution
from math import isfinite
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from filelock import FileLock

from benchmark.industrial.experiments.supervised_pilot import search_journal
from benchmark.industrial.experiments.supervised_pilot.data import canonical_bytes, digest, read_development
from benchmark.industrial.experiments.supervised_pilot.execution import read_record, write_record
from benchmark.industrial.experiments.supervised_pilot.tsc_space_v3 import ELITES, POPULATION, VERSION, TscSpace
from benchmark.industrial.experiments.supervised_pilot.tsc_v3_search import _proposals, _rank, run_on_development
from benchmark.industrial.protocols.json_io import parse_protocol_json
from fedot_ind.core.optimizer.evaluation.contracts import ExecutionStatus

LEGACY_COMMIT = '12ee56d8abfdcbba48814132fcd2250cbf8b0f3a'
SNAPSHOT = 'tsc_v3_completed_prefix@2'
PLAN = 'tsc_v3_continue@1'
COMPLETION = 'tsc_v3_continuation_result@1'
PROFILE_KEYS = ('dataset', 'development_sha256', 'train_sha256', 'classes', 'recipes', 'accelerator', 'seed',
                'graph_version', 'space', 'generations', 'population', 'elites')
ASSESSMENT_KEYS = ('candidate_id', 'status', 'duration_seconds', 'value', 'error')
REPLAY_CATALOG = 'benchmark/industrial/experiments/supervised_pilot/tsc_replay_profiles.json'
REPLAY_SCOPE = ('benchmark', 'fedot_ind', 'packages', 'pyproject.toml', 'requirements.txt')


def _sha(value):
    return digest(canonical_bytes(value))


def seal_record(payload):
    return dict(payload=payload, sha256=_sha(payload))


def checked_payload(record, expected):
    if (set(record) != {'payload', 'sha256'} or not _is_sha(expected)
            or record['sha256'] != expected or _sha(record['payload']) != expected):
        raise ValueError('The record does not match the authorized digest')
    return record['payload']


def _is_sha(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _same(left, right):
    return canonical_bytes(left) == canonical_bytes(right)


def _git(*args):
    root = Path(search_journal.__file__).resolve().parents[4]
    return subprocess.check_output(('git', '-C', str(root), *args), encoding='utf-8').strip()


def replay_tree_sha256(git=_git, *, tree='HEAD'):
    """Hash the exact tracked modes, paths and blobs, independent of commit ancestry."""
    entries = git('ls-tree', '-r', '--full-tree', '-z', tree, '--', *REPLAY_SCOPE).split('\0')
    # The catalogue cannot include its own blob in the fingerprint.
    return _sha([entry for entry in entries if entry and entry.partition('\t')[2] != REPLAY_CATALOG])


def verify_replay_code(git=_git, *, catalogue_git=None):
    """Allow only reviewed code for the legacy candidate evaluator."""
    if git('status', '--porcelain', '--untracked-files=normal', '--', *REPLAY_SCOPE):
        raise ValueError('Legacy continuation requires committed runtime sources')
    profiles = parse_protocol_json((catalogue_git or git)('show', f'HEAD:{REPLAY_CATALOG}'))
    if (not isinstance(profiles, dict) or set(profiles) != {'legacy_commit', 'candidate_trees'}
            or profiles['legacy_commit'] != LEGACY_COMMIT
            or not isinstance(profiles['candidate_trees'], dict) or not profiles['candidate_trees']
            or not all(_is_sha(value) for value in profiles['candidate_trees'].values())):
        raise ValueError('Invalid legacy continuation profile catalogue')
    if replay_tree_sha256(git) not in profiles['candidate_trees'].values():
        raise ValueError('Legacy continuation does not support this runtime tree')


def _run_candidate_checkout(args, *, catalogue_git=_git):
    checkout = args.candidate_checkout.resolve(strict=True)

    def git(*command):
        return subprocess.check_output(('git', '-C', str(checkout), *command), encoding='utf-8').strip()

    if (Path(git('rev-parse', '--show-toplevel')).resolve() != checkout
            or git('status', '--porcelain', '--untracked-files=normal')):
        raise ValueError('Candidate checkout must be the root of a clean Git worktree')
    verify_replay_code(git, catalogue_git=catalogue_git)
    command = [sys.executable, '-m', 'benchmark.industrial.experiments.supervised_pilot.tsc_continuation', args.action,
               '--snapshot', str(args.snapshot.resolve()), '--snapshot-sha256', args.snapshot_sha256,
               '--development', str(args.development.resolve()), '--development-sha256', args.development_sha256,
               '--extra-generations', str(args.extra_generations)]
    if args.action == 'run':
        command.extend(('--output', str(args.output.resolve()), '--plan-sha256', args.plan_sha256))
    env = os.environ.copy()
    python_paths = [checkout, *(checkout / 'packages' / name / 'src' for name in
                                ('industrial-neural', 'industrial-forecasting'))]
    if env.get('PYTHONPATH'):
        python_paths.extend(Path(path).resolve() for path in env['PYTHONPATH'].split(os.pathsep) if path)
    env['PYTHONPATH'] = os.pathsep.join(map(str, python_paths))
    return subprocess.run(command, cwd=checkout, env=env, check=False).returncode


def _profile(receipt):
    result = {key: receipt[key] for key in PROFILE_KEYS}
    if (receipt['status'] != 'complete' or receipt['official_test_used'] is not False
            or result['graph_version'] != VERSION or result['population'] != POPULATION or result['elites'] != ELITES
            or type(result['seed']) is not int or result['seed'] < 0
            or type(result['generations']) is not int or result['generations'] < 1
            or not all(_is_sha(value) for value in (result['train_sha256'], result['development_sha256']))
            or not _is_sha(receipt['runtime_sha256'])):
        raise ValueError('Expected a complete compatible TRAIN-only search')
    return result


def _assessment(row, candidate_id):
    if set(row) != {*ASSESSMENT_KEYS, 'graph', 'mutation', 'parent'}:
        raise ValueError('Unexpected saved candidate fields')
    result = {key: row[key] for key in ASSESSMENT_KEYS}
    if (result['candidate_id'] != candidate_id or result['status'] != ExecutionStatus.SUCCEEDED.value
            or result['error'] is not None or not isinstance(result['value'], dict)
            or type(result['value'].get('loss')) not in (int, float)
            or not isfinite(result['value']['loss']) or not 0 <= result['value']['loss'] <= 1
            or type(result['duration_seconds']) not in (int, float)
            or not isfinite(result['duration_seconds']) or result['duration_seconds'] < 0):
        raise ValueError('A prefix requires a successful finite evaluation for each candidate')
    return result


@dataclass(frozen=True)
class Prefix:
    profile: dict
    generations: tuple[tuple[dict, ...], ...]
    history_members: tuple[tuple[str, ...], ...]

    @property
    def evaluations(self):
        return sum(map(len, self.generations))


def verified_prefix(receipt, generations, history_members):
    """Reconstruct the search from saved candidates without calling an evaluator."""
    profile = _profile(receipt)
    if (len(generations) != profile['generations'] + 1 or len(generations) != len(receipt['steps'])
            or len(history_members) != len(generations)):
        raise ValueError('The saved prefix does not contain every completed generation')
    space = TscSpace(**profile['space'])
    survivors, all_scored, seen, checked = (), {}, set(), []
    for index, (rows, step, members) in enumerate(zip(generations, receipt['steps'], history_members, strict=True)):
        proposals = _proposals(space, index, profile['seed'], survivors, all_scored, seen)
        expected = POPULATION - len(survivors)
        if (len(proposals) != expected or len(rows) != expected or step['index'] != index
                or step['status'] != 'complete' or step['evaluated'] != expected
                or step['candidates'] != expected or step['carried'] != len(survivors)):
            raise ValueError(f'Incomplete or incompatible generation {index}')
        current, assessments = [], []
        for item, row in zip(proposals, rows, strict=True):
            candidate = item.graph
            if (not _same(candidate.record(), row['graph'])
                    or (row['mutation'], row['parent']) != (item.family, item.parent)):
                raise ValueError(f'Saved graph or parent does not match generation {index}')
            result = _assessment(row, candidate.key)
            current.append((candidate, result['value']['loss']))
            assessments.append(result)
        population = _rank((*survivors, *current))
        if tuple(graph.key for graph, _ in population) != tuple(members):
            raise ValueError(f'Saved FEDOT population does not match generation {index}')
        all_scored.update(current)
        seen.update(graph.key for graph, _ in current)
        survivors = tuple(population[:ELITES])
        checked.append(tuple(assessments))
    winner, best_loss = _rank(all_scored.items())[0]
    if not _same(receipt['winner'], dict(graph=winner.record(), graph_sha256=winner.key, loss=best_loss)):
        raise ValueError('The saved winner is not the best evaluated graph')
    return Prefix(profile, tuple(checked), tuple(map(tuple, history_members)))


def _wavelet_runtime():
    info = distribution('PyWavelets')
    return dict(version=info.version, direct_url=info.read_text('direct_url.json'))


def export_prefix(source, *, runtime, commit, legacy_pywavelets):
    """Read only the completed legacy run. A bare OptHistory is not an export."""
    if commit != LEGACY_COMMIT:
        raise ValueError('Export must run with the pinned legacy Python implementation')
    waves = _wavelet_runtime()
    if not legacy_pywavelets or waves['version'] != legacy_pywavelets:
        raise ValueError('Installed PyWavelets differs from the version recorded for the legacy search')
    receipt = read_record(source / 'search.json')
    profile = _profile(receipt)
    checkpoint = source / 'checkpoint'
    if (receipt['runtime_sha256'] != runtime or not _same(read_record(checkpoint / 'search-binding.json'),
                                                          dict(schema=1, revision=runtime, **profile))):
        raise ValueError('Legacy runtime or checkpoint binding does not match the completed search')
    history = read_record(source / 'opt_history.json')
    groups = history['_generations']
    if [row['generation_num'] for row in groups] != list(range(profile['generations'] + 1)):
        raise ValueError('The source history does not contain the completed generation sequence')
    rows = [read_record(source / f'generation-{i:02d}.json') for i in range(len(groups))]
    members = [group['data'] for group in groups]
    prefix = verified_prefix(receipt, rows, members)
    for index, candidates in enumerate(prefix.generations):
        folder = checkpoint / f'generation-{index:02d}'
        ids = [row['candidate_id'] for row in candidates]
        if not _same(read_record(folder / 'plan.json'), dict(index=index, candidates=ids)):
            raise ValueError(f'Legacy checkpoint plan differs at generation {index}')
        for candidate in candidates:
            path = folder / (candidate['candidate_id'] + '.json')
            if not _same(read_record(path), candidate):
                raise ValueError(f'Legacy checkpoint differs: {candidate["candidate_id"]}')
    return seal_record(dict(version=SNAPSHOT, commit=commit, pywavelets=waves, receipt=receipt,
                            generations=rows, members=members,
                            history_sha256=_sha(history)))


def plan_continuation(snapshot, expected, extra_generations, runtime, *, legacy_runtime,
                      development_sha256, train_sha256):
    source = checked_payload(snapshot, expected)
    if (source['version'] != SNAPSHOT or source['commit'] != LEGACY_COMMIT
            or type(extra_generations) is not int or extra_generations < 1 or not _is_sha(runtime)):
        raise ValueError('Unsupported continuation transition or generation budget')
    if source['receipt']['runtime_sha256'] != legacy_runtime:
        raise ValueError('The current host, Python or dependency environment differs from the legacy search')
    if source.get('pywavelets') != _wavelet_runtime():
        raise ValueError('PyWavelets provenance is missing or differs from the legacy export')
    prefix = verified_prefix(source['receipt'], source['generations'], source['members'])
    profile = prefix.profile
    if (profile['development_sha256'], profile['train_sha256']) != (development_sha256, train_sha256):
        raise ValueError('The supplied TRAIN is not the saved search input')
    boundary = profile['generations']
    plan = seal_record(dict(version=PLAN, prefix_sha256=expected, source_runtime=source['receipt']['runtime_sha256'],
                            source_receipt_sha256=_sha(source['receipt']),
                            source_history_sha256=source['history_sha256'], runtime=runtime,
                            from_generation=boundary, first_new_generation=boundary + 1,
                            through_generation=boundary + extra_generations, reused=prefix.evaluations,
                            new_evaluations=extra_generations * (POPULATION - ELITES), dataset=profile['dataset']))
    return prefix, plan


def continuation_result(plan, plan_sha256, receipt):
    reused_steps = receipt['steps'][:plan['from_generation'] + 1]
    if (receipt['status'] != 'complete' or receipt['dataset'] != plan['dataset']
            or receipt['runtime_sha256'] != plan['runtime']
            or receipt['generations'] != plan['through_generation'] or receipt['official_test_used'] is not False
            or len(receipt['steps']) != plan['through_generation'] + 1
            or len(reused_steps) != plan['from_generation'] + 1
            or any(step['index'] != index or step['status'] != 'complete'
                   or step.get('reused') != step['candidates'] for index, step in enumerate(reused_steps))
            or sum(step['reused'] for step in reused_steps) != plan['reused']):
        raise ValueError('The completed search did not restore the authorized prefix')
    return seal_record(dict(version=COMPLETION, plan_sha256=plan_sha256, prefix_sha256=plan['prefix_sha256'],
                            receipt_sha256=_sha(receipt), reused_evaluations=plan['reused']))


def _write_or_check(path, value):
    if path.exists():
        if not _same(read_record(path), value):
            raise ValueError('Continuation files do not match the verified prefix')
    else:
        write_record(path, value)


def _install_prefix(output, prefix, plan):
    root = output / 'checkpoint'
    root.mkdir(exist_ok=True)
    profile = dict(prefix.profile, generations=plan['payload']['through_generation'])
    _write_or_check(root / 'search-binding.json', dict(schema=1, revision=plan['payload']['runtime'], **profile))
    for index, candidates in enumerate(prefix.generations):
        folder = root / f'generation-{index:02d}'
        folder.mkdir(exist_ok=True)
        _write_or_check(folder / 'plan.json', dict(index=index, candidates=[row['candidate_id'] for row in candidates]))
        for row in candidates:
            _write_or_check(folder / (row['candidate_id'] + '.json'), row)
    _write_or_check(output / 'continuation.json', plan)


def initialize_continuation(output, prefix, plan):
    """Atomically publish a new output directory; do not repair an existing one silently."""
    output = Path(output)
    if any((parent / 'checkpoint' / 'search-binding.json').exists()
           for parent in output.resolve().parents):
        raise ValueError('Continuation output must be outside an existing search')
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(output.name + '.continuation.lock')
    with FileLock(str(lock), timeout=0):
        if output.exists():
            if not _same(read_record(output / 'continuation.json'), plan):
                raise ValueError('Output belongs to a different continuation')
            for index, candidates in enumerate(prefix.generations):
                folder = output / 'checkpoint' / f'generation-{index:02d}'
                expected = dict(index=index, candidates=[row['candidate_id'] for row in candidates])
                if not _same(read_record(folder / 'plan.json'), expected):
                    raise ValueError(f'Imported plan changed at generation {index}')
                for row in candidates:
                    if not _same(read_record(folder / (row['candidate_id'] + '.json')), row):
                        raise ValueError('Imported candidate was changed')
            return
        with TemporaryDirectory(dir=output.parent) as temp:
            staged = Path(temp) / 'run'
            staged.mkdir()
            _install_prefix(staged, prefix, plan)
            staged.rename(output)


def main(argv=None):
    from benchmark.industrial.experiments.supervised_pilot.tsc_v3_admission import GpuAdmission

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    export = commands.add_parser('export')
    export.add_argument('--source', required=True, type=Path)
    export.add_argument('--snapshot', required=True, type=Path)
    export.add_argument('--legacy-pywavelets', required=True,
                        help='PyWavelets version from the original search environment record')
    for name in ('plan', 'run'):
        command = commands.add_parser(name)
        command.add_argument('--candidate-checkout', type=Path,
                             help='Run in a clean, previously verified candidate checkout')
        command.add_argument('--snapshot', required=True, type=Path)
        command.add_argument('--snapshot-sha256', required=True)
        command.add_argument('--development', required=True, type=Path)
        command.add_argument('--development-sha256', required=True)
        command.add_argument('--extra-generations', required=True, type=int)
        if name == 'run':
            command.add_argument('--output', required=True, type=Path)
            command.add_argument('--plan-sha256', required=True)
    args = parser.parse_args(argv)
    if args.action != 'export' and args.candidate_checkout is not None:
        return _run_candidate_checkout(args)
    runtime = search_journal.runtime_revision()
    if args.action == 'export':
        if args.snapshot.resolve().is_relative_to(args.source.resolve()):
            parser.error('Write the snapshot outside the original search directory')
        snapshot = export_prefix(args.source, runtime=runtime, commit=_git('rev-parse', 'HEAD'),
                                 legacy_pywavelets=args.legacy_pywavelets)
        _write_or_check(args.snapshot, snapshot)
        print(snapshot['sha256'])
        return
    verify_replay_code()
    _, meta = read_development(args.development, args.development_sha256)
    prefix, plan = plan_continuation(read_record(args.snapshot), args.snapshot_sha256, args.extra_generations, runtime,
                                     legacy_runtime=search_journal.runtime_revision(source_commit=LEGACY_COMMIT),
                                     development_sha256=args.development_sha256, train_sha256=meta['train_sha256'])
    if args.action == 'plan':
        print(canonical_bytes(plan).decode())
        return
    from benchmark.industrial.experiments.supervised_pilot.tsc_work_dispatch import TscDaskMode

    request = checked_payload(plan, args.plan_sha256)
    config = GpuAdmission(**prefix.profile['accelerator'])
    if not _same(asdict(config), prefix.profile['accelerator']):
        raise ValueError('The saved executor configuration changed during validation')
    initialize_continuation(args.output, prefix, plan)
    # The archived binding uses candidate execution; a different evaluator needs a separate transition.
    receipt = run_on_development(args.development, args.development_sha256, args.output, config,
                                 prefix.profile['seed'], request['through_generation'], dask_mode=TscDaskMode.CANDIDATE)
    if receipt['status'] != 'complete':
        return 1
    result = continuation_result(request, args.plan_sha256, receipt)
    _write_or_check(args.output / 'continuation-result.json', result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
