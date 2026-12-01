"""Plan, prepare, run and assess the supervised TRAIN-only pilots."""

import argparse
import json
from pathlib import Path
from subprocess import TimeoutExpired
import sys

from .protocol import TSC_SEARCH_SPACE_VERSION, TSC_VERSION, TSER_VERSION, tsc_protocol, tser_preflight_plan


def _layout(bundle, output, mode, protocol, scheduler=None, recovery=None):
    from .data import canonical_bytes, digest
    from .execution import read_record, write_record

    seal = read_record(bundle / 'seal.json')
    expected = protocol.as_payload()
    if seal.get('protocol') == TSER_VERSION:
        from .regression_inputs import tser_profile
        expected = tser_profile()
    if (seal.get('official_test_used') is not False or seal.get('protocol') != expected['version']
            or seal.get('protocol_sha256') != digest(canonical_bytes(expected))):
        raise ValueError('A matching TRAIN-only seal is required')
    if mode == 'run':
        record = dict(seal_sha256=digest(canonical_bytes(seal)), device='cuda:0', protocol=seal['protocol'],
                      protocol_sha256=seal['protocol_sha256'], scheduler=scheduler)
        if recovery is not None:
            record['recovery'] = recovery
        if recovery is not None and recovery['checkpoint'] and output.exists():
            if read_record(output / 'run.json') != record:
                raise ValueError('The recovery output belongs to another configuration or revision')
        else:
            output.mkdir(parents=True, exist_ok=False)
            write_record(output / 'run.json', record)
    elif read_record(output / 'run.json')['seal_sha256'] != digest(canonical_bytes(seal)):
        raise ValueError('The search output belongs to a different seal')
    return seal


def _admission_datasets(seal):
    return seal['datasets'] if seal['protocol'] == TSER_VERSION else seal['datasets'][:1]


def _require_admission(bundle, admission, scheduler=None):
    from .data import canonical_bytes, digest
    from .execution import read_record

    seal = read_record(bundle / 'seal.json')
    admitted_run = read_record(admission / 'run.json')
    if admitted_run['seal_sha256'] != digest(canonical_bytes(seal)):
        raise ValueError('CUDA admission belongs to a different seal')
    if admitted_run.get('scheduler') != scheduler:
        raise ValueError('CUDA admission used different executor settings')
    datasets = _admission_datasets(seal)
    expected = [dict(dataset=row['dataset'], exit_code=0) for row in datasets]
    if seal['protocol'] == TSER_VERSION and read_record(admission / 'admit_status.json') != expected:
        raise ValueError('CUDA admission did not exit successfully for every required dataset')
    for dataset in datasets:
        rows = read_record(admission / dataset['dataset'] / 'admit' / 'cuda_admission.json')['results']
        if len(rows) != 3 or not all(
            row['status'] == 'succeeded' and row['value']['folds'][0]['training']
            and all(item['device'] == 'cuda:0' for item in row['value']['folds'][0]['training'])
            for row in rows
        ):
            raise ValueError(f"{dataset['dataset']}: all three neural operations must pass CUDA admission")


def _execute(mode, bundle, output, protocol, admission=None, scheduler=None, recovery=None):
    if mode == 'run':
        _require_admission(bundle, admission, scheduler)
    if recovery is not None and recovery['checkpoint']:
        from filelock import FileLock

        output.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(output.resolve()) + '.lock', timeout=0):
            seal = _layout(bundle, output, mode, protocol, scheduler, recovery)
            return _run_stages(mode, bundle, output, protocol, scheduler, seal, recovery)
    seal = _layout(bundle, output, mode, protocol, scheduler, recovery)
    return _run_stages(mode, bundle, output, protocol, scheduler, seal, recovery)


def _run_stages(mode, bundle, output, protocol, scheduler, seal, recovery):
    from ..evolution_parallelism.supervisor import run_guarded
    from .execution import write_record

    budget = protocol.search
    rows = []
    for source in seal['datasets']:
        name = source['dataset']
        stages = ('calibrate', *map(str, budget.seeds)) if mode == 'run' else tuple(map(str, budget.seeds))
        for stage in stages:
            action = 'assess' if mode == 'assess' else 'run'
            command = (sys.executable, '-m', __package__, '_stage', action, str(bundle.resolve()),
                       str(output.resolve()), name, stage, *_scheduler_args(scheduler), *_recovery_args(recovery))
            try:
                code = run_guarded(command, timeout_seconds=budget.process_seconds,
                                   search_seconds=budget.search_seconds)
            except TimeoutExpired:
                code = 124
            rows.append(dict(dataset=name, stage=stage, exit_code=code))
            write_record(output / f'{mode}_status.json', rows)
            if code and stage == 'calibrate':
                break
    return 1 if any(row['exit_code'] for row in rows) else 0


def _scheduler_args(scheduler):
    if scheduler is None:
        return ()
    return ('--dask-workers', str(scheduler['workers']), '--staged-budget', *map(str, scheduler['budget']))


def _scheduler(args):
    values = args.staged_budget
    if values is None:
        if args.dask_workers != 2:
            raise ValueError('Custom workers require an explicit staged budget')
        return None
    slots, memory, reserve = values
    if not (1 <= slots <= args.dask_workers and slots * reserve <= memory and 1 <= reserve):
        raise ValueError('Staged GPU slots and reservations must fit the declared worker and memory budgets')
    return dict(workers=args.dask_workers, budget=values)


def _scheduler_options(parser):
    parser.add_argument('--dask-workers', type=int, default=2)
    parser.add_argument('--staged-budget', type=int, nargs=3, metavar=('SLOTS', 'MEMORY_MIB', 'STAGE_MIB'))


def _recovery_options(parser):
    parser.add_argument('--checkpoint', action='store_true')
    parser.add_argument('--branch-cache', type=Path)


def _recovery(args):
    if not args.checkpoint and args.branch_cache is None:
        return None
    from .search_journal import runtime_revision

    return dict(checkpoint=args.checkpoint, revision=runtime_revision(),
                branch_cache=None if args.branch_cache is None else str(args.branch_cache.resolve()))


def _recovery_args(recovery):
    if recovery is None:
        return ()
    checkpoint = ('--checkpoint',) if recovery['checkpoint'] else ()
    cache = () if recovery['branch_cache'] is None else ('--branch-cache', recovery['branch_cache'])
    return checkpoint + cache


def _stage(args, protocol):
    from .assessment import assess
    from .execution import calibrate, cuda_admission, read_record, search

    from fedot_ind.core.optimizer.evaluation.dask_config import DaskExecutionConfig
    from fedot_ind.core.optimizer.evaluation.dask_executor import DaskEvaluationSession
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('The supervised pilot requires a CUDA device. No fallback to CPU is allowed.')
    seal = read_record(args.bundle / 'seal.json')
    regression = seal['protocol'] == TSER_VERSION
    record, = (value for value in seal['datasets'] if value['dataset'] == args.dataset)
    data = args.bundle / args.dataset
    root = args.output / args.dataset
    root.mkdir(exist_ok=True)
    run_budget = protocol.search
    path = root / args.stage
    if args.mode == 'assess':
        return assess(data, path, record, read_record(root / 'calibrate' / 'recipes.json'), run_budget)
    recovery = _recovery(args)
    if recovery is not None and read_record(args.output / 'run.json').get('recovery') != recovery:
        raise ValueError('Worker recovery settings differ from the run receipt')
    path.mkdir(exist_ok=args.checkpoint)
    if args.checkpoint and args.stage == 'calibrate' and (path / 'recipes.json').is_file():
        if read_record(path / 'recipes.json')['development_sha256'] != record['development']:
            raise ValueError('The calibration record belongs to a different TRAIN split')
        return 0
    scheduler = _scheduler(args)
    accelerator = None
    if scheduler is not None:
        from .staged import PilotAccelerator
        from fedot_ind.core.optimizer.evaluation.dask_stages import AcceleratorBudget
        slots, memory, reserve = scheduler['budget']
        accelerator = PilotAccelerator(AcceleratorBudget(slots, memory), reserve)
    with DaskEvaluationSession(args.dask_workers, DaskExecutionConfig()) as session:
        if args.stage == 'admit':
            return 0 if cuda_admission(session, data / 'development', path, run_budget, protocol.profile.split_seed,
                                       record['development'], regression=regression, accelerator=accelerator) else 1
        if args.stage == 'calibrate':
            calibrate(session, data / 'development', path, run_budget, protocol.profile.split_seed,
                      record['development'], regression=regression, accelerator=accelerator)
        else:
            if int(args.stage) not in run_budget.seeds:
                raise ValueError('Unexpected search seed')
            from .branch_cache import BranchCache
            from .search_journal import SearchJournal

            journal = SearchJournal(path / 'checkpoint', recovery['revision']) if args.checkpoint else None
            cache = (None if args.branch_cache is None
                     else BranchCache(Path(recovery['branch_cache']), recovery['revision']))
            row = search(session, data / 'development', path, run_budget, int(args.stage),
                         record['development'], read_record(root / 'calibrate' / 'recipes.json'),
                         regression=regression, accelerator=accelerator, journal=journal, branch_cache=cache)
            return 0 if row['status'] == 'complete' else 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('plan').add_argument('--protocol', choices=(TSC_VERSION, TSER_VERSION), required=True)
    seal = commands.add_parser('seal')
    seal.add_argument('--data-root', type=Path, required=True)
    seal.add_argument('--output', type=Path, required=True)
    seal.add_argument('--tser-evidence', type=Path)
    for label in ('run', 'assess'):
        command = commands.add_parser(label)
        command.add_argument('--bundle', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
        if label == 'run':
            command.add_argument('--admission', type=Path, required=True)
            _scheduler_options(command)
            _recovery_options(command)
    admission = commands.add_parser('admit')
    admission.add_argument('--bundle', type=Path, required=True)
    admission.add_argument('--output', type=Path, required=True)
    _scheduler_options(admission)
    stage = commands.add_parser('_stage')
    stage.add_argument('mode', choices=('run', 'assess'))
    stage.add_argument('bundle', type=Path)
    stage.add_argument('output', type=Path)
    stage.add_argument('dataset')
    stage.add_argument('stage')
    _scheduler_options(stage)
    _recovery_options(stage)
    args = parser.parse_args(argv)
    if args.action == 'plan' and args.protocol == TSER_VERSION:
        print(json.dumps(tser_preflight_plan(), indent=2))
        return 0
    protocol = tsc_protocol()
    if args.action == 'plan':
        print(json.dumps(dict(protocol=protocol.version, search_space=TSC_SEARCH_SPACE_VERSION,
                              tasks=protocol.tasks(), official_test_used=False), indent=2))
        return 0
    if args.action == 'seal':
        from .data import seal_tsc
        if args.tser_evidence is None:
            receipt = seal_tsc(protocol, args.data_root, args.output)
        else:
            from .regression_inputs import seal_regression
            receipt = seal_regression(args.data_root, args.output, args.tser_evidence)
        print(json.dumps(receipt, indent=2))
        return 0
    if args.action == '_stage':
        return _stage(args, protocol)
    if args.action == 'admit':
        from ..evolution_parallelism.supervisor import run_guarded
        from .execution import write_record

        scheduler = _scheduler(args)
        seal = _layout(args.bundle, args.output, 'run', protocol, scheduler)
        rows = []
        for dataset in _admission_datasets(seal):
            name = dataset['dataset']
            command = (sys.executable, '-m', __package__, '_stage', 'run', str(args.bundle.resolve()),
                       str(args.output.resolve()), name, 'admit', *_scheduler_args(scheduler))
            try:
                code = run_guarded(command, timeout_seconds=protocol.search.process_seconds,
                                   search_seconds=protocol.search.search_seconds)
            except TimeoutExpired:
                code = 124
            rows.append(dict(dataset=name, exit_code=code))
            write_record(args.output / 'admit_status.json', rows)
        return 1 if any(row['exit_code'] for row in rows) else 0
    scheduler = _scheduler(args) if args.action == 'run' else None
    recovery = _recovery(args) if args.action == 'run' else None
    return _execute(args.action, args.bundle, args.output, protocol, getattr(args, 'admission', None), scheduler,
                    recovery)


if __name__ == '__main__':
    sys.exit(main())
