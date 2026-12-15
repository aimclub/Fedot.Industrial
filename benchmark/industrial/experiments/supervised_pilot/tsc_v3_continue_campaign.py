"""Seal or check a successor of the stopped single-seed UCR TRAIN campaign."""

import argparse
from dataclasses import asdict, replace
from math import isfinite
from pathlib import Path

from filelock import FileLock

from fedot_ind.core.optimizer.evaluation.dask_stages import AcceleratorBudget

from .data import canonical_bytes, digest
from .execution import read_record, write_record
from .search_journal import runtime_revision
from .staged import PilotAccelerator
from .tsc_space_v3 import ELITES, VERSION, parse_tsc_graph
from .tsc_v3_admission import GpuAdmission
from .tsc_v3_campaign import campaign_plan
from .tsc_v3_official import _matches_budget
from .tsc_v3_search import run_on_development
from .tsc_work_dispatch import TscDaskMode, validate_shared_cuda

FIXED_SEED = 42
SOURCE_VERSION = 'tsc_ucr_one_seed@1'
PLAN_VERSION = 'tsc_ucr_shared_successor@1'
MODE = TscDaskMode.SHARED_CUDA_DETERMINISTIC


def _identity(value):
    return digest(canonical_bytes(value))


def _source_plan(seal, record, expected_hash):
    source = record['plan']
    if record['sha256'] != expected_hash or _identity(source) != expected_hash:
        raise ValueError('The source campaign does not match the authorized digest')
    expected = campaign_plan(seal)
    if (source['version'] != SOURCE_VERSION or source['original_plan_sha256'] != _identity(expected)
            or source['seed'] != FIXED_SEED or source['official_test_used'] is not False
            or source['generations'] != expected['generations'] or source['population'] != expected['population']
            or source['fallback'] != expected['fallback']
            or source['jobs'] != [item for item in expected['jobs'] if item['seed'] == FIXED_SEED]):
        raise ValueError('The source campaign differs from the sealed one-seed TRAIN protocol')
    return source


def _source_receipt(path, job, source, entry):
    if not path.is_file():
        return None
    result = read_record(path)
    expected = dict(**job, train_sha256=entry['train_sha256'], runtime_sha256=source['runtime_sha256'],
                    accelerator=source['gpu'], generations=source['generations'], population=source['population'],
                    graph_version=VERSION, elites=ELITES)
    if (any(result.get(key) != value for key, value in expected.items())
            or result['official_test_used'] is not False or result['status'] not in ('complete', 'incomplete')):
        raise ValueError(f'{path} does not match the sealed source search')
    if result['status'] == 'complete':
        winner = result['winner']
        if (not _matches_budget(result) or parse_tsc_graph(winner['graph']).key != winner['graph_sha256']
                or type(winner['loss']) not in (int, float) or not isfinite(winner['loss'])
                or not 0 <= winner['loss'] <= 1):
            raise ValueError(f'{path} is not evidence of a complete search')
    return result


def build_continuation(seal, source_root, source_hash, revision):
    if (source_root / 'seed42-exit.txt').read_text(encoding='ascii').strip() != '130':
        raise ValueError('A successor requires an explicitly stopped source campaign')
    source = _source_plan(seal, read_record(source_root / 'seed42-campaign-plan.json'), source_hash)
    config = replace(GpuAdmission(**source['gpu']), candidate_seconds=None, total_seconds=None)
    accelerator = PilotAccelerator(AcceleratorBudget(config.slots, config.memory_mib), config.stage_mib)
    validate_shared_cuda(workers=config.workers, accelerator=accelerator)
    entries = {entry['dataset']: entry for entry in seal['datasets']}
    carried, pending = [], []
    for job in source['jobs']:
        relative = Path('search') / job['dataset'] / str(FIXED_SEED)
        path = source_root / relative
        receipt = _source_receipt(path / 'search.json', job, source, entries[job['dataset']])
        if receipt is not None and receipt['status'] == 'complete':
            carried.append(dict(**job, receipt=(relative / 'search.json').as_posix(), sha256=_identity(receipt)))
        else:
            pending.append(dict(**job, start='fresh-with-archived-partial' if path.exists() else 'fresh',
                                partial_receipt_sha256=None if receipt is None else _identity(receipt)))
    plan = dict(version=PLAN_VERSION, source_campaign=str(source_root), source_plan_sha256=source_hash,
                source_runtime_sha256=source['runtime_sha256'], runtime_sha256=revision,
                seal_sha256=_identity(seal), official_test_used=False, seed=FIXED_SEED,
                generations=source['generations'], population=source['population'], fallback=source['fallback'],
                dask_mode=MODE.value, gpu=asdict(config), carried=carried, pending=pending)
    return dict(plan=plan, sha256=_identity(plan))


def _run(plan, bundle, output):
    config = GpuAdmission(**plan['gpu'])
    records = []
    for item in plan['pending']:
        name, seed = item['dataset'], item['seed']
        result = run_on_development(bundle / name / 'development', item['development_sha256'],
                                    output / 'search' / name / str(seed), config, seed, plan['generations'],
                                    dask_mode=MODE)
        records.append(dict(dataset=name, seed=seed, status=result['status']))
        write_record(output / 'search-status.json', records)
        print(f"{name}/{seed}: {result['status']}", flush=True)
    return all(row['status'] == 'complete' for row in records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'check', 'run'))
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--source-plan-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--plan-sha256')
    parser.add_argument('--restart-archived-partial', action='store_true')
    args = parser.parse_args(argv)
    source, output, bundle = args.source.resolve(), args.output.resolve(), args.bundle.resolve()
    if (output == source or output.is_relative_to(source) or source.is_relative_to(output)
            or output == bundle or output.is_relative_to(bundle) or bundle.is_relative_to(output)):
        parser.error('Output must be separate from the source campaign and TRAIN bundle')
    receipt = build_continuation(read_record(bundle / 'seal.json'), source, args.source_plan_sha256,
                                 runtime_revision())
    plan, identity = receipt['plan'], receipt['sha256']
    path = output / 'continuation-plan.json'
    if args.action == 'prepare':
        output.mkdir(parents=True, exist_ok=True)
    elif not output.is_dir() or args.plan_sha256 != identity:
        parser.error('Check or run requires the prepared continuation digest')
    with FileLock(str(output / 'continuation.lock'), timeout=0):
        if path.is_file():
            if read_record(path) != receipt:
                raise ValueError('The continuation plan or its source receipts have changed')
        elif args.action == 'prepare':
            write_record(path, receipt)
        else:
            raise ValueError('No prepared continuation plan')
        if args.action != 'run':
            partial = [row['dataset'] for row in plan['pending'] if row['start'] != 'fresh']
            print(f"{identity}: {len(plan['carried'])} carried, {len(plan['pending'])} pending; "
                  f"archived partial: {partial}")
            return 0
        if not args.restart_archived_partial and any(row['start'] != 'fresh' for row in plan['pending']):
            parser.error('Running requires explicit agreement to restart the archived partial searches')
        return 0 if _run(plan, bundle, output) else 1


if __name__ == '__main__':
    raise SystemExit(main())
