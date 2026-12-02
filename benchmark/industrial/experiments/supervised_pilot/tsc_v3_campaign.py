"""Plan the fixed UCR-128 matrix or execute it in a single owned search lane."""

import argparse
from dataclasses import asdict
from pathlib import Path
import re

from filelock import FileLock

from .data import canonical_bytes, digest
from .execution import read_record, write_record
from .tsc_space_v3 import ELITES, EVOLUTION_GENERATIONS, POPULATION, VERSION
from .tsc_v3_admission import GpuAdmission
from .tsc_v3_official import SEEDS
from .tsc_v3_search import run_on_development
from .tsc_v3_ucr import FALLBACK, PREPROCESSING, VARIABLE_LENGTH


def campaign_plan(seal):
    if (seal['official_test_used'] is not False or seal['preprocessing'] != PREPROCESSING
            or seal['variable_length'] != VARIABLE_LENGTH):
        raise ValueError('Expected the sealed UCR-128 TRAIN bundle')
    entries = seal['datasets']
    names = {row['dataset'] for row in entries}
    if (len(names) != len(entries) or len(names) != 128 or not FALLBACK <= names
            or any(re.fullmatch(r'[A-Za-z][A-Za-z0-9]*', name) is None for name in names)):
        raise ValueError('Expected 128 distinct named UCR datasets')
    jobs = []
    for row in entries:
        name = row['dataset']
        method = '1nn_euclidean' if name in FALLBACK else 'evolution'
        if row['method'] != method or re.fullmatch('[a-f0-9]{64}', row['development']) is None:
            raise ValueError('The TRAIN method or development identity does not match the campaign')
        if method == 'evolution':
            jobs.extend(dict(dataset=name, seed=seed, development_sha256=row['development']) for seed in SEEDS)
    return dict(version='tsc_ucr_campaign@3', graph_version=VERSION, official_test_used=False,
                seal_sha256=digest(canonical_bytes(seal)), population=POPULATION, generations=EVOLUTION_GENERATIONS,
                elites=ELITES, fallback=sorted(FALLBACK), jobs=jobs)


def run_campaign(plan, bundle, output, config):
    """One lane bounds GPU reservations across the entire campaign."""
    status = []
    for job in plan['jobs']:
        name, seed = job['dataset'], job['seed']
        path = output / 'search' / name / str(seed)
        result = run_on_development(bundle / name / 'development', job['development_sha256'], path,
                                    config, seed, plan['generations'])
        status.append(dict(dataset=name, seed=seed, status=result['status']))
        write_record(output / 'search-status.json', status)
        print(f"{name}/{seed}: {result['status']}", flush=True)
    return all(item['status'] == 'complete' for item in status)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'run'))
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--plan-sha256')
    for name in ('workers', 'slots', 'memory-mib', 'stage-mib', 'candidate-seconds', 'total-seconds'):
        parser.add_argument(f'--{name}', type=int)
    args = parser.parse_args(argv)
    plan = campaign_plan(read_record(args.bundle / 'seal.json'))
    identity = digest(canonical_bytes(plan))
    args.output.mkdir(parents=True, exist_ok=True)
    if args.action == 'plan':
        write_record(args.output / 'campaign-plan.json', dict(plan=plan, sha256=identity))
        print(f"{len(plan['jobs'])} searches; plan SHA-256 {identity}")
        return 0
    if args.plan_sha256 != identity:
        parser.error('Running the campaign requires the approved plan digest')
    options = {name: getattr(args, name) for name in GpuAdmission.__dataclass_fields__}
    if any(value is None for value in options.values()):
        parser.error('Running the campaign requires an explicit GPU budget')
    config = GpuAdmission(**options)
    with FileLock(str(args.output / 'campaign.lock'), timeout=0):
        launch = dict(plan_sha256=identity, gpu=asdict(config))
        path = args.output / 'campaign-launch.json'
        if path.exists() and read_record(path) != launch:
            raise ValueError('A running or completed campaign cannot change its declared GPU budget')
        if not path.exists():
            write_record(path, launch)
        return 0 if run_campaign(plan, args.bundle, args.output, config) else 1


if __name__ == '__main__':
    raise SystemExit(main())
