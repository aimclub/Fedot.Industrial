"""Freeze and compare the three host scheduling policies on identical TRAIN tasks."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from benchmark.industrial.protocols.paper import identity
from benchmark.industrial.protocols.paper_forecast_recipes import ORDERED_WINDOWS

from .comparison import check_rows, compare, summarize
from .dispatch import Job, dump, run_block
from .live_probe import live_probe
from .monitor_context import monitor_context
from .resources import LANES, ROTATIONS


def read(path):
    return json.loads(path.read_bytes())


def _regression(root, archive_pin, pilot_pin):
    from benchmark.industrial.experiments.supervised_pilot.data import canonical_bytes, digest, read_development
    from benchmark.industrial.experiments.supervised_pilot.regression_inputs import tser_profile
    from benchmark.industrial.protocols.paper_tser import load_train

    source = root / 'inputs/tser'
    archive = root / 'inputs/tser-v2'
    if (sha256((archive / 'train-pins.json').read_bytes()).hexdigest() != archive_pin
            or sha256((source / 'seal.json').read_bytes()).hexdigest() != pilot_pin):
        raise ValueError('Different TSER inputs')
    pins, seal = read(archive / 'train-pins.json'), read(source / 'seal.json')
    profile = tser_profile()
    if (seal['official_test_used'] is not False or seal['protocol_sha256'] != digest(canonical_bytes(profile))
            or seal['protocol'] != profile['version']):
        raise ValueError('Different TSER protocol')
    checks = {}
    for case in profile['datasets']:
        name = case['name']
        record, = (row for row in seal['datasets'] if row['dataset'] == name)
        panel, info = read_development(source / name / 'development', record['development'])
        if any(case[k] != info[k] for k in ('split_sha256', 'train_sha256')):
            raise ValueError(f'{name}: changed pilot inputs')
        if name != 'Tecator':
            released = load_train(archive, name, pins[name]['receipt'], pins[name]['sha256'])
            if (not np.array_equal(panel.features, released.features[panel.rows])
                    or not np.array_equal(panel.target, released.target[panel.rows])):
                raise ValueError(f'{name}: v2 TRAIN differs on development rows')
        checks[name] = dict(rows=len(panel.rows), external=name == 'Tecator',
                            train=case['train_sha256'], archive=pins.get(name, {}).get('sha256'))
    return identity(seal), checks


def harness():
    return {path.name: sha256(path.read_bytes()).hexdigest() for path in Path(__file__).parent.glob('*.py')}


def freeze(root, selection_pin, archive_pin, pilot_pin, *, resident_monitor=False):
    from benchmark.industrial.experiments.supervised_pilot.paper_admission import NAMES
    from benchmark.industrial.experiments.supervised_pilot.search_journal import runtime_revision
    from .forecast import task, verify_screen

    selection = read(root / 'screen/selection.json')
    panel = root / 'panel'
    cohort = read(panel / 'cohort.json')
    tasks = cohort['tasks']
    if identity(read(panel / 'seal.json')) != cohort['seal']:
        raise ValueError('Different M4 prefix seal')
    if (identity(selection) != selection_pin or len(tasks) != 6
            or set(tasks) != set(selection['reports'])):
        raise ValueError('Not the six frozen M4 tasks')
    for name in tasks:
        plan = task(panel, selection['cohort'], name)
        report = read(root / 'screen' / name / 'screen.json')
        if verify_screen(plan, report) != selection['reports'][name]:
            raise ValueError('Changed recipe after screening')
    seal, checks = _regression(root, archive_pin, pilot_pin)
    cases = dict(tsc=list(NAMES), tser=list(checks), m4=sorted(tasks))
    plan = dict(runtime=runtime_revision(), cases=cases, selection=selection_pin, tser_seal=seal,
                checks=checks, harness=harness(), modes=ROTATIONS, role='train', cold=True,
                supervised_fit_profile=ORDERED_WINDOWS, resident_monitor=resident_monitor)
    dump(root / 'packets.json', plan)
    return identity(plan)


def _jobs(root, folder, cases, pin):
    jobs = {lane: [] for lane in LANES}
    for lane, names in cases.items():
        for name in names:
            job = f'{lane}-{name}'
            command = ('timeout', '--kill-after=30', '1200', sys.executable, '-m', __package__ + '.packet',
                       str(root), pin, lane, name,
                       str(folder / job))
            jobs[lane].append(Job(job, command))
    return jobs


def _read_block(folder, expected, pin):
    for job, lane in expected.items():
        row = read(folder / job / 'record.json')
        if row['plan'] != pin or row['lane'] != lane or job != lane + '-' + row['case']:
            raise ValueError(f'Wrong packet {job}')
        yield job, row['rows']


def run(root, pin, output):
    plan = read(root / 'packets.json')
    if identity(plan) != pin or plan['harness'] != harness() or plan['role'] != 'train':
        raise ValueError('Unexpected packet plan or code')
    if type(plan.get('resident_monitor')) is not bool:
        raise ValueError('Expected a pinned boolean monitor policy')
    expected = {f'{lane}-{case}': lane for lane, names in plan['cases'].items() for case in names}
    output.mkdir()
    baseline, rows = None, []
    for repetition, order in enumerate(ROTATIONS):
        group = {}
        for mode in order:
            folder = output / f'{repetition}-{mode}'
            lifetime = monitor_context() if plan['resident_monitor'] else nullcontext()
            with lifetime as info, live_probe() as observer:
                block = run_block(folder, mode, _jobs(root, folder, plan['cases'], pin), observer=observer)
            if info is not None:
                dump(folder / 'monitor.json', info)
            result = summarize(block, expected)
            observed = dict(_read_block(folder, expected, pin))
            if baseline is None:
                baseline = observed
            result['max_absolute_delta'] = max(check_rows(baseline[k], observed[k]) for k in expected)
            group[mode] = result
            dump(folder / 'verified.json', result)
            print(folder.name, result['seconds'], result['max_absolute_delta'], flush=True)
        rows.append(group)
    dump(output / 'summary.json', dict(plan=pin, blocks=rows, **compare(rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    sub = parser.add_subparsers(dest='action', required=True)
    prepare = sub.add_parser('freeze')
    prepare.add_argument('--resident-monitor', action='store_true',
                         help='Retain a CUDA context in the observer for each block, not in the cold workers')
    for name in ('selection_pin', 'archive_pin', 'pilot_pin'):
        prepare.add_argument(name)
    execute = sub.add_parser('run')
    execute.add_argument('pin')
    execute.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.action == 'freeze':
        print('packets', freeze(args.root.resolve(), args.selection_pin, args.archive_pin, args.pilot_pin,
                                resident_monitor=args.resident_monitor))
    else:
        run(args.root.resolve(), args.pin, args.output.resolve())


if __name__ == '__main__':
    main()
