"""Verify split-zero TSER reference metrics and archive input identity."""

import argparse
import csv
from io import BytesIO, StringIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import numpy as np

from .data import canonical_bytes, digest
from .execution import read_record, write_record
from .regression import parse_regression_panel
from .suite_data import TSER

ROOT = 'https://timeseriesclassification.com'
METHODS = ('1NN-DTW', '1NN-ED', '5NN-DTW', '5NN-ED', 'CNN', 'DrCIF', 'FCN', 'FPCR-b-spline',
           'FPCR', 'FreshPRINCE', 'GridSVR', 'InceptionTime', 'ROCKET', 'RandF', 'ResNet', 'Ridge',
           'RotF', 'SingleInceptionTime', 'XGBoost')


def _read(url, limit):
    with urlopen(url, timeout=20) as response:
        raw = response.read(limit + 1)
    if len(raw) > limit:
        raise ValueError('Reference response exceeds its size bound')
    return raw


def collect(destination):
    values, failures = [], []
    for model in METHODS:
        url = f'{ROOT}/results/ReferenceResults/regression/rmse/{model}_rmse.csv'
        try:
            rows = csv.reader(StringIO(_read(url, 2 * 1024**2).decode('utf-8-sig')))
            header = next(rows)
            index = header.index('0')
            for row in rows:
                if row and row[0] in TSER and len(row) > index and row[index]:
                    value = float(row[index])
                    if np.isfinite(value) and value >= 0:
                        values.append(dict(dataset=row[0], model=model, rmse=value, split=0, source=url))
        except (OSError, ValueError, UnicodeError, StopIteration) as error:
            failures.append(dict(model=model, source=url, reason=str(error)))
    write_record(destination, dict(rows=values, failures=failures))


def _same_ts(name, path, local, raw):
    ours = parse_regression_panel(path, local, name)
    reference = parse_regression_panel(path, raw, name)
    return (np.array_equal(ours.features, reference.features) and np.array_equal(ours.target, reference.target))


def verify(freeze_file, test_root, source_root, output):
    freeze = read_record(freeze_file)
    receipt = read_record(test_root / 'test-sources.json')
    if (freeze['sha256'] != digest(canonical_bytes(freeze['payload'])) or freeze['sha256'] != receipt['freeze_sha256']
            or freeze['payload']['version'] != 'supervised-suite-freeze@1'):
        raise ValueError('Official sources can only be verified after freezing candidates')
    cases = {row['dataset']: row for row in freeze['payload']['cases']}
    rows = []
    for name in TSER:
        url = f'{ROOT}/aeon-toolkit/{name}.zip'
        try:
            train_path = source_root / name / f'{name}_TRAIN.ts'
            train = train_path.read_bytes()
            train_sha = digest(train)
            if train_sha != cases.get(name, {}).get('train_asset_sha256'):
                raise ValueError('TRAIN bytes differ from the frozen source')
            local = test_root / receipt['assets'][name]['path']
            test_bytes = local.read_bytes()
            test_sha = digest(test_bytes)
            if test_sha != receipt['assets'][name]['sha256']:
                raise ValueError('TEST bytes differ from the transfer receipt')
            with ZipFile(BytesIO(_read(url, 64 * 1024**2))) as archive:
                matches = {}
                for role, path, raw in (('TRAIN', train_path, train), ('TEST', local, test_bytes)):
                    filename = f'{name}_{role}.ts'
                    key, = tuple(item for item in archive.namelist() if Path(item).name == filename)
                    if archive.getinfo(key).file_size > 64 * 1024**2:
                        raise ValueError('Archive member exceeds its size bound')
                    matches[role] = _same_ts(name, path, raw, archive.read(key))
            matches['sealed_train'] = True
            rows.append(dict(dataset=name, compatible=all(matches.values()), archive=url, matches=matches,
                             train_sha256=train_sha, test_sha256=test_sha))
        except (OSError, ValueError, BadZipFile) as error:
            rows.append(dict(dataset=name, compatible=False, archive=url, reason=str(error)))
    write_record(output, dict(freeze_sha256=freeze['sha256'], rows=rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('collect').add_argument('--output', type=Path, required=True)
    pair = commands.add_parser('verify')
    for name in ('freeze', 'test-root', 'source-root', 'output'):
        pair.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == 'collect':
        collect(args.output)
    else:
        verify(args.freeze, args.test_root, args.source_root, args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
