"""The stateless UCR preprocessing bound to the existing sealed TRAIN panels."""

import re
from hashlib import sha256
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np

from ...datasets.local_io import load_local_ts_cases
from .data import Panel, digest

PREPROCESSING = 'ucr_linear_interpolation_and_fixed_resampling@1'
FALLBACK = frozenset(('Fungi', 'PigAirwayPressure', 'PigArtPressure', 'PigCVP'))
VARIABLE = frozenset((
    'AllGestureWiimoteX', 'AllGestureWiimoteY', 'AllGestureWiimoteZ',
    'GestureMidAirD1', 'GestureMidAirD2', 'GestureMidAirD3', 'GesturePebbleZ1', 'GesturePebbleZ2',
    'PickupGestureWiimoteZ', 'PLAID', 'ShakeGestureWiimoteZ',
))
VARIABLE_LENGTH = 256


def _hash_stream(source):
    identity = sha256()
    for block in iter(lambda: source.read(1024 * 1024), b''):
        identity.update(block)
    return identity.hexdigest()


def hash_archive(path):
    with path.open('rb') as source:
        return _hash_stream(source)


def prepare_rows(features, dataset, expected_length):
    """Interpolate within each object; no statistic is learned from any other row."""
    values = np.asarray(features, dtype=np.float64)
    variable = dataset in VARIABLE
    if (values.ndim != 2 or not values.size or np.isinf(values).any()
            or (not variable and values.shape[1] != expected_length)):
        raise ValueError('Invalid UCR time axis or infinite observations')
    if not variable and not np.isnan(values).any():
        return np.ascontiguousarray(values[:, None, :])
    grid = np.arange(values.shape[1])
    output = np.empty((len(values), 1, VARIABLE_LENGTH if variable else len(grid)), dtype=np.float64)
    for index, row in enumerate(values):
        observed = np.flatnonzero(np.isfinite(row))
        if not len(observed):
            raise ValueError('UCR object has no finite observations')
        points = np.linspace(observed[0], observed[-1], VARIABLE_LENGTH) if variable else grid
        output[index, 0] = np.interp(points, observed, row[observed])
    return output


def _test_member(archive: ZipFile, dataset):
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9]*', dataset):
        raise ValueError('Invalid UCR dataset identifier')
    filename = f'{dataset}_TEST.ts'
    members = [entry for entry in archive.infolist() if _is_member(entry, dataset, filename)]
    if len(members) != 1 or members[0].file_size > 128 * 1024**2:
        raise ValueError(f'{dataset}: expected one eligible official TEST member')
    return members[0]


def hash_test_member(archive: ZipFile, dataset):
    with archive.open(_test_member(archive, dataset)) as source:
        return _hash_stream(source)


def load_test(archive: ZipFile, dataset, raw_length, offset):
    raw = archive.read(_test_member(archive, dataset))
    cases, labels, metadata = load_local_ts_cases(Path(f'{dataset}_TEST.ts'), content=raw)
    if (not cases or metadata['target_type'] != 'classification' or metadata['timestamps']
            or any(len(case) != 1 for case in cases) or
            any(label is None or label != label or not str(label).strip() for label in labels)):
        raise ValueError('Expected valid untimestamped univariate UCR classification rows')
    panel = np.full((len(cases), max(len(case[0]) for case in cases)), np.nan)
    for i, (series,) in enumerate(cases):
        panel[i, :len(series)] = series
    return Panel(dataset, np.arange(offset, offset + len(cases)),
                 prepare_rows(panel, dataset, raw_length), labels.astype(str)), digest(raw)


def _is_member(entry, dataset, filename):
    parts = PurePosixPath(entry.filename).parts
    return (len(parts) in (2, 3) and parts[-2:] == (dataset, filename)
            and '..' not in parts and not entry.is_dir())
