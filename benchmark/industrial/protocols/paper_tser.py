"""Check TSER v2 member metadata and admit only independently pinned TRAIN snapshots."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import md5
from io import BytesIO
import json
from pathlib import Path

from .assets import LocalAsset
from .json_io import read_protocol_json
from .paper import identity
from .paper_tser_catalog import (
    ARCHIVE_MD5, ARCHIVE_NAME, ARCHIVE_RECORD, ARCHIVE_SIZE, CORRECTIONS, DATASETS, TSML_CATALOG_REVISION,
    official_pair,
)
from .schema import ProtocolError, array, fields, string


VERSION = 'industrial_paper_tser_v2@1'
TRAIN_RECEIPT_VERSION = 'industrial_paper_tser_v2_train@1'
_FLAGS = ('timestamps', 'targetlabel', 'classlabel', 'univariate', 'equallength', 'missing')
_INTEGERS = ('dimensions', 'serieslength')
_HEADER_TAGS = (*_FLAGS, *_INTEGERS, 'problemname', 'data', 'dimension')


def catalog():
    cases = []
    for dataset in sorted(DATASETS):
        train, test = official_pair(dataset)
        correction = CORRECTIONS.get(dataset)
        cases.append(dict(dataset=dataset, train_member=train, test_member=test,
                          correction=asdict(correction) if correction is not None else None))
    return dict(version=VERSION, archive=dict(record=ARCHIVE_RECORD, filename=ARCHIVE_NAME,
                                              size=ARCHIVE_SIZE, md5=ARCHIVE_MD5),
                tsml_catalog_revision=TSML_CATALOG_REVISION, dataset_count=len(cases), cases=cases)


def check_members(members):
    """Audit the published file inventory, excluding directory entries, without opening it."""
    counts = Counter(string(name, 'archive member') for name in array(members, 'archive members'))
    expected = {member for dataset in DATASETS for member in official_pair(dataset)}
    missing, extra = sorted(expected - counts.keys()), sorted(counts.keys() - expected)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    if missing or extra or duplicates:
        raise ProtocolError(f'Unexpected TSER v2 inventory: missing={missing}, extra={extra}, duplicates={duplicates}')
    return dict(version=VERSION, manifest_sha256=identity(catalog()), dataset_count=len(DATASETS),
                file_count=len(expected), status='member_names_verified', test_contents_verified=False)


def _header_value(tag, value):
    if tag in _FLAGS:
        if value not in ('true', 'false'):
            raise ProtocolError(f'Expected an explicit boolean for @{tag}')
        return value == 'true'
    if tag in _INTEGERS:
        if not value.isascii() or not value.isdigit() or len(value) > 10 or int(value) == 0:
            raise ProtocolError(f'Expected a positive value for @{tag}')
        return int(value)
    return value


def _train_header(content):
    tags = {}
    with BytesIO(content) as stream:
        while stream.tell() < 65536:
            raw = stream.readline(65537 - stream.tell())
            if not raw or stream.tell() > 65536:
                break
            line = raw.decode('utf-8-sig', errors='replace').lower().strip()
            if not line or line.startswith('#'):
                continue
            if line == '@data':
                return tags
            if not line.startswith('@'):
                break
            tokens = line[1:].split(maxsplit=1)
            if not tokens:
                raise ProtocolError('Empty .ts header tag')
            key, *parts = tokens
            if key not in _HEADER_TAGS:
                if any(key.startswith(tag) for tag in _HEADER_TAGS):
                    raise ProtocolError(f'Ambiguous .ts header tag: @{key}')
                continue
            tag = 'dimensions' if key == 'dimension' else key
            if tag in tags or not parts or tag == 'data':
                raise ProtocolError(f'Malformed or repeated .ts header tag: @{tag}')
            tags[tag] = _header_value(tag, parts[0])
    raise ProtocolError('TRAIN requires an explicit @data boundary within the header')


def _checked_train_asset(dataset, receipt, receipt_sha256):
    train, test = official_pair(dataset)
    row = fields(receipt, ('version', 'dataset', 'archive_record', 'archive_md5',
                           'train_member', 'test_member', 'train_sha256', 'source'), 'TRAIN receipt')
    if (row['version'], row['dataset'], row['archive_record'], row['archive_md5']) != (
            TRAIN_RECEIPT_VERSION, dataset, ARCHIVE_RECORD, ARCHIVE_MD5):
        raise ProtocolError('Expected TRAIN provenance for the pinned TSER v2 release')
    if (row['train_member'], row['test_member']) != (train, test):
        raise ProtocolError('Declared TSER v2 members do not match the dataset and TRAIN/TEST roles')
    string(row['source'], 'TRAIN receipt provenance')
    if identity(row) != receipt_sha256:
        raise ProtocolError('TSER v2 TRAIN receipt differs from its trusted digest')
    return LocalAsset(train, row['train_sha256'])


def _check_corrected_train(dataset, content, header):
    correction = CORRECTIONS.get(dataset)
    if correction is None:
        return
    if (len(content) != correction.train.size
            or md5(content, usedforsecurity=False).hexdigest() != correction.train.md5):
        raise ProtocolError(f'{dataset}: TRAIN bytes do not match the corrected Zenodo release')
    if (header.get('equallength') is not True or header.get('missing') is not False
            or (correction.dimensions is not None and header.get('dimensions') != correction.dimensions)
            or (correction.series_length is not None and header.get('serieslength') != correction.series_length)):
        raise ProtocolError(f'{dataset}: TRAIN header does not match the corrected Zenodo release')


def _parse_train(path, content, dataset):
    import numpy as np

    from ..datasets.local_io import load_local_ts_cases
    from ..experiments.supervised_pilot.data import Panel

    header = _train_header(content)
    _check_corrected_train(dataset, content, header)
    if (header.get('targetlabel') is not True or header.get('classlabel') is True
            or header.get('timestamps') is not False):
        raise ProtocolError('TSER v2 needs an untimestamped panel with a scalar regression target')
    if header.get('equallength') is False or header.get('missing') is True:
        raise ProtocolError('Variable lengths or missing values require an explicit adaptation policy')
    try:
        cases, targets, metadata = load_local_ts_cases(path, content=content)
    except ValueError as exc:
        raise ProtocolError(f'{dataset}: invalid TSER TRAIN schema or non-numeric data') from exc
    if not metadata['uniform_channel_layout']:
        raise ProtocolError('TSER v2 needs a rectangular panel with nonempty channels')
    features = np.asarray(cases, dtype=float)
    _, dimensions, length = features.shape
    if header.get('univariate', dimensions == 1) != (dimensions == 1) or header.get('serieslength', length) != length:
        raise ProtocolError('TSER v2 TRAIN shape disagrees with the header')
    if targets.shape != (len(features),) or not np.isfinite(targets).all() or not np.isfinite(features).all():
        raise ProtocolError('TSER v2 expects one finite target per finite case')
    return Panel(dataset, np.arange(len(targets)), features, targets)


def load_train(root, dataset, receipt, receipt_sha256):
    """Read exactly one local TRAIN member; neither resolve nor hash the TEST path."""
    from ..experiments.supervised_pilot.data import _snapshot

    asset = _checked_train_asset(dataset, receipt, receipt_sha256)
    path, content = _snapshot(root, asset)
    return _parse_train(path, content, dataset)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('catalog')
    inventory = commands.add_parser('check-members')
    inventory.add_argument('members', type=Path, help='JSON array of archive file member names, excluding directories')
    args = parser.parse_args(argv)
    try:
        result = catalog() if args.action == 'catalog' else check_members(read_protocol_json(args.members))
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f'{exc}\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
