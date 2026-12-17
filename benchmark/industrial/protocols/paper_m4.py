"""M4 source identities and a deterministic panel built from organizer metadata only."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
from heapq import nsmallest
from io import StringIO
import json
from pathlib import Path
import re

from ..evaluation.forecasting_protocols import M4_GROUPS
from .paper import identity
from .schema import ProtocolError


VERSION = 'industrial_paper_m4@1'
REVISION = '6c1067e5a57161249b17289a565178dc7a3fb3ca'
METADATA_SHA256 = '26a75cc9b9f65e351b39b0bdbb7e3464ac837df0baf541ab55abdd2ba1a14c88'
PANEL_SHA256 = 'df7980fa638cc2bf115751460d45e4de55b3087276963edb6c8c62cb065392ff'
NAIVE2_ARCHIVE_BLOB = '959c91094c71f1991651fa34ebd5ade2f1c1063e'
PANEL_SALT = 'industrial-m4-panel@1'
SERIES_PER_GROUP = 100
_COLUMNS = ('M4id', 'category', 'Frequency', 'Horizon', 'SP', 'StartingDate')


@dataclass(frozen=True)
class ArchiveGroup:
    prefix: str
    count: int
    train_size: int
    train_git_blob: str

    def series_ids(self):
        return (f'{self.prefix}{i}' for i in range(1, self.count + 1))


GROUPS = {
    'Yearly': ArchiveGroup('Y', 23000, 25355736, '639f4aa455f07fe83776ba2459be782730b45ed6'),
    'Quarterly': ArchiveGroup('Q', 24000, 38788547, '94ce474ab74463e3db3edb616b5948be6af5079c'),
    'Monthly': ArchiveGroup('M', 48000, 91655432, 'd956904cd5991422f70598453571572f5e6ba7f3'),
    'Weekly': ArchiveGroup('W', 359, 4015067, '8760c8b31bba7da2d2e495ccb06909267a4b900a'),
    'Daily': ArchiveGroup('D', 4227, 95765153, '2393f4c26e7e002b3df8d173d83902ab26596928'),
    'Hourly': ArchiveGroup('H', 414, 2347115, '8c30294d79ac2b2f4c71b2769b74057d86143fbf'),
}
_PREFIXES = {group.prefix: name for name, group in GROUPS.items()}


def series_group(series_id):
    match = re.fullmatch(r'([A-Z])([1-9][0-9]{0,4})', series_id) if isinstance(series_id, str) else None
    if match is not None:
        group = _PREFIXES.get(match[1])
        if group is not None and int(match[2]) <= GROUPS[group].count:
            return group
    raise ProtocolError(f'{series_id!r} is not an official M4 series ID')


def official_series_ids():
    return (series_id for group in GROUPS.values() for series_id in group.series_ids())


def _rank(series_id):
    return sha256(f'{PANEL_SALT}:{series_id}'.encode('ascii')).digest(), series_id


def frozen_panel():
    panel = {name: nsmallest(SERIES_PER_GROUP, group.series_ids(), key=_rank) for name, group in GROUPS.items()}
    if identity(panel) != PANEL_SHA256:
        raise ProtocolError('M4 panel differs from the frozen selection')
    return panel


def catalog():
    groups = {}
    for name, group in GROUPS.items():
        horizon, period = M4_GROUPS[name]
        groups[name] = dict(series_count=group.count, horizon=horizon, mase_lag=period,
                            train=dict(path=f'Dataset/Train/{name}-train.csv', size=group.train_size,
                                       git_blob=group.train_git_blob))
    return dict(version=VERSION, revision=REVISION, metadata_sha256=METADATA_SHA256, groups=groups,
                archive_series=sum(group.count for group in GROUPS.values()), panel_sha256=PANEL_SHA256,
                panel_series_per_group=SERIES_PER_GROUP, panel=frozen_panel(), test_contents_verified=False,
                naive2=dict(path='Point Forecasts/submission-Naive2.rar', git_blob=NAIVE2_ARCHIVE_BLOB))


def check_metadata(content):
    """Audit the original M4-info.csv bytes; never load TRAIN or TEST observations."""
    if sha256(content).hexdigest() != METADATA_SHA256:
        raise ProtocolError('M4-info.csv differs from the pinned organizer metadata')
    rows = csv.DictReader(StringIO(content.decode('utf-8-sig'), newline=''), strict=True)
    if tuple(rows.fieldnames or ()) != _COLUMNS:
        raise ProtocolError('Unexpected M4-info.csv columns')
    seen, counts = set(), Counter()
    for row in rows:
        series_id = row['M4id']
        group = series_group(series_id)
        horizon, period = M4_GROUPS[group]
        if (series_id in seen or None in row
                or (row['SP'], row['Horizon'], row['Frequency']) != (group, str(horizon), str(period))):
            raise ProtocolError(f'{series_id}: duplicate or inconsistent M4 metadata')
        counts[group] += 1
        seen.add(series_id)
    if counts != Counter({name: group.count for name, group in GROUPS.items()}):
        raise ProtocolError('M4-info.csv does not cover the full official archive')
    return dict(series_count=len(seen), counts=dict(counts), metadata_sha256=METADATA_SHA256,
                panel_sha256=PANEL_SHA256, test_contents_verified=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('catalog')
    check = commands.add_parser('check-metadata')
    check.add_argument('metadata', type=Path)
    args = parser.parse_args(argv)
    try:
        result = catalog() if args.action == 'catalog' else check_metadata(args.metadata.read_bytes())
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f'{error}\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
