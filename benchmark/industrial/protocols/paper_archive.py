"""Read historical UCR metric summaries without upgrading their evidence status."""

import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
import re

from .schema import ProtocolError


_REQUIRED = ('dataset', 'split', 'accuracy', 'test_objects', 'test_source', 'graph_sha256', 'test_sha256')


@dataclass(frozen=True)
class HistoricalUcrRow:
    dataset: str
    accuracy: float
    test_objects: int
    test_source: str
    graph_sha256: str
    test_sha256: str


def _parse_row(row):
    if None in row or any(not row[key] for key in _REQUIRED):
        raise ProtocolError('Historical UCR CSV has a missing or surplus field')
    if row['split'] != 'official_TEST' or row['test_source'] not in ('prior', 'new'):
        raise ProtocolError('Unknown historical UCR split or receipt origin')
    graph, test = row['graph_sha256'], row['test_sha256']
    if not all(re.fullmatch(r'[0-9a-f]{64}', value) for value in (graph, test)):
        raise ProtocolError('Historical UCR graph or TEST fingerprint is malformed')
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9]*', row['dataset']):
        raise ProtocolError('Historical UCR dataset ID is malformed')
    try:
        accuracy, count = float(row['accuracy']), int(row['test_objects'])
    except ValueError as exc:
        raise ProtocolError('Invalid historical UCR accuracy or object count') from exc
    if not 0 <= accuracy <= 1 or count <= 0:
        raise ProtocolError('Invalid historical UCR accuracy or object count')
    return HistoricalUcrRow(row['dataset'], accuracy, count, row['test_source'], graph, test)


def read_historical_ucr(path, expected_sha256):
    """Check the exact bytes of an authorized metrics export, not the underlying TEST."""
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected_sha256:
        raise ProtocolError('Historical UCR CSV differs from its trusted digest')
    reader = csv.DictReader(StringIO(raw.decode('utf-8-sig'), newline=''), strict=True)
    try:
        header = reader.fieldnames or ()
        if len(set(header)) != len(header) or not set(_REQUIRED) <= set(header):
            raise ProtocolError('Historical UCR CSV has missing or repeated columns')
        rows = tuple(_parse_row(row) for row in reader)
    except csv.Error as exc:
        raise ProtocolError('Invalid historical UCR CSV') from exc
    if not rows or len({row.dataset for row in rows}) != len(rows):
        raise ProtocolError('Historical UCR CSV requires nonempty, unique dataset rows')
    return rows
