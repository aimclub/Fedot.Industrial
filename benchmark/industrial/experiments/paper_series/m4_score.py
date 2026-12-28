"""Only after a frequency block is sealed, open that one official M4 release member."""
import csv
from hashlib import sha1
from io import StringIO
from urllib.request import urlopen

import numpy as np

from ...evaluation.forecasting_protocols import reference_mase, reference_smape
from ...protocols.assets import LocalAsset
from ...protocols.paper import identity
from ...protocols.paper_m4 import REVISION, series_group
from ...protocols.paper_m4_series import FULL, check_decision
from ..paper_forecast_recipe_run import load_train_vector
from .locks import locked, read, reserve, save

TEST_BLOBS = {
    'Daily': (576459, '141594f92a932b99000c0566d94f0130ee3ec635'),
    'Hourly': (132820, '34fa4fbedbba8263e12d52f321a01235c23404d3'),
    'Monthly': (7942698, 'c27ca44ca20b15a40da9e96ca1867f1fff7aeecb'),
    'Quarterly': (1971754, '841cd91e32a95756e1d8a639997eafa448de9150'),
    'Weekly': (44247, '36cdf6284b397ecef9a054838630f51ffdf5cc1f'),
    'Yearly': (1486434, 'b569724085746120559790ebe26ce05b83b698a1'),
}


def official_targets(group, names):
    size, blob = TEST_BLOBS[group]
    url = f'https://raw.githubusercontent.com/Mcompetitions/M4-methods/{REVISION}/Dataset/Test/{group}-test.csv'
    with urlopen(url, timeout=90) as response:
        raw = response.read(size + 1)
    if len(raw) != size or sha1(f'blob {size}\0'.encode() + raw).hexdigest() != blob:
        raise ValueError('M4 official release blob differs from the frozen source')
    result = {}
    for row in csv.reader(StringIO(raw.decode('utf-8-sig'))):
        if row and row[0] in names:
            if row[0] in result:
                raise ValueError('Duplicate M4 ID')
            result[row[0]] = np.asarray(row[1:], dtype=float)
    if set(result) != set(names):
        raise ValueError('Missing M4 target')
    return result


def compare(x, truth, values, season):
    prediction = np.asarray(values, dtype=float)
    mase = None if np.all(x[season:] == x[:-season]) else reference_mase(x, truth, prediction, season)
    return dict(smape=reference_smape(truth, prediction), mase=mase, lag=season,
                mase_exclusion='zero_scale' if mase is None else None)


def score_group(panel, directory, group, rows, plan_pin, pins, read_targets=official_targets,
                *, prior_directory=None, coverage_pin=None):
    expected = {key for key in rows if series_group(key) == group}
    if len(expected) != 100:
        raise ValueError('Expected the entire pinned M4 frequency')
    carried = set()
    if prior_directory is not None or coverage_pin is not None:
        if prior_directory is None or coverage_pin is None:
            raise ValueError('Supplement requires a pinned coverage report')
        previous = read(prior_directory / group / 'coverage.json', coverage_pin)
        missing = set(previous['missing'])
        carried = {key for key in expected if (prior_directory / key / 'score.json').exists()}
        if (previous != dict(total=len(expected), scored=len(carried), missing=sorted(expected - carried))
                or not missing or set(pins) != missing):
            raise ValueError('Supplement must include only the entire unscored remainder')
    if any((directory / key / 'score.json').exists() for key in pins):
        raise FileExistsError('Refusing to evaluate a scored series again')
    if set(pins) != expected - carried:
        raise ValueError('Need a terminal TRAIN record for every series of this frequency')
    decisions = {}
    for name in sorted(pins):
        output = directory / name
        item = locked(output, pins[name], plan_pin, 'm4', name)
        row = rows[name]
        if item is None:
            continue
        check_decision(name, row['length'], item['method'], item['graph'])
        if item['method'] == FULL and identity(item['graph']) != item['graph_sha256']:
            raise ValueError('Changed forecast graph')
        y = np.asarray(item['final'], dtype=float)
        if y.shape != (row['horizon'],) or not np.isfinite(y).all():
            raise ValueError('Bad forecast before official access')
        decisions[name] = item
    guard = directory / group
    guard.mkdir()
    reserve(guard, identity(pins))
    targets = read_targets(group, decisions) if decisions else {}
    for name, item in decisions.items():
        row = rows[name]
        asset = LocalAsset(f'{name}/forecast-train.npy', row['train_sha256'])
        x = load_train_vector(panel, asset, row['length'])
        values = compare(x, targets[name], item['final'], row['season'])
        save(directory / name / 'score.json', dict(freeze_sha256=pins[name], dataset=name,
             official_test_used=True, method=item['method'], release=TEST_BLOBS[group][1], **values))
    save(guard / 'coverage.json', dict(total=len(expected), scored=len(carried) + len(decisions),
                                       missing=sorted(expected - carried - set(decisions))))
