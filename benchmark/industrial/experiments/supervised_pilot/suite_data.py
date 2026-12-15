"""Cohort and source contracts for the paired supervised comparison."""

from dataclasses import dataclass, replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ...datasets.local_io import _load_tabular_split, load_local_ts_cases
from ...protocols.assets import LocalAsset
from .data import Panel, PreparedDataset, _require_new_bundle, _write_bundle, digest, tsc_splits
from .execution import read_record
from .protocol import TrainSource, tsc_protocol
from .regression import parse_regression_panel

TSC = ('ECG200', 'ArrowHead', 'BasicMotions', 'Coffee')
TSER = ('FloodModeling2', 'BoronConcentration')
DATASETS = (*TSC, *TSER)


@dataclass(frozen=True)
class Case:
    dataset: str
    bundle: Path
    development: str
    assessment: str

    @property
    def regression(self):
        return self.dataset in TSER

    def path(self, role):
        return self.bundle / self.dataset / role


def cohort(tsc, additional, tser):
    states = {}
    for bundle, selected in ((tsc, TSC[:-1]), (additional, TSC[-1:]), (tser, TSER)):
        seal = read_record(bundle / 'seal.json')
        if seal.get('official_test_used') is not False:
            raise ValueError('The suite requires TRAIN-only bundles')
        for name in selected:
            row, = (r for r in seal['datasets'] if r['dataset'] == name)
            states[name] = Case(name, bundle, row['development'], row['assessment'])
    return states


def read_ucr_zip(archive, dataset, role):
    path = f'{dataset}/{dataset}_{role}.ts'
    with ZipFile(archive) as source:
        info = source.getinfo(path)
        if info.file_size > 64 * 1024**2:
            raise ValueError('Unexpected size for the selected UCR asset')
        return source.read(info)


def _tsv_panel(raw, name, role):
    values, labels = _load_tabular_split(Path(f'{name}_{role}.tsv'), separator='\t', content=raw)
    if not np.isfinite(values).all():
        raise ValueError('Non-finite UCR inputs')
    return Panel(name, np.arange(len(labels)), values[:, None, :], labels.astype(str))


def _ts_classification(raw, path, name):
    x, y, metadata = load_local_ts_cases(path, content=raw)
    if metadata['target_type'] != 'classification' or not metadata['uniform_channel_layout']:
        raise ValueError('Expected a rectangular classification panel')
    return Panel(name, np.arange(len(y)), np.asarray(x, dtype=float), np.asarray(y).astype(str))


def prepare_coffee(train, output):
    _require_new_bundle(output)
    raw = train.read_bytes()
    panel = _ts_classification(raw, train, 'Coffee')
    protocol = tsc_protocol()
    split = tsc_splits(panel.target, protocol.profile)
    classes = tuple(sorted(set(panel.target)))
    asset = LocalAsset('Coffee_TRAIN.ts', digest(raw))
    source = TrainSource('Coffee', panel.features.shape, len(classes), len(split.development), asset, split.identity)
    output.mkdir(parents=True)
    _write_bundle(output, replace(protocol, datasets=(source,)), (PreparedDataset(source, panel, classes, split),))


def open_official_test(case, root, classes, offset):
    suffix = '.tsv' if case.dataset in ('ECG200', 'ArrowHead') else '.ts'
    # This function is called exclusively by the post-freeze command.
    path = f'{case.dataset}/{case.dataset}_TEST{suffix}'
    raw = (root / path).read_bytes()
    if suffix == '.tsv':
        panel = _tsv_panel(raw, case.dataset, 'TEST')
    elif case.regression:
        panel = parse_regression_panel(Path(path), raw, case.dataset)
    else:
        panel = _ts_classification(raw, Path(path), case.dataset)
    if classes and not set(panel.target).issubset(classes):
        raise ValueError('Official TEST classes do not match TRAIN')
    return replace(panel, rows=panel.rows + offset), digest(raw)


def combine_official_train(development, holdout):
    rows = np.concatenate((development.rows, holdout.rows))
    order = rows.argsort()
    if not np.array_equal(rows[order], np.arange(len(rows))):
        raise ValueError('Sealed roles do not reconstruct the complete official TRAIN order')
    return Panel(development.dataset, rows[order], np.concatenate((development.features, holdout.features))[order],
                 np.concatenate((development.target, holdout.target))[order])
