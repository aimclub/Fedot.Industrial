"""Offline task and weight pins for PAPER-12B; no FEV data or weight loading."""

import argparse
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path

import pandas as pd

from ..evaluation.forecast_transfer import TrainingSources
from .json_io import read_protocol_json
from .paper import identity
from .paper_m4_controls import control_recipes
from .schema import ProtocolError, fields, integer, string


VERSION = 'paper-fev-bench@1'
MANIFEST_SHA256 = '901fabf43b97cdb319d8b48dbcf3c502c89475c1502e5872376828a731ae0c27'
TASK_REVISION = '13b1913881bb7c680d47262bbc32327304bb0571'
TASK_YAML_SHA256 = 'c7160f61a5e1ded66a3954ef1c514d55d13be18534b34fca817356312a6520a9'
DATA_REPO = 'autogluon/fev_datasets'
DATA_REVISION = 'd3e7e720f4158eab03ebcb021f1cce779cd92acc'
METRICS = ('SQL', 'MASE', 'WAPE', 'WQL')
QUANTILES = tuple(i / 10 for i in range(1, 10))

# The upstream declaration is positive evidence only; an unlisted row is not known clean.
_WRAPPERS = {
    'chronos2': ('chronos-2', ()),
    'timesfm_2_5': ('timesfm-2.5', ('favorita_transactions_1D', 'favorita_transactions_1W', 'fred_md_2025',
                                    'proenfo_gfc12', 'proenfo_gfc14', 'proenfo_gfc17', 'kdd_cup_2022_10T',
                                    'm5_1D', 'm5_1W')),
    'tirex': ('tirex', ('kdd_cup_2022_10T',)),
}


def _column_tuple(value, name):
    if type(value) not in (tuple, list):
        raise ProtocolError(f'{name} requires an ordered sequence of column names')
    values = tuple(string(item, name) for item in value)
    if len(set(values)) != len(values):
        raise ProtocolError(f'{name} contains repeated columns')
    return values


@dataclass(frozen=True)
class Task:
    name: str
    config: str
    frequency: str
    origin: str
    path: str
    targets: tuple[str, ...]
    horizon: int
    count: int
    initial: int | str
    min_context: int
    seasonality: int
    past: tuple[str, ...]
    known: tuple[str, ...]
    static: tuple[str, ...]

    @classmethod
    def from_record(cls, value):
        row = dict(fields(value, cls.__dataclass_fields__, 'fev task'))
        for name in ('name', 'config', 'frequency', 'origin', 'path'):
            string(row[name], name)
        for name in ('horizon', 'count', 'min_context', 'seasonality'):
            integer(row[name], name)
        for name in ('targets', 'past', 'known', 'static'):
            row[name] = _column_tuple(row[name], name)
        _column_tuple(row['targets'] + row['past'] + row['known'] + row['static'], 'task columns')
        if not row['targets'] or not row['origin'].startswith(('https://', 'http://')):
            raise ProtocolError('Expected target columns and the dataset-card source')
        if type(row['initial']) is int:
            if row['initial'] != -row['horizon'] * row['count']:
                raise ProtocolError('Relative fev cutoffs must cover the declared tail')
        elif not isinstance(row['initial'], str) or not row['initial']:
            raise ProtocolError('Expected a relative cutoff or explicit initial timestamp')
        return cls(**row)

    @property
    def cutoffs(self):
        if type(self.initial) is int:
            return tuple(self.initial + i * self.horizon for i in range(self.count))
        start = pd.Timestamp(self.initial)
        offset = pd.tseries.frequencies.to_offset(self.frequency) * self.horizon
        return (start.isoformat(), *((start + i * offset).isoformat() for i in range(1, self.count)))

    @property
    def deterministic_calendar(self):
        return ('DayOfWeek',) if self.config == 'rossmann_1D' and 'DayOfWeek' in self.known else ()

    def record(self):
        return dict(version=VERSION, task_revision=TASK_REVISION, task_yaml_sha256=TASK_YAML_SHA256,
                    dataset_repo=DATA_REPO,
                    dataset_revision=DATA_REVISION, upstream_storage_split='train', official_cutoffs=self.cutoffs,
                    cutoff_kind='inclusive_timestamp' if isinstance(self.initial, str) else 'exclusive_index',
                    step=self.horizon, max_context=None, metrics=METRICS, quantiles=QUANTILES,
                    wape_wql_epsilon=1., deterministic_calendar=self.deterministic_calendar, **asdict(self))

    @property
    def key(self):
        return identity(self.record())


@lru_cache(maxsize=1)
def _verified_tasks():
    raw = read_protocol_json(Path(__file__).with_name('paper_fev_tasks.json'))
    if identity(raw) != MANIFEST_SHA256:
        raise ProtocolError('Checked-in FEV metadata does not match the frozen release')
    tasks = tuple(map(Task.from_record, raw))
    if len(tasks) != 100 or len({task.name for task in tasks}) != 100 or sum(t.count for t in tasks) != 1308:
        raise ProtocolError('Unexpected FEV task or window coverage')
    return tasks


def task_catalog():
    return {task.name: task for task in _verified_tasks()}


def weight_catalog():
    """Same checkpoint schema as PR-03B; local FEV input policies are separate."""
    result = {}
    recipes = control_recipes()
    for name, (wrapper, overlaps) in _WRAPPERS.items():
        row = recipes[name]
        result[name] = dict(label=row['label'], mode='pretrained', runtime=row['runtime'],
                            entrypoint=row['entrypoint'], revision=row['revision'], checkpoint=row['checkpoint'],
                            pretraining=dict(source=row['pretraining']['source'], corpora=row['pretraining']['corpora'],
                                             known_datasets=overlaps, complete=False,
                                             wrapper=f'https://github.com/autogluon/fev/blob/{TASK_REVISION}/models/{wrapper}/model.py'),
                            supports_dynamic=name == 'chronos2', supports_static=False, adapts_weights=False)
    return result


def exposure(weight, task):
    audit = weight['pretraining']
    sources = TrainingSources(weight['checkpoint']['revision'], audit['known_datasets'], audit['complete'])
    return sources.overlap((task.config, task.name))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task')
    args = parser.parse_args(argv)
    tasks = task_catalog()
    if args.task is not None and args.task not in tasks:
        parser.error('Task is not part of this FEV release')
    selected = tasks.values() if args.task is None else (tasks[args.task],)
    print(json.dumps(dict(version=VERSION, catalog_sha256=MANIFEST_SHA256, weights=weight_catalog(),
                          tasks=[dict(task.record(), task_sha256=task.key) for task in selected]), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
