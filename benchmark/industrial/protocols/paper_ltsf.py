"""Metadata-only protocol for the two PAPER-12A long-horizon datasets."""

import argparse
from dataclasses import asdict, dataclass
import json
from types import MappingProxyType

from .paper import _digest, identity
from .schema import ProtocolError, integer


VERSION = 'paper-ltsf-electricity-weather@1'
DATA_REVISION = 'ffdb671c1a34bbed9fa689dbc4bcbf1ac7c5ba4a'
DATA_SOURCE = 'https://huggingface.co/datasets/thuml/Time-Series-Library'
DLINEAR_REVISION = '0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6'
LOOKBACK = 96
HORIZONS = (96, 192, 336, 720)

_WEATHER = (
    'p (mbar)', 'T (degC)', 'Tpot (K)', 'Tdew (degC)', 'rh (%)', 'VPmax (mbar)', 'VPact (mbar)',
    'VPdef (mbar)', 'sh (g/kg)', 'H2OC (mmol/mol)', 'rho (g/m**3)', 'wv (m/s)', 'max. wv (m/s)',
    'wd (deg)', 'rain (mm)', 'raining (s)', 'SWDR (W/m\ufffd)', 'PAR (\ufffdmol/m\ufffd/s)',
    'max. PAR (\ufffdmol/m\ufffd/s)', 'Tlog (degC)', 'OT',
)


@dataclass(frozen=True)
class Release:
    directory: str
    rows: int
    channels: tuple[str, ...]
    interval_seconds: int
    first_timestamp: str
    byte_size: int
    checksum_type: str
    checksum: str

    def record(self):
        source = f'{DATA_SOURCE}/blob/{DATA_REVISION}/{self.directory}/{self.directory}.csv'
        return dict(source=source, revision=DATA_REVISION, **asdict(self))

    @property
    def key(self):
        return identity(self.record())


RELEASES = MappingProxyType({
    'Electricity': Release('electricity', 26304, (*map(str, range(320)), 'OT'), 3600,
                           '2016-07-01T02:00:00+00:00', 95581762, 'lfs-sha256',
                           '7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad'),
    'Weather': Release('weather', 52696, _WEATHER, 600, '2020-01-01T00:10:00+00:00', 7235425,
                       'git-blob-sha1', '490cacf73d5129165cbdabe74f99c39763ae8ebf'),
})


@dataclass(frozen=True)
class Span:
    start: int
    stop: int


@dataclass(frozen=True)
class DLinearRecipe:
    initial_lr: float
    moving_average: int = 25
    batch_size: int = 16
    epochs: int = 10
    patience: int = 3
    seed: int = 2021

    def lr(self, epoch):
        integer(epoch, 'one-based epoch')
        # Upstream adjusts LR after the epoch, so epochs 1 and 2 have equal LR.
        return self.initial_lr * .5 ** max(0, epoch - 2)

    def record(self):
        return dict(upstream_revision=DLINEAR_REVISION, method='DLinear', channel_mode='shared', optimizer='Adam',
                    loss='mse', scheduler='type1-post-epoch', train_drop_last=True, validation_drop_last=False,
                    checkpoint='earliest_min_validation_mse', **asdict(self))


@dataclass(frozen=True)
class Protocol:
    dataset: str
    horizon: int

    def __post_init__(self):
        if (not isinstance(self.dataset, str) or self.dataset not in RELEASES
                or type(self.horizon) is not int or self.horizon not in HORIZONS):
            raise ProtocolError('Pin Electricity or Weather and one declared LTSF horizon')

    @property
    def release(self):
        return RELEASES[self.dataset]

    @property
    def spans(self):
        rows = self.release.rows
        train_stop, validation_stop = rows * 7 // 10, rows - rows * 2 // 10
        return dict(train=Span(0, train_stop), validation=Span(train_stop, validation_stop),
                    reserved_test=Span(validation_stop, rows))

    def origins(self, role):
        """Only window indices. A reserved-test span is metadata, not an available role."""
        if role not in ('train', 'validation'):
            raise ProtocolError('Only TRAIN and validation are available to PAPER-12A')
        span = self.spans[role]
        return range(max(LOOKBACK - 1, span.start - 1), span.stop - self.horizon)

    @property
    def recipe(self):
        return DLinearRecipe(.001 if self.dataset == 'Electricity' else .0001)

    def record(self):
        return dict(version=VERSION, dataset=self.dataset, release=self.release.record(), horizon=self.horizon,
                    lookback=LOOKBACK, stride=1, spans={role: asdict(span) for role, span in self.spans.items()},
                    input_mode='all_channels_in_release_order', scaling='per_channel_train_standard_scaler',
                    metrics=('mse', 'mae'), aggregation='equal_weight_per_origin_horizon_channel',
                    baseline=self.recipe.record(), official_test_used=False)

    @property
    def key(self):
        return identity(self.record())


@dataclass(frozen=True)
class DevelopmentReceipt:
    release_sha256: str
    prefix_sha256: str
    byte_size: int
    custody_sha256: str

    def __post_init__(self):
        for field in ('release_sha256', 'prefix_sha256', 'custody_sha256'):
            _digest(getattr(self, field), field)
        integer(self.byte_size, 'local development byte size')

    @property
    def key(self):
        return identity(dict(version=VERSION, role='train_validation_prefix', **asdict(self)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=tuple(RELEASES))
    args = parser.parse_args(argv)
    tasks = (Protocol(dataset, horizon) for dataset in RELEASES if args.dataset in (None, dataset)
             for horizon in HORIZONS)
    print(json.dumps([dict(protocol_sha256=task.key, **task.record()) for task in tasks], indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
