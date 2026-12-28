"""MH100 v1. The technical gate accepts four sealed TRAIN assets, never an archive path."""

from dataclasses import dataclass
from itertools import product

from .assets import LocalAsset
from .paper_forecast_recipes import ADMISSION_CONTEXT, ORDERED_REPLAY, Plan
from .paper_m4 import frozen_panel

VERSION = 'mh100-hourly-train@1'
HORIZON = 48
SEASON = 24
GATE = {
    'H2': (700, '16b00f31464d94beac382e720b81fac2e51060be0964b054ca7e36408696d301'),
    'H12': (700, '1f8fb7e879f97baef2f945849654aa29616e38a5f3b2a0ef8ba0806d17bbb2e9'),
    'H174': (960, '20cde1b77be5e73f0138b7684f6c3b77ef8eb0da1c4012d99b6f24b60632e8a4'),
    'H182': (960, 'b1a9b045e6e7cb00a7ed006f49ed967b3a6679a74bc79eadef0d222fd098a0d2'),
}
RANK_RULES = {f'K{k}-{name}': (k, penalty) for k in (2, 4, 5)
              for name, penalty in (('M', 0.), ('R', .5))}
ARM_IDS = tuple(f'{rule}-{weight}-{merge}' for rule, weight, merge in
                product(RANK_RULES, ('U', 'W'), ('0', 'D', 'S'))) + ('LATE',)


@dataclass(frozen=True)
class Calendar:
    calibration: tuple[int, ...]
    selection: tuple[int, ...]
    weights: tuple[int, ...]
    validation: tuple[int, ...]

    def __post_init__(self):
        blocks = self.calibration, self.selection, self.weights, self.validation
        origins = sum(blocks, ())
        if (tuple(map(len, blocks)) != (2, 5, 2, 2) or any(type(t) is not int for t in origins)
                or origins[0] not in (172, 432)
                or any(b - a != HORIZON for a, b in zip(origins, origins[1:]))):
            raise ValueError('Invalid or overlapping MH100 windows')


def calendar(length):
    if type(length) is not int or length not in (700, 960):
        raise ValueError('Unexpected Hourly TRAIN length')
    t = tuple(range(length - 11 * HORIZON, length, HORIZON))
    return Calendar(t[:2], t[2:7], t[7:9], t[9:])


def gate_inputs(series_id, runtime):
    if series_id not in GATE or series_id not in frozen_panel()['Hourly']:
        raise ValueError('Only the four MH100 admission rows are enabled')
    length, digest = GATE[series_id]
    windows = calendar(length)

    def plan(origins, audit):
        return Plan(series_id, digest, runtime, length, HORIZON, SEASON, ADMISSION_CONTEXT, 42,
                    'cuda:0', origins, (audit,), None, ORDERED_REPLAY)

    asset = LocalAsset(f'{series_id}/forecast-train.npy', digest)
    return (asset, windows, plan(windows.calibration, windows.selection[0]),
            plan(windows.weights, windows.validation[0]))
