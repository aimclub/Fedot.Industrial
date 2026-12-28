"""Versioned first-generation TSF recipes and configuration-only admission."""

from dataclasses import asdict, dataclass
from itertools import product
from math import isfinite
from statistics import mean

from .paper import _digest, identity


VERSION = 'paper-forecast-recipes@1'
ORDERED_WINDOWS = 'ordered-windows@1'
ORDERED_REPLAY = 'ordered-cuda-replay@1'
SOURCE_SHA256 = 'ef0bd51bf9f05b90259aad5bb02bc0c47ccdc8768aa2232c51112266598177dc'
ARCHITECTURES = {
    'deepar': ((300, 1000), 32, 2),
    'inception': ((1000, 3000), 16, 3),
    'resnet': ((1000, 3000), 16, 4),
}
BATCHES = (16, 32, 64)
EPOCH_POLICY = dict(minimum=30, maximum=150, patience=24, scheduler_patience=7, grace=5,
                    factor=.5, threshold=.001, cooldown=1, min_lr=1e-6)


@dataclass(frozen=True)
class Recipe:
    lr_micros: int
    batch_size: int

    def __post_init__(self):
        if (type(self.lr_micros) is not int or self.lr_micros <= 0
                or type(self.batch_size) is not int or self.batch_size not in BATCHES):
            raise ValueError('Expected positive integer LR micros and a frozen batch size')

    @property
    def learning_rate(self):
        return self.lr_micros / 1_000_000


CONTROL = Recipe(1000, 32)
ADMISSION_CONTEXT = 24


def admission_origins(length, horizon):
    """Reserve one epoch-selection, two screening and one assessment horizon."""
    if length < max(48, ADMISSION_CONTEXT + horizon) + 4 * horizon:
        return None
    return (length - 3 * horizon, length - 2 * horizon), (length - horizon,)


def grid():
    return tuple((family, Recipe(lr, batch)) for family, (rates, _, _) in ARCHITECTURES.items()
                 for lr, batch in product(rates, BATCHES))


@dataclass(frozen=True)
class Plan:
    task: str
    train_sha256: str
    runtime_sha256: str
    train_length: int
    horizon: int
    season: int
    context: int
    seed: int
    device: str
    screening: tuple[int, int]
    assessment: tuple[int, ...]
    total_seconds: float | None
    fit_profile: str = 'native'

    def __post_init__(self):
        _digest(self.train_sha256, 'TRAIN digest')
        _digest(self.runtime_sha256, 'runtime digest')
        if self.fit_profile not in ('native', ORDERED_WINDOWS, ORDERED_REPLAY):
            raise ValueError('Unknown forecast fit profile')
        if self.fit_profile == ORDERED_REPLAY and self.device != 'cuda:0':
            raise ValueError('Recorded forecast training is CUDA-only')
        if (not isinstance(self.task, str) or not self.task.strip()
                or any(type(n) is not int or n <= 0 for n in (self.train_length, self.horizon, self.season))
                or type(self.context) is not int or self.context < 2
                or self.season >= self.train_length or type(self.seed) is not int or not 0 <= self.seed < 2**32
                or self.device not in ('cpu', 'cuda:0')):
            raise ValueError('Expected a frozen forecasting task and explicit device')
        if self.total_seconds is None:
            if self.fit_profile != ORDERED_REPLAY:
                raise ValueError('Only ordered CUDA replay supports an unbounded grid')
        elif (type(self.total_seconds) not in (int, float) or not isfinite(self.total_seconds)
              or self.total_seconds <= 0):
            raise ValueError('Expected a finite positive budget')
        if (type(self.screening) is not tuple or len(self.screening) != 2 or type(self.assessment) is not tuple
                or not self.assessment):
            raise ValueError('Expected two screening origins and at least one separate assessment origin')
        end = max(48, self.context + self.horizon) + self.horizon
        for origin in (*self.screening, *self.assessment):
            if type(origin) is not int or origin < end or origin + self.horizon > self.train_length:
                raise ValueError('Screening and assessment windows must be ordered, disjoint and inside TRAIN')
            end = origin + self.horizon

    @property
    def key(self):
        task = asdict(self)
        if self.fit_profile == 'native':
            del task['fit_profile']  # Preserve legacy recipe pins.
        return identity(dict(version=VERSION, source_sha256=SOURCE_SHA256, role='train_only',
                             architectures=ARCHITECTURES, batches=BATCHES, control=asdict(CONTROL),
                             epoch_policy=EPOCH_POLICY, **task))


@dataclass(frozen=True)
class Trial:
    family: str
    recipe: Recipe
    origin: int
    seconds: float
    rmse: float | None = None
    reason: str | None = None

    def __post_init__(self):
        if type(self.seconds) not in (int, float) or not isfinite(self.seconds) or self.seconds < 0:
            raise ValueError('Trial time must be finite and nonnegative')
        if self.rmse is None:
            if not isinstance(self.reason, str) or not self.reason:
                raise ValueError('An unscored trial requires a reason')
        elif type(self.rmse) not in (int, float) or not isfinite(self.rmse) or self.rmse < 0 or self.reason is not None:
            raise ValueError('A successful trial requires finite nonnegative RMSE with no error')


@dataclass(frozen=True)
class FrozenRecipes:
    plan_sha256: str
    choices: tuple[tuple[str, Recipe], ...]

    def config(self, plan):
        if (plan.key != self.plan_sha256 or tuple(name for name, _ in self.choices) != tuple(ARCHITECTURES)
                or any(choice not in grid() for choice in self.choices)):
            raise ValueError('Expected one frozen recipe per architecture for this exact task')
        return {name: dict(learning_rate=recipe.learning_rate, batch_size=recipe.batch_size)
                for name, recipe in self.choices}


def choose(plan, rows):
    results = {(row.family, row.recipe, row.origin): row for row in rows}
    expected = {(family, recipe, origin) for family, recipe in grid() for origin in plan.screening}
    if len(rows) != len(expected) or results.keys() != expected:
        raise ValueError('Every frozen configuration and origin needs exactly one terminal result')
    choices, missing = [], []
    for family in ARCHITECTURES:
        scored = []
        for name, recipe in grid():
            if name != family:
                continue
            scores = [results[name, recipe, origin].rmse for origin in plan.screening]
            if all(score is not None for score in scores):
                scored.append((mean(scores), recipe != CONTROL, recipe.lr_micros, recipe.batch_size, recipe))
        if scored:
            choices.append((family, min(scored, key=lambda row: row[:-1])[-1]))
        else:
            missing.append(family)
    return (None if missing else FrozenRecipes(plan.key, tuple(choices))), tuple(missing)
