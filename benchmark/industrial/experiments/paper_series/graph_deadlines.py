"""One service clock per TSER candidate, derived only from sealed TRAIN timing."""
from dataclasses import dataclass
from math import ceil, isfinite

from ..supervised_pilot.space import NEURAL, REGRESSION_OPERATIONS
from .budget import BASE_CANDIDATE_SECONDS as _FLOOR

_HEADS = frozenset(ops[-1] for ops in REGRESSION_OPERATIONS if ops[-1] in NEURAL)


@dataclass(frozen=True)
class GraphLimitPolicy:
    factor: float = 1.5
    cap_seconds: int = 48 * 3600

    def __post_init__(self):
        if type(self.factor) not in (int, float) or not isfinite(self.factor) or self.factor < 1:
            raise ValueError('Expected a finite TSER time factor >= 1')
        if type(self.cap_seconds) is not int or self.cap_seconds < _FLOOR:
            raise ValueError('TSER limit cap must be an integer at least as large as the candidate floor')


def _cost(receipt, candidate):
    rows = [r for r in receipt['results'] if r['candidate_id'] == candidate]
    if len(rows) != 1 or rows[0]['status'] != 'succeeded' or rows[0]['error'] is not None:
        raise ValueError('Missing successful calibration for ' + candidate)
    return stage_seconds(receipt['stages'], candidate)


def stage_seconds(events, candidate):
    """Validate a potentially selectable recipe before resuming the rest of the grid."""
    stages = {}
    for row in events:
        if row['candidate_id'] != candidate or row['status'] != 'succeeded':
            continue
        name, seconds = row.get('stage'), row.get('execution_seconds')
        if (name in stages or type(seconds) not in (int, float) or not isfinite(seconds) or seconds <= 0):
            raise ValueError('Invalid or ambiguous calibration timing for ' + candidate)
        stages[name] = seconds
    if set(stages) != {'prepare', 'neural'} or not isfinite(sum(stages.values())):
        raise ValueError('Missing stage timing for ' + candidate)
    return sum(stages.values())


@dataclass(frozen=True)
class GraphClock:
    policy: GraphLimitPolicy
    service_seconds: tuple[tuple[str, float], ...]

    @classmethod
    def from_train(cls, policy, recipes, calibration):
        if (set(recipes['recipes']) != _HEADS
                or calibration['development_sha256'] != recipes['development_sha256']
                or calibration.get('tser_execution') != recipes.get('tser_execution')):
            raise ValueError('TSER timing and recipes must describe the same TRAIN grid')
        costs = []
        for family, recipe in sorted(recipes['recipes'].items()):
            key = f"{family}-{recipe['learning_rate']}-{recipe['batch_size']}"
            costs.append((family, _cost(calibration, key)))
        return cls(policy, tuple(costs))

    def seconds(self, graph):
        if not graph.regression or (graph.requires_cuda and graph.fusion != 'mean'):
            raise ValueError('Uncalibrated graph type for TSER')
        by_head = dict(self.service_seconds)
        cost = sum(by_head[b.head] for b in graph.branches if b.head in NEURAL)
        return max(_FLOOR, ceil(min(self.policy.cap_seconds, self.policy.factor * cost)))
