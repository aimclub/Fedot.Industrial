"""Frozen constraints, Pareto ranking and reporting for the PAPER-10 TSC comparison."""

from dataclasses import dataclass
from math import inf, log
from statistics import mean

from .paper import _digest, _number
from .paper_scalar_reference import _frontier
from .schema import ProtocolError, integer


def _fraction(value, name):
    if not 0 <= _number(value, name) <= 1:
        raise ProtocolError(f'{name} must be in [0, 1]')
    return value


def _nonnegative(value, name):
    if _number(value, name) < 0:
        raise ProtocolError(f'{name} cannot be negative')
    return value


@dataclass(frozen=True)
class Limits:
    latency_ns: int
    reference_loss: float
    loss_tolerance: float
    class_count: int
    log_loss_tolerance: float = 0.

    def __post_init__(self):
        integer(self.latency_ns, 'C50 limit')
        integer(self.class_count, 'TRAIN class count', minimum=2)
        _fraction(self.reference_loss, 'TRAIN reference loss')
        _fraction(self.loss_tolerance, 'quality tolerance')
        _nonnegative(self.log_loss_tolerance, 'log loss tolerance')

    @property
    def max_loss(self):
        return min(1., self.reference_loss + self.loss_tolerance)

    @property
    def max_log_loss(self):
        return log(self.class_count) + self.log_loss_tolerance

    @property
    def hypervolume_reference(self):
        return (1., self.latency_ns)


@dataclass(frozen=True)
class Quality:
    loss: float
    log_loss: float

    def __post_init__(self):
        _fraction(self.loss, 'classification loss')
        _nonnegative(self.log_loss, 'log loss')

    @classmethod
    def from_folds(cls, folds, metric):
        """Use the same outer-fold weights and class-aligned log loss in every arm."""
        if metric not in ('accuracy', 'balanced_accuracy') or not folds:
            raise ProtocolError('Expected ordered TRAIN folds and a declared classification metric')
        return cls(1. - mean(_fraction(row.get(metric), metric) for row in folds),
                   mean(_nonnegative(row.get('log_loss'), 'log loss') for row in folds))


@dataclass(frozen=True)
class Point:
    graph_sha256: str
    quality: Quality
    c50_ns: float

    def __post_init__(self):
        _digest(self.graph_sha256, 'graph')
        if not isinstance(self.quality, Quality) or _number(self.c50_ns, 'C50') <= 0:
            raise ProtocolError('A point requires complete quality and a positive C50')

    @property
    def loss(self):
        return self.quality.loss


def violation(point, limits):
    return (max(0., point.loss - limits.max_loss)
            + max(0., point.c50_ns / limits.latency_ns - 1.)
            + max(0., point.quality.log_loss / limits.max_log_loss - 1.))


def _dominates(left, right, vleft, vright):
    if vleft or vright:
        return vleft < vright
    return (left.loss <= right.loss and left.c50_ns <= right.c50_ns
            and (left.loss < right.loss or left.c50_ns < right.c50_ns))


def _ranks(points, limits):
    """Compare each pair once, then peel fronts by their remaining incoming edges."""
    violations = [violation(point, limits) for point in points]
    beaten, incoming = [[] for _ in points], [0] * len(points)
    for i, left in enumerate(points):
        for j in range(i + 1, len(points)):
            right = points[j]
            if _dominates(left, right, violations[i], violations[j]):
                beaten[i].append(j)
                incoming[j] += 1
            elif _dominates(right, left, violations[j], violations[i]):
                beaten[j].append(i)
                incoming[i] += 1
    front = [i for i, n in enumerate(incoming) if n == 0]
    while front:
        yield tuple(points[index] for index in front)
        following = []
        for index in front:
            for other in beaten[index]:
                incoming[other] -= 1
                if incoming[other] == 0:
                    following.append(other)
        front = following


def _crowding(front):
    score = dict.fromkeys((point.graph_sha256 for point in front), 0.)
    for objective in ('loss', 'c50_ns'):
        groups = {}
        for point in front:
            groups.setdefault(getattr(point, objective), []).append(point.graph_sha256)
        values = sorted(groups)
        if len(values) < 2:
            continue
        span = values[-1] - values[0]
        for i, value in enumerate(values):
            gap = inf if i in (0, len(values) - 1) else (values[i + 1] - values[i - 1]) / span
            for key in groups[value]:
                score[key] += gap
    return score


def nsga2_survivors(points, limits, count):
    """Truncate the parent-offspring pool, not the retrospective Pareto archive."""
    integer(count, 'survivors')
    points = tuple(points)
    if len({point.graph_sha256 for point in points}) != len(points):
        raise ProtocolError('NSGA-II requires unique graph identities in the pool')
    selected = []
    for front in _ranks(points, limits):
        slots = count - len(selected)
        if slots < len(front):
            crowding = _crowding(front)
            selected.extend(sorted(front, key=lambda p: (-crowding[p.graph_sha256], p.graph_sha256))[:slots])
            break
        selected.extend(sorted(front, key=lambda p: p.graph_sha256))
        if len(selected) == count:
            break
    return tuple(selected)


@dataclass(frozen=True)
class FeasibleFront:
    feasible: int
    measured: int
    front: tuple[Point, ...]
    least_loss: Point | None
    fastest: Point | None
    hypervolume: float


def feasible_front(points, limits):
    points = tuple(points)
    valid = tuple(point for point in points if violation(point, limits) == 0.)
    front = _frontier(valid)
    best = min(front, key=lambda p: (p.loss, p.c50_ns, p.graph_sha256), default=None)
    fastest = front[0] if front else None
    previous_loss, volume = 1., 0.
    for point in front:
        volume += (previous_loss - point.loss) * (1. - point.c50_ns / limits.latency_ns)
        previous_loss = point.loss
    return FeasibleFront(len(valid), len(points), front, best, fastest, volume)
