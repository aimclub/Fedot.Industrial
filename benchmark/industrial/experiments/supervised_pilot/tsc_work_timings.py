"""Rank TSC work using observed stage durations on matching inputs."""

from collections import deque
from math import isfinite
from statistics import median

from .dag import SupervisedDag


def _operations(part):
    if isinstance(part, SupervisedDag):
        return tuple(node.operation for node in part.nodes)
    return part.operations


def _signature(unit):
    fit, score = unit.fold.fit.features, unit.fold.score.features
    return (unit.neural, fit.shape, score.shape, len(unit.members[0].job.classes),
            tuple(_operations(member.part) for member in unit.members))


class TscWorkTimings:
    def __init__(self):
        self._samples = {}
        self._scale = deque(maxlen=32)

    def observe(self, unit, seconds):
        if not isfinite(seconds) or seconds <= 0:
            return
        self._samples.setdefault(_signature(unit), deque(maxlen=5)).append(seconds)
        self._scale.append(seconds / unit.priority)

    def measured_cost(self, unit):
        samples = self._samples.get(_signature(unit))
        return median(samples) if samples else None

    def cost(self, unit):
        measured = self.measured_cost(unit)
        return measured if measured is not None else unit.priority * (median(self._scale) if self._scale else 1.)

    def order(self, units):
        return tuple(sorted(units, key=lambda unit: (-self.cost(unit), unit.task.candidate_id)))
