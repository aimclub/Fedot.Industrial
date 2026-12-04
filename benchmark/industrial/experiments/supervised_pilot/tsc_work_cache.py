"""Bounded classical prediction reuse within one TSC search coordinator."""

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .data import canonical_bytes, digest
from .runtime import _fold_identity
from .tsc_space_v3 import _component_key


@dataclass(frozen=True)
class ReuseCounts:
    requested: int
    reused: int
    scheduled: int


class TscWorkCache:
    def __init__(self, *, max_bytes=96 * 1024**2, max_entries=512):
        if any(type(n) is not int or n < 1 for n in (max_bytes, max_entries)):
            raise ValueError('TSC cache limits must be positive integers')
        self.max_bytes, self.max_entries = max_bytes, max_entries
        self._values = OrderedDict()
        self.bytes_used = 0

    def get(self, key):
        if key in self._values:
            self._values.move_to_end(key)
            return self._values[key]
        return None

    def put(self, key, values):
        if key in self._values:
            self._values.move_to_end(key)
            return
        if values.nbytes > self.max_bytes:
            return
        while self._values and (self.bytes_used + values.nbytes > self.max_bytes
                                or len(self._values) >= self.max_entries):
            _, oldest = self._values.popitem(last=False)
            self.bytes_used -= oldest.nbytes
        stored = np.array(values, copy=True)
        stored.setflags(write=False)
        self._values[key] = stored
        self.bytes_used += stored.nbytes


def fold_key(fold):
    return digest(canonical_bytes((fold.fit.dataset, fold.score.dataset, _fold_identity(fold))))


def work_key(fold, seed, member):
    job, part = member.job, member.part
    return digest(canonical_bytes((fold, seed, job.device, job.classes, _component_key(part), job.settings(part))))
