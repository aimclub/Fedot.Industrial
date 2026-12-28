"""Inference-only C50 measurements with an explicit, reproducible boundary."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import re
from statistics import median
from time import perf_counter_ns

import numpy as np

from .paper import _digest, identity
from .schema import ProtocolError


def _ns(value, *, positive=False):
    if type(value) is not int or value < int(positive):
        raise ProtocolError('Expected an integer nanosecond value')
    return value


def _batch_key(batch, payload):
    return identity(dict(shape=batch.shape, dtype=batch.dtype.str, bytes_sha256=sha256(payload).hexdigest()))


def raw_batch_key(batch):
    """Pin one finite, numeric host batch, including layout semantics (shape and dtype)."""
    if (type(batch) is not np.ndarray or batch.ndim < 2 or not batch.size
            or batch.dtype.kind not in 'iuf' or not np.isfinite(batch).all()):
        raise ProtocolError('Expected a finite raw numeric batch with a sample axis')
    return _batch_key(batch, batch.tobytes())


@dataclass(frozen=True)
class C50Profile:
    device: str
    runtime_sha256: str
    batch_sha256: str
    batch_size: int
    warmups: int
    repetitions: int

    def __post_init__(self):
        if not isinstance(self.device, str) or not re.fullmatch(r'cpu|cuda:(0|[1-9][0-9]*)', self.device):
            raise ProtocolError('Pin cpu or a specific CUDA device')
        _digest(self.runtime_sha256, 'C50 runtime')
        _digest(self.batch_sha256, 'C50 batch')
        if any(type(n) is not int or n < 1 for n in (self.batch_size, self.warmups, self.repetitions)):
            raise ProtocolError('Pin a positive batch size, warmup count and repetition count')

    @property
    def key(self):
        return identity(dict(version='paper-c50@1', **asdict(self)))


@dataclass(frozen=True)
class C50Receipt:
    history_sha256: str
    graph_sha256: str
    profile_sha256: str
    samples_ns: tuple[int, ...]
    charge_ns: int

    def __post_init__(self):
        for key in ('history_sha256', 'graph_sha256', 'profile_sha256'):
            _digest(getattr(self, key), key)
        if type(self.samples_ns) is not tuple or not self.samples_ns:
            raise ProtocolError('C50 requires at least one elapsed sample')
        if _ns(self.charge_ns, positive=True) < sum(_ns(n, positive=True) for n in self.samples_ns):
            raise ProtocolError('Probe charge cannot be less than the sum of its samples')

    @property
    def c50_ns(self):
        return median(self.samples_ns)


def _synchronize(device):
    if device != 'cpu':
        import torch
        torch.cuda.synchronize(device)


def measure_c50(profile, batch, predict_fitted, *, history_sha256, graph_sha256,
                clock=perf_counter_ns, synchronize=_synchronize):
    """Time the full fitted prediction; the callable must return a host NumPy batch."""
    _digest(history_sha256, 'history_sha256')
    _digest(graph_sha256, 'graph_sha256')
    if raw_batch_key(batch) != profile.batch_sha256 or len(batch) != profile.batch_size:
        raise ProtocolError('Raw prediction batch differs from the frozen C50 profile')
    payload = batch.tobytes()
    if _batch_key(batch, payload) != profile.batch_sha256:
        raise ProtocolError('Raw prediction batch changed while pinning its contents')
    raw = np.frombuffer(payload, dtype=batch.dtype).reshape(batch.shape)
    started = last = _ns(clock())

    def tick():
        nonlocal last
        now = _ns(clock())
        if now < last:
            raise ProtocolError('The C50 clock went backwards')
        last = now
        return now

    samples = []
    for index in range(profile.warmups + profile.repetitions):
        synchronize(profile.device)
        before = tick()
        prediction = predict_fitted(raw)
        synchronize(profile.device)
        elapsed = tick() - before
        if (type(prediction) is not np.ndarray or not prediction.ndim or len(prediction) != len(raw)
                or not prediction.size or prediction.dtype.kind not in 'iuf' or not np.isfinite(prediction).all()):
            raise ProtocolError('C50 requires finite host predictions with the same sample axis')
        if index >= profile.warmups:
            samples.append(elapsed)
    return C50Receipt(history_sha256, graph_sha256, profile.key, tuple(samples), tick() - started)
