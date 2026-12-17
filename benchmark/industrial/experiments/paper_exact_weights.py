"""Immutable weight-only forecast checkpoints for the opted-in benchmark."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
import os
from pathlib import Path
from pickle import UnpicklingError
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from benchmark.industrial.protocols.assets import local_root
from benchmark.industrial.protocols.paper import _digest, identity
from benchmark.industrial.protocols.paper_forecast_recipes import ARCHITECTURES, Recipe


VERSION = 'paper-exact-forecast-weights@1'
ROLES = ('screening', 'assessment')


class IncompatibleWeights(ValueError):
    """A present checkpoint does not match the requested model or identity."""


class WeightConflict(IncompatibleWeights):
    """A second publisher produced a different checkpoint for the same key."""


def check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError('Exact forecast checkpoint operation cancelled')


def prefix_digest(values):
    ordered = np.ascontiguousarray(values)
    if ordered.ndim != 1 or ordered.dtype.kind not in 'iuf' or not len(ordered) or not np.isfinite(ordered).all():
        raise ValueError('Expected finite ordered numeric TRAIN prefix values')
    return identity(dict(dtype=ordered.dtype.str, shape=ordered.shape,
                         bytes_sha256=sha256(memoryview(ordered)).hexdigest()))


@dataclass(frozen=True)
class WeightKey:
    task: str
    role: str
    train_sha256: str
    split_sha256: str
    prefix_sha256: str
    cutoff: int
    family: str
    architecture_sha256: str
    inputs_sha256: str
    context: int
    horizon: int
    recipe: Recipe
    seed: int
    epoch_policy_sha256: str
    runtime_sha256: str
    numerics_sha256: str

    def __post_init__(self):
        if (not isinstance(self.task, str) or not self.task.strip() or self.role not in ROLES
                or self.family not in ARCHITECTURES or not isinstance(self.recipe, Recipe)
                or type(self.seed) is not int or not 0 <= self.seed < 2**32
                or any(type(n) is not int or n < 1 for n in (self.cutoff, self.context, self.horizon))
                or self.cutoff < self.context + self.horizon):
            raise ValueError('Expected a complete exact forecast weight identity')
        for field in ('train_sha256', 'split_sha256', 'prefix_sha256', 'architecture_sha256', 'inputs_sha256',
                      'epoch_policy_sha256', 'runtime_sha256', 'numerics_sha256'):
            _digest(getattr(self, field), field)

    def record(self):
        return dict(version=VERSION, **asdict(self))

    @property
    def digest(self):
        return identity(self.record())


@dataclass(frozen=True)
class FitEvidence:
    full_end: int
    full_rows: int
    selected_epoch: int
    refit_steps: int
    x_center: float
    x_spread: float
    y_center: float
    y_spread: float

    def validate(self, key):
        if (any(type(n) is not int or n < 1 for n in (self.full_end, self.full_rows,
                                                      self.selected_epoch, self.refit_steps))
                or self.full_end != key.cutoff or self.full_rows != self.full_end - key.context - key.horizon + 1
                or self.refit_steps != self.selected_epoch * ((self.full_rows + key.recipe.batch_size - 1)
                                                              // key.recipe.batch_size)
                or any(type(n) not in (int, float) or not isfinite(n) for n in
                       (self.x_center, self.x_spread, self.y_center, self.y_spread))
                or self.x_spread <= 0 or self.y_spread <= 0):
            raise IncompatibleWeights('Expected successful full-prefix refit evidence and valid normalization')


def _capture(model):
    state = model.state_dict()
    if not state or any(not isinstance(value, torch.Tensor) or value.layout != torch.strided
                        or value.is_quantized for value in state.values()):
        raise IncompatibleWeights('Exact checkpoints require a nonempty dense tensor state')
    return {name: value.detach().to(device='cpu', copy=True).contiguous() for name, value in state.items()}


def _tensor_digest(state):
    if not isinstance(state, dict) or not state:
        raise IncompatibleWeights('The checkpoint contains no tensor state')
    rows = {}
    for name, tensor in state.items():
        if (not isinstance(name, str) or not isinstance(tensor, torch.Tensor) or tensor.device.type != 'cpu'
                or tensor.layout != torch.strided or tensor.is_quantized or not torch.isfinite(tensor).all()):
            raise IncompatibleWeights('Checkpoint weights must be finite dense CPU tensors')
        data = tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
        rows[name] = (str(tensor.dtype), tuple(tensor.shape), sha256(memoryview(data)).hexdigest())
    return identity(rows)


@dataclass(frozen=True)
class _Snapshot:
    evidence: FitEvidence
    checksum: str
    _state: dict

    def restore(self, model):
        expected = model.state_dict()
        if (expected.keys() != self._state.keys() or any(
                not isinstance(expected[name], torch.Tensor) or value.shape != expected[name].shape
                or value.dtype != expected[name].dtype for name, value in self._state.items())):
            raise IncompatibleWeights('Checkpoint tensor names, shapes or dtypes differ from the receiver')
        # Explicit copy semantics: a receiver cannot mutate this loaded snapshot.
        model.load_state_dict(self._state, strict=True, assign=False)


class ExactWeightStore:
    def __init__(self, directory):
        self.directory = local_root(directory)
        if not self.directory.is_dir():
            raise ValueError('Exact weight storage requires an existing private local directory')

    def _path(self, key):
        return self.directory / f'{key.digest}.pt'

    def read(self, key):
        path = self._path(key)
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise IncompatibleWeights('Exact checkpoint must be a regular local file')
        try:
            with path.open('rb') as handle:
                row = torch.load(handle, map_location='cpu', weights_only=True)
        except FileNotFoundError:
            return None
        except (OSError, EOFError, ValueError, TypeError, RuntimeError, UnpicklingError) as error:
            raise IncompatibleWeights('Cannot read the exact-weight checkpoint') from error
        if (not isinstance(row, dict) or set(row) != {'key', 'evidence', 'weights', 'checksum'}
                or row['key'] != key.record()):
            raise IncompatibleWeights('Checkpoint schema or exact identity differs')
        try:
            evidence = FitEvidence(**row['evidence'])
        except TypeError as error:
            raise IncompatibleWeights('Invalid full-prefix checkpoint evidence') from error
        evidence.validate(key)
        checksum = identity(dict(key=key.record(), evidence=asdict(evidence), weights=_tensor_digest(row['weights'])))
        if row['checksum'] != checksum:
            raise IncompatibleWeights('Checkpoint tensor or evidence checksum differs')
        return _Snapshot(evidence, checksum, row['weights'])

    def publish(self, key, model, evidence, *, cancelled=None):
        check_cancelled(cancelled)
        evidence.validate(key)
        state = _capture(model)
        metadata = dict(key=key.record(), evidence=asdict(evidence))
        checksum = identity(dict(**metadata, weights=_tensor_digest(state)))
        temporary = None
        try:
            with NamedTemporaryFile(dir=self.directory, suffix='.tmp', delete=False) as handle:
                temporary = Path(handle.name)
                torch.save(dict(**metadata, weights=state, checksum=checksum), handle)
                handle.flush()
                os.fsync(handle.fileno())
            check_cancelled(cancelled)
            try:
                os.link(temporary, self._path(key))
            except FileExistsError:
                first = self.read(key)
                if first is None or first.checksum != checksum:
                    raise WeightConflict('A different completed checkpoint already owns this exact key') from None
                return False
            return True
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
