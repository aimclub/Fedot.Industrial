"""Content-addressed classical predictions shared by local Dask processes."""

import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .data import canonical_bytes, digest


def _is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(char in '0123456789abcdef' for char in value)


@dataclass(frozen=True)
class BranchCache:
    directory: Path
    revision: str

    def __post_init__(self):
        if not isinstance(self.directory, Path) or not self.directory.is_absolute() or not _is_digest(self.revision):
            raise ValueError('Branch cache needs an absolute local path and frozen runtime digest')

    def key(self, *, development, fold, classes, branch, seed, device):
        return digest(canonical_bytes(dict(
            schema=1, revision=self.revision, role='development', development=development, fold=fold,
            classes=classes, operations=branch.operations, parameter=branch.parameter, seed=seed, device=device)))

    def prediction(self, key, compute, validate):
        from filelock import FileLock

        if not _is_digest(key):
            raise ValueError('Expected a SHA-256 branch key')
        directory = self.directory / key[:2]
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / (key + '.npz')
        # The OS releases this per-key lock if a worker is terminated.
        with FileLock(str(destination) + '.lock'):
            for orphan in directory.glob(f'{key}.*.partial'):
                orphan.unlink(missing_ok=True)
            if destination.exists():
                with np.load(destination, allow_pickle=False) as archive:
                    if archive['key'].item() != key:
                        raise ValueError('Branch cache record does not match its key')
                    return validate(archive['prediction']), True
            prediction = validate(compute())
            temporary = None
            try:
                with NamedTemporaryFile(dir=directory, prefix=f'{key}.', suffix='.partial', delete=False) as file:
                    temporary = Path(file.name)
                    np.savez(file, key=key, prediction=prediction)
                    file.flush()
                    os.fsync(file.fileno())
                temporary.replace(destination)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            return prediction, False
