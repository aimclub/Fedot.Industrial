"""Replay a deterministic search from atomic, provenance-bound candidate records."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from importlib.metadata import distribution
from pathlib import Path
import platform
import subprocess

from fedot_ind.core.optimizer.evaluation.contracts import ExecutionResult, ExecutionStatus

from ..cyclic_mutations.history import atomic_text
from ...protocols.json_io import parse_protocol_json
from .branch_cache import _is_digest
from .data import canonical_bytes, digest


def runtime_revision(*, source_commit=None):
    root = Path(__file__).resolve().parents[4]

    def git(*args):
        return subprocess.check_output(('git', '-C', str(root), *args), text=True).strip()

    if git('status', '--porcelain', '--untracked-files=normal', '--',
           'benchmark', 'fedot_ind', 'packages', 'pyproject.toml'):
        raise ValueError('Checkpoint recovery requires a committed runtime')
    if source_commit is not None and git('rev-parse', '--verify', '--end-of-options',
                                         source_commit + '^{commit}') != source_commit:
        raise ValueError('Cannot attest the specified historical runtime commit')
    packages = ('fedot', 'thegolem', 'distributed', 'numpy', 'scipy', 'scikit-learn', 'torch', 'filelock')
    if source_commit is None:
        packages = (*packages, 'PyWavelets')
    dependencies = {}
    for package in packages:
        metadata = distribution(package)
        dependencies[package] = (metadata.version, metadata.read_text('direct_url.json'))
    return digest(canonical_bytes(dict(
        git=git('rev-parse', 'HEAD') if source_commit is None else source_commit,
        python=platform.python_version(), host=platform.node(),
        platform=platform.platform(), dependencies=dependencies)))


def _read(path):
    return parse_protocol_json(path.read_text(encoding='utf-8'))


def _record(path, value):
    atomic_text(path, canonical_bytes(value).decode())


def _require_record(path, value):
    if not path.exists():
        _record(path, value)
    elif canonical_bytes(_read(path)) != canonical_bytes(value):
        raise ValueError(f'Checkpoint is incompatible: {path.name}')


@dataclass(frozen=True)
class GenerationJournal:
    directory: Path
    expected: tuple[str, ...]

    def load(self, candidate_id):
        path = self._candidate_path(candidate_id)
        if not path.exists():
            return None
        row = _read(path)
        if row.get('candidate_id') != candidate_id or row.get('status') != ExecutionStatus.SUCCEEDED.value:
            raise ValueError('The completed candidate record does not match the generation plan')
        return ExecutionResult(candidate_id, ExecutionStatus.SUCCEEDED, row['duration_seconds'], row['value'])

    def record(self, result):
        if result.status is ExecutionStatus.SUCCEEDED:
            _require_record(self._candidate_path(result.candidate_id), asdict(result))

    def _candidate_path(self, candidate_id):
        if candidate_id not in self.expected:
            raise ValueError('Candidate does not belong to this generation')
        return self.directory / f'{candidate_id}.json'


@dataclass(frozen=True)
class SearchJournal:
    directory: Path
    revision: str

    @contextmanager
    def session(self, binding, *, fresh=False):
        from filelock import FileLock

        self.directory.mkdir(parents=True, exist_ok=True)
        if not _is_digest(self.revision):
            raise ValueError('A checkpoint requires a frozen runtime digest')
        with FileLock(str(self.directory / 'coordinator.lock'), timeout=0):
            path = self.directory / 'search-binding.json'
            if fresh and (path.exists() or any(self.directory.glob('generation-*'))):
                raise ValueError('Scalar wall-clock capture requires a fresh, uninterrupted attempt')
            _require_record(path, dict(schema=1, revision=self.revision, **binding))
            yield

    def generation(self, index, graphs):
        expected = tuple(graph.key for graph in graphs)
        if len(set(expected)) != len(expected) or not all(_is_digest(key) for key in expected):
            raise ValueError('A generation requires unique hashed candidate identities')
        path = self.directory / f'generation-{index:02d}'
        path.mkdir(exist_ok=True)
        _require_record(path / 'plan.json', dict(index=index, candidates=expected))
        return GenerationJournal(path, expected)
