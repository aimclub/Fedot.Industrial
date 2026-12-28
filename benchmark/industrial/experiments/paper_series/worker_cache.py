"""One FEDOT SQLite index per spawned TSER worker, including replacements."""
from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

_ROOT = 'INDUSTRIAL_TSER_CACHE_ROOT'


def isolate_child():
    # FEDOT resolves CACHE_PATH at import, before a WorkerPlugin can change it.
    if root := os.environ.get(_ROOT):
        os.environ['CACHE_PATH'] = mkdtemp(prefix=f'worker-{os.getpid()}-', dir=root)


def _index():
    from fedot.core.caching.index_db import CacheIndexDB

    return str(Path(CacheIndexDB().db_path).resolve())


@contextmanager
def worker_caches():
    previous = os.environ.get(_ROOT)
    with TemporaryDirectory(prefix='tser-cache-') as name:
        os.environ[_ROOT] = name
        try:
            yield Path(name).resolve()
        finally:
            if previous is None:
                del os.environ[_ROOT]
            else:
                os.environ[_ROOT] = previous


def verify_indexes(session, root):
    paths = [Path(p) for p in session.client.run(_index).values()]
    if (len(set(paths)) != session.max_workers or len(paths) != session.max_workers
            or any(p.parent.parent != root for p in paths)):
        raise RuntimeError('TSER workers must have independent FEDOT cache indexes')
    print('TSER isolated FEDOT indexes:', sorted(str(p) for p in paths), flush=True)
