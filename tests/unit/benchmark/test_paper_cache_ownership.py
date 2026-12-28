import os
from pathlib import Path

import pytest

from benchmark.industrial.experiments.paper_series.worker_cache import worker_caches


@pytest.mark.parametrize('prior', [None, 'external-cache-root'])
def test_worker_failure_only_removes_owned_cache_root(monkeypatch, prior):
    key = 'INDUSTRIAL_TSER_CACHE_ROOT'
    if prior is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, prior)
    with pytest.raises(RuntimeError, match='interrupted'):
        with worker_caches() as root:
            assert root.is_dir()
            assert Path(os.environ[key]).resolve() == root
            raise RuntimeError('interrupted')
    assert not root.exists()
    assert os.environ.get(key) == prior
