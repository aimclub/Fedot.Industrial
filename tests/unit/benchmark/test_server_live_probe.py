from datetime import datetime
import subprocess
from types import SimpleNamespace

import pytest

from benchmark.industrial.experiments.server_admission import live_probe as probe


STAMP = datetime(2026, 12, 21, 10, 0).timestamp()
ROW = b'2026/12/21 10:00:00.000, GPU-1, 20000, 84'


@pytest.mark.parametrize('bad', [
    ROW.replace(b'GPU-1', b'GPU-2'), ROW.replace(b'84', b'101'), ROW.replace(b'20000', b'-1'),
    ROW.replace(b'20000', b'[N/A]'), ROW.replace(b'10:00:00', b'10:01:00'), b'invalid',
])
def test_bad_stream_samples_never_authorize_new_work(bad):
    with pytest.raises(ValueError):
        probe._decode(bad, 'GPU-1', 0., STAMP)


def test_current_and_stale_measurements():
    assert probe._decode(ROW, 'GPU-1', 0., STAMP + .8) == (STAMP, 20000, 84)
    assert probe._decode(ROW, 'GPU-1', 0., STAMP + 1.1) is None
    assert probe._decode(ROW, 'GPU-1', STAMP, STAMP) is None


def test_partial_line_then_stale_backlog_and_timeout(monkeypatch, tmp_path):
    chunks = [ROW[:9], ROW[9:] + b'\n' + ROW.replace(b'00.000', b'02.000') + b'\n', ROW + b'\n']
    monkeypatch.setattr(probe, 'time', lambda: STAMP + 2.3)
    monkeypatch.setattr(probe, 'select', lambda pipes, *_: (pipes if chunks else [], [], []))
    monkeypatch.setattr(probe.os, 'read', lambda *_: chunks.pop(0))
    monkeypatch.setattr(probe, 'host_capacity', lambda _, mem, util: (mem, util))
    reader = probe._Reader(SimpleNamespace(stdout=SimpleNamespace(fileno=lambda: 7), poll=lambda: None), 'GPU-1')
    assert reader(tmp_path) == (20000, 84)
    assert reader.last == STAMP + 2
    with pytest.raises(subprocess.TimeoutExpired) as error:
        reader(tmp_path)
    assert error.value.timeout == 5


def test_close_own_monitor_on_dispatch_error(monkeypatch):
    events = []

    class Child:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            events.append('exit')

        def terminate(self):
            events.append('terminate')

        def wait(self, timeout):
            events.append(('wait', timeout))

    monkeypatch.setattr(probe, '_smi', lambda _: ['GPU-1'])
    monkeypatch.setattr(subprocess, 'Popen', lambda *args, **kwargs: Child())
    with pytest.raises(RuntimeError, match='interrupted'):
        with probe.live_probe():
            raise RuntimeError('interrupted')
    assert events == ['terminate', ('wait', 5), 'exit']
