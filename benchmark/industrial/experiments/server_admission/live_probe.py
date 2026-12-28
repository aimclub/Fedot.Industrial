"""One Linux nvidia-smi stream per block; an old sample never authorizes a launch."""

from contextlib import contextmanager
from datetime import datetime
import os
from select import select
import subprocess
from time import monotonic, time

from .resources import _smi, host_capacity


_TIMEOUT = 5
_COMMAND = ('nvidia-smi', '--query-gpu=timestamp,uuid,memory.free,utilization.gpu',
            '--format=csv,noheader,nounits', '--loop-ms=1000')


def _decode(line, device, last, now):
    stamp, uuid, free, load = (field.strip() for field in line.decode('ascii').split(','))
    measured = datetime.strptime(stamp, '%Y/%m/%d %H:%M:%S.%f').timestamp()
    memory, utilization = int(free), int(load)
    if uuid != device or memory < 0 or not 0 <= utilization <= 100 or measured > now:
        raise ValueError('Invalid GPU telemetry or unexpected device')
    if measured <= last or now - measured > 1:
        return None
    return measured, memory, utilization


class _Reader:
    def __init__(self, process, device):
        self.process = process
        self.device = device
        self.pending = b''
        self.last = 0.

    def __call__(self, root):
        deadline = monotonic() + _TIMEOUT
        pipe = self.process.stdout
        while (remaining := deadline - monotonic()) > 0:
            readable, _, _ = select([pipe], [], [], remaining)
            if not readable:
                break
            block = os.read(pipe.fileno(), 8192)
            if not block or self.process.poll() is not None:
                raise OSError('GPU telemetry process stopped')
            lines = (self.pending + block).split(b'\n')
            self.pending = lines.pop()
            if len(self.pending) > 1024:
                raise ValueError('Malformed GPU telemetry line')
            # After a long pause the pipe can contain several obsolete samples.
            current = None
            for line in lines:
                current = _decode(line, self.device, self.last, time())
                if current is not None:
                    self.last = current[0]
            if current is not None and monotonic() < deadline:
                return host_capacity(root, current[1], current[2])
        raise subprocess.TimeoutExpired(_COMMAND, _TIMEOUT)


@contextmanager
def live_probe():
    """Only the owning process may close this probe. Never fall back to cached capacity."""
    device, = _smi('gpu=uuid')
    if not device.startswith('GPU-'):
        raise ValueError('Expected one identifiable GPU')
    with subprocess.Popen(_COMMAND, stdout=subprocess.PIPE, bufsize=0) as process:
        try:
            yield _Reader(process, device)
        finally:
            process.terminate()
            try:
                process.wait(timeout=_TIMEOUT)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
