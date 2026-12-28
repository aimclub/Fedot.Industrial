"""Block-local CUDA observation context, independent of all packet workers."""

from contextlib import contextmanager
import ctypes
from time import monotonic


def _check(status):
    if status:
        raise RuntimeError(f'CUDA monitor driver call failed: {status}')


@contextmanager
def monitor_context():
    """Retain one primary context in the coordinator; never reset the device or change flags."""
    start = monotonic()
    driver = ctypes.CDLL('libcuda.so.1')
    _check(driver.cuInit(0))
    count = ctypes.c_int()
    _check(driver.cuDeviceGetCount(ctypes.byref(count)))
    if count.value != 1:
        raise RuntimeError('Resident monitoring requires exactly one visible CUDA device')
    device = ctypes.c_int()
    _check(driver.cuDeviceGet(ctypes.byref(device), 0))
    handle = ctypes.c_void_p()
    _check(driver.cuDevicePrimaryCtxRetain(ctypes.byref(handle), device))
    try:
        # Only the initial memory diagnostic needs a current context. Never use
        # this reading for admission: every grant still needs fresh telemetry.
        _check(driver.cuCtxPushCurrent_v2(handle))
        try:
            free, total = ctypes.c_size_t(), ctypes.c_size_t()
            _check(driver.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)))
        finally:
            popped = ctypes.c_void_p()
            _check(driver.cuCtxPopCurrent_v2(ctypes.byref(popped)))
        yield dict(startup=monotonic() - start, free=free.value, total=total.value)
    finally:
        _check(driver.cuDevicePrimaryCtxRelease_v2(device))
