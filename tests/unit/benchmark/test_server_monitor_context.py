from contextlib import contextmanager
import ctypes
from unittest.mock import Mock, call

import pytest

from benchmark.industrial.experiments.server_admission import __main__ as driver
from benchmark.industrial.experiments.server_admission import monitor_context as resident


def fake_driver(monkeypatch, count=1):
    def devices(ptr):
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int))[0] = count
        return 0

    lib = Mock()
    lib.cuDeviceGetCount.side_effect = devices
    for func in (lib.cuInit, lib.cuDeviceGet, lib.cuDevicePrimaryCtxRetain, lib.cuCtxPushCurrent_v2,
                 lib.cuMemGetInfo_v2, lib.cuCtxPopCurrent_v2, lib.cuDevicePrimaryCtxRelease_v2):
        func.return_value = 0
    monkeypatch.setattr(resident.ctypes, 'CDLL', lambda _: lib)
    return lib


def test_observer_restores_context_and_releases_only_its_reference(monkeypatch):
    lib = fake_driver(monkeypatch)
    with pytest.raises(RuntimeError, match='interrupted'):
        with resident.monitor_context() as record:
            assert record['startup'] >= 0
            lib.cuCtxPopCurrent_v2.assert_called_once()
            lib.cuDevicePrimaryCtxRelease_v2.assert_not_called()
            raise RuntimeError('interrupted')
    lib.cuDevicePrimaryCtxRelease_v2.assert_called_once()
    lib.cuDevicePrimaryCtxReset.assert_not_called()
    lib.cuDevicePrimaryCtxSetFlags.assert_not_called()


@pytest.mark.parametrize('func,pops,releases', [
    ('cuDevicePrimaryCtxRetain', 0, 0), ('cuCtxPushCurrent_v2', 0, 1),
    ('cuMemGetInfo_v2', 1, 1), ('cuCtxPopCurrent_v2', 1, 1),
])
def test_probe_failure_unwinds_acquired_resources(monkeypatch, func, pops, releases):
    lib = fake_driver(monkeypatch)
    getattr(lib, func).return_value = 501
    with pytest.raises(RuntimeError, match='501'):
        with resident.monitor_context():
            pytest.fail('must not dispatch')
    assert lib.cuCtxPopCurrent_v2.call_count == pops
    assert lib.cuDevicePrimaryCtxRelease_v2.call_count == releases


@pytest.mark.parametrize('count', [0, 2])
def test_reject_ambiguous_context_before_retain(monkeypatch, count):
    lib = fake_driver(monkeypatch, count)
    with pytest.raises(RuntimeError, match='exactly one'):
        with resident.monitor_context():
            pytest.fail('must not dispatch')
    lib.cuDevicePrimaryCtxRetain.assert_not_called()


@pytest.mark.parametrize('enabled', [True, False, 'false'])
def test_frozen_policy_controls_lifetime_but_never_supplies_capacity(monkeypatch, tmp_path, enabled):
    plan = dict(harness=driver.harness(), role='train', resident_monitor=enabled, cases={'tsc': ['ACSF1']})
    driver.dump(tmp_path / 'packets.json', plan)
    events = Mock()
    observer = object()

    @contextmanager
    def context():
        events.start()
        try:
            yield {'free': 1}
        finally:
            events.finish()

    @contextmanager
    def probe():
        yield observer

    def dispatch(folder, mode, jobs, **kwargs):
        assert kwargs['observer'] is observer
        events.run()
        raise RuntimeError('stop block')

    monkeypatch.setattr(driver, 'monitor_context', context)
    monkeypatch.setattr(driver, 'live_probe', probe)
    monkeypatch.setattr(driver, 'run_block', dispatch)
    if type(enabled) is not bool:
        with pytest.raises(ValueError, match='boolean'):
            driver.run(tmp_path, driver.identity(plan), tmp_path / 'out')
        assert not events.mock_calls
        return
    with pytest.raises(RuntimeError, match='stop block'):
        driver.run(tmp_path, driver.identity(plan), tmp_path / 'out')
    assert events.mock_calls == ([call.start(), call.run(), call.finish()] if enabled else [call.run()])
