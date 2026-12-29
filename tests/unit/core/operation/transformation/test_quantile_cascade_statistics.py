"""Portable failure cases plus an explicit comparison when the optional backend is built."""
import numpy as np
import pytest
import torch

from fedot_ind.core.operation.transformation.representation.statistical.windows import statistical_window_plan
from fedot_ind.core.operation.transformation.torch_backend.statistical import (
    cascade_statistics as cpu, stat_features, window_batch,
)


def test_absent_or_incompatible_extension_leaves_reference(monkeypatch):
    monkeypatch.setattr(cpu, 'sys', type('System', (), {'platform': 'win32'}))
    monkeypatch.setattr(cpu, 'supported_cpu', lambda: True)

    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr(cpu, 'import_module', missing)
    assert cpu.backend() is None
    monkeypatch.setattr(cpu, 'import_module', lambda name: object())
    assert cpu.backend() is None
    assert cpu.cascade_statistics(None, torch.empty(5, cpu.LENGTH)) is None


def test_rejects_bad_row_groups_before_native_access():
    native = object()
    row = torch.zeros(5, cpu.LENGTH)
    assert cpu.cascade_statistics(native, row[:4]) is None
    assert cpu.cascade_statistics(native, row[:, :-1]) is None
    assert cpu.cascade_statistics(native, row.double()) is None
    row[1, 0] = -0.
    assert cpu.cascade_statistics(native, row) is None
    row[1, 0] = float('inf')
    assert cpu.cascade_statistics(native, row) is None


def test_declines_all_features_after_a_late_failure(monkeypatch):
    batch = torch.ones(5, cpu.LENGTH)
    monkeypatch.setattr(cpu, '_hurst', lambda native, x: torch.zeros(5))

    def invalid(*args):
        raise ValueError('inconsistent rank state')

    monkeypatch.setattr(cpu, '_rolling', invalid)
    assert cpu.cascade_statistics(object(), batch) is None


def test_malformed_result_does_not_change_storage(monkeypatch):
    class Incompatible:
        def rolling(self, row, means):
            return bytearray(8)

    batch = torch.ones(5, cpu.LENGTH)
    state = batch._version, batch.untyped_storage().resizable()
    monkeypatch.setattr(cpu, '_hurst', lambda native, x: torch.zeros(5))
    assert cpu.cascade_statistics(Incompatible(), batch) is None
    assert state == (batch._version, batch.untyped_storage().resizable())


@pytest.fixture
def native():
    result = cpu.backend()
    if result is None:
        pytest.skip('Requires the optional x64 backend and single-threaded CPU profile')
    return result


def test_native_rejects_malformed_buffers(native):
    x = np.zeros(cpu.LENGTH, dtype=np.float32)
    means = np.zeros(cpu.COUNT, dtype=np.float32)
    for invalid in (x[:-1], x.view('i4'), x[::-1], x[None, :], np.full_like(x, np.nan)):
        with pytest.raises((BufferError, ValueError)):
            native.rolling(invalid, means)
    with pytest.raises(ValueError):
        native.prefixes(x, x, x, x[:-1])
    x[-1] = -0.
    with pytest.raises(ValueError):
        native.rolling(x, means)


def test_native_statistics_preserve_reference_bytes(native):
    batch = torch.randn(5, cpu.LENGTH, generator=torch.Generator().manual_seed(307))
    batch[:, 21:40] = 0.
    before = batch.clone()
    state = batch._version, batch.untyped_storage().resizable()
    windows, medians, hurst = cpu.cascade_statistics(native, batch)
    plan = statistical_window_plan(cpu.LENGTH, 10, 1, True)
    reference = window_batch.window_statistics(batch[:1], plan, 262144)
    expected = stat_features.mean_moving_median_torch(batch[:1])
    assert torch.equal(reference[0].view(torch.int32), windows[0].view(torch.int32))
    assert medians[0].item() == expected
    assert torch.equal(hurst.view(torch.int32), stat_features.hurst_exponent_torch(batch).view(torch.int32))
    assert torch.equal(before.view(torch.int32), batch.view(torch.int32))
    assert state == (batch._version, batch.untyped_storage().resizable())
