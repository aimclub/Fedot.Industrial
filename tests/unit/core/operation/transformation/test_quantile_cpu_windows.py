"""W must preserve the baseline's actual floating point operations."""
from dataclasses import replace

import pytest
import torch

from fedot_ind.core.operation.transformation.representation.statistical.windows import statistical_window_plan
from fedot_ind.core.operation.transformation.torch_backend.statistical import cpu_windows, window_batch


PLAN = statistical_window_plan(2016, 10, 1, True)


@pytest.fixture
def cpu(monkeypatch):
    # No permanent thread-pool changes to the test process.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(cpu_windows, 'supported_cpu', lambda: True)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize('scale,offset', [(1., 0.), (1.e-7, 1.), (0., 0.), (0.25, 1.e6)])
def test_both_window_blocks_match_reference_bytes(cpu, scale, offset):
    row = torch.randn(1, 2016, generator=torch.Generator().manual_seed(101)) * scale + offset
    row[row == 0] = 0.
    before = row.clone()
    expected = window_batch.window_statistics(row, PLAN, 262144)
    with cpu_windows.quantile_cpu() as counts:
        actual = window_batch.window_statistics(row, PLAN, 262144)
    assert counts.window_requests == counts.fast_windows == 1
    assert actual.shape == expected.shape == (1, 1815 * 9)
    assert actual.dtype == expected.dtype == torch.float32
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(row.view(torch.int32), before.view(torch.int32))


def test_guard_checks_the_entire_plan_and_buffer_layout(cpu, monkeypatch):
    counts = cpu_windows.QuantileCounts()
    row = torch.ones(1, 2016)
    hole = replace(PLAN, starts=PLAN.starts[:31] + PLAN.starts[32:])
    assert cpu_windows.try_windows(row, hole, 262144, counts) is None
    assert cpu_windows.try_windows(row, PLAN, 1024, counts) is None
    assert cpu_windows.try_windows(torch.ones(1, 4032)[:, ::2], PLAN, 262144, counts) is None
    row[0, 0] = float('nan')
    assert cpu_windows.try_windows(row, PLAN, 262144, counts) is None
    monkeypatch.setattr(cpu_windows, 'supported_cpu', lambda: False)
    assert cpu_windows.try_windows(torch.ones_like(row), PLAN, 262144, counts) is None
    assert counts.fast_windows == 0


def test_signed_zero_uses_existing_reference_and_scope_is_restored(cpu, monkeypatch):
    row = torch.ones(1, 2016)
    row[0, 5] = -0.
    sentinel = object()
    monkeypatch.setattr(window_batch, '_reference_windows', lambda x, plan: sentinel)
    assert cpu_windows.active_counts() is None
    with cpu_windows.quantile_cpu() as counts:
        with pytest.raises(RuntimeError, match='interrupted'):
            with cpu_windows.quantile_cpu() as inner:
                assert window_batch.window_statistics(row, PLAN, 262144) is sentinel
                assert inner.window_requests == 1 and not inner.fast_windows
                raise RuntimeError('interrupted')
        assert cpu_windows.active_counts() is counts
        assert counts.window_requests == 0
    assert cpu_windows.active_counts() is None
