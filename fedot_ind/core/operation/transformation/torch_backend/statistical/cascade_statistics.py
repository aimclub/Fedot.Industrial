"""Optional CPU kernels for one audited geometry. Import failure leaves the reference available."""
from importlib import import_module
import sys

import torch

from .cpu_windows import supported_cpu
from .stat_features import _hurst_regression_slope


LENGTH = 28752
WIDTH = 2875
COUNT = LENGTH - WIDTH + 1


def backend():
    if sys.platform != 'win32' or not supported_cpu():
        return None
    try:
        native = import_module(f'{__package__}._quantile_avx2')
    except (ImportError, OSError):
        return None
    if (getattr(native, 'ABI', None) == 1 and callable(getattr(native, 'prefixes', None))
            and callable(getattr(native, 'rolling', None))):
        return native
    return None


def _unpack(raw, rows, columns):
    if type(raw) is not bytearray or len(raw) != rows * columns * 4:
        raise ValueError('Incompatible CPU backend result')
    return torch.frombuffer(raw, dtype=torch.float32).reshape(rows, columns)


def _rolling(native, row):
    # Keep mean and interpolation in PyTorch, including column strides.
    means = row.unfold(0, WIDTH, 1).mean(-1).contiguous()
    raw = native.rolling(row.numpy(), means.numpy())
    columns = _unpack(raw, 12, COUNT)
    result = row.new_empty((COUNT, 9))
    result[:, 0] = means
    result[:, 1] = columns[1]
    result[:, 2] = columns[0]
    result[:, 3:5] = columns[2:4].T
    positions = row.new_tensor([.05, .25, .75, .95]) * (WIDTH - 1)
    for index, position in enumerate(positions):
        target = result[:, 5 + index]
        target.copy_(columns[4 + 2 * index])
        weight = position - position.floor()
        target.lerp_(columns[5 + 2 * index], weight.expand_as(target))
    # The median trajectory is dense in the reference implementation.
    return result.flatten(), columns[1].mean()


def _hurst(native, batch):
    time = torch.arange(1, LENGTH + 1, device=batch.device, dtype=batch.dtype)
    cumulative = batch.cumsum(-1)
    slopes = cumulative / time
    # std uses independently rounded prefix means, not cumsum / prefix size.
    centres = torch.stack([batch[:, :i].mean(-1) for i in range(1, LENGTH + 1)], dim=1)
    rows = []
    for vectors in zip(batch, cumulative, slopes, centres):
        raw = native.prefixes(*(value.numpy() for value in vectors))
        rows.append(_unpack(raw, 2, LENGTH))
    deviations, ranges = torch.stack(rows).unbind(1)
    signal = (ranges[:, 1:] / (deviations[:, 1:] + 1e-12)).log()
    if not torch.isfinite(signal).all():
        return None
    return _hurst_regression_slope(time[1:].log(), signal)


def cascade_statistics(native, batch):
    """Return local windows, mean moving medians and Hurst values, or decline the entire batch.

    Called after admission on private batch views. Do not retain native buffers
    or publish a partial result when a prefix or an order statistic is invalid.
    """
    if (native is None or type(batch) is not torch.Tensor or batch.is_nested or batch.ndim != 2
            or batch.shape[1] != LENGTH or not 5 <= len(batch) <= 9
            or batch.layout != torch.strided or batch.device.type != 'cpu'
            or batch.dtype != torch.float32 or batch.requires_grad or batch.is_neg() or batch.is_inference()
            or any(name is not None for name in batch.names)
            or not batch.is_contiguous() or not torch.isfinite(batch).all()
            or batch.abs().max().item() > 1e24 or ((batch == 0) & batch.signbit()).any()):
        return None
    try:
        # Export slices of a temporary storage owner. Calling numpy() on a
        # slice of the caller's tensor would clear its resizable flag.
        if torch.autograd.forward_ad.unpack_dual(batch).tangent is not None:
            return None
        owned_view = torch.from_dlpack(batch)
    except (RuntimeError, ValueError, BufferError, TypeError):
        return None
    try:
        hurst = _hurst(native, owned_view)
        if hurst is None or not torch.isfinite(hurst).all():
            return None
        windows, medians = zip(*(_rolling(native, row) for row in owned_view))
    except (ValueError, BufferError):
        return None
    return torch.stack(windows), torch.stack(medians), hurst
