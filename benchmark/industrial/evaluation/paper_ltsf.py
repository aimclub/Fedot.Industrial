"""Local TRAIN-prefix admission, causal windows and paired PAPER-12A metrics."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ..datasets.catalog import CatalogRelease
from ..datasets.ltsf import load_ltsf_csv
from ..protocols.assets import LocalAsset
from ..protocols.paper import identity
from ..protocols.paper_ltsf import LOOKBACK, DevelopmentReceipt, Protocol
from ..protocols.schema import Access, ProtocolError, integer


@dataclass(frozen=True)
class TrainScale:
    key: str
    means: tuple[float, ...]
    scales: tuple[float, ...]


@dataclass(frozen=True)
class BatchKey:
    protocol_sha256: str
    scaler_sha256: str
    role: str
    channels: tuple[str, ...]
    origins: tuple[int, ...]


@dataclass(frozen=True)
class Batch:
    key: BatchKey
    history: np.ndarray
    truth: np.ndarray


@dataclass(frozen=True)
class Prediction:
    key: BatchKey
    values: np.ndarray


@dataclass(frozen=True)
class Score:
    mse: float
    mae: float
    values: int


@dataclass(frozen=True)
class Development:
    protocol: Protocol
    scale: TrainScale
    _standardized: np.ndarray

    def batch(self, role, origins):
        admitted = self.protocol.origins(role)
        origins = tuple(origins)
        if (not origins or any(type(origin) is not int or origin not in admitted for origin in origins)
                or len(set(origins)) != len(origins)):
            raise ProtocolError('Forecast origins must be unique and inside their declared split')
        indices = np.asarray(origins)[:, None]
        history = self._standardized[indices + np.arange(1 - LOOKBACK, 1)]
        targets = self._standardized[indices + np.arange(1, self.protocol.horizon + 1)]
        history.setflags(write=False)
        targets.setflags(write=False)
        key = BatchKey(self.protocol.key, self.scale.key, role, self.protocol.release.channels, origins)
        return Batch(key, history, targets)

    def validation_batches(self, batch_size):
        integer(batch_size, 'validation batch size')
        origins = self.protocol.origins('validation')
        for start in range(0, len(origins), batch_size):
            yield self.batch('validation', origins[start:start + batch_size])


def load_development(protocol, protocol_sha256, receipt, receipt_sha256, root):
    """Open only the independently authorized local TRAIN and validation prefix."""
    if not isinstance(protocol, Protocol) or protocol.key != protocol_sha256:
        raise ProtocolError('Protocol differs from its independent pin')
    if (not isinstance(receipt, DevelopmentReceipt) or receipt.key != receipt_sha256
            or receipt.release_sha256 != protocol.release.key or receipt.byte_size >= protocol.release.byte_size):
        raise ProtocolError('Expected an authorized prefix receipt for the exact release, not its full CSV')
    release = protocol.release
    asset = LocalAsset(f'{release.directory}/development.csv', receipt.prefix_sha256)
    declared = CatalogRelease(release.directory, release.key, release.record()['source'], Access.PUBLIC, 'CC-BY-4.0',
                              (('series', asset),))
    data = load_ltsf_csv(declared, root, targets=release.channels, strict_columns=True, exact_bytes=receipt.byte_size)
    if len(data.dates) != protocol.spans['validation'].stop or data.dates[0] != release.first_timestamp:
        raise ProtocolError('Development must start at the pinned release origin and end before reserved TEST')
    times = pd.to_datetime(data.dates, utc=True).to_numpy(dtype='datetime64[ns]')
    gap = np.diff(times)
    step = np.timedelta64(release.interval_seconds, 's')
    if np.any(gap % step != np.timedelta64(0, 'ns')) or not np.isfinite(data.target).all():
        raise ProtocolError('Expected finite observations on the pinned timestamp grid')
    train_end = protocol.spans['train'].stop
    scaler = StandardScaler().fit(data.target[:train_end])
    means, scales = tuple(scaler.mean_.tolist()), tuple(scaler.scale_.tolist())
    values = scaler.transform(data.target)
    if not np.isfinite(values).all():
        raise ProtocolError('TRAIN standardization returned non-finite values')
    values.setflags(write=False)
    scaler_sha256 = identity(dict(version='paper-ltsf-train-standardization@1', release=release.key,
                                  prefix=receipt.key, train_stop=train_end, mean=means, scale=scales))
    return Development(protocol, TrainScale(scaler_sha256, means, scales), values)


def score_batch(batch, predicted):
    """Match every axis and TRAIN scaler; no shape-only or univariate comparison."""
    if not isinstance(predicted, Prediction) or batch.key != predicted.key:
        raise ProtocolError('Forecast origin order, channel order or TRAIN scale differs')
    actual, forecast = batch.truth, np.asarray(predicted.values, dtype=np.float64)
    if (forecast.ndim != 3 or forecast.shape != actual.shape or not forecast.size
            or not np.isfinite(forecast).all() or not np.isfinite(actual).all()):
        raise ProtocolError('Expected finite multivariate forecasts shaped [origins, horizon, channels]')
    with np.errstate(over='ignore', invalid='ignore'):
        error = forecast - actual
        mse, mae = float(np.mean(error**2)), float(np.mean(np.abs(error)))
    if not np.isfinite((mse, mae)).all():
        raise ProtocolError('Forecast errors exceed the finite metric range')
    return Score(mse, mae, forecast.size)
