"""CWT power images on an explicit common digital frequency grid."""

from dataclasses import dataclass

import numpy as np
import pywt

from .training import NeuralClassifier


@dataclass(frozen=True)
class ScalogramSpec:
    frequencies: tuple[float, ...]
    wavelets: tuple[str, ...] = ('morl',)
    batch_objects: int = 16

    def __post_init__(self):
        frequencies = np.asarray(self.frequencies, dtype=float)
        if (frequencies.ndim != 1 or len(frequencies) < 2 or not np.isfinite(frequencies).all()
                or np.any(frequencies <= 0) or np.any(frequencies >= .5) or np.any(np.diff(frequencies) <= 0)
                or not self.wavelets or len(set(self.wavelets)) != len(self.wavelets)
                or type(self.batch_objects) is not int or self.batch_objects < 1):
            raise ValueError('Expected distinct wavelets and a strictly increasing digital frequency grid in (0, 0.5)')
        for name in self.wavelets:
            pywt.ContinuousWavelet(name)


@dataclass(frozen=True)
class ScalogramBatch:
    rows: tuple[int, ...]
    frequencies: tuple[float, ...]
    planes: tuple[tuple[str, int], ...]
    values: np.ndarray


def integer_keys(rows):
    if any(not isinstance(key, (int, np.integer)) or isinstance(key, bool) for key in rows):
        raise ValueError('CWT requires integer object keys')
    return tuple(map(int, rows))


def scalograms(panel, spec):
    rows = integer_keys(panel.rows)
    features = np.asarray(panel.features, dtype=np.float32)
    if (features.ndim != 3 or not features.shape[0] or not features.shape[1] or features.shape[2] < 2
            or len(rows) != len(features) or len(set(rows)) != len(features)
            or not np.isfinite(features).all()):
        raise ValueError('CWT requires finite (objects, channels, time) with unique object keys and at least two points')
    objects, channels, length = features.shape
    frequencies = np.asarray(spec.frequencies, dtype=float)
    images = np.empty((objects, channels * len(spec.wavelets), len(frequencies), length), dtype=np.float32)
    for index, name in enumerate(spec.wavelets):
        scales = pywt.frequency2scale(name, frequencies[::-1])
        if not np.isfinite(scales).all():
            raise ValueError(f'Wavelet {name!r} cannot resolve the declared frequency grid with finite scales')
        for start in range(0, objects, spec.batch_objects):
            block = features[start:start + spec.batch_objects]
            coefficients, returned = pywt.cwt(block.reshape(-1, length), scales, name, axis=-1)
            actual = returned[::-1]
            if actual.shape != frequencies.shape or not np.allclose(actual, frequencies, atol=1e-10, rtol=1e-8):
                raise ValueError(f'Wavelet {name!r} did not resolve the declared frequency grid: '
                                 f'expected {frequencies}, got {actual}')
            power = np.square(coefficients.real, dtype=np.float64)
            if np.iscomplexobj(coefficients):
                power += np.square(coefficients.imag, dtype=np.float64)
            np.log1p(power, out=power)
            images[start:start + len(block), index * channels:(index + 1) * channels] = (
                power[::-1].transpose(1, 0, 2).reshape(len(block), channels, len(frequencies), length))
    if not np.isfinite(images).all():
        raise ValueError('CWT produced non-finite powers')
    planes = tuple((name, channel) for name in spec.wavelets for channel in range(channels))
    return ScalogramBatch(rows, spec.frequencies, planes, images)


@dataclass(frozen=True)
class ScalogramNormalization:
    frequencies: tuple[float, ...]
    planes: tuple[tuple[str, int], ...]
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, batch, fit_rows):
        required = frozenset(fit_rows)
        if not required or not required.issubset(batch.rows) or len(required) != len(fit_rows):
            raise ValueError('Normalization requires unique available fit keys')
        selected = batch.values[[key in required for key in batch.rows]]
        mean = selected.mean(axis=(0, 3), dtype=np.float64)
        scale = np.maximum(selected.std(axis=(0, 3), dtype=np.float64), 1e-6)
        return cls(batch.frequencies, batch.planes, mean, scale)

    def transform(self, batch):
        if batch.frequencies != self.frequencies or batch.planes != self.planes:
            raise ValueError('Incompatible CWT planes or frequency grid')
        result = (batch.values - self.mean[None, :, :, None]) / self.scale[None, :, :, None]
        return result.astype(np.float32)


def default_cwt():
    return ScalogramSpec(tuple(np.geomspace(.025, .25, num=12).tolist()))


def cwt_inference_inputs(fold, spec):
    fit = scalograms(fold.fit, spec)
    if fit.rows != tuple(fold.fit.rows):
        raise ValueError('The scalogram cannot change object order')
    validation = set(fold.epoch_validation)
    normalizer = ScalogramNormalization.fit(fit, tuple(row for row in fit.rows if row not in validation))

    def prepare_score():
        score = scalograms(fold.score, spec)
        if score.rows != tuple(fold.score.rows):
            raise ValueError('The scalogram cannot change object order')
        return normalizer.transform(score)

    return normalizer.transform(fit), prepare_score, fit.values.shape[1:]


def cwt_inputs(fold, spec):
    fit, prepare_score, shape = cwt_inference_inputs(fold, spec)
    return fit, prepare_score(), shape


class ScalogramClassifier(NeuralClassifier):
    def _features(self, features):
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 4 or x.shape[1:] != tuple(self.params['image_shape']) or not np.isfinite(x).all():
            raise ValueError('CNN expected the exact CWT image shape and finite inputs')
        return np.ascontiguousarray(x)
