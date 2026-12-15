from dataclasses import replace

import numpy as np
import pytest
import pywt
from industrial_forecasting.neural.wavelet_attention import WaveletAttentionSpec, cwt_view

from benchmark.industrial.experiments.supervised_pilot import training
from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.runtime import ValidationFold
from benchmark.industrial.experiments.supervised_pilot.scalogram import ScalogramNormalization, ScalogramSpec, scalograms
from benchmark.industrial.experiments.supervised_pilot.scalogram_comparison import WAVELETS, _evaluate


def _panel(length=96):
    features = np.random.default_rng(42).standard_normal((12, 2, length))
    return Panel('Synthetic', np.arange(len(features)), features, np.array(['a', 'b'] * 6))


def test_batch_matches_direct_pywavelets_with_known_frequencies_and_order():
    time = np.arange(256)
    series = np.sin(2 * np.pi * .125 * time).astype(np.float32)
    panel = Panel('sines', np.array([3, 1]), np.stack(((series, series / 2), (series / 3, series / 4))),
                  np.array(['a', 'b']))
    spec = ScalogramSpec((.0625, .125, .25), ('morl', 'cmor1.5-1.0', 'mexh'), batch_objects=1)
    actual = scalograms(panel, spec)
    assert actual.rows == (3, 1)
    assert actual.planes == tuple((wavelet, channel) for wavelet in spec.wavelets for channel in range(2))
    assert actual.values.shape == (2, 6, 3, 256)
    for channel, wavelet in ((0, 'morl'), (2, 'cmor1.5-1.0')):
        coefficients, frequencies = pywt.cwt(series, pywt.frequency2scale(wavelet, spec.frequencies), wavelet)
        np.testing.assert_allclose(frequencies, spec.frequencies)
        np.testing.assert_allclose(actual.values[0, channel], np.log1p(np.abs(coefficients)**2), rtol=2e-6, atol=1e-6)
        assert actual.values[0, channel, :, 32:-32].mean(axis=-1).argmax() == 1
    np.testing.assert_array_equal(actual.values, scalograms(panel, replace(spec, batch_objects=32)).values)


def test_fractional_object_keys_are_rejected_before_cwt(monkeypatch):
    panel = replace(_panel().take((1, 0)), rows=np.array([1.1, 1.9]))
    monkeypatch.setattr(pywt, 'cwt', lambda *args, **kwargs: pytest.fail('CWT ran on invalid keys'))
    with pytest.raises(ValueError, match='integer object keys'):
        scalograms(panel, ScalogramSpec((.125, .25)))


def test_default_comparison_families_match_the_previous_cwt_view():
    panel = _panel(length=32)
    objects, channels, length = panel.features.shape
    windows = panel.features.reshape(-1, length).astype(np.float32)
    spec = ScalogramSpec((.075, .15, .25), WAVELETS, batch_objects=5)
    actual = scalograms(panel, spec)
    assert actual.rows == tuple(panel.rows)
    assert actual.planes == tuple((wavelet, channel) for wavelet in WAVELETS for channel in range(channels))
    for index, wavelet in enumerate(WAVELETS):
        scales = tuple(pywt.frequency2scale(wavelet, spec.frequencies[::-1]))
        _, returned = pywt.cwt(windows[0], scales, wavelet)
        np.testing.assert_allclose(actual.frequencies, returned[::-1], atol=1e-10, rtol=1e-8)
        _, maps = cwt_view(windows, WaveletAttentionSpec(window=length, scales=scales, wavelet=wavelet, branch='cnn'))
        legacy = np.log1p(np.square(maps.numpy()).sum(axis=1)[:, ::-1])
        expected = legacy.reshape(objects, channels, len(spec.frequencies), length)
        np.testing.assert_allclose(actual.values[:, index * channels:(index + 1) * channels], expected,
                                   rtol=2e-6, atol=1e-6)


def test_high_center_frequency_is_not_mislabeled_on_a_shared_grid():
    panel = _panel()
    wavelet = 'cmor1.5-10.0'
    spec = ScalogramSpec((.125, .25), ('morl', wavelet))
    scales = pywt.frequency2scale(wavelet, spec.frequencies[::-1])
    coefficients, frequencies = pywt.cwt(panel.features[0, 0].astype(np.float32), scales, wavelet)
    if not np.allclose(frequencies[::-1], spec.frequencies, atol=1e-10, rtol=1e-8):
        with pytest.raises(ValueError, match=r'cmor1\.5-10\.0.*frequency grid'):
            scalograms(panel, spec)
    else:
        actual = scalograms(panel, spec)
        expected = np.log1p(np.abs(coefficients.astype(np.complex128))**2)[::-1]
        np.testing.assert_allclose(actual.values[0, 2], expected, rtol=2e-6, atol=1e-6)


def test_frequency_mismatch_reported_by_cwt_is_checked_on_every_batch(monkeypatch):
    original = pywt.cwt
    calls = 0

    def cwt(*args, **kwargs):
        nonlocal calls
        calls += 1
        coefficients, frequencies = original(*args, **kwargs)
        return coefficients, frequencies[::-1] if calls == 2 else frequencies

    monkeypatch.setattr(pywt, 'cwt', cwt)
    with pytest.raises(ValueError, match='morl.*frequency grid'):
        scalograms(_panel(), ScalogramSpec((.125, .25), batch_objects=1))
    assert calls == 2


@pytest.mark.parametrize('wavelet', ['morl', 'cmor1.5-1.0'])
def test_large_finite_signal_does_not_overflow_before_log_power(wavelet):
    series = (1e20 * np.sin(2 * np.pi * .125 * np.arange(96))).astype(np.float32)
    panel = Panel('sine', np.array([4]), series[None, None, :], np.array(['a']))
    spec = ScalogramSpec((.125, .25), (wavelet,))
    coefficients, _ = pywt.cwt(series, pywt.frequency2scale(wavelet, spec.frequencies), wavelet)
    power = np.abs(coefficients.astype(np.complex128))**2
    assert power.max() > np.finfo(np.float32).max
    with np.errstate(over='raise', invalid='raise'):
        actual = scalograms(panel, spec)
    assert actual.values.dtype == np.float32
    np.testing.assert_allclose(actual.values[0, 0], np.log1p(power), rtol=2e-6, atol=1e-6)


def test_normalization_uses_only_declared_fit_keys_and_rejects_mismatched_frequencies():
    panel = _panel(length=3)
    spec = ScalogramSpec((.075, .15, .25))
    x = scalograms(panel, spec)
    norm = ScalogramNormalization.fit(x, (0, 1))
    changed = replace(panel, features=panel.features.copy())
    changed.features[2:] *= 100
    y = scalograms(changed, spec)
    again = ScalogramNormalization.fit(y, (0, 1))
    np.testing.assert_array_equal(norm.mean, again.mean)
    np.testing.assert_array_equal(norm.scale, again.scale)
    assert norm.transform(x).shape == (12, 2, 3, 3)
    with pytest.raises(ValueError, match='frequency grid'):
        norm.transform(scalograms(panel, ScalogramSpec((.06, .12, .24))))
    with pytest.raises(ValueError, match='at least two'):
        scalograms(_panel(length=1), spec)


def test_scalograms_can_train_and_score_the_existing_cnn(monkeypatch):
    policy = replace(training.training_policy(), min_epochs=1, max_epochs=1, width=4, depth=1)
    monkeypatch.setattr(training, 'training_policy', lambda: policy)
    panel = _panel()
    fold = ValidationFold(panel.take(tuple(range(8))), panel.take((8, 9, 10, 11)), (6, 7))
    spec = ScalogramSpec(tuple(np.geomspace(.04, .25, 8).tolist()), ('morl', 'mexh'))
    previous = training.torch.get_num_threads()
    training.torch.set_num_threads(1)
    try:
        report = _evaluate(fold, ('a', 'b'), spec, 'cpu', 42, .001, 4)
    finally:
        training.torch.set_num_threads(previous)
        training._TRAINED.clear()
    assert report['image_shape'] == (4, 8, 96)
    assert report['keys'] == [8, 9, 10, 11]
    assert report['training']['optimizer_steps'] > 0
    np.testing.assert_allclose(np.asarray(report['probabilities']).sum(axis=1), 1)
