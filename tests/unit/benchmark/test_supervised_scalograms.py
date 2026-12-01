from dataclasses import replace

import numpy as np
import pytest
import pywt

from benchmark.industrial.experiments.supervised_pilot import training
from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.runtime import ValidationFold
from benchmark.industrial.experiments.supervised_pilot.scalogram import ScalogramNormalization, ScalogramSpec, scalograms
from benchmark.industrial.experiments.supervised_pilot.scalogram_comparison import _evaluate


def _panel(length=96):
    features = np.random.default_rng(42).standard_normal((12, 2, length))
    return Panel('Synthetic', np.arange(len(features)), features, np.array(['a', 'b'] * 6))


def test_batch_matches_direct_pywavelets_with_known_frequencies_and_order():
    time = np.arange(256)
    series = np.sin(2 * np.pi * .125 * time).astype(np.float32)
    panel = Panel('sines', np.array([3, 1]), np.stack(((series, series / 2), (series / 3, series / 4))),
                  np.array(['a', 'b']))
    spec = ScalogramSpec((.0625, .125, .25), ('morl', 'cmor1.5-1.0'), batch_objects=1)
    actual = scalograms(panel, spec)
    assert actual.rows == (3, 1)
    assert actual.planes == (('morl', 0), ('morl', 1), ('cmor1.5-1.0', 0), ('cmor1.5-1.0', 1))
    assert actual.values.shape == (2, 4, 3, 256)
    for channel, wavelet in ((0, 'morl'), (2, 'cmor1.5-1.0')):
        coefficients, frequencies = pywt.cwt(series, pywt.frequency2scale(wavelet, spec.frequencies), wavelet)
        np.testing.assert_allclose(frequencies, spec.frequencies)
        np.testing.assert_allclose(actual.values[0, channel], np.log1p(np.abs(coefficients)**2), rtol=2e-6, atol=1e-6)
        assert actual.values[0, channel, :, 32:-32].mean(axis=-1).argmax() == 1
    np.testing.assert_array_equal(actual.values, scalograms(panel, replace(spec, batch_objects=32)).values)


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
