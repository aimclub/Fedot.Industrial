from dataclasses import replace

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot.recurrence import (
    RecurrenceImageLayout, RecurrenceTransform, _cosine_windows, build_pilot_pipeline, recurrence_manifest,
)


@pytest.mark.parametrize('channels', (1, 6))
def test_pack_preserves_metric_and_channel_order(channels):
    layout = RecurrenceImageLayout.for_panel(channels, 12)
    panel = np.stack([np.arange(12) ** (1 + c % 2) + c for c in range(channels)])[None, :, :]
    packed = RecurrenceTransform(True, channels, 12).transform(panel)
    planes = layout.unpack(packed)
    assert planes.shape == (1, 3 * channels, 5, 5)
    for c in range(channels):
        solo = RecurrenceImageLayout.for_panel(1, 12).unpack(
            RecurrenceTransform(True, 1, 12).transform(panel[:, c:c + 1]))
        np.testing.assert_array_equal(planes[:, c * 3:(c + 1) * 3], solo)
    with pytest.raises(ValueError, match='layout'):
        layout.unpack(packed[:, :, :-1])


def test_codec_preserves_independent_pixel_markers_and_sample_order():
    layout = RecurrenceImageLayout(channels=2, pixels=3)
    markers = np.arange(108, dtype=np.uint8).reshape(2, 6, 3, 3)
    packed = layout.pack(markers)
    for plane in range(6):
        np.testing.assert_array_equal(packed[:, plane * 3:(plane + 1) * 3], markers[:, plane])
    expected = markers.astype(np.float32) / 255
    np.testing.assert_array_equal(layout.unpack(packed), expected)
    np.testing.assert_array_equal(layout.unpack(packed[::-1]), expected[[1, 0]])
    np.testing.assert_array_equal(layout.unpack(packed[::-1].astype(float)), expected[[1, 0]])


def test_zero_window_distances_use_the_explicit_contract():
    signal = np.r_[np.zeros(8), 1.].reshape(1, 1, -1)
    layout = RecurrenceImageLayout.for_panel(1, 9)
    image = layout.unpack(RecurrenceTransform(True, 1, 9).transform(signal))
    expected = np.array([[0, 1], [1, 0]], dtype=np.float32)
    np.testing.assert_array_equal(image[0], np.stack([expected] * 3))
    zeros = np.zeros((2, 1, 12))
    assert not RecurrenceTransform(True, 1, 12).transform(zeros).any()
    assert np.isfinite(RecurrenceTransform().transform(zeros)).all()


def test_rqa_uses_all_ones_when_distinct_windows_have_zero_computed_distance():
    signal = np.r_[np.zeros(8), 1e-200].reshape(1, 1, -1)
    assert signal[0, 0, -1] != 0
    features = RecurrenceTransform().transform(signal)
    assert features[0, 0] == 1.0  # RR
    np.testing.assert_array_equal(features, RecurrenceTransform().transform(np.zeros_like(signal)))


def test_tiny_constant_windows_produce_a_zero_distance_image():
    signal = np.full((1, 1, 16), 1e-200)
    packed = RecurrenceTransform(True, 1, 16).transform(signal)
    np.testing.assert_array_equal(packed, np.zeros((1, 27, 9), dtype=np.uint8))


@pytest.mark.parametrize('scale', (1e-200, 1e200))
def test_cosine_preserves_angles_with_mixed_window_scales(scale):
    windows = np.array([[scale, 0.], [1., 1.], [-1., 0.], [0., 0.]])
    diagonal = 1 / np.sqrt(2)
    expected = [1 - diagonal, 2., 1., 1 + diagonal, 1., 1.]
    np.testing.assert_allclose(_cosine_windows(windows), expected, atol=1e-15, rtol=0)


def test_recurrence_matches_existing_numpy_implementation_on_nonzero_windows():
    from fedot.core.operations.operation_parameters import OperationParameters
    from fedot_ind.core.operation.transformation.representation.recurrence.recurrence_extractor import (
        RecurrenceExtractor,
    )

    panel = np.random.default_rng(32).normal(size=(2, 1, 20))
    with np.errstate(divide='ignore', invalid='ignore'):
        for image in (False, True):
            original = RecurrenceExtractor(OperationParameters(window_size=8, rec_metric='euclidean',
                                                               image_mode=image))
            emitted = RecurrenceTransform(image, 1, 20).transform(panel)
            expected = np.stack([original.generate_recurrence_features(row[0]) for row in panel])
            if image:
                expected = RecurrenceImageLayout.for_panel(1, 20).pack(expected)
            np.testing.assert_array_equal(emitted, expected)


@pytest.mark.parametrize(('operation', 'axis'), [('fourier_basis', 2), ('wavelet_basis', 6)])
def test_spectral_channels_anchor_a_tabular_route(operation, axis):
    from fedot import create_data
    from fedot.core.pipelines.pipeline_builder import PipelineBuilder
    from fedot.extensions import extension_scope
    from fedot_ind.integration.fedot.extensions import industrial_extension_scope

    panel = np.random.default_rng(13).normal(size=(8, 2, 32))
    data = create_data(panel, target=np.arange(len(panel)) % 2, task='classification', data_type='ts', use_cache=False)
    predict = replace(data, target=None, state='predict')
    with industrial_extension_scope(), extension_scope(recurrence_manifest()):
        spectral = PipelineBuilder().add_node(operation).build()
        table = PipelineBuilder().add_node(operation).add_node('quantile_extractor_torch').build()
        try:
            spectral.fit(data)
            coefficients = spectral.predict(predict).features
            assert tuple(coefficients.shape) == (8, axis, 32)
            table.fit(data)
            features = table.predict(predict).features
            assert features.ndim == 2 and len(features) == len(panel)
            assert np.isfinite(features.numpy()).all()
        finally:
            spectral.unfit()
            table.unfit()


class _ImageReader:
    def __init__(self, params):
        self.layout = RecurrenceImageLayout.for_panel(params['channels'], params['length'])

    def fit(self, features, target):
        self.layout.unpack(features)
        return self

    def predict(self, features):
        return self.layout.unpack(features)[:, 1, 0, -1]


@pytest.mark.parametrize('consumer', ('quantile_extractor_torch', 'logreg', 'cnn2d_regressor'))
def test_pilot_rejects_wrong_recurrence_consumer_before_graph_adaptation(consumer, monkeypatch):
    from fedot.core.pipelines.pipeline_builder import PipelineBuilder
    from fedot.extensions import ExtensionContractError

    builder = PipelineBuilder().add_node('recurrence_image', params={'channels': 1, 'length': 16})
    builder.add_node(consumer)
    if consumer == 'quantile_extractor_torch':
        builder.add_node('logreg')

    def forbidden():
        pytest.fail('An illegal edge must not reach FEDOT graph adaptation')

    monkeypatch.setattr(builder, 'build', forbidden)
    with pytest.raises(ExtensionContractError, match=consumer) as exc:
        build_pilot_pipeline(builder)
    assert exc.value.code == 'invalid_consumer'


@pytest.mark.parametrize(('producer', 'consumer', 'valid'), (
    ('recurrence_image/1', 'logreg', False),
    ('recurrence_image/1', None, False),
    ('recurrence_rqa', 'cnn2d_classifier/2', False),
    ('recurrence_image/1', 'cnn2d_classifier/2', True),
))
def test_pilot_validates_operation_types_with_fedot_suffixes(producer, consumer, valid, monkeypatch):
    from fedot.core.pipelines.pipeline_builder import PipelineBuilder
    from fedot.extensions import ExtensionContractError

    params = dict(channels=1, length=16)
    builder = PipelineBuilder().add_node(producer, params=params)
    if consumer:
        builder.add_node(consumer, params=params)

    def build():
        assert valid, 'An illegal edge must not reach FEDOT graph adaptation'
        return builder

    monkeypatch.setattr(builder, 'build', build)
    if valid:
        assert build_pilot_pipeline(builder) is builder
    else:
        with pytest.raises(ExtensionContractError) as exc:
            build_pilot_pipeline(builder)
        assert exc.value.code == 'invalid_consumer'


def test_pilot_rejects_an_image_decoder_with_additional_parents():
    from fedot.core.pipelines.pipeline_builder import PipelineBuilder
    from fedot.extensions import ExtensionContractError

    params = dict(channels=1, length=16)
    builder = PipelineBuilder().add_node('recurrence_image', params=params)
    builder.add_node('recurrence_rqa', branch_idx=1).join_branches('cnn2d_classifier', params=params)
    with pytest.raises(ExtensionContractError, match='exactly one recurrence_image parent'):
        build_pilot_pipeline(builder)


def test_pilot_rejects_incompatible_recurrence_layouts():
    from fedot.core.pipelines.pipeline_builder import PipelineBuilder
    from fedot.extensions import ExtensionContractError

    builder = PipelineBuilder().add_node('recurrence_image', params={'channels': 1, 'length': 16})
    builder.add_node('cnn2d_classifier', params={'channels': 1, 'length': 17})
    with pytest.raises(ExtensionContractError, match='layouts must match') as exc:
        build_pilot_pipeline(builder)
    assert exc.value.code == 'invalid_layout'


@pytest.mark.parametrize('operation', ('recurrence_rqa', 'recurrence_image'))
def test_recurrence_runs_through_fedot_fit_and_predict(operation):
    from fedot import create_data
    from fedot.core.pipelines.pipeline_builder import PipelineBuilder
    from fedot.core.repository.dataset_types import DataTypesEnum as D
    from fedot.core.repository.tasks import TaskTypesEnum as T
    from fedot.extensions import ExternalModelSpec, ModelCapabilities, ModelHyperparamsSchema, extension_scope

    rng = np.random.default_rng(17)
    panel = rng.normal(size=(10, 1, 16))
    y = np.arange(len(panel)) % 2
    data = create_data(panel, target=y, task='classification', data_type=D.ts, use_cache=False)
    output_spec = ExternalModelSpec('cnn2d_classifier', _ImageReader,
                                    ModelCapabilities((T.classification,), (D.image,)),
                                    ModelHyperparamsSchema(required=('channels', 'length')))
    image = operation == 'recurrence_image'
    params = dict(channels=1, length=16) if image else None
    ending = 'cnn2d_classifier' if image else 'logreg'
    with extension_scope(recurrence_manifest((output_spec,))):
        builder = PipelineBuilder().add_node(operation, params=params).add_node(ending, params=params)
        pipeline = build_pilot_pipeline(builder)
        try:
            pipeline.fit(data)
            # The image reader exposes a pixel, not a class label for decoding.
            prediction_input = replace(data, target=None, state='predict')
            result = (pipeline.predict(prediction_input, output_mode='raw')
                      if image else pipeline.predict(prediction_input))
            assert len(result.predict) == len(panel)
            if image:
                expected = _ImageReader(params).fit(RecurrenceTransform(True, 1, 16).transform(panel), y)
                np.testing.assert_allclose(
                    result.predict.reshape(-1), expected.predict(RecurrenceTransform(True, 1, 16).transform(panel)))
        finally:
            pipeline.unfit()
