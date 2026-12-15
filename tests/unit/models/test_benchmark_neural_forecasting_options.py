from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from benchmark.industrial import forecasting
from benchmark.industrial.core import ForecastingSeriesRecord, ModelSpec, RunSpec
from fedot_ind.core.models.ts_forecasting.neural_models.neural_forecast_head import NeuralForecastHeadSpec


SERIES = ForecastingSeriesRecord(
    benchmark='in_memory', dataset_name='toy', subset='small', series_id='one', frequency='daily',
    forecast_horizon=1, seasonal_period=1, train_values=(1., 2., 3.), test_values=(4.,),
)


@pytest.fixture
def heads(monkeypatch):
    """Capture real runtime normalization without constructing or fitting a network."""
    specs = []

    def capture(model_name, *, time_series, forecast_horizon, params):
        specs.append(NeuralForecastHeadSpec(model_name, forecast_horizon, params))
        return SimpleNamespace(forecast=(time_series[-1],), diagnostics={})

    monkeypatch.setattr(forecasting, 'run_neural_forecast_head_on_series', capture)
    return specs


@pytest.mark.parametrize(('name', 'architecture'), [
    ('patch_tst_model', {'patch_len': 12, 'use_amp': False}),
    ('tst_model', {'model_dim': 32}),
    ('tcn_model', {'num_filters': 5, 'weight_norm': False}),
    ('deepar_model', {'cell_type': 'GRU'}),
    ('nbeats_model', {'n_stacks': 2}),
])
def test_neural_adapter_forwards_explicit_options_only(heads, name, architecture):
    expected = dict(architecture, device='cpu', epochs=7, batch_size=4, learning_rate=0.02)
    if name in {'patch_tst_model', 'tcn_model', 'deepar_model'}:
        expected.update(scheduler_patience=3, scheduler_factor=0.25, scheduler_min_lr=1e-6,
                        early_stopping_patience=6, early_stopping_min_delta=0.0)
    spec = ModelSpec(name, 'baseline', params=dict(expected, progress_policy={}, legacy_unknown=True))

    forecasting.build_model_adapter(spec).forecast(SERIES)

    assert heads[0].model_name == name
    assert heads[0].params == expected


def test_neural_adapter_preserves_runtime_defaults_and_reserves_benchmark_fields(heads):
    spec = ModelSpec('patch_tst_model', 'baseline', tags=('custom',), optional=True, params={
        'name': 'ignored', 'tags': (), 'optional': False, 'neural_model_name': 'tcn_model',
        'stage_tuning_runtime': {}, 'device': None, 'scheduler_patience': None,
    })
    model = forecasting.build_model_adapter(spec)
    model.forecast(SERIES)

    assert (model.name, model.tags, model.optional) == ('baseline', ('custom',), True)
    assert heads == [NeuralForecastHeadSpec('patch_tst_model', SERIES.forecast_horizon)]


@pytest.mark.parametrize(('name', 'options', 'best'), [
    ('patch_tst_model', {'patch_len': 8, 'output_attention': False}, {'scheduler_patience': 5, 'patch_len': 4}),
    ('tcn_model', {'split_data': True, 'num_filters': 4}, {'num_filters': 8}),
    ('tcn_model', {'split_data': False}, {'num_filters': 8}),
    ('tcn_model', {}, {'num_filters': 8}),
])
def test_neural_post_fit_rebuild_keeps_base_options_and_applies_overrides(heads, monkeypatch, name, options, best):
    base = dict(options, device='cpu', scheduler_patience=3, early_stopping_min_delta=0.002)
    spec = ModelSpec(name, 'baseline', params=dict(
        base, progress_policy={}, stage_tuning_runtime={'metric_name': 'mae'}, legacy_unknown=True,
    ))
    report = Mock(metadata={})
    report.to_dict.return_value = {'sequential_result': {'best_parameters': best}}
    tune = Mock(return_value=report)
    monkeypatch.setattr(forecasting, 'run_forecasting_stage_tuning_on_series', tune)
    recorder = Mock()
    recorder.validate_forecast_length.return_value = (np.array([4.]), np.array([3.]))
    recorder.record_metric_bundle.return_value = ({}, {})
    coordinator = forecasting.ForecastingPostFitTuningCoordinator(
        SimpleNamespace(run_spec=RunSpec()), forecasting.ForecastingVerbosityPolicy(), recorder,
    )
    model = forecasting.build_model_adapter(spec)
    _, metadata = model.forecast(SERIES)
    result = coordinator.run(
        model_spec=spec, model=model, series_record=SERIES, baseline_metadata=metadata,
        baseline_metrics_summary={}, regime_diagnostics=Mock(), routing_recommendation=Mock(),
    )

    assert 'stage_tuning_comparison' in result, result
    assert heads == [NeuralForecastHeadSpec(name, SERIES.forecast_horizon, params) for params in (base, base | best)]
    # One inline and one post-fit tuning call; the rebuilt adapter must not start another.
    assert [call.kwargs['base_params'] for call in tune.call_args_list] == [base, base]
    assert all(spec.params[key] == value for key, value in base.items())
