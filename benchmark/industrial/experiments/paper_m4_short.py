"""Fixed M4 procedure only for IDs assigned to the short route before training."""

import numpy as np

from benchmark.industrial.protocols.assets import LocalAsset
from benchmark.industrial.protocols.paper_m4_access import verified_panel_prefixes
from benchmark.industrial.protocols.paper_m4_short import SHORT, route
from benchmark.industrial.protocols.schema import ProtocolError

from .paper_forecast_recipe_run import load_train_vector


def _forecast(prefix, plan):
    from industrial_forecasting.baselines import forecast_baseline
    from industrial_forecasting.neural.lagged import LaggedRidgeForecaster

    seasonal, _ = forecast_baseline('seasonal_naive', prefix, plan.horizon, seasonal_period=plan.season)
    mean, scale = prefix.mean(), prefix.std() or 1.
    model = LaggedRidgeForecaster(forecast_horizon=plan.horizon, window_size=plan.window,
                                  stride=1, alpha=1., device='cpu', dtype='float64')
    ridge = model.fit((prefix - mean) / scale).predict() * scale + mean
    result = .5 * seasonal + .5 * ridge
    if result.shape != (plan.horizon,) or not np.isfinite(result).all():
        raise ProtocolError('Expected a finite short-history forecast at the official M4 horizon')
    return result


def short_forecast(root, seal, seal_sha256, series_id, *, role):
    """Never use the short procedure after a failure of a full-length search."""
    prefixes = verified_panel_prefixes(seal, seal_sha256)
    if role not in ('assessment', 'final') or series_id not in prefixes:
        raise ProtocolError('Expected a panel series and an explicit assessment or final role')
    row = prefixes[series_id]
    plan = route(series_id, row['length'])
    if plan.method != SHORT:
        raise ProtocolError('Cannot substitute a short-history model for an eligible series')
    asset = LocalAsset(f'{series_id}/forecast-train.npy', row['sha256'])
    series = load_train_vector(root, asset, plan.length)
    end = plan.assessment_origin if role == 'assessment' else plan.length
    return _forecast(series[:end].copy(), plan)
