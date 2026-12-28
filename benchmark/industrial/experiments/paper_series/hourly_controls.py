"""Local comparators. Only the clipped prefix crosses the statsforecast environment boundary."""

import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np


def controls(prefix, control_python):
    from industrial_forecasting.neural.lagged import LaggedRidgeForecaster

    from ...evaluation.forecasting_protocols import m4_naive2
    from ...protocols.paper_m4_controls import control_recipes
    from ...protocols.paper_m4_hourly import HORIZON, SEASON

    config = control_recipes()
    started = monotonic()
    proc = subprocess.run(
        [str(control_python), '-I', '-B', str(Path(__file__).resolve())],
        input=json.dumps(dict(prefix=prefix.tolist(), horizon=HORIZON, period=SEASON), allow_nan=False),
        capture_output=True, text=True, timeout=720)
    if proc.returncode:
        raise RuntimeError(f'AutoARIMA control failed: {proc.stderr[-1200:]}')
    auto = json.loads(proc.stdout)
    elapsed = monotonic() - started
    ridge = LaggedRidgeForecaster(forecast_horizon=HORIZON, **config['hankel_ridge']['params'])
    ridge.fit(prefix.copy())
    forecasts = dict(autoarima=auto, naive2_local=m4_naive2(prefix, HORIZON, SEASON),
                     seasonal=np.resize(prefix[-SEASON:], HORIZON),
                     hankel_ridge=ridge.predict().reshape(-1))
    result = np.asarray(list(forecasts.values()), dtype=float)
    if result.shape != (4, HORIZON) or not np.isfinite(result).all():
        raise ValueError('Invalid local control forecasts')
    return dict(predictions=dict(zip(forecasts, result.tolist())), auto_seconds=elapsed,
                wall=monotonic() - started, ridge_window=ridge.resolved_window_size_)


if __name__ == '__main__':
    from importlib.metadata import version
    from statsforecast.models import AutoARIMA

    payload = json.load(sys.stdin)
    if version('statsforecast') != '1.7.8' or (payload['period'], payload['horizon']) != (24, 48):
        raise ValueError('Wrong AutoARIMA runtime or task')
    model = AutoARIMA(season_length=24, seasonal=True, ic='aicc', stepwise=True, approximation=False)
    mean = model.forecast(y=np.array(payload['prefix'], dtype=float), h=48)['mean']
    json.dump(mean.tolist(), sys.stdout, allow_nan=False)
