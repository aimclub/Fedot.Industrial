"""M4 panel metrics and a separate, full-archive-only official OWA gate."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean
from sys import float_info

import numpy as np

from ..evaluation.forecasting_protocols import M4_GROUPS, vector
from .json_io import read_protocol_json
from .paper import identity
from .paper_m4 import NAIVE2_ARCHIVE_BLOB, PANEL_SHA256, REVISION, frozen_panel, official_series_ids, series_group
from .schema import ProtocolError, array, fields, integer, string


VERSION = 'industrial_paper_m4_scores@1'
NAIVE2_METHOD = 'organizer_naive2'


@dataclass(frozen=True)
class SeriesErrors:
    series_id: str
    smape: tuple[float | None, ...]
    mase: tuple[float | None, ...]
    mase_reason: str | None = None


def score_series(series_id, history, truth, prediction, *, steps):
    """Score only supplied vectors, in canonical 1-based forecast order."""
    horizon, lag = M4_GROUPS[series_group(series_id)]
    steps = tuple(integer(step, 'forecast step') for step in array(steps, 'forecast steps'))
    if steps != tuple(range(1, horizon + 1)):
        raise ProtocolError(f'{series_id}: forecast steps must follow the official horizon order')
    history, truth, prediction = (vector(value, label) for value, label in
                                  ((history, 'history'), (truth, 'truth'), (prediction, 'prediction')))
    if len(truth) != horizon or len(prediction) != horizon:
        raise ProtocolError(f'{series_id}: prediction and truth must match the official horizon')

    scale = np.maximum(np.abs(truth), np.abs(prediction))
    a = np.divide(truth, scale, out=np.zeros_like(truth), where=scale != 0)
    b = np.divide(prediction, scale, out=np.zeros_like(prediction), where=scale != 0)
    smape = tuple(None if bound == 0 else float(200 * (abs(x - y) / (abs(x) + abs(y))))
                  for bound, x, y in zip(scale, a, b, strict=True))
    if len(history) <= lag:
        return SeriesErrors(series_id, smape, (None,) * horizon, 'short_history')
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        training_scale = np.abs(history[lag:] - history[:-lag]).mean()
        if training_scale == 0:
            return SeriesErrors(series_id, smape, (None,) * horizon, 'zero_scale')
        mase = np.abs(truth - prediction) / training_scale
    if not np.isfinite(training_scale) or not np.isfinite(mase).all():
        raise ProtocolError(f'{series_id}: MASE scale or error is not representable')
    return SeriesErrors(series_id, smape, tuple(float(value) for value in mase))


def _check_error(value, metric):
    if type(value) not in (int, float) or not 0 <= value <= (200 if metric == 'smape' else float_info.max):
        raise ProtocolError(f'{metric} must be a defined, finite M4 error')
    return value


def _average(values):
    defined = [value for value in values if value is not None]
    return dict(mean=mean(defined) if defined else None, covered=len(defined))


def _panel_group(group, expected, rows):
    horizon, lag = M4_GROUPS[group]
    selected = [rows[series_id] for series_id in expected if series_id in rows]
    by_step = []
    summary = {}
    for metric in ('smape', 'mase'):
        values = [getattr(row, metric) for row in selected]
        for series in values:
            if len(series) != horizon:
                raise ProtocolError(f'{group}: series error vectors must match the official horizon')
            for value in series:
                if value is not None:
                    _check_error(value, metric)
        summary[metric] = _average(mean(series) if all(value is not None for value in series) else None
                                   for series in values)
    for index in range(horizon):
        by_step.append(dict(step=index + 1, **{
            metric: _average(getattr(row, metric)[index] for row in selected) for metric in ('smape', 'mase')
        }))
    return dict(horizon=horizon, lag=lag, expected=len(expected), submitted=len(selected), metrics=summary,
                missing_series=[series_id for series_id in expected if series_id not in rows],
                mase_unavailable=dict(Counter(row.mase_reason for row in selected if row.mase_reason)),
                by_step=by_step)


def panel_report(errors):
    """Return descriptive panel metrics and missing coverage, never OWA."""
    panel = frozen_panel()
    expected = {series_id for group in panel.values() for series_id in group}
    rows = {}
    for row in errors:
        if not isinstance(row, SeriesErrors) or row.series_id not in expected or row.series_id in rows:
            raise ProtocolError('Panel scores require unique IDs from the frozen 600-series panel')
        rows[row.series_id] = row
    return dict(scope='exploratory_panel', panel_sha256=PANEL_SHA256, expected=len(expected), submitted=len(rows),
                groups={group: _panel_group(group, ids, rows) for group, ids in panel.items()})


def _checked_export(payload, pin, *, naive2, archive):
    export = fields(payload, ('version', 'revision', 'score_role', 'score_source_sha256', 'method', 'rows'),
                    'M4 score export', ('naive2_archive_blob',))
    if identity(export) != pin:
        raise ProtocolError('M4 score export differs from its trusted digest')
    if (export['version'], export['revision'], export['score_role']) != (VERSION, REVISION, 'official_test'):
        raise ProtocolError('Official OWA requires the pinned M4 release and official score role')
    source = string(export['score_source_sha256'], 'score source digest')
    if re.fullmatch(r'[0-9a-f]{64}', source) is None:
        raise ProtocolError('Official OWA requires a SHA-256 score source')
    method = string(export['method'], 'M4 method')
    if naive2:
        if method != NAIVE2_METHOD or export.get('naive2_archive_blob') != NAIVE2_ARCHIVE_BLOB:
            raise ProtocolError('Official OWA requires the pinned organizers Naive2 archive')
    elif method == NAIVE2_METHOD or 'naive2_archive_blob' in export:
        raise ProtocolError('The comparison method must not claim organizers Naive2 provenance')
    rows = array(export['rows'], 'M4 per-series scores')
    if len(rows) != len(archive):
        raise ProtocolError('Official OWA requires every series from the full M4 archive')
    seen, smape, mase = set(), [], []
    for value in rows:
        row = fields(value, ('series_id', 'horizon', 'smape', 'mase'), 'M4 series score')
        series_id = string(row['series_id'], 'series_id')
        if series_id in seen or series_id not in archive:
            raise ProtocolError(f'{series_id}: duplicate or non-official M4 series')
        horizon, _ = M4_GROUPS[series_group(series_id)]
        if integer(row['horizon'], 'horizon') != horizon:
            raise ProtocolError(f'{series_id}: wrong official M4 horizon')
        seen.add(series_id)
        smape.append(_check_error(row['smape'], 'smape'))
        mase.append(_check_error(row['mase'], 'mase'))
    return source, dict(smape=mean(smape), mase=mean(mase))


def official_owa(model, model_sha256, naive2, naive2_sha256):
    """Combine two independently pinned, verified official per-series score exports."""
    archive = set(official_series_ids())
    source, model_errors = _checked_export(model, model_sha256, naive2=False, archive=archive)
    baseline_source, baseline_errors = _checked_export(naive2, naive2_sha256, naive2=True, archive=archive)
    if baseline_source != source:
        raise ProtocolError('M4 exports must use the same verified score source')
    if min(baseline_errors.values()) == 0:
        raise ProtocolError('Official OWA is undefined when an aggregate Naive2 error is zero')
    owa = sum(0.5 * (model_errors[key] / baseline_errors[key]) for key in ('smape', 'mase'))
    if not isfinite(owa):
        raise ProtocolError('Official OWA is not representable')
    return dict(scope='full_official_archive', revision=REVISION, series_count=len(archive), method=model['method'],
                score_source_sha256=source, model_sha256=model_sha256, naive2_sha256=naive2_sha256,
                model=model_errors, naive2=baseline_errors, owa=owa)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'naive2'):
        parser.add_argument(f'--{name}', required=True, type=Path)
        parser.add_argument(f'--{name}-sha256', required=True)
    args = parser.parse_args(argv)
    try:
        result = official_owa(read_protocol_json(args.model), args.model_sha256,
                              read_protocol_json(args.naive2), args.naive2_sha256)
    except (OSError, ValueError, RecursionError) as error:
        parser.exit(2, f'{error}\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
