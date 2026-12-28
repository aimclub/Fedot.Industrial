"""Verify M4 TRAIN access, forecast shape and paired scope without opening datasets."""

import argparse
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import json
from pathlib import Path
import re
from sys import float_info

from .json_io import read_protocol_json
from .paper import identity
from .paper_m4 import GROUPS, M4_GROUPS, PANEL_SHA256, REVISION, frozen_panel, series_group
from .paper_m4_controls import GLOBAL, GRAPH, LOCAL, control_recipes, exposure
from .paper_m4_score import SeriesErrors, panel_report
from .schema import ProtocolError, array, fields, integer, mapping, string


TRAIN_VERSION = 'industrial_paper_m4_train@1'
ACCESS_VERSION = 'industrial_paper_m4_access@1'
PREDICTION_VERSION = 'industrial_paper_m4_prediction@1'


@dataclass(frozen=True)
class CheckedAccess:
    method: str
    mode: str
    series_id: str
    group: str
    horizon: int
    origin: int
    seal_sha256: str
    access_sha256: str
    recipe_sha256: str
    exposure: str


@dataclass(frozen=True)
class ScopedErrors:
    access: CheckedAccess
    errors: SeriesErrors
    score_source_sha256: str


def _digest(value, description):
    if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None:
        raise ProtocolError(f'{description} must be a SHA-256 digest')


def _check_pin(value, pin, description):
    if identity(value) != pin:
        raise ProtocolError(f'{description} differs from its trusted digest')


@lru_cache(maxsize=1)
def _panel():
    return {group: tuple(ids) for group, ids in frozen_panel().items()}


def _prefixes(seal, seal_sha256, panel):
    root = fields(seal, ('version', 'revision', 'panel_sha256', 'role', 'prefixes'), 'M4 TRAIN seal')
    _check_pin(root, seal_sha256, 'M4 TRAIN seal')
    if (root['version'], root['revision'], root['panel_sha256'], root['role']) != (
            TRAIN_VERSION, REVISION, PANEL_SHA256, 'train'):
        raise ProtocolError('Expected an official M4 TRAIN seal for the frozen panel')
    prefixes = mapping(root['prefixes'], 'sealed prefixes')
    for series_id, record in prefixes.items():
        group = series_group(series_id)
        row = fields(record, ('length', 'sha256', 'train_git_blob'), f'{series_id} TRAIN prefix')
        if series_id not in panel[group] or row['train_git_blob'] != GROUPS[group].train_git_blob:
            raise ProtocolError(f'{series_id}: TRAIN prefix must come from the pinned M4 source and panel')
        integer(row['length'], 'sealed prefix length')
        _digest(row['sha256'], 'sealed prefix digest')
    return prefixes


def verified_panel_prefixes(seal, seal_sha256):
    """Require the complete sealed panel, unlike a single local model's access."""
    panel = _panel()
    prefixes = _prefixes(seal, seal_sha256, panel)
    if prefixes.keys() != {name for ids in panel.values() for name in ids}:
        raise ProtocolError('Routing requires every series of the frozen M4 panel')
    return prefixes


def _model_mode(method, row):
    recipe = control_recipes().get(method)
    if method == GRAPH:
        _digest(row['recipe_sha256'], 'frozen Industrial DAG recipe')
        mode, checkpoint = LOCAL, None
    elif recipe is not None:
        if row['recipe_sha256'] != identity(recipe):
            raise ProtocolError(f'{method}: control recipe differs from its pin')
        mode, checkpoint = recipe['mode'], recipe.get('checkpoint', {}).get('sha256')
    else:
        raise ProtocolError(f'{method!r} is not a frozen M4 model')
    if row['mode'] != mode or row['checkpoint_sha256'] != checkpoint:
        raise ProtocolError(f'{method}: mode or checkpoint differs from the frozen recipe')
    return mode


def _check_sources(refs, expected, prefixes, stage):
    refs = mapping(refs, f'{stage} sources')
    if refs.keys() != expected or expected - prefixes.keys():
        raise ProtocolError(f'{stage} requires exactly the sealed TRAIN prefixes for its mode')
    for series_id, record in refs.items():
        row = fields(record, ('length', 'sha256'), f'{series_id} source')
        integer(row['length'], 'access prefix length')
        if any(row[key] != prefixes[series_id][key] for key in ('length', 'sha256')):
            raise ProtocolError(f'{series_id}: {stage} source differs from the admitted TRAIN prefix')


def check_access(seal, seal_sha256, access, access_sha256):
    panel = _panel()
    prefixes = _prefixes(seal, seal_sha256, panel)
    row = fields(access, ('version', 'seal_sha256', 'method', 'mode', 'recipe_sha256', 'checkpoint_sha256',
                          'series_id', 'origin', 'horizon', 'fit_prefixes', 'context_prefixes'), 'M4 access')
    _check_pin(row, access_sha256, 'M4 access')
    if row['version'] != ACCESS_VERSION or row['seal_sha256'] != seal_sha256:
        raise ProtocolError('M4 access does not belong to the independently pinned TRAIN seal')
    method = string(row['method'], 'model')
    mode = _model_mode(method, row)
    target = string(row['series_id'], 'target series')
    group = series_group(target)
    horizon, _ = M4_GROUPS[group]
    if (target not in prefixes or integer(row['origin'], 'forecast origin') != prefixes[target]['length']
            or integer(row['horizon'], 'forecast horizon') != horizon):
        raise ProtocolError(f'{target}: expected the admitted TRAIN origin and official M4 horizon')
    fit_ids = set(panel[group]) if mode == GLOBAL else ({target} if mode == LOCAL else set())
    _check_sources(row['fit_prefixes'], fit_ids, prefixes, 'fit')
    _check_sources(row['context_prefixes'], {target}, prefixes, 'forecast context')
    return CheckedAccess(method, mode, target, group, horizon, row['origin'], seal_sha256,
                         access_sha256, row['recipe_sha256'], exposure(method, group))


def check_prediction(access: CheckedAccess, prediction, prediction_sha256):
    row = fields(prediction, ('version', 'access_sha256', 'series_id', 'steps', 'values'), 'M4 forecast')
    _check_pin(row, prediction_sha256, 'M4 forecast')
    if (row['version'], row['access_sha256'], row['series_id']) != (
            PREDICTION_VERSION, access.access_sha256, access.series_id):
        raise ProtocolError('M4 forecast does not match the checked access record')
    steps = tuple(integer(step, 'forecast step') for step in array(row['steps'], 'forecast steps'))
    values = array(row['values'], 'forecast values')
    if steps != tuple(range(1, access.horizon + 1)) or len(values) != access.horizon:
        raise ProtocolError('M4 forecast must cover the exact horizon in step order')
    if any(type(value) not in (int, float) or not -float_info.max <= value <= float_info.max for value in values):
        raise ProtocolError('M4 forecast values must be finite real numbers')


def _score_index(method, scores, source):
    result = {}
    for item in scores:
        if (not isinstance(item, ScopedErrors) or item.access.method != method
                or item.score_source_sha256 != source
                or item.errors.series_id != item.access.series_id or item.errors.series_id in result
                or any(len(values) != item.access.horizon for values in (item.errors.smape, item.errors.mase))):
            raise ProtocolError('M4 scored rows must match a unique checked series, model, horizon and score source')
        result[item.errors.series_id] = item
    if len({item.access.recipe_sha256 for item in result.values()}) > 1:
        raise ProtocolError(f'{method}: cannot mix different frozen recipes in one report')
    return result


def _intersect(first, second):
    masks = {name: [(x, y) if x is not None and y is not None else (None, None)
                    for x, y in zip(getattr(first, name), getattr(second, name), strict=True)]
             for name in ('smape', 'mase')}
    return (replace(first, **{name: tuple(pair[0] for pair in values) for name, values in masks.items()}),
            replace(second, **{name: tuple(pair[1] for pair in values) for name, values in masks.items()}))


def paired_reports(candidate, control, candidate_scores, control_scores, *, candidate_source, control_source):
    """Intersect pinned, already-scored rows and keep information-set differences visible."""
    _digest(candidate_source, 'candidate score source')
    if candidate_source != control_source:
        raise ProtocolError('Paired M4 metrics must use the same verified score source')
    modes = {GRAPH: LOCAL, **{method: recipe['mode'] for method, recipe in control_recipes().items()}}
    if candidate not in modes or control not in modes or candidate == control:
        raise ProtocolError('Pair two distinct frozen M4 methods')
    left = _score_index(candidate, candidate_scores, candidate_source)
    right = _score_index(control, control_scores, control_source)
    all_scores = (*left.values(), *right.values())
    if (len({item.access.seal_sha256 for item in all_scores}) > 1
            or any(item.access.mode != modes[item.access.method] for item in all_scores)):
        raise ProtocolError('Paired M4 rows must share the same TRAIN seal and use their declared modes')
    paired = sorted(left.keys() & right.keys())
    if any((left[name].access.origin, left[name].access.horizon) !=
           (right[name].access.origin, right[name].access.horizon) for name in paired):
        raise ProtocolError('Paired M4 rows must match the forecast origin and horizon')
    matched = [_intersect(left[name].errors, right[name].errors) for name in paired]
    candidate_mode, control_mode = modes[candidate], modes[control]
    interpretation = ('same_local_information' if candidate_mode == control_mode == LOCAL else 'reference_only')
    return dict(candidate=candidate, control=control, candidate_mode=candidate_mode, control_mode=control_mode,
                interpretation=interpretation, score_source_sha256=candidate_source, paired_ids=paired,
                candidate_only=sorted(left.keys() - right.keys()), control_only=sorted(right.keys() - left.keys()),
                candidate_exposure={group: exposure(candidate, group) for group in GROUPS},
                control_exposure={group: exposure(control, group) for group in GROUPS},
                candidate_metrics=panel_report(first for first, _ in matched),
                control_metrics=panel_report(second for _, second in matched))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('seal', 'access'):
        parser.add_argument(f'--{name}', required=True, type=Path)
        parser.add_argument(f'--{name}-sha256', required=True)
    args = parser.parse_args(argv)
    try:
        checked = check_access(read_protocol_json(args.seal), args.seal_sha256,
                               read_protocol_json(args.access), args.access_sha256)
    except (OSError, ValueError, RecursionError) as error:
        parser.exit(2, f'{error}\n')
    print(json.dumps(asdict(checked), indent=2))


if __name__ == '__main__':
    main()
