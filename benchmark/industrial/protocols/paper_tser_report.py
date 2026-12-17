"""Score ordered regression vectors and pair frozen TSER v2 RMSE receipts offline."""

import argparse
from collections import Counter, defaultdict
import json
from math import log
from pathlib import Path
from statistics import mean, median

from .json_io import read_protocol_json
from .paper import audit
from .paper_tser_catalog import ARCHIVE_RECORD, DATASETS
from .paper_tser_controls import GRAPH, PRIMARY, external_reference, local_controls
from .schema import ProtocolError


VERSION = 'industrial_paper_tser_report@1'
SOURCE = 'zenodo_tser'
RELEASE = ARCHIVE_RECORD
PREVIOUSLY_SCORED = frozenset(('BoronConcentration', 'FloodModeling2'))


def score_rmse(target_keys, target, prediction_keys, predictions):
    """Score only the supplied vectors; fail before subtraction on shape or ordering errors."""
    import numpy as np

    keys, pred_keys, values, forecast = map(np.asarray, (target_keys, prediction_keys, target, predictions))
    if (keys.ndim != 1 or not keys.size or keys.dtype.kind not in 'iu' or pred_keys.dtype.kind not in 'iu'
            or len(np.unique(keys)) != len(keys) or not np.array_equal(keys, pred_keys)):
        raise ProtocolError('Regression predictions must follow the unique source-ordered object keys')
    if values.shape != keys.shape or forecast.shape != keys.shape:
        raise ProtocolError('RMSE requires one prediction and one target per object')
    if values.dtype.kind not in 'iuf' or forecast.dtype.kind not in 'iuf':
        raise ProtocolError('RMSE requires numeric vectors')
    if not np.isfinite(values).all() or not np.isfinite(forecast).all():
        raise ProtocolError('RMSE requires finite targets and predictions')
    with np.errstate(over='ignore', invalid='ignore'):
        residuals = forecast.astype(float) - values.astype(float)
    if not np.isfinite(residuals).all():
        raise ProtocolError('Regression residual is not representable')
    scale = np.max(np.abs(residuals))
    return 0.0 if scale == 0 else float(scale * np.sqrt(np.mean(np.square(residuals / scale))))


def _check_trial(trial, controls):
    dataset, method = trial['dataset'], trial['method']
    if (trial['task'], trial['source'], trial['release']) != ('tser', SOURCE, RELEASE) or dataset not in DATASETS:
        raise ProtocolError(f'{dataset}: expected the admitted TSER v2 catalog and release')
    if trial['exposure'] == 'unseen' or dataset in PREVIOUSLY_SCORED and trial['exposure'] != 'seen':
        raise ProtocolError(f'{dataset}: TSER v2 exposure must retain the documented history')
    if method == GRAPH and trial['method_kind'] == 'graph':
        return
    expected = controls.get(method)
    if expected is None or (trial['method_kind'], trial['method_revision'], trial['config_sha256']) != (
            'baseline', expected['revision'], expected['config_sha256']):
        raise ProtocolError(f'{method}: expected a frozen local TSER v2 recipe')


def _score_groups(plan, states, score_inputs, locks, controls, verified):
    groups, raw = defaultdict(dict), []
    sources, configs = {}, {}
    for trial in plan['trials']:
        _check_trial(trial, controls)
        name, method, seed, trial_id = (trial[key] for key in ('dataset', 'method', 'seed', 'id'))
        key = name, method
        binding = tuple(trial[k] for k in ('method_revision', 'config_sha256', 'environment_sha256', 'budget'))
        if configs.setdefault(key, binding) != binding:
            raise ProtocolError(f'{name}: repeats of {method} use different recipes, environments or budgets')
        lock = locks['decisions'].get(trial_id)
        if lock is not None:
            source = lock['score_source_sha256']
            if sources.setdefault(name, source) != source:
                raise ProtocolError(f'{name}: different locked evaluation sources')
            if method != GRAPH and lock['graph_sha256'] is not None:
                raise ProtocolError(f'{trial_id}: a control must not have a graph binding')
        receipt = score_inputs.get(trial_id, {})
        status = states[trial_id]
        rmse = verified.get(trial_id, {}).get('rmse')
        if status == 'scored' and (rmse is None or rmse < 0):
            raise ProtocolError(f'{trial_id}: a scored receipt must carry nonnegative RMSE')
        groups[key][seed] = rmse
        raw.append(dict(trial_id=trial_id, dataset=name, method=method, seed=seed, status=status,
                        split_sha256=trial['split_sha256'], rmse=rmse, reason=receipt.get('reason')))
    return groups, raw


def _complete(repeats):
    return bool(repeats) and all(value is not None for value in repeats.values())


def _pair_row(dataset, industrial, control):
    first, second = mean(industrial.values()), mean(control.values())
    outcome = 'win' if first < second else ('loss' if first > second else 'tie')
    if first == 0 and second == 0:
        zero = 'both_zero'
    elif first == 0:
        zero = 'industrial_zero'
    elif second == 0:
        zero = 'control_zero'
    else:
        zero = None
    ranks = {'win': (1, 2), 'loss': (2, 1), 'tie': (1.5, 1.5)}
    left_rank, right_rank = ranks[outcome]
    return dict(dataset=dataset, seeds=sorted(industrial), industrial_rmse=first, control_rmse=second,
                outcome=outcome, zero=zero, log_ratio=None if zero else log(first) - log(second),
                industrial_rank=left_rank, control_rank=right_rank)


def _against_control(panel, groups, method):
    rows, unmatched = [], []
    left_coverage = right_coverage = left_planned = right_planned = incompatible = both_complete = 0
    for dataset in panel:
        industrial = groups.get((dataset, GRAPH), {})
        control = groups.get((dataset, method), {})
        left, right = _complete(industrial), _complete(control)
        left_planned += bool(industrial)
        right_planned += bool(control)
        left_coverage += left
        right_coverage += right
        both_complete += left and right
        if left and right and industrial.keys() == control.keys():
            rows.append(_pair_row(dataset, industrial, control))
        else:
            different = left and right
            incompatible += different
            unmatched.append(dict(dataset=dataset, incompatible_seeds=different, industrial_complete=left,
                                  control_complete=right,
                                  industrial_seeds=sorted(industrial), control_seeds=sorted(control)))
    results = Counter(row['outcome'] for row in rows)
    zeroes = Counter(row['zero'] for row in rows if row['zero'] is not None)
    ratios = [row['log_ratio'] for row in rows if row['log_ratio'] is not None]
    return dict(planned_scope=len(panel), industrial_planned=left_planned, control_planned=right_planned,
                industrial_covered=left_coverage, control_covered=right_coverage, both_complete=both_complete,
                incompatible_seeds=incompatible, paired=len(rows), log_ratio_pairs=len(ratios),
                wins=results['win'], ties=results['tie'], losses=results['loss'],
                zero_pairs={name: zeroes[name] for name in ('both_zero', 'industrial_zero', 'control_zero')},
                mean_log_ratio=mean(ratios) if ratios else None, median_log_ratio=median(ratios) if ratios else None,
                industrial_mean_rank=mean(row['industrial_rank'] for row in rows) if rows else None,
                control_mean_rank=mean(row['control_rank'] for row in rows) if rows else None,
                pairs=rows, unmatched=unmatched)


def build_report(plan, plan_sha256, locks, locks_sha256, receipts=(), evidence=None, results_sha256=None):
    checked = audit(plan, plan_sha256, receipts, locks=locks, locks_sha256=locks_sha256,
                    evidence=evidence, results_sha256=results_sha256)
    if locks is None or plan['cohort'] != 'exploratory' or plan['score_role'] != 'official_test':
        raise ProtocolError('TSER v2 reporting requires a frozen exploratory official-score plan')
    controls = local_controls()
    score_inputs = {row['trial_id']: row for row in receipts}
    groups, raw = _score_groups(plan, checked['trials'], score_inputs, locks, controls, checked['verified_metrics'])
    panel = sorted({row['dataset'] for row in plan['trials']})
    return dict(version=VERSION, plan_sha256=plan_sha256, locks_sha256=locks_sha256, cohort=plan['cohort'],
                score_role=plan['score_role'], archive_datasets=len(DATASETS),
                unplanned_datasets=sorted(DATASETS - set(panel)), trial_coverage=checked['coverage'], trials=raw,
                primary_control=PRIMARY, recipes=controls,
                comparisons={method: _against_control(panel, groups, method) for method in controls},
                external_reference=external_reference())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'locks', 'receipts'):
        parser.add_argument(f'--{name}', type=Path, required=name != 'receipts')
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--locks-sha256', required=True)
    parser.add_argument('--evidence', type=Path)
    parser.add_argument('--results-sha256')
    args = parser.parse_args(argv)
    try:
        receipts = read_protocol_json(args.receipts) if args.receipts else ()
        report = build_report(read_protocol_json(args.plan), args.plan_sha256,
                              read_protocol_json(args.locks), args.locks_sha256, receipts,
                              read_protocol_json(args.evidence) if args.evidence else None, args.results_sha256)
    except (OSError, ValueError, RecursionError) as error:
        parser.exit(2, f'{error}\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
