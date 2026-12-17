"""Pair verified TSC exports without loading datasets or running models."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from random import Random
from statistics import mean

from .json_io import read_protocol_json
from .paper import audit, identity
from .paper_archive import read_historical_ucr
from .paper_tsc_controls import FALLBACK_METHOD, GRAPH, PAPER_TABLES, PUBLISHED_MANTIS, local_controls
from .paper_ucr import FALLBACK, plan_matrix
from .paper_ucr_catalog import HISTORICAL_EXPOSURE, HISTORICAL_EXPOSURE_SHA256, UCR2018_DATASETS
from .schema import ProtocolError, array, fields


VERSION = 'industrial_paper_tsc_report@1'
EVIDENCE_VERSION = 'industrial_paper_tsc_scores@2'
PUBLISHED_SHA256 = '92996083c89206a753a8bdfc168e1fb4d8a347954c0e592dfa6d635876523978'
METRICS = ('accuracy', 'balanced_accuracy', 'log_loss')


def published_mantis(path, expected_sha256):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected_sha256:
        raise ProtocolError('Published export differs from its trusted digest')
    required = {'dataset_name', 'model_name', 'metric_name', 'metric_value', 'split_protocol',
                'paper_table', 'source_url'}
    result = {}
    try:
        rows = csv.DictReader(StringIO(raw.decode('utf-8-sig'), newline=''), strict=True)
        header = rows.fieldnames or ()
        if not required <= set(header) or len(header) != len(set(header)):
            raise ProtocolError('Published export has missing or repeated columns')
        for row in rows:
            if None in row or any(not row[key] for key in required):
                raise ProtocolError('Published export has a missing or surplus field')
            if row['model_name'] != 'Mantis':
                continue
            name, table = row['dataset_name'], row['paper_table']
            value = float(row['metric_value'])
            if (name not in UCR2018_DATASETS or name in result or not 0 <= value <= 1
                    or row['metric_name'] != 'accuracy' or row['split_protocol'] != 'standard_ucr'
                    or row['source_url'] != PAPER_TABLES.get(table)):
                raise ProtocolError(f'{name}: duplicate or incompatible published Mantis accuracy')
            result[name] = value
    except (csv.Error, UnicodeError) as exc:
        raise ProtocolError('Invalid published CSV') from exc
    if not result:
        raise ProtocolError('Published export must contain Mantis accuracy')
    return result


def _check_trial(trial, cases, controls, semantics):
    name, method = trial['dataset'], trial['method']
    if (trial['task'] != 'tsc' or trial['source'] != 'ucr' or trial['release'] != 'UCR2018'
            or name not in cases or trial['train_sha256'] != cases[name]['train_sha256']
            or trial['exposure'] != cases[name]['exposure']):
        raise ProtocolError(f'{name}: trial does not match the sealed UCR TRAIN matrix')
    if method == GRAPH:
        valid = name not in FALLBACK and trial['method_kind'] == 'graph'
    else:
        control = controls.get(method)
        valid = control is not None and (method != FALLBACK_METHOD or name in FALLBACK)
        valid = valid and (trial['method_kind'], trial['method_revision'], trial['config_sha256']) == (
            control['kind'], control['revision'], control['config_sha256'])
    if not valid:
        raise ProtocolError(f'{name}: method differs from the frozen recipe or fallback policy: {method}')
    keys = ('method_revision', 'config_sha256', 'environment_sha256', 'budget')
    binding = tuple(trial[key] for key in keys)
    if semantics.setdefault((name, method), binding) != binding:
        raise ProtocolError(f'{name}: repeats of {method} use different recipes, environments or budgets')


def _local_scores(evidence, pins, cases, classes, controls):
    if evidence is None:
        if pins is not None:
            raise ProtocolError('Local pins require local evidence')
        return {}, {}
    pins = fields(pins, ('evidence', 'plan', 'locks'), 'local pins')
    if identity(evidence) != pins['evidence']:
        raise ProtocolError('Local score envelope differs from its trusted digest')
    envelope = fields(evidence, ('version', 'plan', 'locks', 'rows', 'evidence'), 'local scores')
    if envelope['version'] != EVIDENCE_VERSION:
        raise ProtocolError('Unknown local score envelope version')
    rows = [fields(row, ('receipt', 'classes'), 'score row') for row in array(envelope['rows'], 'score rows')]
    plan = envelope['plan']
    receipts = [row['receipt'] for row in rows]
    # The independent envelope pin above covers both fields of this projection.
    vectors = envelope['evidence']
    checked = audit(plan, pins['plan'], receipts, locks=envelope['locks'], locks_sha256=pins['locks'],
                    evidence=vectors, results_sha256=identity(dict(receipts=receipts, evidence=vectors)))
    if plan['score_role'] != 'official_test' or plan['cohort'] != 'exploratory':
        raise ProtocolError('Local comparisons require exploratory official-score receipts')
    by_id = {row['receipt']['trial_id']: row for row in rows}
    locks = envelope['locks']['decisions']
    scores, states = defaultdict(dict), defaultdict(lambda: defaultdict(dict))
    semantics, sources = {}, {}
    groups = defaultdict(list)
    for trial in plan['trials']:
        _check_trial(trial, cases, controls, semantics)
        trial_id, name, method, seed = (trial[key] for key in ('id', 'dataset', 'method', 'seed'))
        if trial_id in locks:
            source = locks[trial_id]['score_source_sha256']
            if sources.setdefault(name, source) != source:
                raise ProtocolError(f'{name}: different locked evaluation sources')
        score = by_id.get(trial_id)
        status = checked['trials'][trial_id]
        state = dict(status=status)
        states[method][name][seed] = state
        if status != 'scored':
            if score is not None:
                state['reason'] = score['receipt']['reason']
                if score['classes'] is not None:
                    raise ProtocolError(f'{trial_id}: unscored row must not declare class order')
            groups[(method, name)].append((seed, {}))
            continue
        if (list(array(score['classes'], 'score classes')) != classes[name]
                or vectors[trial_id]['source']['classes'] != classes[name]):
            raise ProtocolError(f'{trial_id}: class order differs from sealed TRAIN')
        receipt = score['receipt']
        metrics = checked['verified_metrics'][trial_id]
        if (method != GRAPH and receipt['graph_sha256'] is not None
                or not 0 <= metrics.get('accuracy', -1) <= 1):
            raise ProtocolError(f'{trial_id}: invalid graph binding or accuracy')
        if ('balanced_accuracy' in metrics and not 0 <= metrics['balanced_accuracy'] <= 1
                or 'log_loss' in metrics and metrics['log_loss'] < 0):
            raise ProtocolError(f'{trial_id}: invalid secondary metric')
        groups[(method, name)].append((seed, metrics))
    for (method, name), repeats in groups.items():
        if method == FALLBACK_METHOD and len(repeats) != 1:
            raise ProtocolError(f'{name}: fixed 1-NN requires a single deterministic score')
        # A partial set of repeats cannot stand in for the frozen procedure.
        metrics = {metric: mean(values[metric] for _, values in repeats)
                   for metric in METRICS if all(metric in values for _, values in repeats)}
        if metrics:
            scores[method][name] = dict(metrics=metrics, seeds=sorted(seed for seed, _ in repeats))
    return dict(scores), {method: dict(datasets) for method, datasets in states.items()}


def _interval(deltas):
    if len(deltas) < 2:
        return None
    rng = Random(419)
    samples = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(2000))
    return [samples[50], samples[1949]]


def _pair(names, target, control, metric, *, match_repeats=False):
    left = {name for name in names if metric in target.get(name, {}).get('metrics', {})}
    right = {name for name in names if metric in control.get(name, {}).get('metrics', {})}
    incompatible = {name for name in left & right if match_repeats and not target[name].get('deterministic')
                    and target[name]['seeds'] != control[name]['seeds']}
    paired = sorted((left & right) - incompatible)
    scale = 1 if metric == 'log_loss' else 100
    direction = -1 if metric == 'log_loss' else 1
    tolerance = 0 if metric == 'log_loss' else 0.0005
    rows = []
    for name in paired:
        first, second = target[name]['metrics'][metric], control[name]['metrics'][metric]
        delta = (first - second) * scale
        rows.append(dict(dataset=name, industrial=first, control=second, delta=delta))
    deltas = [row['delta'] for row in rows]
    wins = sum(delta * direction > tolerance * scale + 1e-12 for delta in deltas)
    losses = sum(delta * direction < -tolerance * scale - 1e-12 for delta in deltas)
    return dict(expected=len(names), industrial_covered=len(left), control_covered=len(right),
                paired=len(rows), industrial_only=sorted(left - right), control_only=sorted(right - left),
                neither=sorted(names - (left | right)), incompatible_repeats=sorted(incompatible),
                wins=wins, ties=len(rows) - wins - losses, losses=losses,
                industrial_mean=mean(row['industrial'] for row in rows) if rows else None,
                control_mean=mean(row['control'] for row in rows) if rows else None,
                delta_unit='raw' if scale == 1 else 'percentage_points',
                mean_delta=mean(deltas) if rows else None, bootstrap_interval_95=_interval(deltas), pairs=rows)


def _accuracy_only(scores):
    return {name: dict(metrics={'accuracy': value}) for name, value in scores.items()}


def build_report(seal, seal_sha256, published, *, historical=None, evidence=None, pins=None):
    matrix = plan_matrix(seal, seal_sha256)
    cases = {case['dataset']: case for case in matrix['cases']}
    classes = {row['dataset']: sorted(row['classes']) for row in seal['datasets']}
    controls = local_controls()
    local, states = _local_scores(evidence, pins, cases, classes, controls)
    graph = local.get(GRAPH, {})
    fallback = {name: dict(score, deterministic=True) for name, score in local.get(FALLBACK_METHOD, {}).items()}
    reference = _accuracy_only(published)
    reports = {}
    for procedure, names, targets in (
        ('graph_only', cases.keys() - FALLBACK, graph), ('with_fallback', set(cases), graph | fallback),
    ):
        reports[procedure] = {
            'local_controls': {
                method: {metric: _pair(names, targets, local.get(method, {}), metric, match_repeats=True)
                         for metric in METRICS}
                for method in controls if method != FALLBACK_METHOD
            },
            PUBLISHED_MANTIS: _pair(names, targets, reference, 'accuracy'),
        }
    retrospective = None
    if historical is not None:
        historical_names = {row.dataset for row in historical}
        if historical_names != HISTORICAL_EXPOSURE or historical_names & FALLBACK:
            raise ProtocolError('Historical scores do not match the pinned exposure inventory')
        retrospective = _pair(cases.keys() - FALLBACK,
                              _accuracy_only({row.dataset: row.accuracy for row in historical}),
                              reference, 'accuracy')
    return dict(version=VERSION, cohort='descriptive', confirmatory=matrix['confirmatory'],
                seal_sha256=seal_sha256, local_pins=pins, recipes=controls, local_trial_status=states,
                published=dict(method=PUBLISHED_MANTIS, split_protocol='standard_ucr', tables=PAPER_TABLES,
                               evidence='reported_values_not_local_receipts', coverage=len(published)),
                retrospective=dict(evidence='historical_only_nominal_official_split', accuracy=retrospective)
                if retrospective is not None else None, procedures=reports)


def _markdown(report):
    lines = ['| Procedure / control | Industrial | Control | Paired | Accuracy delta, pp |',
             '|---|---:|---:|---:|---:|']

    def row(label, item):
        size = item['expected']
        delta = 'n/a' if item['mean_delta'] is None else f"{item['mean_delta']:+.3f}"
        return (f"| {label} | {item['industrial_covered']}/{size} | {item['control_covered']}/{size} | "
                f"{item['paired']} | {delta} |")

    for procedure, results in report['procedures'].items():
        for control, metrics in results['local_controls'].items():
            lines.append(row(f"{procedure}: {report['recipes'][control]['label']}", metrics['accuracy']))
        lines.append(row(f'{procedure}: Mantis (published reference)', results[PUBLISHED_MANTIS]))
    if report['retrospective'] is not None:
        lines.append(row('Historical graph scores vs published Mantis', report['retrospective']['accuracy']))
    lines.extend(('', 'Descriptive only. Published accuracy is not a local reproduction or a split-byte audit.',
                  'Use JSON for omitted datasets, intervals, trial status and separate secondary metrics.'))
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('seal', 'published', 'historical', 'local-evidence'):
        parser.add_argument(f'--{name}', type=Path, required=name in ('seal', 'published'))
    parser.add_argument('--seal-sha256', required=True)
    parser.add_argument('--published-sha256', default=PUBLISHED_SHA256)
    for name in ('local-evidence', 'plan', 'locks'):
        parser.add_argument(f'--{name}-sha256')
    parser.add_argument('--format', choices=('json', 'markdown'), default='json')
    args = parser.parse_args(argv)
    pins = dict(evidence=args.local_evidence_sha256, plan=args.plan_sha256, locks=args.locks_sha256)
    if (args.local_evidence and not all(pins.values())) or (not args.local_evidence and any(pins.values())):
        parser.error('Provide local evidence and all three pins together')
    try:
        published = published_mantis(args.published, args.published_sha256)
        historical = read_historical_ucr(args.historical, HISTORICAL_EXPOSURE_SHA256) if args.historical else None
        evidence = read_protocol_json(args.local_evidence) if args.local_evidence else None
        report = build_report(read_protocol_json(args.seal), args.seal_sha256, published,
                              historical=historical, evidence=evidence, pins=pins if evidence is not None else None)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f'{exc}\n')
    report['published']['input_sha256'] = args.published_sha256
    if report['retrospective'] is not None:
        report['retrospective']['input_sha256'] = HISTORICAL_EXPOSURE_SHA256
    print(_markdown(report) if args.format == 'markdown' else json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
