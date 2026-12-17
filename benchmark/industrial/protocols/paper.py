"""Verify paper experiment metadata without invoking loaders or estimators."""

import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import re
from sys import float_info

from .json_io import read_protocol_json
from .paper_archive import read_historical_ucr
from .paper_scores import recompute
from .schema import ProtocolError, array, fields, integer, mapping, string


PLAN_VERSION = 'industrial_paper_plan@1'
LOCK_VERSION = 'industrial_paper_locks@1'
RECEIPT_VERSION = 'industrial_paper_receipt@1'
_HASH = re.compile(r'[0-9a-f]{64}')
_TRIAL_FIELDS = (
    'id', 'task', 'dataset', 'source', 'release', 'train_sha256', 'split_sha256',
    'exposure', 'exposure_evidence', 'method', 'method_revision', 'method_kind', 'config_sha256',
    'environment_sha256', 'seed', 'budget',
)


def identity(value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return sha256(payload.encode('utf-8')).hexdigest()


def _digest(value, path):
    if not isinstance(value, str) or not _HASH.fullmatch(value):
        raise ProtocolError(f'{path} requires a lowercase SHA-256 digest')


def _choice(value, choices, path):
    if value not in choices:
        raise ProtocolError(f'{path} must be one of {choices}')


def _number(value, path):
    if type(value) not in (int, float) or not -float_info.max <= value <= float_info.max:
        raise ProtocolError(f'{path} must be finite and numeric')
    return value


def _trial(value, cohort, path):
    row = fields(value, _TRIAL_FIELDS, path)
    for key in ('id', 'dataset', 'source', 'release', 'exposure_evidence', 'method', 'method_revision'):
        string(row[key], f'{path}.{key}')
    for key in ('train_sha256', 'split_sha256', 'config_sha256', 'environment_sha256'):
        _digest(row[key], f'{path}.{key}')
    _choice(row['task'], ('tsc', 'tser', 'tsf'), f'{path}.task')
    _choice(row['method_kind'], ('graph', 'baseline', 'fallback_1nn'), f'{path}.method_kind')
    if row['method_kind'] == 'fallback_1nn' and row['task'] != 'tsc':
        raise ProtocolError(f'{path}: the 1-NN fallback is a classification procedure')
    _choice(row['exposure'], ('seen', 'unseen', 'unknown'), f'{path}.exposure')
    if cohort == 'confirmatory' and row['exposure'] != 'unseen':
        raise ProtocolError(f'{path}: confirmatory cohorts require documented unseen data')
    integer(row['seed'], f'{path}.seed', minimum=0)
    budget = fields(row['budget'], ('candidate_limit', 'search_seconds'), f'{path}.budget')
    if budget['candidate_limit'] is not None:
        integer(budget['candidate_limit'], f'{path}.budget.candidate_limit')
    if (budget['search_seconds'] is not None
            and _number(budget['search_seconds'], f'{path}.budget.search_seconds') <= 0):
        raise ProtocolError(f'{path}.budget.search_seconds must be positive')
    if row['method_kind'] == 'graph' and all(limit is None for limit in budget.values()):
        raise ProtocolError(f'{path}: a graph search requires a declared budget')
    return row


def check_plan(value):
    plan = fields(value, ('version', 'cohort', 'score_role', 'trials'), 'plan')
    _choice(plan['version'], (PLAN_VERSION,), 'plan.version')
    _choice(plan['cohort'], ('exploratory', 'confirmatory'), 'plan.cohort')
    _choice(plan['score_role'], ('train_holdout', 'official_test'), 'plan.score_role')
    trials = {}
    seen = set()
    sources = {}
    for index, value in enumerate(array(plan['trials'], 'plan.trials')):
        row = _trial(value, plan['cohort'], f'plan.trials[{index}]')
        dataset = (row['task'], row['dataset'])
        key = (*dataset, row['method'], row['seed'])
        source = tuple(row[name] for name in ('source', 'release', 'train_sha256', 'split_sha256',
                                              'exposure', 'exposure_evidence'))
        if sources.setdefault(dataset, source) != source:
            raise ProtocolError(f'Inconsistent dataset binding for {dataset}')
        if row['id'] in trials or key in seen:
            raise ProtocolError('Duplicate trial ID or task/dataset/method/seed')
        seen.add(key)
        trials[row['id']] = row
    if not trials:
        raise ProtocolError('The paper plan must contain at least one trial')
    return trials


def _pinned(value, expected, message):
    if identity(value) != expected:
        raise ProtocolError(message)


def check_locks(value, plan_sha256, trials):
    root = fields(value, ('version', 'plan_sha256', 'decisions'), 'locks')
    if root['plan_sha256'] != plan_sha256 or root['version'] != LOCK_VERSION:
        raise ProtocolError('Locks do not belong to this paper plan')
    locks = mapping(root['decisions'], 'locks.decisions')
    for trial_id, row in locks.items():
        if trial_id not in trials:
            raise ProtocolError(f'Lock for unknown trial {trial_id}')
        path = f'locks.decisions.{trial_id}'
        fields(row, ('decision_sha256', 'graph_sha256', 'score_source_sha256'), path)
        for key in ('decision_sha256', 'score_source_sha256'):
            _digest(row[key], f'{path}.{key}')
        if trials[trial_id]['method_kind'] == 'graph' or row['graph_sha256'] is not None:
            _digest(row['graph_sha256'], f'{path}.graph_sha256')
    return locks


def _score(row, lock, role, trial_id):
    if lock is None or any(row.get(name) != value for name, value in lock.items()):
        raise ProtocolError(f'{trial_id}: score differs from its locked decision or score source')
    if 'graph_sha256' not in row:
        raise ProtocolError(f'{trial_id}: graph_sha256 must be explicit, including a null graph')
    if row.get('score_role') != role:
        raise ProtocolError(f'{trial_id}: score role differs from the paper plan')
    _digest(row.get('predictions_sha256'), f'{trial_id}.predictions_sha256')
    metrics = mapping(row.get('metrics'), f'{trial_id}.metrics')
    if not metrics or 'reason' in row:
        raise ProtocolError(f'{trial_id}: a scored receipt requires metrics and no failure reason')
    for name, value in metrics.items():
        string(name, f'{trial_id}.metrics name')
        _number(value, f'{trial_id}.metrics.{name}')


def _replay(trials, receipts, evidence, results_sha256):
    scored = {row['trial_id']: row for row in receipts if row['status'] == 'scored'}
    if not scored and evidence is None and results_sha256 is None:
        return {}
    if mapping(evidence, 'evidence').keys() != scored.keys():
        raise ProtocolError('Expected evidence for exactly the scored trials')
    _pinned(dict(receipts=receipts, evidence=evidence), results_sha256,
            'Scoring export does not match the trusted digest')
    verified = {}
    for trial_id, row in scored.items():
        pair = fields(evidence[trial_id], ('source', 'prediction'), trial_id)
        _pinned(pair['source'], row['score_source_sha256'], f'{trial_id}: changed source digest')
        _pinned(pair['prediction'], row['predictions_sha256'], f'{trial_id}: changed prediction digest')
        values = recompute(trials[trial_id]['task'], pair['source'], pair['prediction'])
        for name, claimed in row['metrics'].items():
            if name not in values or not isclose(claimed, values[name], rel_tol=1e-12, abs_tol=1e-12):
                raise ProtocolError(f'{trial_id}: {name} differs from recomputed score or is unsupported')
        verified[trial_id] = {name: values[name] for name in row['metrics']}
    return verified


def audit(plan, plan_sha256, receipts=(), *, locks=None, locks_sha256=None, evidence=None, results_sha256=None):
    """Reject the entire table if any scored trial cannot be independently replayed."""
    trials = check_plan(plan)
    _pinned(plan, plan_sha256, 'Paper plan does not match the trusted digest')
    if (locks is None) != (locks_sha256 is None):
        raise ProtocolError('Expected both the lock document and its trusted digest')
    decisions = {}
    if locks is not None:
        decisions = check_locks(locks, plan_sha256, trials)
        _pinned(locks, locks_sha256, 'Paper locks do not match the trusted digest')
    states = {}
    for receipt in array(receipts, 'receipts'):
        row = fields(receipt, ('version', 'trial_id', 'plan_sha256', 'trial_sha256', 'status'), 'receipt', (
            'reason', 'score_role', 'decision_sha256', 'graph_sha256', 'score_source_sha256',
            'predictions_sha256', 'metrics',
        ))
        trial_id = string(row['trial_id'], 'receipt.trial_id')
        if trial_id not in trials or trial_id in states:
            raise ProtocolError(f'Unknown or repeated trial receipt: {trial_id}')
        if row['version'] != RECEIPT_VERSION or row['plan_sha256'] != plan_sha256:
            raise ProtocolError(f'{trial_id}: receipt version or plan differs')
        _pinned(trials[trial_id], row['trial_sha256'], f'{trial_id}: receipt trial binding differs')
        status = row['status']
        _choice(status, ('scored', 'incomplete', 'failed', 'timed_out', 'not_admitted'), f'{trial_id}.status')
        if status == 'scored':
            _score(row, decisions.get(trial_id), plan['score_role'], trial_id)
        else:
            string(row.get('reason'), f'{trial_id}.reason')
            if any(name in row for name in ('score_role', 'predictions_sha256', 'metrics')):
                raise ProtocolError(f'{trial_id}: an unscored receipt cannot contribute metrics')
            for name in ('decision_sha256', 'graph_sha256', 'score_source_sha256'):
                if name in row:
                    if trial_id not in decisions or row[name] != decisions[trial_id][name]:
                        raise ProtocolError(f'{trial_id}: unscored receipt does not match its locks')
        states[trial_id] = status
    coverage = dict.fromkeys(('scored', 'incomplete', 'failed', 'timed_out', 'not_admitted', 'missing'), 0)
    for trial_id in trials:
        coverage[states.get(trial_id, 'missing')] += 1
    verified = _replay(trials, receipts, evidence, results_sha256)
    return dict(plan_sha256=plan_sha256, expected=len(trials), coverage=coverage, verified_metrics=verified,
                trials={trial_id: states.get(trial_id, 'missing') for trial_id in trials})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    check = commands.add_parser('check', help='check a pinned plan and optional score receipts')
    check.add_argument('plan', type=Path)
    check.add_argument('--plan-sha256', required=True)
    check.add_argument('--receipts', type=Path)
    check.add_argument('--locks', type=Path)
    check.add_argument('--locks-sha256')
    check.add_argument('--evidence', type=Path)
    check.add_argument('--results-sha256')
    archive = commands.add_parser('archive', help='audit a pinned historical UCR metrics CSV')
    archive.add_argument('csv', type=Path)
    archive.add_argument('--sha256', required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == 'check':
            result = audit(read_protocol_json(args.plan), args.plan_sha256,
                           read_protocol_json(args.receipts) if args.receipts else (),
                           locks=read_protocol_json(args.locks) if args.locks else None,
                           locks_sha256=args.locks_sha256, results_sha256=args.results_sha256,
                           evidence=read_protocol_json(args.evidence) if args.evidence else None)
        else:
            rows = read_historical_ucr(args.csv, args.sha256)
            result = dict(cohort='historical', source_sha256=args.sha256, rows=len(rows),
                          by_test_source={source: sum(item.test_source == source for item in rows)
                                          for source in sorted({item.test_source for item in rows})})
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f'{exc}\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
