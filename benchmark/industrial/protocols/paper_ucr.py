"""Plan the paper UCR matrix and check frozen TRAIN decisions offline."""

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
import re

from ..experiments.supervised_pilot.tsc_v3_ucr import FALLBACK, PREPROCESSING, VARIABLE, VARIABLE_LENGTH
from .json_io import read_protocol_json
from .paper import identity
from .paper_ucr_catalog import (
    HISTORICAL_EXPOSURE, HISTORICAL_EXPOSURE_SHA256, UCR2018_DATASETS, UCR2018_TS_ARCHIVE_SHA256,
)
from .schema import ProtocolError, array, fields, integer, mapping, string


VERSION = 'industrial_paper_ucr_matrix@1'
PROCEDURES = ('graph_only', 'with_fallback')
_SEALED_ENTRY_FIELDS = ('dataset', 'method', 'development', 'train_sha256',
                        'source_rows', 'processed_length', 'classes')


def _require_digest(value, name):
    if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None:
        raise ProtocolError(f'{name} requires a SHA-256 digest')


def _index(rows, path):
    result = {}
    for row in array(rows, path):
        record = mapping(row, path)
        name = string(record.get('dataset'), f'{path}.dataset')
        if name in result:
            raise ProtocolError(f'{path} contains duplicate dataset {name}')
        result[name] = record
    return result


def _checked_train_entries(seal, seal_sha256):
    seal = mapping(seal, 'TRAIN seal')
    _require_digest(seal_sha256, 'TRAIN seal pin')
    if identity(seal) != seal_sha256:
        raise ProtocolError('UCR TRAIN seal does not match its trusted digest')
    if (seal.get('official_test_used') is not False or seal.get('archive_sha256') != UCR2018_TS_ARCHIVE_SHA256
            or seal.get('preprocessing') != PREPROCESSING or seal.get('variable_length') != VARIABLE_LENGTH):
        raise ProtocolError('Expected the pinned UCR 2018 TRAIN release and preprocessing')
    indexed = _index(seal.get('datasets'), 'TRAIN seal')
    if indexed.keys() != UCR2018_DATASETS:
        missing = sorted(UCR2018_DATASETS - indexed.keys())
        extra = sorted(indexed.keys() - UCR2018_DATASETS)
        raise ProtocolError(f'UCR catalog differs: missing={missing}, unknown={extra}')
    for name, row in indexed.items():
        if not set(_SEALED_ENTRY_FIELDS) <= row.keys():
            raise ProtocolError(f'{name}: incomplete TRAIN seal entry')
        expected = '1nn_euclidean' if name in FALLBACK else 'evolution'
        if row['method'] != expected:
            raise ProtocolError(f'{name}: expected the fixed UCR method {expected}')
        for key in ('development', 'train_sha256'):
            _require_digest(row[key], f'{name}.{key}')
        size = integer(row['source_rows'], f'{name}.source_rows')
        length = integer(row['processed_length'], f'{name}.processed_length', minimum=2)
        if name in VARIABLE and length != VARIABLE_LENGTH:
            raise ProtocolError(f'{name}: unexpected variable-length preprocessing output')
        classes = mapping(row['classes'], f'{name}.classes')
        if len(classes) < 2 or sum(integer(count, f'{name}.{label}') for label, count in classes.items()) != size:
            raise ProtocolError(f'{name}: class counts do not match TRAIN size')
        for label in classes:
            string(label, f'{name}.class')
    return indexed


def _matrix(entries, seal_sha256, procedure):
    if procedure not in PROCEDURES:
        raise ProtocolError(f'Expected a UCR procedure in {PROCEDURES}')
    cases = []
    for name, entry in sorted(entries.items()):
        fallback = name in FALLBACK
        excluded = fallback and procedure == 'graph_only'
        status = 'excluded_from_graph_only' if excluded else ('fixed_baseline' if fallback else 'planned')
        cases.append(dict(dataset=name, method=entry['method'], status=status,
                          exposure='seen' if name in HISTORICAL_EXPOSURE else 'unknown',
                          train_sha256=entry['train_sha256'], development_sha256=entry['development']))
    return dict(version=VERSION, cohort='descriptive', procedure=procedure, confirmatory='blocked_no_approved_panel',
                archive_sha256=UCR2018_TS_ARCHIVE_SHA256, seal_sha256=seal_sha256, official_test_used=False,
                exposure_inventory_sha256=HISTORICAL_EXPOSURE_SHA256,
                denominators=dict(graph_only=len(entries) - len(FALLBACK), with_fallback=len(entries)), cases=cases)


def plan_matrix(seal, seal_sha256, *, procedure='with_fallback', cohort='descriptive'):
    if cohort != 'descriptive':
        raise ProtocolError('Confirmatory admission requires a separate approved independent panel')
    return _matrix(_checked_train_entries(seal, seal_sha256), seal_sha256, procedure)


def _check_graph_choice(candidate, entry):
    from ..experiments.supervised_pilot.space import NEURAL, Branch
    from ..experiments.supervised_pilot.tsc_space_v3 import parse_tsc_graph

    name = entry['dataset']
    if list(array(candidate['classes'], f'{name}.choice.classes')) != sorted(entry['classes']):
        raise ProtocolError(f'{name}: frozen class order differs from TRAIN')
    if type(candidate['loss']) not in (int, float) or not 0 <= candidate['loss'] <= 1:
        raise ProtocolError(f'{name}: invalid frozen TRAIN loss')
    graph = parse_tsc_graph(candidate['graph'])
    if graph.key != candidate['graph_sha256']:
        raise ProtocolError(f'{name}: frozen graph fingerprint differs')
    device = string(candidate['device'], f'{name}.choice.device')
    recipes = mapping(candidate['recipes'], f'{name}.choice.recipes')
    neural_heads = {part.head for part in graph.components if isinstance(part, Branch) and part.head in NEURAL}
    if neural_heads and (re.fullmatch(r'cuda:[0-9]+', device) is None or neural_heads - recipes.keys()):
        raise ProtocolError(f'{name}: neural graph requires a frozen CUDA device and recipes for its heads')
    for head, recipe in recipes.items():
        path = f'{name}.recipes.{head}'
        values = fields(recipe, ('learning_rate', 'batch_size'), path)
        lr = values['learning_rate']
        if type(lr) not in (int, float) or lr <= 0 or (type(lr) is float and not isfinite(lr)):
            raise ProtocolError(f'{path}.learning_rate must be finite and positive')
        integer(values['batch_size'], f'{path}.batch_size')


def _decision_status(entry, row):
    from ..experiments.supervised_pilot.tsc_v3_official import SEEDS

    name = entry['dataset']
    if (not set(_SEALED_ENTRY_FIELDS) <= row.keys()
            or any(identity(row[key]) != identity(entry[key]) for key in _SEALED_ENTRY_FIELDS)):
        raise ProtocolError(f'{name}: frozen decision differs from the sealed TRAIN entry')
    if 'choice' not in row:
        raise ProtocolError(f'{name}: frozen decision has no explicit choice')
    searches = array(row.get('searches'), f'{name}.searches')
    choice = row['choice']
    if name in FALLBACK:
        if choice is not None or searches:
            raise ProtocolError(f'{name}: the fixed 1-NN fallback cannot bind a graph or search receipt')
        return 'frozen_baseline'
    by_seed = {}
    for search in searches:
        state = fields(search, ('seed', 'status', 'sha256'), f'{name}.searches')
        seed = integer(state['seed'], f'{name}.seed', minimum=0)
        if seed not in SEEDS or seed in by_seed or state['status'] not in ('complete', 'incomplete'):
            raise ProtocolError(f'{name}: invalid or duplicate frozen search state')
        _require_digest(state['sha256'], f'{name}.searches.sha256')
        by_seed[seed] = state['status']
    if set(by_seed) != set(SEEDS):
        raise ProtocolError(f'{name}: frozen decision does not account for the fixed search seeds')
    if choice is None:
        if 'complete' in by_seed.values():
            raise ProtocolError(f'{name}: completed search has no frozen winner')
        return 'no_completed_search'
    candidate = fields(choice, ('classes', 'seed', 'graph', 'graph_sha256', 'loss', 'device', 'recipes'),
                       f'{name}.choice')
    seed = integer(candidate['seed'], f'{name}.choice.seed', minimum=0)
    if by_seed.get(seed) != 'complete':
        raise ProtocolError(f'{name}: selected graph requires a completed search receipt')
    _check_graph_choice(candidate, entry)
    return 'frozen_graph'


def check_frozen_matrix(seal, seal_sha256, freeze, freeze_sha256, runtime, *, procedure='with_fallback'):
    """Audit the existing pre-score metadata without opening the scorer's input."""
    from ..experiments.supervised_pilot.tsc_v3_official import FREEZE_VERSION, checked_freeze

    entries = _checked_train_entries(seal, seal_sha256)
    matrix = _matrix(entries, seal_sha256, procedure)
    _require_digest(runtime, 'runtime pin')
    _require_digest(freeze_sha256, 'freeze pin')
    record = fields(freeze, ('payload', 'sha256'), 'UCR freeze')
    payload = fields(record['payload'], ('version', 'official_test_used', 'runtime_sha256', 'archive_sha256',
                                         'seal_sha256', 'decisions'), 'UCR freeze payload', ('archive_allowlist_sha256',))
    if payload['version'] != FREEZE_VERSION:
        raise ProtocolError('Expected the full UCR freeze; historical freezes are retrospective only')
    checked = checked_freeze(record, freeze_sha256, seal, runtime)
    decisions = _index(checked['decisions'], 'UCR freeze')
    if not decisions or decisions.keys() - entries.keys():
        raise ProtocolError('UCR freeze does not identify a nonempty subset of the pinned matrix')
    statuses = {name: _decision_status(entries[name], row) for name, row in decisions.items()}
    for case in matrix['cases']:
        if case['status'] != 'excluded_from_graph_only':
            case['status'] = statuses.get(case['dataset'], 'missing_frozen_decision')
    return dict(matrix, freeze_sha256=freeze_sha256,
                coverage=dict(Counter(case['status'] for case in matrix['cases'])))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    plan = commands.add_parser('plan')
    plan.add_argument('--cohort', choices=('descriptive', 'confirmatory'), default='descriptive')
    freeze = commands.add_parser('check-freeze')
    freeze.add_argument('--freeze', required=True, type=Path)
    freeze.add_argument('--freeze-sha256', required=True)
    freeze.add_argument('--runtime-sha256', required=True)
    for command in (plan, freeze):
        command.add_argument('--seal', required=True, type=Path)
        command.add_argument('--seal-sha256', required=True)
        command.add_argument('--procedure', choices=PROCEDURES, default='with_fallback')
    args = parser.parse_args(argv)
    try:
        if args.action == 'plan' and args.cohort == 'confirmatory':
            raise ProtocolError('Confirmatory admission requires a separate approved independent panel')
        seal = read_protocol_json(args.seal)
        if args.action == 'plan':
            result = plan_matrix(seal, args.seal_sha256, procedure=args.procedure, cohort=args.cohort)
        else:
            result = check_frozen_matrix(seal, args.seal_sha256, read_protocol_json(args.freeze),
                                         args.freeze_sha256, args.runtime_sha256, procedure=args.procedure)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f'{exc}\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
