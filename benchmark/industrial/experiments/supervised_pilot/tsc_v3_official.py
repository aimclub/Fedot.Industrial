"""Freeze v3 winners using TRAIN receipts only, then score on the sealed UCR release."""

import argparse
import csv
from math import isfinite
from pathlib import Path
import re
from zipfile import ZipFile

from filelock import FileLock
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, pairwise_distances_argmin

from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask

from .data import canonical_bytes, digest, read_development
from .execution import read_record, write_record
from .runtime import ValidationFold
from .search_journal import runtime_revision
from .training import TrainingHyperparameters
from .tsc_runtime_v3 import TscJob, evaluate_tsc
from .tsc_space_v3 import ELITES, EVOLUTION_GENERATIONS, POPULATION, VERSION, parse_tsc_graph
from .tsc_v3_ucr import FALLBACK, PREPROCESSING, VARIABLE_LENGTH, hash_archive, hash_test_member, load_test

SEEDS = (42, 123)
FREEZE_VERSION = 'tsc_ucr_winners@3'
SINGLE_SEED_FREEZE = 'tsc_ucr_winners_single_seed@1'
ARCHIVE_ALLOWLIST = 'tsc_ucr_seed42_archive_allowlist@1'
_METRICS = ('accuracy', 'balanced_accuracy', 'f1_macro')


def _is_digest(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def checked_dataset_method(entry):
    method = '1nn_euclidean' if entry['dataset'] in FALLBACK else 'evolution'
    if entry['method'] != method:
        raise ValueError('Fallback is allowed only for the four fixed datasets')
    return method


def _archive_receipts(record, expected, seal, runtime):
    if not isinstance(record, dict) or set(record) != {'version', 'seal_sha256', 'runtime_sha256', 'receipts'}:
        raise ValueError('Invalid seed-42 archive allowlist format')
    if (record['version'] != ARCHIVE_ALLOWLIST or record['runtime_sha256'] != runtime
            or record['seal_sha256'] != digest(canonical_bytes(seal)) or not _is_digest(expected)
            or digest(canonical_bytes(record)) != expected):
        raise ValueError('The approved seed-42 archive allowlist does not match the seal or runtime')
    receipts = record['receipts']
    if (not isinstance(receipts, dict) or not receipts
            or any(not isinstance(item, dict) or set(item) != {'receipt_sha256', 'search_runtime_sha256'}
                   or not all(_is_digest(value) for value in item.values()) for item in receipts.values())):
        raise ValueError('Every approved dataset requires immutable search receipt and runtime digests')
    eligible = {entry['dataset'] for entry in seal['datasets'] if entry['method'] == 'evolution'}
    if not receipts.keys() <= eligible:
        raise ValueError('Seed-42 allowlist contains a dataset outside the sealed evolution tasks')
    return receipts


def _matches_budget(row):
    steps = row['steps']
    return (row['generations'] >= EVOLUTION_GENERATIONS and len(steps) == row['generations'] + 1
            and all(step['index'] == i and step['status'] == 'complete'
                    and step['carried'] == (ELITES if i else 0)
                    and step['candidates'] == step['evaluated'] == POPULATION - step['carried']
                    for i, step in enumerate(steps)))


def _choice(entry, rows, runtime, *, seeds=SEEDS):
    if tuple(row['seed'] for row in rows) != seeds:
        raise ValueError(f'A dataset requires terminal receipts for the fixed seeds {seeds}')
    finals, states = [], []
    expected = {key: rows[0][key] for key in ('generations', 'recipes', 'classes', 'accelerator')}
    for row in rows:
        if (row['dataset'] != entry['dataset'] or row['graph_version'] != VERSION
                or row['development_sha256'] != entry['development'] or row['train_sha256'] != entry['train_sha256']
                or row['official_test_used'] is not False or row['runtime_sha256'] != runtime
                or row['status'] not in ('complete', 'incomplete')
                or any(row[key] != value for key, value in expected.items())):
            raise ValueError('Search receipt differs from the sealed TRAIN, graph profile or runtime')
        states.append(dict(seed=row['seed'], status=row['status'], sha256=digest(canonical_bytes(row))))
        if row['status'] == 'incomplete':
            continue
        winner = row['winner']
        graph = parse_tsc_graph(winner['graph'])
        loss = winner['loss']
        if (not _matches_budget(row) or graph.key != winner['graph_sha256']
                or type(loss) not in (int, float) or not isfinite(loss) or not 0 <= loss <= 1):
            raise ValueError('Winner does not satisfy the completed search protocol')
        finals.append(dict(**winner, seed=row['seed'], recipes=row['recipes'],
                           device=row['accelerator']['device'], classes=row['classes']))
    return dict(**entry, searches=states,
                choice=min(finals, key=lambda value: (value['loss'], value['seed'], value['graph_sha256']),
                           default=None))


def freeze_plan(seal, read_search, runtime, *, archive_allowlist=None, allowlist_sha256=None):
    """Freeze winners without a TEST argument or effect."""
    if (seal['official_test_used'] is not False or seal['preprocessing'] != PREPROCESSING
            or seal['variable_length'] != VARIABLE_LENGTH):
        raise ValueError('Expected the sealed official UCR TRAIN bundle')
    archived = None
    if archive_allowlist is not None or allowlist_sha256 is not None:
        archived = _archive_receipts(archive_allowlist, allowlist_sha256, seal, runtime)
    entries = seal['datasets']
    found = set()
    decisions = []
    for entry in entries:
        name = entry['dataset']
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9]*', name) or name in found:
            raise ValueError('Invalid or duplicate UCR dataset name')
        found.add(name)
        expected_method = checked_dataset_method(entry)
        if expected_method == '1nn_euclidean':
            decisions.append(dict(**entry, searches=[], choice=None))
        elif archived is None:
            decisions.append(_choice(entry, tuple(read_search(name, seed) for seed in SEEDS), runtime))
        elif name not in archived:
            decisions.append(dict(**entry, searches=[], choice=None, reason='not_in_approved_archive'))
        else:
            row = read_search(name, 42)
            approved = archived[name]
            if digest(canonical_bytes(row)) != approved['receipt_sha256']:
                raise ValueError(f'The archived search differs from the approved receipt: {name}')
            decisions.append(_choice(entry, (row,), approved['search_runtime_sha256'], seeds=(42,)))
    if not decisions:
        raise ValueError('No UCR datasets in the seal')
    payload = dict(version=FREEZE_VERSION, official_test_used=False, runtime_sha256=runtime,
                   archive_sha256=seal['archive_sha256'], seal_sha256=digest(canonical_bytes(seal)),
                   decisions=decisions)
    if archived is not None:
        payload.update(version=SINGLE_SEED_FREEZE, archive_allowlist_sha256=allowlist_sha256)
    return dict(payload=payload, sha256=digest(canonical_bytes(payload)))


def checked_freeze(record, expected, seal, runtime):
    payload = record['payload']
    version = payload['version']
    if (version not in (FREEZE_VERSION, SINGLE_SEED_FREEZE)
            or (version == SINGLE_SEED_FREEZE and not _is_digest(payload.get('archive_allowlist_sha256')))
            or payload['official_test_used'] is not False
            or payload['runtime_sha256'] != runtime or payload['seal_sha256'] != digest(canonical_bytes(seal))
            or payload['archive_sha256'] != seal['archive_sha256']
            or digest(canonical_bytes(payload)) != record['sha256'] or record['sha256'] != expected):
        raise ValueError('The approved pre-TEST freeze or runtime does not match')
    return payload


def _labels_metrics(target, prediction):
    return dict(accuracy=float(accuracy_score(target, prediction)),
                balanced_accuracy=float(balanced_accuracy_score(target, prediction)),
                f1_macro=float(f1_score(target, prediction, average='macro', zero_division=0)))


def score_locked(decision, train, metadata, read_test, *, evaluate=evaluate_tsc):
    """Score one checked decision. The caller must verify the freeze and archive first."""
    choice, method = decision['choice'], decision['method']
    if choice is None and method == 'evolution':
        return dict(dataset=decision['dataset'], status='not_evaluated',
                    reason=decision.get('reason', 'no_completed_search'),
                    official_test_used=False)
    classes = tuple(metadata['classes'])
    if (train.dataset != decision['dataset'] or metadata['train_sha256'] != decision['train_sha256']
            or decision['source_rows'] != len(train.rows) or not np.array_equal(train.rows, np.arange(len(train.rows)))
            or set(train.target) != set(classes)):
        raise ValueError('The sealed panel does not match the complete official TRAIN')
    graph, recipes = None, {}
    if choice is not None:
        graph = parse_tsc_graph(choice['graph'])
        if graph.key != choice['graph_sha256'] or tuple(choice['classes']) != classes:
            raise ValueError('The frozen graph or class order differs from TRAIN')
        recipes = {name: TrainingHyperparameters(**row) for name, row in choice['recipes'].items()}
    test, test_digest = read_test()
    if (test.dataset != train.dataset or not set(test.target).issubset(classes)
            or not np.array_equal(test.rows, np.arange(len(train.rows), len(train.rows) + len(test.rows)))
            or train.features.shape[1:] != test.features.shape[1:]):
        raise ValueError('Official TEST has incompatible shape, keys or labels')
    if method == '1nn_euclidean':
        nearest = pairwise_distances_argmin(test.features[:, 0], train.features[:, 0])
        metrics = _labels_metrics(test.target, train.target[nearest])
        training = []
    else:
        fold = ValidationFold(train, test, tuple(metadata['final_epoch_validation']),
                              tuple(metadata['final_epoch_fit']))
        evaluation = evaluate(EvaluationTask(graph.key, choice['seed']),
                              TscJob(graph, (fold,), classes, recipes, choice['device']))
        row, = evaluation['folds']
        if row['keys'] != test.rows.tolist():
            raise ValueError('The prediction keys differ from the official test order')
        metrics = {key: row[key] for key in _METRICS}
        if 'log_loss' in row:
            loss = row['log_loss']
            if not isfinite(loss) or loss < 0:
                raise ValueError('The evaluation returned an invalid log loss')
            metrics['log_loss'] = float(loss)
        training = row['training']
    return dict(dataset=train.dataset, status='scored', official_test_used=True, test_sha256=test_digest,
                test_objects=len(test.rows), method=method, graph_id=None if graph is None else graph.key,
                seed=None if choice is None else choice['seed'], metrics=metrics, training=training)


def compare_accuracy(receipts, reference):
    data = {}
    with reference.open(encoding='utf-8', newline='') as file:
        for row in csv.DictReader(file):
            if (row['metric_name'] != 'accuracy' or row['split_protocol'] != 'standard_ucr'
                    or row['paper_table'] not in ('18', '19')):
                continue
            methods = data.setdefault(row['dataset_name'], {})
            score = float(row['metric_value'])
            if row['model_name'] in methods or not 0 <= score <= 1:
                raise ValueError('Duplicate or invalid published accuracy')
            methods[row['model_name']] = score
    comparison = []
    for row in receipts:
        if row['status'] != 'scored':
            continue
        methods = data.get(row['dataset'], {})
        if 'Mantis' not in methods:
            comparison.append(dict(dataset=row['dataset'], status='no_published_match'))
            continue
        actual = row['metrics']['accuracy']
        best = max(methods.values())
        comparison.append(dict(dataset=row['dataset'], method=row['method'], accuracy=actual, mantis=methods['Mantis'],
                               best_in_article=best, best_models=sorted(k for k, v in methods.items() if v == best),
                               delta_mantis=actual - methods['Mantis'], delta_best=actual - best))
    return comparison


def _checked_score(row, decision, freeze_hash):
    if isinstance(row, dict) and row.get('dataset') == decision['dataset'] and row.get('freeze_sha256') == freeze_hash:
        choice, method = decision['choice'], checked_dataset_method(decision)
        if method == 'evolution' and choice is None:
            if (row.get('status') == 'not_evaluated' and row.get('official_test_used') is False
                    and row.get('reason') == decision.get('reason', 'no_completed_search')
                    and not {'metrics', 'test_sha256', 'seed', 'graph_id'} & row.keys()):
                return row
        elif (row.get('status') == 'scored' and row.get('official_test_used') is True
              and row.get('method') == method and 'graph_id' in row and 'seed' in row
              and row['graph_id'] == (None if choice is None else choice['graph_sha256'])
              and row['seed'] == (None if choice is None else choice['seed'])
              and (choice is None or type(row['seed']) is int)
              and _is_digest(row.get('test_sha256')) and type(row.get('test_objects')) is int
              and row['test_objects'] > 0):
            metrics = row.get('metrics')
            if isinstance(metrics, dict) and set(metrics).difference(('log_loss',)) == set(_METRICS):
                loss = metrics.get('log_loss', 0.)
                if (type(loss) in (int, float) and isfinite(loss) and loss >= 0
                        and all(type(metrics[key]) in (int, float) and isfinite(metrics[key])
                                and 0 <= metrics[key] <= 1 for key in _METRICS)):
                    return row
    raise ValueError('An existing evaluation differs from the frozen winner')


def score_archive(bundle, output, archive_path, record, expected, seal, runtime):
    payload = checked_freeze(record, expected, seal, runtime)
    test_output = output / 'official_test'
    results, pending = {}, []
    for decision in payload['decisions']:
        name = decision['dataset']
        path = test_output / f'{name}.json'
        if path.exists():
            results[name] = _checked_score(read_record(path), decision, expected)
        else:
            pending.append((name, path, decision))
    if hash_archive(archive_path) != payload['archive_sha256']:
        raise ValueError('The archive differs from the sealed UCR release')
    cached = {name: row['test_sha256'] for name, row in results.items() if row['status'] == 'scored'}
    if cached or pending:
        with ZipFile(archive_path) as archive:
            for name, test_sha256 in cached.items():
                if hash_test_member(archive, name) != test_sha256:
                    raise ValueError(f'{name}: an existing evaluation differs from the official TEST member')
            if pending:
                test_output.mkdir(exist_ok=True)
            for name, path, decision in pending:
                train, metadata = read_development(bundle / name / 'development', decision['development'])
                row = score_locked(decision, train, metadata,
                                   lambda: load_test(archive, name, metadata['raw_length'], len(train.rows)))
                row['freeze_sha256'] = expected
                _checked_score(row, decision, expected)
                write_record(path, row)
                results[name] = row
    return [results[decision['dataset']] for decision in payload['decisions']]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'score'))
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--freeze-sha256')
    parser.add_argument('--archive-allowlist', type=Path)
    parser.add_argument('--allowlist-sha256')
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args(argv)
    if (args.archive_allowlist is None) != (args.allowlist_sha256 is None):
        parser.error('An archive allowlist and its approved digest must be supplied together')
    if args.action == 'score' and args.archive_allowlist is not None:
        parser.error('An archive allowlist is used only when freezing the winners')
    seal = read_record(args.bundle / 'seal.json')
    runtime = runtime_revision()
    args.output.mkdir(parents=True, exist_ok=True)
    freeze = args.output / 'frozen-winners.json'
    with FileLock(str(args.output / 'campaign.lock'), timeout=0):
        if args.action == 'freeze':
            allowlist = read_record(args.archive_allowlist) if args.archive_allowlist else None
            record = freeze_plan(seal, lambda name, seed: read_record(
                args.output / 'search' / name / str(seed) / 'search.json'), runtime,
                archive_allowlist=allowlist, allowlist_sha256=args.allowlist_sha256)
            if freeze.exists() and read_record(freeze) != record:
                raise ValueError('The freeze already exists with a different decision')
            if not freeze.exists():
                write_record(freeze, record)
            print(record['sha256'])
        else:
            if args.archive is None or not args.freeze_sha256:
                parser.error('Scoring requires the approved freeze digest and the official archive')
            rows = score_archive(args.bundle, args.output, args.archive, read_record(freeze),
                                 args.freeze_sha256, seal, runtime)
            if args.reference:
                write_record(args.output / 'article-comparison.json', compare_accuracy(rows, args.reference))


if __name__ == '__main__':
    main()
