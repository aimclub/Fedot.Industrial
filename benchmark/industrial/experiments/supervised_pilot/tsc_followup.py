"""Plan, run and score a sealed four-way TSC finalization comparison."""

import argparse
import csv
from dataclasses import asdict, replace
from pathlib import Path
from zipfile import ZipFile

from filelock import FileLock

from .data import canonical_bytes, digest, read_development
from .execution import read_record, write_record
from .search_journal import runtime_revision
from .tsc_continuation import PLAN as CONTINUATION_PLAN
from .tsc_continuation import checked_payload, continuation_result, seal_record, _write_or_check
from .tsc_followup_trials import TrialPolicy, TrialStore, finalize_case
from .tsc_runtime_v3 import evaluate_tsc
from .tsc_space_v3 import VERSION as GRAPH_VERSION, parse_tsc_graph
from .tsc_tuning import GRID_VERSION, parse_tsc_recipe
from .tsc_v3_official import _matches_budget, checked_dataset_method, compare_accuracy, score_locked
from .tsc_v3_ucr import PREPROCESSING, VARIABLE_LENGTH, hash_archive, hash_test_member, load_test

MANIFEST = 'tsc_followup_manifest@1'
PLAN = 'tsc_followup_plan@1'
FREEZE = 'tsc_followup_freeze@1'
KNOWN_SCORED = frozenset(
    'ACSF1 Adiac AllGestureWiimoteX AllGestureWiimoteY AllGestureWiimoteZ ArrowHead BME Beef BeetleFly '
    'BirdChicken CBF Car Chinatown ChlorineConcentration CinCECGTorso Coffee Computers'.split())
# Admission requires a reviewed inventory of previous TEST access. The old
# intermediate report is a lower bound, not proof that its complement is unused.
APPROVED_CONFIRMATORY_COHORTS: dict[str, frozenset[str]] = {}
VARIANTS = ('A', 'B', 'C', 'D')


def _key(value):
    return digest(canonical_bytes(value))


def _read_receipt(path, entry, expected):
    receipt = read_record(path)
    if (_key(receipt) != expected or receipt['dataset'] != entry['dataset']
            or receipt['seed'] != 42 or receipt['status'] != 'complete'
            or receipt['official_test_used'] is not False or receipt['graph_version'] != GRAPH_VERSION
            or receipt['development_sha256'] != entry['development']
            or receipt['train_sha256'] != entry['train_sha256'] or not _matches_budget(receipt)):
        raise ValueError(f'Incompatible completed TRAIN search: {entry["dataset"]}')
    winner = receipt['winner']
    if (parse_tsc_graph(winner['graph']).key != winner['graph_sha256']
            or type(winner['loss']) not in (int, float) or not 0 <= winner['loss'] <= 1):
        raise ValueError('Saved winner is not a valid TSC candidate')
    return receipt


def _case(row, entries, paths):
    base_keys = {'dataset', 'search', 'search_sha256'}
    extended_keys = {'continued', 'continued_sha256', 'continuation', 'continuation_sha256'}
    if type(row) is not dict or set(row) not in (base_keys, base_keys | extended_keys):
        raise ValueError('An original search is required; continuation requires both linked records')
    entry = entries[row['dataset']]
    if checked_dataset_method(entry) != 'evolution':
        raise ValueError('Fixed non-evolutionary baselines do not belong in this comparison')
    original = _read_receipt(paths / row['search'], entry, row['search_sha256'])
    if original['generations'] != 30:
        raise ValueError('The comparison starts at 30 completed generations')
    result = dict(entry=entry, source=original, source_sha256=row['search_sha256'])
    if 'continued' not in row:
        return result
    extended_path = paths / row['continued']
    extended = _read_receipt(extended_path, entry, row['continued_sha256'])
    link = checked_payload(read_record(paths / row['continuation']), row['continuation_sha256'])
    stable = ('seed', 'classes', 'recipes', 'accelerator', 'space', 'population', 'elites')
    if (link['version'] != CONTINUATION_PLAN or link['source_receipt_sha256'] != row['search_sha256']
            or link['runtime'] != extended['runtime_sha256'] or link['source_runtime'] != original['runtime_sha256']
            or link['dataset'] != entry['dataset'] or link['from_generation'] != 30
            or link['through_generation'] != extended['generations'] or extended['generations'] != 40
            or (link['reused'], link['new_evaluations']) != (250, 80)
            or any(original[key] != extended[key] for key in stable)):
        raise ValueError('The second receipt is not a comparable 30+10 continuation')
    restored = continuation_result(link, row['continuation_sha256'], extended)
    proof = extended_path.with_name('continuation-result.json')
    if not proof.is_file() or read_record(proof) != restored:
        raise ValueError('The extended receipt has no matching continuation proof')
    old, new = original['winner'], extended['winner']
    if (new['loss'], new['graph_sha256']) > (old['loss'], old['graph_sha256']):
        raise ValueError('The extended search lost the best candidate of its original prefix')
    return dict(result, continued=extended, continued_sha256=row['continued_sha256'],
                continuation_sha256=row['continuation_sha256'])


def _check_seal(seal):
    if (seal['official_test_used'] is not False or seal['preprocessing'] != PREPROCESSING
            or seal['variable_length'] != VARIABLE_LENGTH or not seal['datasets']):
        raise ValueError('An official UCR TRAIN seal is required')


def _check_confirmatory(archive_sha256, names, exclusions):
    if names & (KNOWN_SCORED | set(exclusions)):
        raise ValueError('A known TEST result cannot enter a confirmatory cohort')
    reserved = APPROVED_CONFIRMATORY_COHORTS.get(archive_sha256, frozenset())
    if not names or not names.issubset(reserved):
        raise ValueError('An approved confirmatory cohort is required for this archive and these datasets')


def build_plan(manifest, paths, seal, runtime):
    _check_seal(seal)
    if (type(manifest) is not dict or set(manifest) != {'version', 'mode', 'policy', 'cases', 'excluded_test_datasets'}
            or manifest['version'] != MANIFEST or manifest['mode'] not in ('technical', 'confirmatory')):
        raise ValueError('Invalid follow-up manifest')
    rows, additional = manifest['cases'], manifest['excluded_test_datasets']
    if (type(rows) is not list or not rows or type(additional) is not list
            or any(type(name) is not str for name in additional)):
        raise ValueError('An explicit cohort and TEST exclusion list are required')
    entries = {item['dataset']: item for item in seal['datasets']}
    if len(entries) != len(seal['datasets']):
        raise ValueError('Duplicate datasets in the TRAIN seal')
    cases = tuple(_case(row, entries, Path(paths)) for row in rows)
    names = {case['entry']['dataset'] for case in cases}
    exclusions = KNOWN_SCORED | set(additional)
    if len(names) != len(cases):
        raise ValueError('Duplicate dataset in the follow-up cohort')
    if manifest['mode'] == 'confirmatory':
        _check_confirmatory(seal['archive_sha256'], names, exclusions)
    policy = TrialPolicy.from_record(manifest['policy'])
    return seal_record(dict(version=PLAN, mode=manifest['mode'], runtime=runtime, policy=asdict(policy),
                            grid=GRID_VERSION, train_seal_sha256=_key(seal), archive_sha256=seal['archive_sha256'],
                            excluded_test_datasets=sorted(exclusions), cases=cases, official_test_used=False))


def _check_plan(record, expected, seal, runtime):
    data = checked_payload(record, expected)
    _check_seal(seal)
    if (data['version'] != PLAN or data['runtime'] != runtime or data['grid'] != GRID_VERSION
            or data['train_seal_sha256'] != _key(seal) or data['archive_sha256'] != seal['archive_sha256']
            or data['official_test_used'] is not False or data['mode'] not in ('technical', 'confirmatory')):
        raise ValueError('Plan, runtime or TRAIN seal changed')
    return data


def _read_train(bundle, case):
    entry, source = case['entry'], case['source']
    panel, description = read_development(bundle / entry['dataset'] / 'development', entry['development'])
    if (panel.dataset != entry['dataset'] or list(description['classes']) != source['classes']
            or len(panel.rows) != entry['source_rows'] or description['train_sha256'] != entry['train_sha256']):
        raise ValueError('TRAIN object count, labels or provenance differ from the planned search')
    return panel, description


def run_train(data, expected, bundle, output, *, measure=None):
    policy = TrialPolicy.from_record(data['policy'])
    results = []
    for case in data['cases']:
        name = case['entry']['dataset']
        folder = output / 'train' / name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / 'finalization.json'
        candidate = None
        if path.exists():
            saved = read_record(path)
            candidate = checked_payload(saved, saved['sha256'])
            if (candidate['plan_sha256'] != expected or candidate['dataset'] != name
                    or candidate['official_test_used'] is not False
                    or candidate['status'] not in ('complete', 'incomplete')):
                raise ValueError('Saved finalization belongs to another plan')
        if candidate is None or candidate['status'] == 'incomplete':
            panel, description = _read_train(bundle, case)
            store = TrialStore(folder / 'trials', dict(plan_sha256=expected, dataset=name))
            result = finalize_case(case, panel, description, policy, store,
                                   **({} if measure is None else dict(measure=measure)))
            candidate = dict(dataset=name, plan_sha256=expected, official_test_used=False, **result)
            write_record(path, seal_record(candidate))
        results.append(candidate)
    return results


def _verify_variant(item):
    graph = parse_tsc_graph(item['graph'])
    recipe = parse_tsc_recipe(item['node_recipe']).validate(graph)
    if (item['graph_sha256'], item['recipe_sha256']) != (graph.key, recipe.key):
        raise ValueError('Frozen graph and recipe do not match their identifiers')
    return graph, recipe


def build_freeze(data, plan_sha256, output):
    if data['mode'] != 'confirmatory':
        raise ValueError('Technical runs cannot authorize any TEST access')
    _check_confirmatory(data['archive_sha256'], {case['entry']['dataset'] for case in data['cases']},
                        data['excluded_test_datasets'])
    decisions = []
    for case in data['cases']:
        name = case['entry']['dataset']
        saved = read_record(output / 'train' / name / 'finalization.json')
        result = checked_payload(saved, saved['sha256'])
        variants = result['variants']
        expected = {*VARIANTS, 'continued'} if 'continued' in case else set(VARIANTS)
        if (result['dataset'], result['plan_sha256'], result['status'], result['official_test_used']) != (
                name, plan_sha256, 'complete', False) or set(variants) != expected:
            raise ValueError('Cannot freeze an incomplete or unbound decision')
        graphs = {label: _verify_variant(row)[0].key for label, row in variants.items()}
        if (graphs['A'] != case['source']['winner']['graph_sha256'] or graphs['C'] != graphs['A']
                or graphs['B'] != graphs['D'] or ('continued' in case and
                                                  graphs['continued'] != case['continued']['winner']['graph_sha256'])):
            raise ValueError('Frozen variants are not a paired comparison')
        for label in ('A', 'B', 'continued'):
            if label in variants and variants[label]['node_recipe']['overrides']:
                raise ValueError('The control condition cannot contain tuned node settings')
        decisions.append(dict(dataset=name, train_result_sha256=saved['sha256'], variants=variants))
    return seal_record(dict(version=FREEZE, plan_sha256=plan_sha256, official_test_used=False, decisions=decisions))


def _same_decision_score(path, signature):
    row = read_record(path)
    if row['binding'] != signature or row['status'] not in ('scored', 'error'):
        raise ValueError('Cached score is unbound or an earlier TEST attempt was interrupted')
    return row


def _locked_score(path, signature, decision, panel, metadata, get_test, recipe, evaluator, *, member_hash):
    if path.exists():
        row = _same_decision_score(path, signature)
        if row['status'] == 'scored' and row.get('test_sha256') != member_hash():
            raise ValueError('Cached score does not match the official TEST member')
        return row
    write_record(path, dict(status='started', binding=signature))

    def apply_recipe(task, job):
        return evaluator(task, replace(job, recipe=recipe))

    try:
        result = score_locked(decision, panel, metadata, get_test, evaluate=apply_recipe)
        row = dict(result, binding=signature)
    except (TimeoutError, MemoryError, RuntimeError, ValueError) as error:
        row = dict(dataset=decision['dataset'], status='error', reason=type(error).__name__,
                   detail=str(error), binding=signature)
    write_record(path, row)
    return row


def score_test(data, plan_sha256, frozen, expected, bundle, output, archive_path, *, evaluator=evaluate_tsc):
    """Only this action can load TEST; validate the whole freeze before any archive access."""
    payload = checked_payload(frozen, expected)
    rebuilt = build_freeze(data, plan_sha256, output)
    if rebuilt['sha256'] != expected or payload['version'] != FREEZE:
        raise ValueError('The authorized decision no longer matches the TRAIN evidence')
    if hash_archive(archive_path) != data['archive_sha256']:
        raise ValueError('The official archive differs from the TRAIN seal')
    output = output / 'official'
    output.mkdir(exist_ok=True)
    results = []
    with ZipFile(archive_path) as archive:
        for case, assignment in zip(data['cases'], payload['decisions'], strict=True):
            entry, receipt = case['entry'], case['source']
            panel, meta = _read_train(bundle, case)
            name, cached_test, cached_hash = entry['dataset'], None, None

            def get_test():
                nonlocal cached_test
                if cached_test is None:
                    cached_test = load_test(archive, name, meta['raw_length'], len(panel.rows))
                return cached_test

            def member_hash():
                nonlocal cached_hash
                if cached_hash is None:
                    cached_hash = hash_test_member(archive, name)
                return cached_hash

            for label, variant in assignment['variants'].items():
                graph, recipe = _verify_variant(variant)
                signature = dict(freeze_sha256=expected, dataset=name, graph_sha256=graph.key, recipe_sha256=recipe.key)
                path = output / f'{_key(signature)}.json'
                choice = dict(graph=graph.record(), graph_sha256=graph.key, seed=receipt['seed'],
                              classes=receipt['classes'], recipes=receipt['recipes'], device=receipt['accelerator']['device'])
                score = _locked_score(path, signature, dict(entry, choice=choice), panel, meta, get_test,
                                      recipe, evaluator, member_hash=member_hash)
                results.append(dict(score, variant=label, complexity=variant['complexity'],
                                    train_measurement=variant['train_measurement'], reason_selection=variant['kind']))
    return results


def write_comparison(output, rows, reference=None):
    columns = ('dataset', 'variant', 'status', 'accuracy', 'balanced_accuracy', 'f1_macro', 'log_loss', 'nodes',
               'fitted_nodes', 'parameter_count', 'prediction_seconds', 'prediction_objects_per_second',
               'measurement_device', 'timing_warmups', 'timing_repeats', 'evaluation_seconds', 'peak_cuda_reserved_mib',
               'accuracy_delta_A_pp', 'balanced_accuracy_delta_A_pp', 'log_loss_delta_A', 'prediction_delta_A_seconds',
               'mantis', 'best_in_article', 'best_models', 'delta_mantis_pp', 'delta_best_pp', 'reason',
               'reason_selection')
    indexed = {(row['dataset'], row['variant']): row for row in rows}
    timing_columns = ('prediction_seconds', 'evaluation_seconds', 'peak_cuda_reserved_mib',
                      'prediction_objects_per_second', 'measurement_device', 'timing_warmups', 'timing_repeats')
    published = {}
    if reference is not None:
        for variant in dict.fromkeys(row['variant'] for row in rows):
            comparisons = compare_accuracy([row for row in rows if row['variant'] == variant], reference)
            published.update({(row['dataset'], variant): row for row in comparisons})

    def difference(value, baseline, scale=1):
        return (value - baseline) * scale if value is not None and baseline is not None else None

    with (output / 'test-comparison.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            paper = published.get((row['dataset'], row['variant']), {})
            metrics, timing = row.get('metrics', {}), row['train_measurement'] or {}
            base = indexed[(row['dataset'], 'A')]
            base_metrics, base_timing = base.get('metrics', {}), base['train_measurement'] or {}
            writer.writerow(dict(row, **metrics, **row['complexity'], **{key: timing.get(key) for key in timing_columns},
                                 parameter_count=timing.get('parameter_count', 'not_measured'),
                                 mantis=paper.get('mantis'), best_in_article=paper.get('best_in_article'),
                                 best_models='; '.join(paper.get('best_models', ())),
                                 accuracy_delta_A_pp=difference(metrics.get(
                                     'accuracy'), base_metrics.get('accuracy'), 100),
                                 balanced_accuracy_delta_A_pp=difference(
                                     metrics.get('balanced_accuracy'), base_metrics.get('balanced_accuracy'), 100),
                                 log_loss_delta_A=difference(metrics.get('log_loss'), base_metrics.get('log_loss')),
                                 prediction_delta_A_seconds=difference(timing.get('prediction_seconds'),
                                                                       base_timing.get('prediction_seconds')),
                                 delta_mantis_pp=100 * paper['delta_mantis'] if 'delta_mantis' in paper else None,
                                 delta_best_pp=100 * paper['delta_best'] if 'delta_best' in paper else None))
    measures = ('accuracy', 'balanced_accuracy', 'f1_macro')
    pairs = []
    for name in dict.fromkeys(row['dataset'] for row in rows):
        for treatment, control in (('B', 'A'), ('C', 'A'), ('D', 'A'), ('D', 'C'), ('D', 'B'), ('continued', 'A')):
            a, b = indexed.get((name, treatment)), indexed[(name, control)]
            if a is None:
                continue
            ok = a['status'] == b['status'] == 'scored'
            fit_a, fit_b = a['train_measurement'] or {}, b['train_measurement'] or {}
            pairs.append(dict(dataset=name, treatment=treatment, control=control, complete=ok,
                              quality_delta_pp={k: difference(a['metrics'][k], b['metrics'][k], 100) for k in measures}
                              if ok else {},
                              log_loss_delta=difference(a['metrics'].get('log_loss'), b['metrics'].get('log_loss'))
                              if ok else None,
                              prediction_delta_seconds=difference(fit_a.get('prediction_seconds'),
                                                                  fit_b.get('prediction_seconds')),
                              prediction_delta_objects_per_second=difference(
                                  fit_a.get('prediction_objects_per_second'), fit_b.get('prediction_objects_per_second'))))
    write_record(output / 'paired-summary.json', dict(
        datasets=len({row['dataset'] for row in rows}), scored=sum(row['status'] == 'scored' for row in rows), pairs=pairs))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('plan', 'run', 'freeze', 'score'):
        command = actions.add_parser(name)
        command.add_argument('--bundle', required=True, type=Path)
        command.add_argument('--output', required=True, type=Path)
        if name == 'plan':
            command.add_argument('--manifest', required=True, type=Path)
        else:
            command.add_argument('--plan-sha256', required=True)
        if name == 'score':
            command.add_argument('--freeze-sha256', required=True)
            command.add_argument('--archive', required=True, type=Path)
            command.add_argument('--reference', type=Path)
    args = parser.parse_args(argv)
    if any((path / 'search.json').exists() or (path / 'seed42-campaign-plan.json').exists()
           for path in (args.output.resolve(), *args.output.resolve().parents)):
        parser.error('Write the follow-up outside existing search outputs')
    seal, runtime = read_record(args.bundle / 'seal.json'), runtime_revision()
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / 'followup.lock'), timeout=0):
        plan = args.output / 'plan.json'
        if args.action == 'plan':
            record = build_plan(read_record(args.manifest), args.manifest.parent, seal, runtime)
            _write_or_check(plan, record)
            print(record['sha256'])
            return 0
        data = _check_plan(read_record(plan), args.plan_sha256, seal, runtime)
        frozen = args.output / 'frozen.json'
        if args.action == 'run':
            results = run_train(data, args.plan_sha256, args.bundle, args.output)
            write_record(args.output / 'train-summary.json', dict(plan_sha256=args.plan_sha256, datasets=[
                dict(dataset=row['dataset'], status=row['status'], variants={label: result['kind']
                     for label, result in row['variants'].items()},
                     measured_recipes=len(row['trials'])) for row in results]))
            return 0 if all(row['status'] == 'complete' for row in results) else 1
        if args.action == 'freeze':
            record = build_freeze(data, args.plan_sha256, args.output)
            _write_or_check(frozen, record)
            print(record['sha256'])
            return 0
        rows = score_test(data, args.plan_sha256, read_record(frozen), args.freeze_sha256,
                          args.bundle, args.output, args.archive)
        write_record(args.output / 'test-results.json', rows)
        write_comparison(args.output, rows, args.reference)
        return 0 if all(row['status'] == 'scored' for row in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
