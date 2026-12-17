"""Freeze candidate identities before opening the official benchmark splits."""

from dataclasses import asdict, replace
from time import monotonic

from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask, ExecutionStatus
from fedot_ind.core.optimizer.evaluation.dask_executor import DaskCleanupError

from .dag import parse_dag
from .data import canonical_bytes, digest, read_assessment, read_development
from .execution import read_record, write_record
from .receipt_binding import require_binding
from .runtime import evaluate
from .space import MINIROCKET_LOGREG, MINIROCKET_RIDGE, QUANTILE_LOGREG, QUANTILE_RIDGE, Branch, parse_graph
from .suite_data import combine_official_train, open_official_test
from .suite_search import ARMS, SEEDS, evaluated, model_jobs, recipes
from .suite_structure import MODES, DagJob, _dag_task


def _terminal(path, name):
    source = path / name
    if source.is_file():
        return read_record(source)
    if (path / 'failure.json').is_file():
        return dict(status='failed')
    raise ValueError(f'No terminal receipt for {path.name}: {name}')


def _model(label, kind, graph, seed):
    record = graph.record() if kind == 'dag' else asdict(graph)
    return dict(model=label, kind=kind, graph=record, sha256=digest(canonical_bytes(record)), seed=seed)


def _strongest_branch(assessment, graph, assessment_hash):
    record = assessment.get('strongest')
    if record is None:
        return None
    if (assessment.get('graph_sha256') != graph.key
            or assessment.get('heldout_train_sha256') != assessment_hash
            or assessment.get('official_test_used') is not False):
        raise ValueError('The strongest-branch receipt does not match the winner and held-out TRAIN')
    branch = Branch(tuple(record['operations']), record['parameter'])
    if branch not in graph.branches:
        raise ValueError('The strongest branch is absent from the frozen winner')
    return branch


def _choose(case, root):
    by_seed = {}
    structures = []
    for seed in SEEDS:
        rows = {}
        for arm in ARMS:
            path = root / 'quality' / case.dataset / str(seed) / arm
            row = _terminal(path, 'search.json')
            if row['status'] != 'complete':
                continue
            if (row['seed'] != seed or row['development_sha256'] != case.development
                    or row['official_test_used'] is not False
                    or row['recipes_sha256'] != digest(canonical_bytes(recipes(case)))):
                raise ValueError('Frozen comparator is not bound to current TRAIN data and recipes')
            graph = parse_graph(row['winner']['graph'])
            if graph.key != row['winner']['graph_sha256']:
                raise ValueError('A winner differs from its recorded identity')
            assessment = _terminal(path, 'assessment.json')
            rows[arm] = row, graph, assessment
        if len(rows) == len(ARMS):
            by_seed[seed] = rows
        topology = [_terminal(root / 'structure' / case.dataset / str(seed) / mode, 'result.json')
                    for mode in MODES]
        if all(row['status'] == 'complete' for row in topology):
            if any(row['train_sha256'] != case.development or row['official_test_used'] is not False
                   for row in topology):
                raise ValueError('Topology search does not match the admitted TRAIN data')
            structures.extend(topology)
    controls = ((QUANTILE_RIDGE, MINIROCKET_RIDGE) if case.regression else (QUANTILE_LOGREG, MINIROCKET_LOGREG))
    models = [_model(label, 'branch', Branch(operations), SEEDS[0])
              for label, operations in zip(('quantile', 'minirocket'), controls, strict=True)]
    for arm in ARMS:
        if not by_seed:
            continue
        seed, rows = min(by_seed.items(), key=lambda item: (item[1][arm][0]['winner']['loss'], item[0]))
        _, graph, assessment = rows[arm]
        models.append(_model(arm, 'graph', graph, seed))
        if arm == 'expanded' and len(graph.branches) > 1:
            branch = _strongest_branch(assessment, graph, case.assessment)
            if branch is not None:
                models.append(_model('expanded-strongest-branch', 'branch', branch, seed))
    if structures:
        best = min(structures, key=lambda row: (row['winner']['value']['loss'], row['seed'],
                                                MODES.index(row['mode'])))
        models.append(_model('classical-dag', 'dag', parse_dag(best['winner']['graph']), best['seed']))
    _, receipt = read_development(case.path('development'), case.development)
    return dict(dataset=case.dataset, regression=case.regression, development=case.development,
                train_asset_sha256=receipt['train_sha256'],
                assessment=case.assessment, matched_seeds=sorted(by_seed), models=models, recipes=recipes(case))


def _read_freeze(root, revision):
    record = read_record(root / 'frozen-candidates.json')
    payload = record['payload']
    if (record['sha256'] != digest(canonical_bytes(payload)) or payload['revision'] != revision
            or payload['official_test_used'] is not False):
        raise ValueError('Official evaluation requires the original validated pre-TEST freeze')
    return record


def freeze(cases, root, revision):
    target = root / 'frozen-candidates.json'
    if target.is_file():
        return _read_freeze(root, revision)
    payload = dict(version='supervised-suite-freeze@1', revision=revision, official_test_used=False,
                   quality_revision=read_record(root / 'quality-binding.json')['revision'],
                   structure_revision=read_record(root / 'structure-binding.json')['revision'],
                   cases=[_choose(case, root) for case in cases.values()])
    record = dict(payload=payload, sha256=digest(canonical_bytes(payload)))
    write_record(target, record)
    print(f'Frozen candidate manifest: {record["sha256"]}', flush=True)
    return record


def _read_model(specification):
    raw = specification['graph']
    if digest(canonical_bytes(raw)) != specification['sha256']:
        raise ValueError('Official model does not match the frozen graph fingerprint')
    kind = specification['kind']
    if kind == 'dag':
        return parse_dag(raw)
    return parse_graph(raw) if kind == 'graph' else Branch(tuple(raw['operations']), raw['parameter'])


def check_score_receipt(row, spec, freeze_hash, test_hash):
    fields = ('model', 'kind', 'graph', 'sha256', 'seed')
    message = 'Official result does not match the frozen model or TEST source'
    if not isinstance(spec, dict) or not all(key in spec for key in fields) or not test_hash:
        raise ValueError(message)
    expected = {key: spec[key] for key in fields}
    expected.update(freeze_sha256=freeze_hash, test_sha256=test_hash, official_test_used=True)
    require_binding(row, expected, message)
    result = row.get('result')
    if not isinstance(result, dict) or result.get('status') not in tuple(status.value for status in ExecutionStatus):
        raise ValueError(message)


def _score_models(case, row, test_root, root, freeze_hash, test_identity):
    if (row['development'] != case.development or row['assessment'] != case.assessment
            or row['recipes'] != recipes(case)):
        raise ValueError('Case differs from the frozen TRAIN and recipes')
    prep = tuple((spec, _read_model(spec)) for spec in row['models'])
    remaining = []
    for spec, model in prep:
        path = root / f'{spec["model"]}.json'
        if path.exists():
            check_score_receipt(read_record(path), spec, freeze_hash, test_identity['sha256'])
        else:
            remaining.append((spec, model))
    if not remaining:
        return
    dev, description = read_development(case.path('development'), case.development)
    if description['train_sha256'] != row['train_asset_sha256']:
        raise ValueError('The verified official TRAIN source changed after freezing')
    inside = read_assessment(case.path('assessment'), case.assessment, dev, description)
    train = combine_official_train(dev, inside)
    classes = tuple(description['classes'])
    test, source = open_official_test(case, test_root, classes, len(train.rows))
    if source != test_identity['sha256']:
        raise ValueError('Official TEST bytes changed after the input receipt was prepared')
    if train.features.shape[1:] != test.features.shape[1:]:
        raise ValueError('Official TEST shape differs from TRAIN')
    for spec, model in remaining:
        label = spec['model']
        started = monotonic()
        try:
            if spec['kind'] == 'dag' or label == 'minirocket':
                (_, job), = model_jobs(case, train, description, test, ((label, model),))
                task = EvaluationTask(label, spec['seed'])
                value = (_dag_task(task, DagJob(model, job.folds, classes)) if spec['kind'] == 'dag'
                         else evaluate(task, replace(job, device='cpu')))
                result = dict(status='succeeded', value=value)
            else:
                report = evaluated(model_jobs(case, train, description, test, ((label, model),)), spec['seed'])
                result, = report['results']
        except DaskCleanupError:
            raise
        except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
            result = dict(status='failed', error=dict(error_type=type(exc).__name__, message=str(exc)))
        write_record(root / f'{label}.json', dict(**spec, result=result, official_test_used=True,
                                                  train_rows=len(train.rows), test_rows=len(test.rows),
                                                  freeze_sha256=freeze_hash, test_sha256=source,
                                                  test_target=test.target.tolist(), elapsed=monotonic() - started))
        print(f'{case.dataset}/{label}: official TEST {result["status"]}', flush=True)


def score_official(cases, root, test_root, revision):
    record = _read_freeze(root, revision)
    test_receipt = read_record(test_root / 'test-sources.json')
    if test_receipt['freeze_sha256'] != record['sha256']:
        raise ValueError('Official TEST inputs belong to another freeze')
    for row in record['payload']['cases']:
        case = cases[row['dataset']]
        target = root / 'official' / case.dataset
        target.mkdir(parents=True, exist_ok=True)
        try:
            _score_models(case, row, test_root, target, record['sha256'], test_receipt['assets'][case.dataset])
        except DaskCleanupError:
            raise
        except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
            write_record(target / 'failure.json', dict(kind=type(exc).__name__, detail=str(exc)))
            print(f'{case.dataset}: official data unavailable: {exc}', flush=True)
