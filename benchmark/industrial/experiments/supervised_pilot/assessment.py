"""Independent control prediction after a complete, hash-bound search."""

from io import BytesIO
import json

import numpy as np

from .data import LocalAsset, Panel, _snapshot, canonical_bytes, digest, read_development
from .execution import _batch, read_record, write_record
from benchmark.industrial.experiments.supervised_pilot.protocol import search_space_version
from .runtime import Job, ValidationFold, evaluate
from benchmark.industrial.experiments.supervised_pilot.space import (
    MINIROCKET_LOGREG, MINIROCKET_RIDGE, QUANTILE_LOGREG, QUANTILE_RIDGE, RQA_LOGREG, Branch, parse_graph,
)
from benchmark.industrial.experiments.supervised_pilot.training import TrainingHyperparameters


_TSC_CONTROLS = (
    ('minirocket_logreg', MINIROCKET_LOGREG),
    ('quantile_logreg', QUANTILE_LOGREG),
    ('rqa_logreg', RQA_LOGREG),
    ('cnn2d', ('recurrence_image', 'cnn2d_classifier')),
    ('inception', ('tsc_inception',)),
    ('resnet', ('tsc_resnet',)),
)
_TSER_CONTROLS = (
    ('quantile_ridge', QUANTILE_RIDGE),
    ('minirocket_ridge', MINIROCKET_RIDGE),
    ('cnn2d', ('recurrence_image', 'cnn2d_regressor')),
    ('inception', ('tser_inception',)),
    ('resnet', ('tser_resnet',)),
)


def assess(data, output, record, recipe_decision, budget):
    from dataclasses import asdict
    import os
    from time import time
    from fedot_ind.core.optimizer.evaluation.dask_config import DaskExecutionConfig
    from fedot_ind.core.optimizer.evaluation.dask_executor import DaskEvaluationSession

    result = read_record(output / 'search.json')
    if (result['status'] != 'complete' or result['development_sha256'] != record['development']
            or result['recipes_sha256'] != digest(canonical_bytes(recipe_decision))):
        raise ValueError('Assessment requires a complete search on the same prepared inputs')
    winner = parse_graph(result['winner']['graph'])
    regression = winner.regression
    search_space = search_space_version(regression=regression)
    if result.get('search_space') != search_space:
        task = 'TSER' if regression else 'TSC'
        raise ValueError(f'Assessment requires the current {task} search space')
    if result['winner']['graph_sha256'] != winner.key:
        raise ValueError('The chosen graph changed after search')
    dev, description = read_development(data / 'development', record['development'])
    _, raw = _snapshot(data / 'assessment', LocalAsset('receipt.json', record['assessment']))
    receipt = json.loads(raw)
    if (receipt['role'] != 'assessment' or receipt['dataset'] != dev.dataset
            or receipt['train_sha256'] != description['train_sha256']
            or receipt['split_sha256'] != description['split_sha256']):
        raise ValueError('The assessment receipt does not match development')
    _, raw = _snapshot(data / 'assessment', LocalAsset('panel.npz', receipt['panel_sha256']))
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        external = Panel(dev.dataset, archive['rows'], archive['features'], archive['target'])
    if tuple(external.rows) != tuple(receipt['assessment']) or np.intersect1d(external.rows, dev.rows).size:
        raise ValueError('Assessment object keys do not match the seal or overlap development')
    controls = _TSER_CONTROLS if regression else _TSC_CONTROLS
    models = (('winner', winner), *((label, Branch(operations)) for label, operations in controls))
    fold = (ValidationFold(dev, external, tuple(description['final_epoch_validation'])),)
    classes = tuple(description['classes'])
    recipes = {family: TrainingHyperparameters(**params) for family, params in recipe_decision['recipes'].items()}
    jobs = tuple((label, Job(model, fold, classes, recipes, 'cuda:0')) for label, model in models)
    target = output / 'assessment.json'
    if target.exists():
        raise FileExistsError(target)
    deadline = float(os.environ.get('INDUSTRIAL_SEARCH_DEADLINE_UNIX', time() + budget.search_seconds))
    attempts = []
    with DaskEvaluationSession(2, DaskExecutionConfig()) as session:
        rows = _batch(session, jobs, budget, result['seed'], deadline, evaluate, attempts)
    if regression:
        from .regression import score_regression
        mean = np.repeat(dev.target.mean(), len(external.rows))
        baseline = dict(**score_regression(external, external.rows, mean), keys=external.rows.tolist(),
                        predictions=mean.tolist())
    else:
        baseline = None
    report = dict(results=[asdict(row) for row in rows], attempts=[asdict(item) for item in attempts],
                  official_test_used=False, assessment_sha256=record['assessment'],
                  search_space=search_space, graph_sha256=winner.key, train_mean_baseline=baseline)
    write_record(target, report)
    return 0 if all(row.status.value == 'succeeded' for row in rows) else 1
