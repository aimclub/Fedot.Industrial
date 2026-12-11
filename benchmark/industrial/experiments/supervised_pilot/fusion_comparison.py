"""Compare prediction combiners on a fixed graph and a sealed TRAIN holdout."""

import argparse
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask

from ...protocols.schema import ProtocolError
from .data import canonical_bytes, digest, read_assessment, read_development
from .execution import _folds, read_record, write_record
from .late_fusion import BranchView, evaluate_fusion
from .protocol import TSC_VERSION, TSER_VERSION
from .runtime import Job, ValidationFold, evaluate
from .space import NEURAL, initial, parse_graph
from .training import TrainingHyperparameters


def _branch_key(branch):
    return digest(canonical_bytes(asdict(branch)))


def _views(graph, fold, recipes, classes, device, seed):
    views = []
    for branch in graph.branches:
        key = _branch_key(branch)
        job = Job(branch, (fold,), classes, recipes, device)
        row, = evaluate(EvaluationTask(key, seed), job)['folds']
        if branch.head in NEURAL and (not row['training'] or row['training'][0]['device'] != device):
            raise RuntimeError('Neural branch did not train on the specified device')
        field = 'probabilities' if classes else 'predictions'
        views.append(BranchView(key, classes, tuple(map(int, fold.fit.rows)), tuple(row['keys']),
                                np.asarray(row[field])))
    return tuple(views)


def _pack_views(views):
    return [dict(branch=view.branch, classes=view.classes, fitted=view.fitted, predicted=view.predicted,
                 values=view.values.tolist()) for view in views]


def _unpack_views(records):
    return tuple(BranchView(row['branch'], tuple(row['classes']), tuple(row['fitted']), tuple(row['predicted']),
                            row['values']) for row in records)


def _check_views(views, branches, fit, score):
    if tuple(view.branch for view in views) != branches:
        raise ValueError('Saved predictions do not match the ordered graph branches')
    if any((view.fitted, view.predicted) != (fit, score) for view in views):
        raise ValueError('Prediction object order or fold roles differ from the sealed split')


def compare(bundle, dataset, output, *, graph=None, recipes=None, seed=42, device='cpu', reuse_predictions=None):
    if output.exists():
        raise FileExistsError(output)
    seal = read_record(bundle / 'seal.json')
    if seal.get('official_test_used') is not False or seal['protocol'] not in (TSC_VERSION, TSER_VERSION):
        raise ValueError('A compatible TRAIN-only split is required')
    regression = seal['protocol'] == TSER_VERSION
    dataset_row, = (record for record in seal['datasets'] if record['dataset'] == dataset)
    origin = bundle / dataset
    development, description = read_development(origin / 'development', dataset_row['development'])
    if development.dataset != dataset:
        raise ProtocolError(f'Development receipt names {development.dataset!r}, expected {dataset!r}')
    classes = tuple(description['classes'])
    graph = initial(regression=regression)[-1] if graph is None else graph
    if len(graph.branches) < 2 or graph.regression != regression:
        raise ValueError('The frozen graph must have multiple branches for the same task')
    decision = {'development_sha256': dataset_row['development'], 'recipes': {}} if recipes is None else recipes
    if decision['development_sha256'] != dataset_row['development']:
        raise ValueError('Training recipes do not match the development receipt')
    fitted_recipes = {key: TrainingHyperparameters(**value) for key, value in decision['recipes'].items()}
    if graph.requires_cuda and (device != 'cuda:0' or any(branch.head not in fitted_recipes for branch in graph.branches
                                                          if branch.head in NEURAL)):
        raise ValueError('A neural branch requires CUDA and a frozen training recipe')

    identity = dict(dataset=dataset, task=seal['protocol'], seed=seed, device=device, graph_sha256=graph.key,
                    development_sha256=dataset_row['development'], assessment_sha256=dataset_row['assessment'],
                    recipes_sha256=digest(canonical_bytes(decision)), official_test_used=False)
    if reuse_predictions is None:
        started = perf_counter()
        folds = tuple(_views(graph, fold, fitted_recipes, classes, device, seed)
                      for fold in _folds(development, description))
    else:
        saved = read_record(reuse_predictions)
        if saved.get('official_test_used') is not False or any(saved.get(key) != value
                                                               for key, value in identity.items()):
            raise ValueError('Saved predictions do not match the TRAIN comparison inputs')
        payload = saved.get('branch_predictions')
        if not isinstance(payload, dict) or saved.get('branch_predictions_sha256') != digest(canonical_bytes(payload)):
            raise ValueError('Missing saved branch predictions or invalid prediction checksum')
        folds = tuple(_unpack_views(rows) for rows in payload['oof'])
        controls = _unpack_views(payload['assessment'])
        elapsed = saved.get('branches_seconds')
        if type(elapsed) not in (float, int) or not isfinite(elapsed) or elapsed < 0:
            raise ValueError('Invalid saved branch preparation time')

    holdout = read_assessment(origin / 'assessment', dataset_row['assessment'], development, description)
    if reuse_predictions is None:
        final = ValidationFold(development, holdout, tuple(description['final_epoch_validation']))
        controls = _views(graph, final, fitted_recipes, classes, device, seed)
        elapsed = perf_counter() - started

    branches = tuple(_branch_key(branch) for branch in graph.branches)
    if len(folds) != len(description['inner']):
        raise ValueError('Predictions do not cover the sealed inner folds')
    for views, fold in zip(folds, description['inner']):
        _check_views(views, branches, tuple(fold['fit']), tuple(fold['score']))
    _check_views(controls, branches, tuple(development.rows), tuple(holdout.rows))
    report = evaluate_fusion(folds, controls, development=development, holdout=holdout, classes=classes)
    payload = dict(oof=[_pack_views(views) for views in folds], assessment=_pack_views(controls))
    report.update(identity, graph=asdict(graph), branches_seconds=elapsed, branch_predictions=payload,
                  branch_predictions_sha256=digest(canonical_bytes(payload)),
                  reused_branch_predictions=reuse_predictions is not None)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_record(output, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--graph', type=Path)
    parser.add_argument('--recipes', type=Path)
    parser.add_argument('--reuse-predictions', type=Path, help='Read branch predictions from a previous comparison')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cpu')
    args = parser.parse_args(argv)
    compare(args.bundle, args.dataset, args.output, seed=args.seed, device=args.device,
            reuse_predictions=args.reuse_predictions,
            graph=parse_graph(read_record(args.graph)) if args.graph else None,
            recipes=read_record(args.recipes) if args.recipes else None)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
