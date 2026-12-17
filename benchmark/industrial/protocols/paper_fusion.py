"""Compare fusion methods on one pinned OOF artifact, without running branch models."""

from pathlib import PurePosixPath

import numpy as np

from ..experiments.supervised_pilot.late_fusion import _class_metrics, _rmse, combine_predictions
from .assets import LocalAsset, read_checked_asset
from .json_io import parse_protocol_json
from .paper import identity
from .paper_fusion_artifact import ROLE, bind_predictions, check_plan
from .schema import ProtocolError


_METHODS = {
    'tsc': ('mean', 'log_pool', 'weighted_mean', 'logistic'),
    'tser': ('mean', 'weighted_mean', 'ridge'),
    'tsf': ('mean', 'ridge'),
}
_FIXED = ('mean', 'log_pool')


def _predictions(task, classes, fit, fit_target, score):
    results = {}
    for method in _METHODS[task]:
        training = {} if method in _FIXED else dict(train=fit, target=fit_target)
        values, params = combine_predictions(method, score, classes=classes, **training)
        expected = (len(score), len(classes)) if classes else (len(score),)
        if values.shape != expected or not np.isfinite(values).all():
            raise ProtocolError(f'{method}: invalid combined prediction')
        results[method] = values, params
    return results


def _metrics(target, output, classes):
    if classes:
        return _class_metrics(target, output, classes)
    return dict(rmse=_rmse(target, output), mae=float(np.abs(target - output).mean()))


def _compare(plan, pin, artifact, source):
    values = bind_predictions(plan, pin, artifact)
    results = {}
    try:
        with np.errstate(over='raise', invalid='raise'):
            predictions = _predictions(plan.task, plan.classes, values.fit, values.fit_target, values.score)
            for name, (output, params) in predictions.items():
                metrics = _metrics(values.score_target, output, plan.classes)
                results[name] = dict(predictions=output.tolist(), selected_params=params, metrics=metrics)
                if plan.task == 'tsf':
                    results[name]['absolute_error_by_step'] = np.abs(values.score_target - output).tolist()
    except FloatingPointError as error:
        raise ProtocolError('Fusion arithmetic did not produce finite metrics and predictions') from error
    control = results['mean']['metrics']
    for row in results.values():
        row['delta_vs_mean'] = {name: value - control[name] for name, value in row['metrics'].items()}
    return dict(question='Q-FUSION', role=ROLE, task=plan.task, dataset=plan.dataset,
                plan_sha256=pin, artifact_sha256=identity(artifact), sources=source, branches=plan.branches,
                classes=plan.classes, tuning_keys=tuple(block.keys for block in plan.tuning),
                assessment_keys=plan.assessment.keys, paired_rows=len(plan.assessment.keys), methods=results)


def compare(plan, plan_sha256, artifact):
    """Compare already loaded records; call compare_saved to verify the file bytes too."""
    checked = check_plan(plan, plan_sha256)
    source = {key: plan[key] for key in ('train_sha256', 'split_sha256', 'producer_sha256')}
    return _compare(checked, plan_sha256, artifact, source)


def compare_saved(root, asset, plan, plan_sha256):
    """Load only the declared and independently hashed fusion-oof.json artifact."""
    checked = check_plan(plan, plan_sha256)
    if not isinstance(asset, LocalAsset) or PurePosixPath(asset.path).name != 'fusion-oof.json':
        raise ProtocolError('Expected a pinned local fusion-oof.json artifact')
    _, payload = read_checked_asset(root, asset)
    artifact = parse_protocol_json(payload.decode('utf-8'))
    source = {key: plan[key] for key in ('train_sha256', 'split_sha256', 'producer_sha256')}
    return _compare(checked, plan_sha256, artifact, dict(**source, file_sha256=asset.sha256))
