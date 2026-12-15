"""Evaluate one admitted graph against one or more sealed development folds."""

from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass, replace
from functools import partial
from typing import Generic, TypeVar

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from .branch_cache import BranchCache
from .data import Panel, canonical_bytes, digest
from .late_fusion import BranchView, combine_out_of_fold, combine_predictions, probability_log_loss
from benchmark.industrial.experiments.supervised_pilot.recurrence import build_pilot_pipeline, recurrence_manifest
from .space import CWT_CNN, LEARNED_FUSIONS, NEURAL, Branch, Graph
from benchmark.industrial.experiments.supervised_pilot.training import (
    LabelCodec, TrainingHyperparameters, neural_model_specs,
)


def _forest_factory(params):
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(n_estimators=params['n_estimators'], n_jobs=1, random_state=params['random_state'])


def _regression_forest(params):
    from sklearn.ensemble import RandomForestRegressor

    return RandomForestRegressor(n_estimators=params['n_estimators'], n_jobs=1, random_state=params['random_state'])


def _ridge_factory(params):
    from sklearn.linear_model import Ridge

    return Ridge(alpha=params['alpha'])


_ROCKET_MODEL_LIMIT = 6
_ROCKET_FEATURE_LIMIT = 12
_ROCKET_FEATURE_BYTES = 64 * 1024 ** 2
_ROCKET_MODELS = OrderedDict()
_ROCKET_FEATURES = OrderedDict()
_ROCKET_HITS = Counter()
_CLASSICAL_PREDICTIONS = OrderedDict()
_CLASSICAL_PREDICTION_LIMIT = 128
_CLASSICAL_PREDICTIONS_MAX_ITEMS = 4096
_REUSABLE_REGRESSION_BRANCHES = frozenset((
    ('quantile_extractor_torch', 'pilot_ridge'),
    ('quantile_extractor_torch', 'pilot_regression_forest'),
    ('fourier_basis', 'quantile_extractor_torch', 'pilot_ridge'),
    ('wavelet_basis', 'quantile_extractor_torch', 'pilot_ridge'),
    ('recurrence_rqa', 'pilot_ridge'),
    ('recurrence_rqa', 'pilot_regression_forest'),
))


def _rocket_input_key(values):
    return tuple(values.shape), digest(memoryview(values.numpy()))


def _remember_rocket_features(key, features):
    if features.nbytes == 0 or features.nbytes > _ROCKET_FEATURE_BYTES:
        return
    while (len(_ROCKET_FEATURES) >= _ROCKET_FEATURE_LIMIT or features.nbytes
           + sum(value.nbytes for value in _ROCKET_FEATURES.values()) > _ROCKET_FEATURE_BYTES):
        _ROCKET_FEATURES.popitem(last=False)
    _ROCKET_FEATURES[key] = features.copy()


class PilotMiniRocket:
    """Retain one CPU feature map fitted only on the admitted training panel."""

    def __init__(self, params):
        self.seed = params['seed']
        self.scope = params.get('development_sha256')
        self.fit_key = None
        self.model = None

    def fit(self, features):
        import torch
        from fedot_ind.core.models.nn.network_impl.feature_extraction.mini_rocket import MiniRocketFeatures

        features = torch.as_tensor(features, dtype=torch.float32, device='cpu').detach().contiguous()
        if self.scope is not None:
            self.fit_key = (self.scope, self.seed, _rocket_input_key(features))
            previous = _ROCKET_MODELS.get(self.fit_key)
            if previous is not None:
                self.model, random_state = previous
                # The existing feature map fit leaves NumPy in a seeded state.
                np.random.set_state(random_state)
                _ROCKET_MODELS.move_to_end(self.fit_key)
                _ROCKET_HITS['fit'] += 1
                return self
        self.model = MiniRocketFeatures(features.shape[1], features.shape[2], random_state=self.seed).cpu()
        self.model.fit(features)
        if self.fit_key is not None:
            _ROCKET_MODELS[self.fit_key] = (self.model, np.random.get_state())
            if len(_ROCKET_MODELS) > _ROCKET_MODEL_LIMIT:
                _ROCKET_MODELS.popitem(last=False)
        return self

    def transform(self, features):
        import torch

        if self.model is None or not self.model.prefit:
            raise RuntimeError('MiniRocket has no fitted feature map')
        features = torch.as_tensor(features, dtype=torch.float32, device='cpu').detach().contiguous()
        if self.fit_key is not None:
            key = (self.fit_key, _rocket_input_key(features))
            previous = _ROCKET_FEATURES.get(key)
            if previous is not None:
                _ROCKET_FEATURES.move_to_end(key)
                _ROCKET_HITS['transform'] += 1
                return previous.copy()
        with torch.inference_mode():
            values = self.model(features).numpy()
        if self.fit_key is not None:
            _remember_rocket_features(key, values)
        return values


def _manifest(*, regression=False):
    from fedot.core.repository.dataset_types import DataTypesEnum as D
    from fedot.core.repository.tasks import TaskTypesEnum as T
    from fedot.extensions import (
        ExternalModelSpec, ExternalTransformSpec, ModelCapabilities, ModelHyperparamsSchema, TransformCapabilities,
    )

    forest = ExternalModelSpec('pilot_rf', _forest_factory, ModelCapabilities((T.classification,), (D.tabular,)),
                               ModelHyperparamsSchema(required=('n_estimators', 'random_state')))
    rocket = ExternalTransformSpec('pilot_minirocket', PilotMiniRocket,
                                   TransformCapabilities((T.classification, T.regression), (D.ts,), D.tabular),
                                   ModelHyperparamsSchema(required=('seed',), optional=('development_sha256',)))
    if not regression:
        return recurrence_manifest((*neural_model_specs(), forest), (rocket,))
    from .regression import regression_model_specs
    cap = ModelCapabilities((T.regression,), (D.tabular,))
    ridge = ExternalModelSpec('pilot_ridge', _ridge_factory, cap, ModelHyperparamsSchema(required=('alpha',)))
    forest = ExternalModelSpec('pilot_regression_forest', _regression_forest, cap,
                               ModelHyperparamsSchema(required=('n_estimators', 'random_state')))
    return recurrence_manifest((*regression_model_specs(), ridge, forest), (rocket,))


@dataclass(frozen=True)
class ValidationFold:
    fit: Panel
    score: Panel
    epoch_validation: tuple[int, ...]
    epoch_fit: tuple[int, ...] = ()


_Fold = TypeVar('_Fold', covariant=True)


@dataclass(frozen=True)
class Job(Generic[_Fold]):
    graph: Graph | Branch
    folds: tuple[_Fold, ...]
    classes: tuple[str, ...]
    recipes: dict[str, TrainingHyperparameters]
    device: str
    reuse_scope: str | None = None
    branch_cache: BranchCache | None = None

    @property
    def branches(self) -> tuple[Branch, ...]:
        return (self.graph,) if isinstance(self.graph, Branch) else self.graph.branches

    @property
    def fusion(self):
        return self.graph.fusion if isinstance(self.graph, Graph) else 'mean'


def fold_groups(job, seed):
    if job.fusion not in LEARNED_FUSIONS:
        return tuple((fold,) for fold in job.folds)
    if seed is None:
        raise ValueError('Learned fusion requires an explicit split seed')
    if not job.classes:
        return tuple((_regression_fusion_fold(fold), fold) for fold in job.folds)
    return tuple((*_fusion_folds(fold, job.classes, seed), fold) for fold in job.folds)


def _regression_fusion_fold(outer):
    fit, score = outer.epoch_fit, outer.epoch_validation
    if (not fit or not score or len(set(fit)) != len(fit) or len(set(score)) != len(score)
            or not set(fit).isdisjoint(score) or not set((*fit, *score)).issubset(outer.fit.rows)):
        raise ValueError('Regression fusion requires a sealed disjoint in-training split')
    return ValidationFold(outer.fit.take(fit), outer.fit.take(score), ())


def _fusion_folds(outer, classes, seed):
    fit = outer.fit
    if not set(fit.rows).isdisjoint(outer.score.rows):
        raise ValueError('Outer fusion fit and score keys must be disjoint')
    labels = LabelCodec(classes).encode(fit.target)
    if int(np.bincount(labels, minlength=len(classes)).min()) < 4:
        raise ValueError('Learned fusion requires four fit objects per class for nested training')
    split = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed)
    for inside, outside in split.split(fit.rows, labels):
        epoch = []
        for index in range(len(classes)):
            keys = fit.rows[inside[labels[inside] == index]]
            count = max(1, len(keys) // 5)
            epoch.extend(map(int, rng.choice(keys, size=count, replace=False)))
        yield ValidationFold(fit.take(fit.rows[inside]), fit.take(fit.rows[outside]), tuple(sorted(epoch)))


def _array_identity(value):
    array = np.ascontiguousarray(value)
    if array.dtype.hasobject:
        raise ValueError('Prediction caching requires an explicit data dtype')
    return array.dtype.str, array.shape, digest(memoryview(array))


def _fold_identity(fold):
    inputs = (fold.fit.rows, fold.fit.features, fold.fit.target, fold.score.rows, fold.score.features)
    return tuple(map(_array_identity, inputs))


def _evaluate_branches(task, job, fold, codec, scope, branches=None):
    identity = None
    for branch in job.branches if branches is None else branches:
        if job.branch_cache is not None and branch.head not in NEURAL:
            if scope is None or 'minirocket_extractor' in branch.operations:
                raise ValueError('Shared caching requires TRAIN provenance and excludes MiniRocket')
            if identity is None:
                identity = _fold_identity(fold)
            address = job.branch_cache.key(development=scope, fold=identity, classes=job.classes, branch=branch,
                                           seed=task.seed, device=job.device)

            def compute(branch=branch):
                prediction, _ = _branch_predictions(branch, fold, codec, job.recipes, task.seed, job.device, scope)
                return prediction

            prediction, reused = job.branch_cache.prediction(
                address, compute, lambda output: _validate_prediction(output, len(fold.score.rows), codec))
            yield prediction, None, reused
            continue
        key = None
        if scope is not None and branch.operations in _REUSABLE_REGRESSION_BRANCHES:
            if identity is None:
                identity = _fold_identity(fold)
            key = (scope, task.seed, job.device, branch, identity)
            prediction = _CLASSICAL_PREDICTIONS.get(key)
            if prediction is not None:
                _CLASSICAL_PREDICTIONS.move_to_end(key)
                yield prediction.copy(), None, True
                continue
        prediction, trace = _branch_predictions(branch, fold, codec, job.recipes, task.seed, job.device, scope)
        if key is not None and prediction.size <= _CLASSICAL_PREDICTIONS_MAX_ITEMS:
            _CLASSICAL_PREDICTIONS[key] = prediction.copy()
            if len(_CLASSICAL_PREDICTIONS) > _CLASSICAL_PREDICTION_LIMIT:
                _CLASSICAL_PREDICTIONS.popitem(last=False)
        yield prediction, trace, False


def _neural_params(branch, fold, codec, recipe, seed, device, *, representation=None):
    channels, length = fold.fit.features.shape[1:]
    params = dict(learning_rate=recipe.learning_rate, batch_size=recipe.batch_size,
                  channels=channels, length=length, device=device,
                  fit_rows=fold.fit.rows.tolist(), epoch_validation=list(fold.epoch_validation), seed=seed,
                  partition_sha256=digest(canonical_bytes(
                      [fold.fit.dataset, 'regression' if codec is None else codec.classes])),
                  representation_sha256=digest(canonical_bytes(
                      [branch.operations, representation] if representation else branch.operations)))
    if codec is not None:
        params['class_count'] = len(codec.classes)
    return params


def _branch_inputs(fold, codec):
    import torch
    from fedot import create_data

    regression = codec is None
    inputs = partial(create_data, task='regression' if regression else 'classification', data_type='ts',
                     use_cache=False)
    training = inputs(fold.fit.features, target=fold.fit.target if regression else codec.encode(fold.fit.target))
    evaluation = inputs(fold.score.features)
    training = replace(training, idx=torch.as_tensor(fold.fit.rows))
    evaluation = replace(evaluation, idx=torch.as_tensor(fold.score.rows), target=None, state='predict')
    return training, evaluation


def _branch_pipeline(branch, fold, codec, recipes, seed, device, rocket_scope=None, *, node_settings, indexes=None):
    from fedot.core.pipelines.pipeline_builder import PipelineBuilder
    from .tsc_tuning import training_recipe

    channels, length = fold.fit.features.shape[1:]
    regression = codec is None
    builder = PipelineBuilder()
    for index in range(len(branch.operations)) if indexes is None else indexes:
        operation = branch.operations[index]
        params = None
        overrides = node_settings.get(index, {})
        if operation == 'quantile_extractor_torch':
            params = {'use_cache': False, **overrides}
        elif operation == 'minirocket_extractor':
            operation, params = 'pilot_minirocket', {'seed': seed}
            if regression and rocket_scope is not None:
                params['development_sha256'] = rocket_scope
        elif operation == 'recurrence_image':
            params = dict(channels=channels, length=length)
        elif operation == 'logreg':
            params = {'C': (1., .1, 10., 100.)[branch.parameter], **overrides}
        elif operation in ('pilot_rf', 'pilot_regression_forest'):
            params = {'n_estimators': (100, 32, 64, 128)[branch.parameter], 'random_state': seed, **overrides}
        elif operation == 'pilot_ridge':
            params = {'alpha': (1., .1, 10., 100.)[branch.parameter]}
        elif operation in NEURAL:
            recipe = training_recipe(recipes[operation], overrides) if overrides else recipes[operation]
            params = _neural_params(branch, fold, codec, recipe, seed, device)
        builder.add_node(operation, params=params)
    return build_pilot_pipeline(builder, regression=regression)


def _branch_predictions(branch, fold, codec, recipes, seed, device, rocket_scope=None, *,
                        node_settings=None, measure=None):
    node_settings = node_settings or {}
    if branch.operations == CWT_CNN:
        from .scalogram import ScalogramClassifier, cwt_inference_inputs
        from .tsc_tuning import scalogram_spec, training_recipe

        recipe = training_recipe(recipes[branch.head], node_settings.get(1))
        representation = node_settings.get(0)
        params = _neural_params(branch, fold, codec, recipe, seed, device, representation=representation)
        fit, prepare_score, params['image_shape'] = cwt_inference_inputs(fold, scalogram_spec(representation))
        model = ScalogramClassifier(branch.head, params)
        score = prepare_score() if measure is None else None
        model.fit(params['fit_rows'], fit, codec.encode(fold.fit.target), params)
        output = (model.predict_proba(score) if measure is None
                  else measure(lambda: model.predict_proba(prepare_score()), device=device))
        predictions = _validate_prediction(output, len(fold.score.rows), codec)
        return predictions, _training_trace(model.trace, device)

    training, evaluation = _branch_inputs(fold, codec)
    pipeline = _branch_pipeline(branch, fold, codec, recipes, seed, device, rocket_scope, node_settings=node_settings)
    try:
        pipeline.fit(training)

        def predict():
            return pipeline.predict(evaluation, output_mode='default' if codec is None else 'full_probs')

        output = (predict() if measure is None else
                  measure(predict, device=device if branch.head in NEURAL else 'cpu'))
        predictions = np.asarray(output.predict)
        if not np.array_equal(np.asarray(output.idx).reshape(-1), fold.score.rows) or not np.isfinite(predictions).all():
            raise ValueError('Predictions did not preserve finite values and the evaluation object keys')
        predictions = _validate_prediction(predictions, len(fold.score.rows), codec)
        trace = None
        if branch.head in NEURAL:
            trace = _training_trace(pipeline.root_node.fitted_operation.trace, device)
        return predictions, trace
    finally:
        pipeline.unfit()


def _validate_prediction(predictions, n, codec):
    if not np.isfinite(predictions).all():
        raise ValueError('Predictions must be finite')
    if codec is None:
        if predictions.shape not in ((n,), (n, 1)):
            raise ValueError('Expected one scalar prediction per object')
        return predictions.reshape(-1)
    if (predictions.shape != (n, len(codec.classes)) or np.any(predictions < 0)
            or not np.allclose(predictions.sum(axis=1), 1, atol=1e-6)):
        raise ValueError('Class probabilities or evaluation object keys changed in the pipeline')
    return predictions


def _training_trace(trace, device):
    if trace['device'] != device or (trace['optimizer_steps'] == 0 and trace['route'] != 'exact'):
        raise RuntimeError('No evidence of training or exact reuse on the requested device')
    return trace


def _score_fold(job, fold, codec, outputs, *, probabilities=None):
    probs = np.mean([prediction for prediction, _, _ in outputs], axis=0) if probabilities is None else probabilities
    training = [trace for _, trace, _ in outputs if trace is not None]
    if codec is None:
        from .regression import score_regression
        return dict(**score_regression(fold.score, fold.score.rows, probs),
                    keys=fold.score.rows.tolist(), predictions=probs.tolist(), training=training)
    actual, predicted = codec.encode(fold.score.target), probs.argmax(axis=1)
    return dict(balanced_accuracy=float(balanced_accuracy_score(actual, predicted)),
                accuracy=float(accuracy_score(actual, predicted)),
                f1_macro=float(f1_score(actual, predicted, average='macro')),
                log_loss=probability_log_loss(actual, probs, len(codec.classes)),
                keys=fold.score.rows.tolist(), probabilities=probs.tolist(),
                labels=np.asarray(job.classes)[predicted].tolist(), training=training)


def score_group(job, codec, folds, predictions, *, measure=None):
    outer, outputs = folds[-1], predictions[-1]
    if job.fusion == 'mean':
        probabilities = None if measure is None else measure(
            lambda: np.mean([prediction for prediction, _, _ in outputs], axis=0))
        return _score_fold(job, outer, codec, outputs, probabilities=probabilities)
    if job.fusion == 'log_pool':
        p, params = combine_predictions('log_pool', np.stack([row[0] for row in outputs], axis=1),
                                        classes=job.classes, measure=measure)
        return {**_score_fold(job, outer, codec, outputs, probabilities=p),
                'fusion': dict(method=job.fusion, selected_params=params)}

    def views(fold, result):
        fitted, scored = tuple(map(int, fold.fit.rows)), tuple(map(int, fold.score.rows))
        return tuple(BranchView(digest(canonical_bytes(asdict(branch))), job.classes, fitted, scored, prediction)
                     for branch, (prediction, _, _) in zip(job.branches, result, strict=True))

    nested = [views(fold, values) for fold, values in zip(folds[:-1], predictions[:-1], strict=True)]
    p, extra = combine_out_of_fold(job.fusion, nested, views(outer, outputs), development=outer.fit,
                                   holdout=outer.score, measure=measure)
    return {**_score_fold(job, outer, codec, outputs, probabilities=p),
            'fusion': dict(method=job.fusion, **extra, oof_folds=[
                dict(fit_keys=group[0].fitted, score_keys=group[0].predicted,
                     training=[trace for _, trace, _ in values if trace is not None])
                for group, values in zip(nested, predictions[:-1], strict=True)])}


def _evaluation_value(scores, regression):
    loss = (np.mean([row['rmse'] for row in scores]) if regression
            else 1 - np.mean([row['balanced_accuracy'] for row in scores]))
    return dict(loss=loss.item(), folds=scores)


def evaluate(task, job: Job[ValidationFold]):
    from fedot.extensions import extension_scope
    from fedot_ind.integration.fedot.extensions import industrial_extension_scope

    regression = job.branches[0].regression
    scope = job.reuse_scope if regression or job.branch_cache is not None else None
    rocket_hits_before = _ROCKET_HITS.copy() if scope is not None else None
    classical_hits = 0
    codec = None if regression else LabelCodec(job.classes)
    scores = []
    with industrial_extension_scope(), extension_scope(_manifest(regression=regression)):
        for folds in fold_groups(job, task.seed):
            outputs = tuple(tuple(_evaluate_branches(task, job, fold, codec, scope)) for fold in folds)
            classical_hits += sum(reused for predictions in outputs for _, _, reused in predictions)
            scores.append(score_group(job, codec, folds, outputs))
    result = _evaluation_value(scores, regression)
    if rocket_hits_before is not None:
        result['minirocket_reuse'] = dict(_ROCKET_HITS - rocket_hits_before)
        result['classical_prediction_reuse'] = classical_hits
    return result
