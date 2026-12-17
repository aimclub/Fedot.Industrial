"""Fit/score receipts for the PAPER-11 TRAIN-only finalization protocol."""

from dataclasses import asdict, dataclass
from statistics import median
from typing import Callable

import numpy as np

from fedot_ind.core.optimizer.evaluation import EvaluationTask

from ...protocols.paper import _digest, _number, identity
from ...protocols.paper_c50 import C50Profile, C50Receipt, measure_c50, raw_batch_key
from ...protocols.schema import ProtocolError, integer
from .data import Panel
from .late_fusion import BranchView, _assemble, _class_metrics, _class_targets
from .training import TrainingHyperparameters
from .tsc_pruning import EvaluationFailure, Measurement
from .tsc_runtime_v3 import TscJob, evaluate_tsc
from .tsc_space_v3 import TscGraph, _component_key
from .tsc_tuning import TscRecipe


@dataclass(frozen=True)
class TrialRequest:
    scope_sha256: str
    phase: str
    seed: int
    job: TscJob
    profiles: tuple[C50Profile, ...]
    prediction_atol: float

    @property
    def key(self):
        return identity(dict(scope=self.scope_sha256, phase=self.phase, seed=self.seed,
                             graph=self.job.graph.key, recipe=self.job.recipe.key, classes=self.job.classes,
                             prediction_atol=self.prediction_atol,
                             profiles=[p.key for p in self.profiles],
                             folds=[(fold.fit.rows.tolist(), fold.score.rows.tolist(),
                                     fold.epoch_fit, fold.epoch_validation) for fold in self.job.folds]))


@dataclass(frozen=True)
class FoldScore:
    keys: tuple[int, ...]
    accuracy: float
    balanced_accuracy: float
    log_loss: float
    latency: C50Receipt
    parameter_count: int | None = None

    def __post_init__(self):
        if not (0 <= _number(self.accuracy, 'accuracy') <= 1
                and 0 <= _number(self.balanced_accuracy, 'balanced accuracy') <= 1
                and _number(self.log_loss, 'log loss') >= 0 and isinstance(self.latency, C50Receipt)):
            raise ProtocolError('A successful fold needs valid quality and C50')
        if self.parameter_count is not None:
            integer(self.parameter_count, 'parameter count', minimum=0)


@dataclass(frozen=True)
class TrialScores:
    request_sha256: str
    folds: tuple[FoldScore, ...]

    def validate(self, request):
        _digest(self.request_sha256, 'trial')
        if self.request_sha256 != request.key or len(self.folds) != len(request.job.folds):
            raise ProtocolError('Trial receipt differs in identity or fold coverage')
        for score, fold, profile in zip(self.folds, request.job.folds, request.profiles, strict=True):
            latency = score.latency
            if (score.keys != tuple(fold.score.rows) or latency.history_sha256 != request.key
                    or latency.graph_sha256 != request.job.graph.key or latency.profile_sha256 != profile.key
                    or len(latency.samples_ns) != profile.repetitions):
                raise ProtocolError('Fold rows or C50 provenance differ from the frozen trial')
        return self

    @property
    def measurement(self):
        return Measurement(tuple(score.balanced_accuracy for score in self.folds),
                           median(score.latency.c50_ns for score in self.folds) / 1e9)

    @property
    def log_losses(self):
        return tuple(score.log_loss for score in self.folds)


@dataclass(frozen=True)
class ServingFit:
    graph: TscGraph
    recipe: TscRecipe
    train: Panel
    classes: tuple[str, ...]
    epoch_fit: tuple[int, ...]
    epoch_validation: tuple[int, ...]
    seed: int
    device: str
    recipes: tuple[tuple[str, TrainingHyperparameters], ...]


@dataclass(frozen=True)
class ServingModel:
    predict: Callable[[np.ndarray], np.ndarray]
    parameter_count: int | None = None


def build_evaluator(fit_for_c50, *, scorer=evaluate_tsc, timing=measure_c50):
    """Use v3 TSC quality and refit the complete serving graph outside the C50 probe."""
    def evaluate(request):
        job = request.job
        try:
            scores = scorer(EvaluationTask(job.recipe.key, request.seed), job)['folds']
            if len(scores) != len(job.folds):
                raise ProtocolError('Scorer did not return every requested fold')
            results = []
            for score, fold, profile in zip(scores, job.folds, request.profiles, strict=True):
                if tuple(score['keys']) != tuple(fold.score.rows):
                    raise ProtocolError('Scorer changed object order or coverage')
                fitted = fit_for_c50(ServingFit(
                    job.graph, job.recipe, fold.fit, job.classes, fold.epoch_fit, fold.epoch_validation,
                    request.seed, job.device, tuple(sorted(job.recipes.items()))))
                raw = fold.score.features[:profile.batch_size].copy()
                raw.setflags(write=False)
                expected = np.asarray(score['probabilities'])[:profile.batch_size]
                actual = fitted.predict(raw)
                if (type(actual) is not np.ndarray or actual.shape != (len(raw), len(job.classes))
                        or expected.shape != actual.shape
                        or not np.allclose(expected, actual, rtol=0., atol=request.prediction_atol)):
                    return EvaluationFailure('serving_prediction_mismatch')
                receipt = timing(profile, raw, fitted.predict,
                                 history_sha256=request.key, graph_sha256=job.graph.key)
                results.append(FoldScore(tuple(map(int, fold.score.rows)), score['accuracy'],
                                         score['balanced_accuracy'], score['log_loss'], receipt, fitted.parameter_count))
            return TrialScores(request.key, tuple(results)).validate(request)
        except (MemoryError, TimeoutError) as error:
            return EvaluationFailure(type(error).__name__)

    return evaluate


def request_for(plan, phase, graph, recipe, folds, classes, recipes, seed, *, scope):
    profiles = []
    for fold in folds:
        raw = fold.score.features[:plan.batch_size]
        if len(raw) != plan.batch_size:
            raise ProtocolError('Score fold cannot supply the frozen C50 batch size')
        profiles.append(C50Profile(plan.device, plan.serving_runtime_sha256, raw_batch_key(raw), plan.batch_size,
                                   plan.policy.trials.warmups, plan.policy.trials.repeats))
    job = TscJob(graph, folds, classes, dict(recipes), plan.device, recipe.validate(graph))
    return TrialRequest(scope, phase, seed, job, tuple(profiles), plan.policy.prediction_atol)


def score_record(scores):
    return dict(request_sha256=scores.request_sha256, folds=[asdict(row) for row in scores.folds])


def frozen_branch_effects(graph, fit, score, classes, views, original, predict_frozen):
    """Neutralize one top-level input without changing the trained fusion or other predictions."""
    expected = tuple(_component_key(part) for part in graph.components)
    if len(expected) < 2:
        return ()
    if any(not isinstance(view, BranchView) for view in views):
        raise ProtocolError('Expected saved top-level branch views')
    first, inputs = _assemble(views, expected, classes)
    if (fit.dataset != score.dataset or first.fitted != tuple(fit.rows) or first.predicted != tuple(score.rows)):
        raise ProtocolError('Frozen branch views differ from the paired TRAIN fold')

    def predict(values):
        probabilities = np.asarray(predict_frozen(values))
        if (probabilities.shape != (len(score.rows), len(classes)) or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0) or not np.allclose(probabilities.sum(axis=1), 1.)):
            raise ProtocolError('Frozen fusion returned invalid aligned probabilities')
        return probabilities

    original = np.asarray(original)
    control = predict(inputs.copy())
    if original.shape != control.shape or not np.allclose(control, original, rtol=0., atol=1e-12):
        raise ProtocolError('The fixed fusion does not reproduce the archived control')
    target = _class_targets(score, classes)
    baseline = _class_metrics(target, control, classes)
    results = []
    for i, branch in enumerate(expected):
        neutral = inputs.copy()
        neutral[:, i, :] = 1. / len(classes)
        metrics = _class_metrics(target, predict(neutral), classes)
        results.append(dict(branch_sha256=branch, control=baseline, neutralized=metrics,
                            delta={key: metrics[key] - baseline[key] for key in metrics}))
    return tuple(results)
