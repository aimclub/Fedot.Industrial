"""Evaluate v3 TSC graphs on explicit splits with the established fusion protocol."""

from dataclasses import dataclass
import re

from .dag import SupervisedDag
from .dag_runtime import evaluate_dag
from .runtime import (
    ValidationFold, _branch_predictions, _evaluation_value, _manifest, _validate_prediction, fold_groups, score_group,
)
from .training import LabelCodec, TrainingHyperparameters
from .tsc_space_v3 import TscGraph
from .tsc_tuning import TscRecipe


@dataclass(frozen=True)
class TscJob:
    graph: TscGraph
    folds: tuple[ValidationFold, ...]
    classes: tuple[str, ...]
    recipes: dict[str, TrainingHyperparameters]
    device: str
    recipe: TscRecipe | None = None

    @property
    def branches(self):
        return self.graph.components

    @property
    def fusion(self):
        return self.graph.fusion

    def settings(self, component):
        return {} if self.recipe is None else self.recipe.settings(component)


def classical_dag_output(part, job, fold, codec, seed, *, measure=None):
    expected = tuple(map(int, fold.score.rows))
    output = evaluate_dag(part, fold, job.classes, seed, settings=job.settings(part), measure=measure)
    if output.prediction.rows != expected:
        raise ValueError('Classical DAG outputs changed score object order')
    return _validate_prediction(output.prediction.data, len(expected), codec), None, False


def linear_output(part, job, fold, codec, seed, *, measure=None):
    p, trace = _branch_predictions(part, fold, codec, job.recipes, seed, job.device,
                                   node_settings=job.settings(part), measure=measure)
    return p, trace, False


def _component_outputs(job, fold, codec, seed, *, measure=None):
    for part in job.graph.components:
        if isinstance(part, SupervisedDag):
            yield classical_dag_output(part, job, fold, codec, seed, measure=measure)
        else:
            yield linear_output(part, job, fold, codec, seed, measure=measure)


def validate_job(job):
    if job.recipe is not None:
        job.recipe.validate(job.graph)
    if job.graph.requires_cuda and not re.fullmatch(r'cuda:[0-9]+', job.device):
        raise ValueError('This TSC protocol requires an explicit CUDA device for a neural graph')
    if not job.folds or len(job.classes) < 2:
        raise ValueError('Expected nonempty evaluation folds and at least two classes')
    for fold in job.folds:
        if not set(fold.fit.rows).isdisjoint(fold.score.rows):
            raise ValueError('Fit and score rows must be disjoint before evaluating a TSC graph')


def evaluate_tsc(task, job, *, prediction_timer=None):
    """Run a TSC job without opening a dataset or selecting a device implicitly."""
    from fedot.extensions import extension_scope
    from fedot_ind.integration.fedot.extensions import industrial_extension_scope

    validate_job(job)
    codec = LabelCodec(job.classes)
    scores = []
    with industrial_extension_scope(), extension_scope(_manifest()):
        for group in fold_groups(job, task.seed):
            timer = prediction_timer() if prediction_timer is not None else None
            predictions = tuple(
                tuple(_component_outputs(job, fold, codec, task.seed, measure=timer if index == len(group) - 1 else None))
                for index, fold in enumerate(group))
            score = score_group(job, codec, group, predictions, measure=timer)
            if timer is not None:
                score['prediction_seconds'] = timer.seconds
            scores.append(score)
    return _evaluation_value(scores, regression=False)
