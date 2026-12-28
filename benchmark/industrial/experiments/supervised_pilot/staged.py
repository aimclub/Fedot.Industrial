"""Split pilot evaluation without changing the branch models or score."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import torch

from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask
from fedot_ind.core.optimizer.evaluation.dask_executor import execute_dask_plan
from fedot_ind.core.optimizer.evaluation.dask_stages import AcceleratorBudget, DaskStages, EvaluationStage

from benchmark.industrial.experiments.supervised_pilot.dag import SupervisedDag
from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.recurrence import RecurrenceTransform
from benchmark.industrial.experiments.supervised_pilot.regression import neural_regressor
from benchmark.industrial.experiments.supervised_pilot.runtime import (
    Job, ValidationFold, _evaluate_branches, _evaluation_value, _manifest, _neural_params, _training_trace,
    _validate_prediction, evaluate, fold_groups, score_group,
)
from benchmark.industrial.experiments.supervised_pilot.space import CWT_CNN, NEURAL, Branch
from benchmark.industrial.experiments.supervised_pilot.training import LabelCodec, NeuralClassifier
from benchmark.industrial.experiments.supervised_pilot.tsc_runtime_v3 import (
    TscJob, classical_dag_outputs, evaluate_tsc, linear_output, validate_job,
)
from benchmark.industrial.experiments.supervised_pilot.tsc_tuning import scalogram_spec, training_recipe
from benchmark.industrial.protocols.paper_forecast_recipes import ORDERED_WINDOWS


@dataclass(frozen=True)
class PilotAccelerator:
    budget: AcceleratorBudget
    stage_mib: int
    fit_profile: str = 'native'

    def __post_init__(self):
        if self.fit_profile not in ('native', ORDERED_WINDOWS):
            raise ValueError('Unknown supervised fit profile')
        EvaluationStage('neural', fit_heads, self.stage_mib)
        if not isinstance(self.budget, AcceleratorBudget):
            raise ValueError(f'Pilot accelerator budget {self.budget!r} must be an AcceleratorBudget')
        if not 1 <= self.stage_mib <= self.budget.memory_mib:
            raise ValueError(f'Neural stage reservation {self.stage_mib} MiB must be between 1 and '
                             f'{self.budget.memory_mib} MiB')


@dataclass(frozen=True)
class PreparedHead:
    name: str
    params: dict
    fit: np.ndarray
    target: np.ndarray
    score: np.ndarray


@dataclass(frozen=True)
class PreparedCandidate:
    regression: bool
    folds: tuple
    device: str


@dataclass(frozen=True)
class StagedReceipt:
    folds: tuple
    peak_reserved_mib: float | None


@dataclass(frozen=True)
class _ScoreInputs:
    rows: np.ndarray
    features: np.ndarray


@dataclass(frozen=True)
class _PredictionFold:
    fit: Panel
    score: _ScoreInputs
    epoch_validation: tuple[int, ...]
    epoch_fit: tuple[int, ...]


def prediction_fold(fold):
    return _PredictionFold(fold.fit, _ScoreInputs(fold.score.rows, fold.score.features),
                           fold.epoch_validation, fold.epoch_fit)


def _worker_payload(payload):
    task, job = payload
    return task, replace(job, folds=tuple(map(prediction_fold, job.folds)))


def _codec(job):
    return None if job.branches[0].regression else LabelCodec(job.classes)


def _prepare_head(branch, fold, codec, job, seed):
    settings = job.settings(branch) if isinstance(job, TscJob) else {}
    recipe = training_recipe(job.recipes[branch.head], settings.get(len(branch.operations) - 1))
    representation = settings.get(0) if branch.operations == CWT_CNN else None
    params = _neural_params(branch, fold, codec, recipe, seed, job.device, representation=representation)
    if branch.operations == (branch.head,):
        fit, score = fold.fit.features, fold.score.features
    elif branch.operations == ('recurrence_image', branch.head):
        transform = RecurrenceTransform(True, params['channels'], params['length'])
        # FEDOT's numeric source representation is float32 before any transform.
        fit, score = (transform.transform(np.asarray(panel.features, dtype=np.float32))
                      for panel in (fold.fit, fold.score))
    elif branch.operations == CWT_CNN:
        from benchmark.industrial.experiments.supervised_pilot.scalogram import cwt_inputs

        fit, score, params['image_shape'] = cwt_inputs(fold, scalogram_spec(representation))
    else:
        raise ValueError('The neural feature prefix has no split execution contract')
    return PreparedHead(branch.head, params, fit,
                        fold.fit.target if codec is None else codec.encode(fold.fit.target), score)


def prepare_candidate(payload: tuple[EvaluationTask, Job[_PredictionFold]]):
    from fedot.extensions import extension_scope
    from fedot_ind.integration.fedot.extensions import industrial_extension_scope

    task, job = payload
    extended = isinstance(job, TscJob)
    if extended:
        validate_job(job)
    codec = _codec(job)
    scope = job.reuse_scope if not extended and (codec is None or job.branch_cache is not None) else None
    classical = tuple(branch for branch in job.branches if isinstance(branch, Branch) and branch.head not in NEURAL)

    def prepare_fold(fold):
        dag_outputs = iter(classical_dag_outputs(job, fold, codec, task.seed)) if extended else iter(())
        predictions = ((linear_output(part, job, fold, codec, task.seed) for part in classical) if extended else
                       iter(_evaluate_branches(task, job, fold, codec, scope, classical)))
        outputs = []
        for branch in job.branches:
            if isinstance(branch, SupervisedDag):
                outputs.append(next(dag_outputs))
            elif branch.head in NEURAL:
                outputs.append(_prepare_head(branch, fold, codec, job, task.seed))
            else:
                outputs.append(next(predictions))
        return tuple(outputs)

    with industrial_extension_scope(), extension_scope(_manifest(regression=codec is None)):
        groups = tuple(tuple(map(prepare_fold, group)) for group in fold_groups(job, task.seed))
    return PreparedCandidate(codec is None, groups, job.device)


def _predict_classical(payload):
    return StagedReceipt(prepare_candidate(payload).folds, None)


def _fit_head(head, regression, fit_profile):
    model_class = neural_regressor if regression else NeuralClassifier
    if 'image_shape' in head.params:
        from benchmark.industrial.experiments.supervised_pilot.scalogram import ScalogramClassifier

        model_class = ScalogramClassifier
    params = head.params if fit_profile == 'native' else {**head.params, 'fit_profile': fit_profile}
    model = model_class(head.name, params)
    model.fit(params['fit_rows'], head.fit, head.target, params)
    result = model.predict(head.score) if regression else model.predict_proba(head.score)
    return result, _training_trace(model.trace, head.params['device']), False


@contextmanager
def _deterministic_cuda_scope():
    cudnn = torch.backends.cudnn
    if not cudnn.is_available() or not cudnn.enabled:
        raise RuntimeError('Deterministic CUDA stages require enabled cuDNN')
    deterministic, tf32 = cudnn.deterministic, cudnn.allow_tf32
    precision = torch.get_float32_matmul_precision()
    try:
        cudnn.deterministic = True
        cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        yield
    finally:
        torch.set_float32_matmul_precision(precision)
        cudnn.allow_tf32 = tf32
        cudnn.deterministic = deterministic


def fit_heads(prepared, *, reservation_mib=0, deterministic_cuda=False, fit_profile='native'):
    def run():
        def fit(item):
            return _fit_head(item, prepared.regression, fit_profile) if isinstance(item, PreparedHead) else item

        return tuple(tuple(tuple(map(fit, fold)) for fold in group) for group in prepared.folds)

    if prepared.device == 'cpu':
        if deterministic_cuda:
            raise ValueError('Deterministic CUDA stages require a CUDA device')
        return StagedReceipt(run(), None)
    precision = _deterministic_cuda_scope() if deterministic_cuda else nullcontext()
    with torch.cuda.device(prepared.device), precision:
        torch.cuda.reset_peak_memory_stats()
        folds = run()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_reserved() / 1024**2
        if reservation_mib and peak > reservation_mib:
            raise MemoryError(f'Observed GPU peak {peak:.1f} MiB exceeds stage reservation {reservation_mib}')
        return StagedReceipt(folds, peak)


def _release_cuda_cache(device):
    with torch.cuda.device(device):
        torch.cuda.empty_cache()


def finish_candidate(job: Job[ValidationFold] | TscJob, receipt: StagedReceipt, *, seed=None):
    codec = _codec(job)
    rows = []
    hits = 0
    for folds, predictions in zip(fold_groups(job, seed), receipt.folds, strict=True):
        outputs = []
        for fold, result in zip(folds, predictions, strict=True):
            if len(result) != len(job.branches):
                raise ValueError('Incomplete branch output in staged candidate')
            valid = tuple((_validate_prediction(values, len(fold.score.rows), codec), trace, reused)
                          for values, trace, reused in result)
            outputs.append(valid)
            hits += sum(reused for _, _, reused in valid)
        rows.append(score_group(job, codec, folds, outputs))
    value = _evaluation_value(rows, codec is None)
    has_neural = any(isinstance(branch, Branch) and branch.head in NEURAL for branch in job.branches)
    if isinstance(job, Job) and job.reuse_scope is not None and (
            codec is None or has_neural or job.branch_cache is not None):
        value['minirocket_reuse'] = {}
        value['classical_prediction_reuse'] = hits
    if has_neural:
        value['peak_reserved_mib'] = receipt.peak_reserved_mib
    return value


def _evaluate(payload):
    task, job = payload
    return (evaluate_tsc if isinstance(job, TscJob) else evaluate)(task, job)


def _finalize(payload, value):
    task, job = payload
    return finish_candidate(job, value, seed=task.seed)


def execute_pilot_stages(plan, payloads, *, session, accelerator, on_attempt=None, on_stage=None, on_success=None,
                         deterministic_cuda=False):
    chains = []
    for _, job in payloads:
        linear = tuple(branch for branch in job.branches if isinstance(branch, Branch))
        if any('minirocket' in name.lower() for branch in linear for name in branch.operations):
            raise ValueError('MiniRocket is excluded from new staged evaluations')
        if isinstance(job, TscJob):
            validate_job(job)
        if not any(branch.head in NEURAL for branch in linear):
            chains.append((EvaluationStage('classical', _predict_classical),))
        else:
            reserve = 0 if job.device == 'cpu' else accelerator.stage_mib
            cleanup = partial(_release_cuda_cache, job.device) if reserve else None
            fit = partial(fit_heads, reservation_mib=reserve, deterministic_cuda=deterministic_cuda,
                          fit_profile=accelerator.fit_profile)
            chains.append((EvaluationStage('prepare', prepare_candidate),
                           EvaluationStage('neural', fit, reserve, cleanup)))
    return execute_dask_plan(plan, payloads, _evaluate, session=session, on_attempt=on_attempt,
                             stages=DaskStages(tuple(chains), accelerator.budget, _finalize, _worker_payload),
                             on_stage=on_stage, on_success=on_success)
