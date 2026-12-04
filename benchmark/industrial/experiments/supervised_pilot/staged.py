"""Split pilot evaluation without changing the branch models or score."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial

import numpy as np

from fedot_ind.core.optimizer.evaluation.dask_executor import execute_dask_plan
from fedot_ind.core.optimizer.evaluation.dask_stages import AcceleratorBudget, DaskStages, EvaluationStage

from .dag import SupervisedDag
from .recurrence import RecurrenceTransform
from .runtime import (
    _evaluate_branches, _evaluation_value, _manifest, _neural_params, _training_trace, _validate_prediction, evaluate,
    fold_groups, score_group,
)
from .space import CWT_CNN, NEURAL, Branch
from .training import LabelCodec, NeuralClassifier
from .tsc_runtime_v3 import TscJob, classical_dag_outputs, evaluate_tsc, linear_output, validate_job
from .tsc_tuning import scalogram_spec, training_recipe


@dataclass(frozen=True)
class PilotAccelerator:
    budget: AcceleratorBudget
    stage_mib: int

    def __post_init__(self):
        EvaluationStage('neural', fit_heads, self.stage_mib)
        if not isinstance(self.budget, AcceleratorBudget) or not 1 <= self.stage_mib <= self.budget.memory_mib:
            raise ValueError('The reservation for one neural stage must fit the device budget')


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
        fit, score = transform.transform(fold.fit.features), transform.transform(fold.score.features)
    elif branch.operations == CWT_CNN:
        from .scalogram import cwt_inputs

        fit, score, params['image_shape'] = cwt_inputs(fold, scalogram_spec(representation))
    else:
        raise ValueError('The neural feature prefix has no split execution contract')
    return PreparedHead(branch.head, params, fit,
                        fold.fit.target if codec is None else codec.encode(fold.fit.target), score)


def prepare_candidate(payload):
    from fedot.extensions import extension_scope
    from fedot_ind.integration.fedot.extensions import industrial_extension_scope

    task, job = payload
    extended = isinstance(job, TscJob)
    if extended:
        validate_job(job)
    codec = _codec(job)
    classical = tuple(branch for branch in job.branches if isinstance(branch, Branch) and branch.head not in NEURAL)

    def prepare_fold(fold):
        dag_outputs = iter(classical_dag_outputs(job, fold, codec, task.seed)) if extended else iter(())
        predictions = ((linear_output(part, job, fold, codec, task.seed) for part in classical) if extended else
                       iter(_evaluate_branches(task, job, fold, codec, job.reuse_scope, classical)))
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


def _fit_head(head, regression):
    from .regression import neural_regressor

    model_class = neural_regressor if regression else NeuralClassifier
    if 'image_shape' in head.params:
        from .scalogram import ScalogramClassifier

        model_class = ScalogramClassifier
    model = model_class(head.name, head.params)
    model.fit(head.params['fit_rows'], head.fit, head.target, head.params)
    result = model.predict(head.score) if regression else model.predict_proba(head.score)
    return result, _training_trace(model.trace, head.params['device']), False


@contextmanager
def _deterministic_cuda_scope():
    import torch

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


def fit_heads(prepared, *, reservation_mib=0, deterministic_cuda=False):
    import torch

    def run():
        return tuple(tuple(tuple(_fit_head(item, prepared.regression) if isinstance(item, PreparedHead) else item
                                 for item in fold) for fold in group) for group in prepared.folds)

    if prepared.device == 'cpu':
        if deterministic_cuda:
            raise ValueError('Deterministic CUDA stages require a CUDA device')
        return StagedReceipt(run(), None)
    precision = _deterministic_cuda_scope() if deterministic_cuda else nullcontext()
    with torch.cuda.device(prepared.device), precision:
        torch.cuda.reset_peak_memory_stats()
        try:
            folds = run()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_reserved() / 1024**2
            if reservation_mib and peak > reservation_mib:
                raise MemoryError(f'Observed GPU peak {peak:.1f} MiB exceeds stage reservation {reservation_mib}')
            return StagedReceipt(folds, peak)
        finally:
            torch.cuda.empty_cache()


def finish_candidate(job, receipt, *, seed=None):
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
    if getattr(job, 'reuse_scope', None) is not None:
        value['minirocket_reuse'] = {}
        value['classical_prediction_reuse'] = hits
    value['peak_reserved_mib'] = receipt.peak_reserved_mib
    return value


def _evaluate(payload):
    task, job = payload
    return (evaluate_tsc if isinstance(job, TscJob) else evaluate)(task, job)


def _finalize(payload, value):
    task, job = payload
    return finish_candidate(job, value, seed=task.seed) if isinstance(value, StagedReceipt) else value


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
            chains.append((EvaluationStage('classical', _evaluate),))
        else:
            reserve = 0 if job.device == 'cpu' else accelerator.stage_mib
            fit = partial(fit_heads, reservation_mib=reserve, deterministic_cuda=deterministic_cuda)
            chains.append((EvaluationStage('prepare', prepare_candidate),
                           EvaluationStage('neural', fit, reserve)))
    return execute_dask_plan(plan, payloads, _evaluate, session=session, on_attempt=on_attempt,
                             stages=DaskStages(tuple(chains), accelerator.budget, _finalize), on_stage=on_stage,
                             on_success=on_success)
