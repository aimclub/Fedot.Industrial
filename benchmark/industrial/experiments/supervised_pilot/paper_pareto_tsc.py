"""Bind the common TSC quality evaluator and a fitted serving predictor to TRAIN."""

from dataclasses import asdict, dataclass
from time import perf_counter_ns

import numpy as np

from fedot_ind.core.optimizer.evaluation import ExecutionStatus, EvaluationTask

from ...protocols.paper import _digest, identity
from ...protocols.paper_c50 import measure_c50, raw_batch_key
from ...protocols.paper_pareto import Quality
from ...protocols.schema import ProtocolError
from .data import Panel, read_development
from .execution import _folds
from .paper_pareto_search import Outcome, _check_plan
from .search_journal import runtime_revision
from .tsc_runtime_v3 import TscJob, evaluate_tsc
from .tsc_space_v3 import TscGraph, TscSpace


@dataclass(frozen=True)
class ServingFit:
    graph: TscGraph
    train: Panel
    classes: tuple[str, ...]
    epoch_fit: tuple[int, ...]
    epoch_validation: tuple[int, ...]
    seed: int
    device: str
    recipes: tuple


def evaluator_key(runtime_sha256, recipes, fit_provider_sha256):
    """Pin one fit provider and the recipes before using the common evaluator."""
    _digest(runtime_sha256, 'TSC runtime')
    _digest(fit_provider_sha256, 'serving fit provider')
    return identity(dict(runtime=runtime_sha256, serving_fit=fit_provider_sha256,
                         recipes={name: asdict(recipe) for name, recipe in recipes.items()},
                         evaluator='tsc-v3-serial-fit-and-c50@1', serving_fold=0))


def prepare_evaluator(plan, expected_sha256, development, recipes, *, fit_for_c50, fit_provider_sha256,
                      clock=perf_counter_ns):
    """Return one TRAIN-only packet evaluator for all arms, with cooperative time limits."""
    _check_plan(plan, expected_sha256)
    recipes = dict(recipes)
    if not callable(fit_for_c50) or evaluator_key(runtime_revision(), recipes, fit_provider_sha256) != plan.evaluator_sha256:
        raise ProtocolError('Runtime, recipes or serving fit differ from the frozen evaluator')
    panel, metadata = read_development(development, plan.development_sha256)
    if (panel.dataset, metadata['train_sha256'], metadata['split_sha256']) != (
            plan.dataset, plan.train_sha256, plan.split_sha256):
        raise ProtocolError('Sealed TRAIN data differ from the frozen Pareto plan')
    classes = tuple(metadata['classes'])
    folds = _folds(panel, metadata)

    def fusion_available(fold):
        _, counts = np.unique(fold.fit.target, return_counts=True)
        return len(counts) == len(classes) and int(counts.min()) >= 4

    if (not folds or len(classes) != plan.limits.class_count
            or plan.space != TscSpace(*panel.features.shape[1:], learned_fusion=all(map(fusion_available, folds)))):
        raise ProtocolError('TRAIN classes, folds or graph capabilities differ from the frozen plan')
    serving = folds[0]
    raw = serving.score.features[:plan.profile.batch_size]
    if len(raw) != plan.profile.batch_size or raw_batch_key(raw) != plan.profile.batch_sha256:
        raise ProtocolError('C50 requires the pinned raw batch from the first inner score fold')

    def run_one(graph, request, expired):
        job = TscJob(graph, folds, classes, dict(recipes), plan.profile.device)
        try:
            scored = evaluate_tsc(EvaluationTask(graph.key, plan.seed), job)
            quality = Quality.from_folds(scored['folds'], plan.metric)
            if expired():
                return Outcome(graph.key, ExecutionStatus.TIMED_OUT, reason='Budget elapsed before serving refit')
            # The serving-fit provider never sees the score features or labels.
            predict = fit_for_c50(ServingFit(graph, serving.fit, classes, serving.epoch_fit, serving.epoch_validation,
                                             plan.seed, plan.profile.device, tuple(sorted(recipes.items()))))
            if expired():
                return Outcome(graph.key, ExecutionStatus.TIMED_OUT, reason='Budget elapsed before C50 measurement')
            latency = measure_c50(plan.profile, raw, predict, history_sha256=request.key, graph_sha256=graph.key,
                                  clock=clock)
            return Outcome(graph.key, ExecutionStatus.SUCCEEDED, quality, latency)
        except Exception as error:
            return Outcome(graph.key, ExecutionStatus.FAILED, reason=f'{type(error).__name__}: {error}'.rstrip())

    def evaluate_packet(request):
        if request.plan_sha256 != expected_sha256:
            raise ProtocolError('The evaluation packet belongs to another Pareto plan')
        deadline = None if request.remaining_ns is None else clock() + request.remaining_ns

        def expired():
            return deadline is not None and clock() >= deadline

        return tuple(Outcome(graph.key, ExecutionStatus.CANCELLED, reason='Budget elapsed before admission to evaluator')
                     if expired() else run_one(graph, request, expired) for graph in request.graphs)

    return evaluate_packet
