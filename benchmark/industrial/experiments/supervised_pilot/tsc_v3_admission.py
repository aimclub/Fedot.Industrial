"""Short classical or GPU admission for v3 graphs on one sealed TRAIN fold."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask
from fedot_ind.core.optimizer.evaluation.dask_config import DaskEvaluationPlan, DaskExecutionConfig
from fedot_ind.core.optimizer.evaluation.dask_executor import DaskEvaluationSession
from fedot_ind.core.optimizer.evaluation.dask_stages import AcceleratorBudget

from .dag import shared_comparison_graph
from .dag_mutations import add_feature_path
from .data import read_development
from .execution import _folds, write_record
from .space import CWT_CNN, QUANTILE_LOGREG, RECURRENCE_CNN, Branch
from .staged import PilotAccelerator, execute_pilot_stages
from .training import TrainingHyperparameters, training_policy
from .tsc_riemann import RIEMANN_OPERATIONS, riemann_view
from .tsc_runtime_v3 import TscJob, evaluate_tsc
from .tsc_space_v3 import VERSION, TscGraph, TscSpace, feature_component


def trials(space, seed):
    """Build the same controls for every seed; the seed still controls evaluation."""
    if 'recurrence_rqa' not in space.transforms:
        raise ValueError('This short admission requires a panel long enough for recurrence')
    tree = shared_comparison_graph(shared=False)
    yield 'tree', TscGraph.of((tree,))
    yield 'shared', TscGraph.of((shared_comparison_graph(),))
    yield 'bypass', TscGraph.of((add_feature_path(tree, 'a', bypass=True),))
    for operation in (name for name in space.transforms if name in RIEMANN_OPERATIONS):
        part = feature_component(operation, 'logreg')
        yield operation, TscGraph.of((part,))
        if space.learned_fusion:
            yield f'{operation}_weighted', TscGraph.of((part, Branch(QUANTILE_LOGREG)), 'weighted_mean')


def _input(development, receipt):
    panel, description = read_development(development, receipt)
    fold = _folds(panel, description)[0]
    classes = tuple(description['classes'])
    return panel, fold, classes, admission_space(fold, classes)


def admission_space(fold, classes):
    _, counts = np.unique(fold.fit.target, return_counts=True)
    learned = len(counts) == len(classes) and int(counts.min()) >= 4
    return TscSpace(*fold.fit.features.shape[1:], learned_fusion=learned)


def check_train(development, receipt, output, seed):
    panel, fold, classes, space = _input(development, receipt)
    reports = []
    for name, graph in trials(space, seed):
        before = perf_counter()
        try:
            job = TscJob(graph, (fold,), classes, {}, 'cpu')
            value = evaluate_tsc(EvaluationTask(graph.key, seed), job)
            metrics = {name: value['folds'][0][name] for name in ('accuracy', 'balanced_accuracy', 'f1_macro')}
            reports.append(dict(case=name, graph_id=graph.key, graph=graph.record(), status='succeeded',
                                seconds=perf_counter() - before, metrics=metrics))
        except (ValueError, RuntimeError) as error:
            reports.append(dict(case=name, graph_id=graph.key, graph=graph.record(), status='failed',
                                seconds=perf_counter() - before, error_type=type(error).__name__, error=str(error)))
    row = dict(version=VERSION, dataset=panel.dataset, seed=seed, development_sha256=receipt,
               official_test_used=False, neural_gpu_admitted=False, folds=1, device='cpu',
               riemann_view=riemann_view(*panel.features.shape[1:]
                                         ) if RIEMANN_OPERATIONS[0] in space.transforms else None,
               learned_fusion=space.learned_fusion, trials=reports)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_record(output, row)
    return all(item['status'] == 'succeeded' for item in reports)


@dataclass(frozen=True)
class GpuAdmission:
    device: str
    workers: int
    slots: int
    memory_mib: int
    stage_mib: int
    candidate_seconds: int | None
    total_seconds: int | None

    def __post_init__(self):
        fixed = (self.workers, self.slots, self.memory_mib, self.stage_mib)
        candidate, total = self.candidate_seconds, self.total_seconds
        deadline_ok = (candidate is None and total is None) or (
            type(candidate) is int and type(total) is int and 0 < candidate < total)
        if (not re.fullmatch(r'cuda:[0-9]+', self.device)
                or any(type(value) is not int or value < 1 for value in fixed)
                or self.slots > self.workers or self.slots * self.stage_mib > self.memory_mib or not deadline_ok):
            raise ValueError('Inconsistent Dask GPU admission budget')


def admission_graphs(space, seed):
    cases = dict(trials(space, seed))
    return (TscGraph.of((*cases['shared'].components, Branch(CWT_CNN))),
            TscGraph.of((*cases['bypass'].components, Branch(RECURRENCE_CNN))),
            cases['shared'])


def execute_admission(graphs, fold, classes, seed, config, *, worker_memory="auto", fit_profile='native'):
    policy = training_policy()
    recipe = TrainingHyperparameters(policy.learning_rates[0], policy.batches[1])
    tasks = tuple(EvaluationTask(graph.key, seed) for graph in graphs)
    payloads = tuple((task, TscJob(graph, (fold,), classes, {'cnn2d_classifier': recipe}, config.device))
                     for task, graph in zip(tasks, graphs, strict=True))
    plan = DaskEvaluationPlan(tasks, max_workers=config.workers, candidate_timeout_seconds=config.candidate_seconds,
                              total_timeout_seconds=config.total_seconds)
    allocator = PilotAccelerator(AcceleratorBudget(config.slots, config.memory_mib), config.stage_mib, fit_profile)
    stages = []
    with DaskEvaluationSession(config.workers, DaskExecutionConfig(memory_limit=worker_memory)) as session:
        results = execute_pilot_stages(plan, payloads, session=session, accelerator=allocator, on_stage=stages.append)
    return results, stages, recipe


def check_gpu(development, receipt, output, seed, config):
    panel, fold, classes, space = _input(development, receipt)
    graphs = admission_graphs(space, seed)
    results, stages, recipe = execute_admission(graphs, fold, classes, seed, config)
    reports = []
    for graph, result in zip(graphs, results, strict=True):
        data = result.value or {}
        training = [item for fold_result in data.get('folds', ()) for item in fold_result['training']]
        evidence = not graph.requires_cuda or bool(training) and all(t['device'] == config.device for t in training)
        reports.append(dict(graph=graph.record(), graph_id=graph.key, status=result.status.value,
                            cuda_evidence=evidence, seconds=result.duration_seconds, training=training,
                            peak_reserved_mib=data.get('peak_reserved_mib'),
                            error=asdict(result.error) if result.error else None))
    complete = all(row['status'] == 'succeeded' and row['cuda_evidence'] for row in reports)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_record(output, dict(version=VERSION, dataset=panel.dataset, seed=seed, development_sha256=receipt,
                              official_test_used=False, neural_gpu_admitted=complete, folds=1,
                              config=asdict(config), recipe=asdict(recipe), trials=reports,
                              stages=[asdict(stage) for stage in stages]))
    return complete


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', required=True, type=Path)
    parser.add_argument('--development-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--device', default='cpu')
    for name in ('workers', 'slots', 'memory-mib', 'stage-mib', 'candidate-seconds', 'total-seconds'):
        parser.add_argument(f'--{name}', type=int)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Choose a new admission receipt path')
    if args.device != 'cpu':
        values = {name: getattr(args, name) for name in GpuAdmission.__dataclass_fields__ if name != 'device'}
        if any(value is None for value in values.values()):
            parser.error('GPU admission requires explicit process, memory and time budgets')
        config = GpuAdmission(args.device, **values)
        return 0 if check_gpu(args.development, args.development_sha256, args.output, args.seed, config) else 1
    return 0 if check_train(args.development, args.development_sha256, args.output, args.seed) else 1


if __name__ == '__main__':
    raise SystemExit(main())
