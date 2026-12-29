"""Explicit TRAIN diagnostic for one serial process. Normal benchmark commands are unchanged."""
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from benchmark.industrial.experiments.mutation_diversity.study import MutationStudy
from benchmark.industrial.experiments.staged_mutations.training import StagedTrainingStudy, load_training_protocol

from .config import SearchConfig
from .search import run_search, write_json


def _counts():
    from fedot_ind.core.operation.transformation.torch_backend.statistical.cpu_windows import active_counts
    current = active_counts()
    if current is None:
        return None
    return {**vars(current), 'declined': dict(current.declined)}


@dataclass(frozen=True)
class QuantileTrainingStudy(StagedTrainingStudy):
    accelerated: bool = False

    def load_data(self):
        data = super().load_data()
        if (data.source.get('official_test_used') is not False
                or data.source.get('outer_used_for_search') is not False
                or data.source.get('outer_role') != 'control_holdout_inside_official_train'):
            raise ValueError('Expected an internal TRAIN holdout')
        return replace(data, test=None)

    def configure_environment(self, params):
        params = super().configure_environment(params)
        if self.accelerated and self.task == 'regression':
            from fedot.core.pipelines.verification import verifier_for_task
            from fedot.core.repository.tasks import TaskTypesEnum
            from fedot_ind.core.optimizer.graph_validation import IndustrialGraphVerifier
            from fedot_ind.integration.fedot.quantile_adapter import QuantilePipelineAdapter
            params.adapter = QuantilePipelineAdapter()
            params.verifier = IndustrialGraphVerifier(
                adapter=params.adapter, task_type=TaskTypesEnum.regression,
                legacy_verifier=verifier_for_task(TaskTypesEnum.regression, params.adapter))
        return params

    def evaluate_selected(self, winner, data, root):
        if data.test is not None or not (root / 'selected_graph.json').is_file():
            raise ValueError('The winner must be fixed before releasing the TRAIN holdout')
        write_json(root / 'quantile_search_counts.json', _counts())
        full = super().load_data()
        if full.source != data.source or full.test is None:
            raise ValueError('TRAIN data or split changed')
        # MutationStudy predicts with target=None. Its test field carries only
        # the reserved part of the training archive supplied by load_training_data.
        return MutationStudy.evaluate_selected(self, winner, replace(data, test=full.test), root)

    def implementation_paths(self):
        from fedot_ind.core.operation.transformation.torch_backend.statistical import cpu_windows
        base = Path(cpu_windows.__file__).parent
        return [*super().implementation_paths(), *base.glob('*.py'), base / 'batch_defaults.json',
                *base.glob('_quantile_avx2*.pyd'), Path('tools/quantile_avx2.cpp'),
                Path('tools/build_quantile_cpu.py')]


def run_trial(config, destination, *, accelerated):
    """Call from a fresh interpreter. Wall time of this function excludes process startup."""
    if (type(accelerated) is not bool or config.backend != 'sequential' or config.workers != 1
            or config.native_threads != 1 or config.protocol != 'generations' or not config.pilot
            or config.budget_seconds != load_training_protocol()['pilot_seconds']):
        raise ValueError('Use the sequential single-worker TRAIN pilot configuration')
    import torch
    from fedot_ind.core.operation.transformation.torch_backend.statistical.cpu_windows import (
        active_counts, quantile_cpu, supported_cpu,
    )
    from fedot_ind.core.operation.transformation.torch_backend.statistical.cascade_statistics import backend

    if active_counts() is not None or torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise ValueError('Run in an isolated single-threaded interpreter')
    root = Path(destination)
    root.mkdir(exist_ok=False, parents=True)
    start = perf_counter()
    native = backend()
    profile = dict(request=asdict(config), accelerated=accelerated, supported_cpu=supported_cpu(),
                   backend_sha256=sha256(Path(native.__file__).read_bytes()).hexdigest() if native else None)
    write_json(root / 'profile.json', profile)
    study = QuantileTrainingStudy('fixed', config.task, pilot=True, accelerated=accelerated)
    status = 'interrupted'
    with quantile_cpu() if accelerated else nullcontext():
        try:
            result = run_search(config, root / 'search', study=study)
            status = result['status']
            return result
        finally:
            write_json(root / 'quantile_totals.json',
                       dict(status=status, elapsed_s=perf_counter() - start, counts=_counts()))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('classification', 'regression', 'ts_forecasting'))
    parser.add_argument('variant', choices=('stock', 'automatic'))
    parser.add_argument('destination', type=Path)
    parser.add_argument('--seed', type=int, required=True)
    args = parser.parse_args()
    protocol = load_training_protocol()
    config = SearchConfig(args.task, 'sequential', workers=1, seed=args.seed, pilot=True,
                          generations=1, budget_seconds=protocol['pilot_seconds'])
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run_trial(config, args.destination, accelerated=args.variant == 'automatic')


if __name__ == '__main__':
    main()
