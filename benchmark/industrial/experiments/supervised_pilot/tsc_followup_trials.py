"""TRAIN-only trial execution and paired finalization for one fixed TSC winner."""

from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from time import perf_counter

from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask

from .data import canonical_bytes, digest
from .execution import _folds, read_record, write_record
from .runtime import fold_groups
from .training import TrainingHyperparameters
from .tsc_pruning import EvaluationFailure, Measurement, PruningPolicy, complexity, prune_graph, pruning_guard
from .tsc_runtime_v3 import TscJob, evaluate_tsc
from .tsc_space_v3 import parse_tsc_graph
from .tsc_tuning import TscRecipe, tune_graph


@dataclass(frozen=True)
class TrialPolicy:
    pruning: PruningPolicy = PruningPolicy()
    tuning_trials: int = 12
    warmups: int = 2
    repeats: int = 5

    def __post_init__(self):
        if (not isinstance(self.pruning, PruningPolicy) or type(self.tuning_trials) is not int
                or not 1 <= self.tuning_trials <= 12 or self.pruning.max_trials > 12
                or type(self.warmups) is not int or not 1 <= self.warmups <= 10
                or type(self.repeats) is not int or not 3 <= self.repeats <= 25):
            raise ValueError('Invalid tuning or timing budget')

    @classmethod
    def from_record(cls, value):
        if type(value) is not dict or set(value) != {'pruning', 'tuning_trials', 'warmups', 'repeats'}:
            raise ValueError('Trial policy must include explicit pruning, tuning and timing budgets')
        return cls(PruningPolicy(**value['pruning']), value['tuning_trials'], value['warmups'], value['repeats'])


class PredictionTimer:
    """Sum serial component and fusion durations on the same score batch, without fitting."""

    def __init__(self, policy, *, clock=perf_counter, sync=None):
        self.policy = policy
        self.clock = clock
        self.sync = self._sync if sync is None else sync
        self.totals = [0.] * policy.repeats

    @staticmethod
    def _sync(device):
        if device != 'cpu':
            import torch

            torch.cuda.synchronize(device)

    def __call__(self, predict, *, device='cpu'):
        for _ in range(self.policy.warmups):
            predict()
        for i in range(self.policy.repeats):
            self.sync(device)
            started = self.clock()
            result = predict()
            self.sync(device)
            self.totals[i] += self.clock() - started
        return result

    @property
    def seconds(self):
        return median(self.totals)


def _key(value):
    return digest(canonical_bytes(value))


def freeze_graph(graph, recipe, kind):
    recipe.validate(graph)
    return dict(graph=graph.record(), graph_sha256=graph.key, node_recipe=recipe.record(),
                recipe_sha256=recipe.key, kind=kind)


class TrialStore:
    """Persist only metrics. Trial identity includes graph, recipe, TRAIN and runtime."""

    _RETRYABLE = frozenset(('TimeoutError', 'MemoryError', 'CudaOutOfMemory'))

    def __init__(self, output, scope):
        self.directory = Path(output)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.scope = scope
        self.readouts = {}

    def __call__(self, graph, recipe, measure):
        request = dict(scope=self.scope, graph=graph.key, recipe=recipe.key)
        identity = _key(request)
        path = self.directory / f'{identity}.json'
        row = self.readouts.get(identity)
        if row is None and path.exists():
            row = read_record(path)
            if row['request'] != request:
                raise ValueError('A saved trial does not match the requested configuration')
            if row['status'] != 'succeeded' and row.get('reason') in self._RETRYABLE:
                row = None
        if row is None:
            row = dict(request=request, **measure(graph, recipe))
            write_record(path, row)
        self.readouts[identity] = row
        if row['status'] != 'succeeded':
            return EvaluationFailure(row['reason'])
        return Measurement(tuple(row['fold_quality']), row['prediction_seconds'])


def _masked_cuda_peak(device):
    if device == 'cpu':
        return lambda: None
    import torch

    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    return lambda: torch.cuda.max_memory_reserved(device) / 1024**2


def measure_trial(job, seed, policy, *, evaluator=evaluate_tsc):
    peak = _masked_cuda_peak(job.device if job.graph.requires_cuda else 'cpu')
    started = perf_counter()
    result = evaluator(EvaluationTask(job.recipe.key, seed), job,
                       prediction_timer=lambda: PredictionTimer(policy))
    folds = result['folds']
    if len(folds) != len(job.folds) or any(row['keys'] != fold.score.rows.tolist()
                                           for row, fold in zip(folds, job.folds, strict=True)):
        raise ValueError('The evaluation lost one or more requested TRAIN objects or folds')
    sizes = [len(row['keys']) for row in folds]
    timings = [row['prediction_seconds'] for row in folds]
    if any(seconds <= 0 for seconds in timings):
        raise ValueError('Expected positive inference timings for each fold')
    return dict(status='succeeded', fold_quality=[row['balanced_accuracy'] for row in folds],
                fold_log_loss=[row['log_loss'] for row in folds],
                prediction_seconds=median(timings),
                prediction_objects_per_second=median(size / seconds for size, seconds in
                                                     zip(sizes, timings, strict=True)),
                prediction_score_batch_rows=sizes, timing_warmups=policy.warmups, timing_repeats=policy.repeats,
                measurement_device=job.device if job.graph.requires_cuda else 'cpu',
                evaluation_seconds=perf_counter() - started, peak_cuda_reserved_mib=peak())


def finalize_case(case, panel, description, policy, store, *, measure=measure_trial):
    context_start = perf_counter()
    base = case['source']
    seed, device = base['seed'], base['accelerator']['device']
    folds = _folds(panel, description)
    recipes = {name: TrainingHyperparameters(**value) for name, value in base['recipes'].items()}
    classes = tuple(description['classes'])
    original = parse_tsc_graph(base['winner']['graph'])
    untouched = TscRecipe(original.key)
    setup_seconds = perf_counter() - context_start

    def evaluate(graph, recipe):
        def fit(part, settings):
            job = TscJob(part, folds, classes, recipes, device, settings)
            try:
                return measure(job, seed, policy)
            except (TimeoutError, MemoryError, ValueError) as error:
                return dict(status='error', reason=type(error).__name__, detail=str(error))
            except RuntimeError as error:
                import torch

                if isinstance(error, torch.cuda.OutOfMemoryError):
                    return dict(status='error', reason='CudaOutOfMemory', detail=str(error))
                raise
        return store(graph, recipe, fit)

    control = evaluate(original, untouched)
    if isinstance(control, EvaluationFailure):
        return dict(status='incomplete', reason='reference_measurement_unavailable', variants={},
                    trials=list(store.readouts.values()))
    pruned = prune_graph(original, lambda graph: evaluate(graph, TscRecipe(graph.key)), enabled=True,
                         policy=policy.pruning, reference=control)
    lighter = TscRecipe(pruned.graph.key)
    lighter_control = evaluate(pruned.graph, lighter)

    def tune(graph, baseline, *, constraint=None):
        job = TscJob(graph, folds, classes, recipes, device)
        sizes = tuple(size for group in fold_groups(job, seed) for fold in group
                      for size in (len(fold.fit.rows), len(fold.epoch_fit) or
                                   (len(fold.fit.rows) - len(fold.epoch_validation))))
        return tune_graph(graph, recipes, sizes, int(panel.features.shape[-1]), evaluate,
                          max_trials=policy.tuning_trials, reference=baseline, constraint=constraint)

    def preserve_pruning(measurement):
        guard = pruning_guard(control, measurement, policy.pruning)
        return None if guard == 'accepted' else guard

    tuned = tune(original, control)
    both = tuned if pruned.graph.key == original.key else tune(
        pruned.graph, lighter_control, constraint=preserve_pruning)
    variants = dict(
        A=freeze_graph(original, untouched, 'unchanged'),
        B=freeze_graph(pruned.graph, lighter, pruned.reason),
        C=freeze_graph(original, tuned.recipe, tuned.reason),
        D=freeze_graph(pruned.graph, both.recipe, both.reason),
    )
    extended = case.get('continued')
    if extended is not None:
        graph = parse_tsc_graph(extended['winner']['graph'])
        variants['continued'] = freeze_graph(graph, TscRecipe(graph.key), 'extended_search_only')
    for item in variants.values():
        graph = parse_tsc_graph(item['graph'])
        item['complexity'] = asdict(complexity(graph))
        request = dict(scope=store.scope, graph=graph.key, recipe=item['recipe_sha256'])
        item['train_measurement'] = store.readouts.get(_key(request))
    return dict(status='complete', variants=variants, setup_seconds=setup_seconds,
                pruning=[dict(graph_sha256=row.graph.key, edit=row.edit, result=row.result) for row in pruned.trials],
                tuning={'C': [dict(recipe=row.recipe.record(), status=row.status) for row in tuned.trials],
                        'D': [dict(recipe=row.recipe.record(), status=row.status) for row in both.trials]},
                trials=list(store.readouts.values()))
