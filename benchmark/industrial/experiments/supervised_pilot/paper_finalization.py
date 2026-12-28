"""Freeze and assess paired A/B/C/D variants on disjoint roles inside TRAIN."""

from collections import Counter
from dataclasses import asdict, dataclass
import re
from statistics import mean

from ...protocols.paper import _digest, _number, identity
from ...protocols.schema import ProtocolError, integer, string
from .data import read_assessment, read_development
from .execution import _folds
from .paper_finalization_trials import TrialScores, request_for, score_record
from .runtime import ValidationFold, fold_groups
from .search_journal import runtime_revision
from .tsc_continuation import checked_payload, seal_record
from .tsc_followup import VARIANTS, _check_confirmatory
from .tsc_followup_trials import TrialPolicy, freeze_graph
from .tsc_pruning import EvaluationFailure, complexity, pruning_candidates, pruning_guard
from .tsc_runtime_v3 import TscJob
from .tsc_space_v3 import VERSION as GRAPH_VERSION, parse_tsc_graph
from .tsc_tuning import GRID_VERSION, TscRecipe, _nodes, parse_tsc_recipe, tune_graph
from .tsc_v3_official import _matches_budget
from .tsc_v3_ucr import FALLBACK
from .training import TrainingHyperparameters


VERSION = 'paper-tsc-finalization@1'
PAIRS = (('B', 'A'), ('C', 'A'), ('D', 'A'), ('D', 'B'), ('D', 'C'))


@dataclass(frozen=True)
class Policy:
    trials: TrialPolicy
    max_pruned_nodes: int
    max_removed_nodes: int
    log_loss_increase: float | None
    protected_operations: tuple[str, ...] = ()
    prediction_atol: float = 1e-6

    def __post_init__(self):
        if not isinstance(self.trials, TrialPolicy):
            raise ProtocolError('Pin the existing pruning and tuning budgets')
        integer(self.max_pruned_nodes, 'pruned graph size')
        integer(self.max_removed_nodes, 'maximum nodes removed')
        if self.log_loss_increase is not None and _number(self.log_loss_increase, 'log loss tolerance') < 0:
            raise ProtocolError('Log loss tolerance cannot be negative')
        if not 0 <= _number(self.prediction_atol, 'serving prediction tolerance') <= 1:
            raise ProtocolError('Expected an absolute serving prediction tolerance in [0, 1]')
        _ordered_strings(self.protected_operations, 'protected operations')


def _ordered_strings(items, name):
    if (type(items) is not tuple or any(not isinstance(item, str) or not item or item != item.strip() for item in items)
            or tuple(sorted(set(items))) != items):
        raise ProtocolError(f'{name} must be unique and in a fixed order')


@dataclass(frozen=True)
class Plan:
    dataset: str
    seed: int
    archive_sha256: str
    train_sha256: str
    split_sha256: str
    development_sha256: str
    assessment_sha256: str
    search_sha256: str
    runtime_sha256: str
    serving_runtime_sha256: str
    device: str
    batch_size: int
    policy: Policy
    cohort: str = 'technical'
    excluded_datasets: tuple[str, ...] = ()

    def __post_init__(self):
        string(self.dataset, 'dataset')
        integer(self.seed, 'seed', minimum=0)
        integer(self.batch_size, 'batch size')
        if (self.seed >= 2**32 or not isinstance(self.policy, Policy) or self.cohort not in ('technical', 'confirmatory')
                or not isinstance(self.device, str) or not re.fullmatch(r'cpu|cuda:(0|[1-9][0-9]*)', self.device)):
            raise ProtocolError('Invalid seed, deployment scope or policy')
        for field in ('archive_sha256', 'train_sha256', 'split_sha256', 'development_sha256', 'assessment_sha256',
                      'search_sha256', 'runtime_sha256', 'serving_runtime_sha256'):
            _digest(getattr(self, field), field)
        if self.assessment_sha256 == self.development_sha256:
            raise ProtocolError('Development and assessment require separate sealed receipts')
        _ordered_strings(self.excluded_datasets, 'dataset exclusions')

    @property
    def key(self):
        return identity(dict(version=VERSION, tuning_grid=GRID_VERSION, **asdict(self)))


def _check_plan(plan, expected_sha256):
    if plan.key != expected_sha256 or plan.runtime_sha256 != runtime_revision():
        raise ProtocolError('Plan or runtime differs from its independent pin')
    if plan.cohort == 'confirmatory':
        _check_confirmatory(plan.archive_sha256, {plan.dataset}, plan.excluded_datasets)
    if plan.dataset in FALLBACK:
        raise ProtocolError('A fixed UCR 1-NN fallback is not a graph finalization case')


def _source(plan, source):
    if (identity(source) != plan.search_sha256 or source.get('official_test_used') is not False
            or (source.get('dataset'), source.get('seed'), source.get('train_sha256'), source.get('development_sha256'))
            != (plan.dataset, plan.seed, plan.train_sha256, plan.development_sha256)
            or source.get('status') != 'complete' or source.get('graph_version') != GRAPH_VERSION
            or not _matches_budget(source)):
        raise ProtocolError('Expected a complete source graph selected only on this development receipt')
    _digest(source.get('runtime_sha256'), 'source runtime')
    winner = source['winner']
    graph = parse_tsc_graph(winner['graph'])
    if graph.key != winner['graph_sha256'] or not 0 <= _number(winner['loss'], 'source loss') <= 1:
        raise ProtocolError('Invalid source winner')
    return graph


def _partition(left, right, full):
    return (len(left) + len(right) == len(full) and set(left).isdisjoint(right)
            and set(left).union(right) == set(full))


def _check_epoch(fit, epoch_fit, epoch_validation, classes):
    if (not _partition(epoch_fit, epoch_validation, fit.rows)
            or any(set(fit.take(keys).target) != set(classes) for keys in (epoch_fit, epoch_validation))):
        raise ProtocolError('Epoch selection must partition the corresponding TRAIN fit and retain every class')


def _development(plan, source, directory):
    panel, description = read_development(directory, plan.development_sha256)
    classes = tuple(description['classes'])
    if ((panel.dataset, description['train_sha256'], description['split_sha256'])
            != (plan.dataset, plan.train_sha256, plan.split_sha256)
            or not len(set(classes)) == len(classes) >= 2 or tuple(source['classes']) != classes
            or len(set(panel.rows)) != len(panel.rows)):
        raise ProtocolError('Development differs in its sealed provenance, object identity or class order')
    recipes = {name: TrainingHyperparameters(**value) for name, value in source['recipes'].items()}
    return panel, description, classes, recipes


def _inner_folds(panel, description, classes):
    folds = _folds(panel, description)
    scored = [row for fold in folds for row in fold.score.rows]
    if len(folds) < 2 or Counter(scored) != Counter(panel.rows):
        raise ProtocolError('Inner scoring folds must partition development exactly once')
    for fold in folds:
        if not _partition(fold.fit.rows, fold.score.rows, panel.rows) or set(fold.score.target) != set(classes):
            raise ProtocolError('Every inner fold requires disjoint fit and score rows and all class labels')
        _check_epoch(fold.fit, fold.epoch_fit, fold.epoch_validation, classes)
    return folds


def _pruning_options(graph, policy):
    original = complexity(graph)
    protected = set(policy.protected_operations)

    def footprint(item):
        names = Counter(name for part in item.components for name, _ in _nodes(part) if name in protected)
        if len(item.components) > 1 and item.fusion in protected:
            names[item.fusion] += 1
        return names

    required = footprint(graph)
    return tuple(option for option in pruning_candidates(graph, policy.trials.pruning.max_trials)
                 if complexity(option.graph).nodes <= policy.max_pruned_nodes
                 and original.nodes - complexity(option.graph).nodes <= policy.max_removed_nodes
                 and footprint(option.graph) == required)


def _quality_guard(reference, candidate, policy):
    before, after = reference.measurement, candidate.measurement
    rule = policy.trials.pruning
    gap = tuple(a - b for a, b in zip(before.fold_quality, after.fold_quality, strict=True))
    if max(gap) > rule.fold_drop + 1e-12:
        return 'fold_quality_drop'
    if mean(gap) > rule.mean_drop + 1e-12:
        return 'mean_quality_drop'
    if policy.log_loss_increase is not None and max(b - a for a, b in zip(
            reference.log_losses, candidate.log_losses, strict=True)) > policy.log_loss_increase + 1e-12:
        return 'log_loss_increased'
    return 'accepted'


def _pruning_guard(reference, candidate, policy):
    guard = _quality_guard(reference, candidate, policy)
    if guard != 'accepted':
        return guard
    timing_guard = pruning_guard(reference.measurement, candidate.measurement, policy.trials.pruning)
    if timing_guard != 'accepted':
        return timing_guard
    before, after = reference.measurement.predict_seconds, candidate.measurement.predict_seconds
    return ('accepted' if before > after and after <= before * (1 - policy.trials.pruning.latency_noise)
            else 'no_measurable_speedup')


def _trials(plan, phase, folds, classes, recipes, evaluate, scope):
    results = {}

    def read(graph, recipe):
        if (graph.key, recipe.key) not in results:
            request = request_for(plan, phase, graph, recipe, folds, classes, recipes, plan.seed, scope=scope)
            result = evaluate(request)
            if not isinstance(result, EvaluationFailure):
                if not isinstance(result, TrialScores):
                    raise ProtocolError('Evaluator must return typed TRAIN trial receipts')
                result.validate(request)
            results[graph.key, recipe.key] = result
        return results[graph.key, recipe.key]

    return read, results


def _tune(plan, graph, baseline, evaluate, guard, panel, folds, classes, recipes):
    job = TscJob(graph, folds, classes, recipes, plan.device)
    sizes = tuple(size for group in fold_groups(job, plan.seed) for fold in group
                  for size in (len(fold.fit.rows), len(fold.epoch_fit) or len(fold.fit.rows) - len(fold.epoch_validation)))

    def measure(part, recipe):
        scores = evaluate(part, recipe)
        if isinstance(scores, EvaluationFailure):
            return scores
        verdict = guard(scores)
        return scores.measurement if verdict == 'accepted' else EvaluationFailure(verdict)

    return tune_graph(graph, recipes, sizes, panel.features.shape[-1], measure,
                      max_trials=plan.policy.trials.tuning_trials, reference=baseline.measurement)


def freeze_selection(plan, expected_sha256, source, development, *, evaluate):
    """Use only sealed development inputs; return a decision to pin before assessment."""
    _check_plan(plan, expected_sha256)
    original = _source(plan, source)
    panel, description, classes, recipes = _development(plan, source, development)
    folds = _inner_folds(panel, description, classes)
    read, evidence = _trials(plan, 'selection', folds, classes, recipes, evaluate, expected_sha256)
    base = TscRecipe(original.key)
    control = read(original, base)
    common = dict(version=VERSION, plan_sha256=expected_sha256, source_sha256=plan.search_sha256,
                  official_test_used=False)
    if isinstance(control, EvaluationFailure):
        return seal_record(dict(**common, status='incomplete', reason=control.reason))

    candidates, pruning = [], []
    for option in _pruning_options(original, plan.policy):
        graph = option.graph
        scores = read(graph, TscRecipe(graph.key))
        verdict = scores.reason if isinstance(
            scores, EvaluationFailure) else _pruning_guard(control, scores, plan.policy)
        pruning.append(dict(graph_sha256=graph.key, edit=option.edit, result=verdict))
        if not isinstance(scores, EvaluationFailure) and verdict == 'accepted':
            size = complexity(graph)
            order = (size.fitted_nodes, size.nodes, scores.measurement.predict_seconds,
                     -scores.measurement.score, graph.key)
            candidates.append((order, graph, option.edit, scores))
    if candidates:
        _, pruned, edit, b_score = min(candidates, key=lambda row: row[0])
    else:
        pruned, edit, b_score = original, 'no_admissible_pruning', control

    c = _tune(plan, original, control, read, lambda score: _quality_guard(control, score, plan.policy),
              panel, folds, classes, recipes)
    d = c if pruned.key == original.key else _tune(
        plan, pruned, b_score, read, lambda score: _pruning_guard(control, score, plan.policy),
        panel, folds, classes, recipes)
    variants = dict(A=freeze_graph(original, base, 'unchanged'), B=freeze_graph(pruned, TscRecipe(pruned.key), edit),
                    C=freeze_graph(original, c.recipe, c.reason), D=freeze_graph(pruned, d.recipe, d.reason))
    trials = [dict(graph_sha256=graph, recipe_sha256=recipe,
                   result={'failure': result.reason} if isinstance(result, EvaluationFailure) else score_record(result))
              for (graph, recipe), result in evidence.items()]
    return seal_record(dict(**common, status='complete', variants=variants, pruning=pruning, trials=trials,
                            tuning={arm: [dict(recipe_sha256=t.recipe.key, status=t.status) for t in result.trials]
                                    for arm, result in (('C', c), ('D', d))}))


def _validate_frozen(plan, source_graph, freeze, freeze_sha256):
    data = checked_payload(freeze, freeze_sha256)
    if (data.get('version') != VERSION or data.get('plan_sha256') != plan.key
            or data.get('source_sha256') != plan.search_sha256 or data.get('status') != 'complete'
            or data.get('official_test_used') is not False or set(data.get('variants', {})) != set(VARIANTS)):
        raise ProtocolError('Expected a complete, independently pinned A/B/C/D selection')
    arms = {}
    for arm in VARIANTS:
        row = data['variants'][arm]
        graph = parse_tsc_graph(row['graph'])
        recipe = parse_tsc_recipe(row['node_recipe']).validate(graph)
        if (graph.key, recipe.key) != (row['graph_sha256'], row['recipe_sha256']):
            raise ProtocolError('A frozen graph or recipe does not match its own digest')
        arms[arm] = graph, recipe
    (a, ar), (b, br), (c, cr), (d, dr) = (arms[arm] for arm in VARIANTS)
    if (a.key != source_graph.key or c.key != a.key or d.key != b.key or ar.overrides or br.overrides
            or (b.key == a.key and cr.key != dr.key)
            or (b.key != a.key and b.key not in {option.graph.key for option in _pruning_options(a, plan.policy)})):
        raise ProtocolError('Frozen A/B/C/D variants violate the single-source factorial design')
    return arms


def _summary(graph, recipe, scores, batch_size):
    size = complexity(graph)
    record = dict(graph_sha256=graph.key, recipe_sha256=recipe.key, fitted_nodes=size.fitted_nodes,
                  total_nodes=size.nodes)
    if isinstance(scores, EvaluationFailure):
        return dict(**record, status='unavailable', reason=scores.reason)
    fold, = scores.folds
    c50 = fold.latency.c50_ns
    return dict(**record, status='scored', accuracy=fold.accuracy, balanced_accuracy=fold.balanced_accuracy,
                log_loss=fold.log_loss, c50_ns=c50, objects_per_second=batch_size * 1e9 / c50,
                parameter_count=fold.parameter_count, receipt=score_record(scores))


def score_assessment(plan, expected_sha256, source, freeze, freeze_sha256, development, assessment, *, evaluate):
    """Check the frozen decision before opening the reserved TRAIN assessment."""
    _check_plan(plan, expected_sha256)
    arms = _validate_frozen(plan, _source(plan, source), freeze, freeze_sha256)
    panel, description, classes, recipes = _development(plan, source, development)
    epoch_fit, epoch_val = tuple(description['final_epoch_fit']), tuple(description['final_epoch_validation'])
    _check_epoch(panel, epoch_fit, epoch_val, classes)
    holdout = read_assessment(assessment, plan.assessment_sha256, panel, description)
    if set(holdout.target) != set(classes):
        raise ProtocolError('Reserved assessment must retain the frozen class order and support')
    fold = ValidationFold(panel, holdout, epoch_val, epoch_fit)
    read, _ = _trials(plan, 'assessment', (fold,), classes, recipes, evaluate, freeze_sha256)
    measurements = {arm: read(*value) for arm, value in arms.items()}
    variants = {arm: _summary(*arms[arm], result, plan.batch_size) for arm, result in measurements.items()}
    contrasts = []
    for treatment, control in PAIRS:
        left, right = variants[treatment], variants[control]
        pair = dict(treatment=treatment, control=control)
        if left['status'] != 'scored' or right['status'] != 'scored':
            contrasts.append(dict(**pair, status='unavailable'))
            continue
        metrics = ('accuracy', 'balanced_accuracy', 'log_loss', 'total_nodes', 'fitted_nodes',
                   'parameter_count', 'c50_ns', 'objects_per_second')
        delta = {key: None if left[key] is None or right[key] is None else left[key] - right[key] for key in metrics}
        guard = None
        if (treatment, control) in (('B', 'A'), ('D', 'C')):
            guard = ('unchanged_structure' if left['graph_sha256'] == right['graph_sha256'] else
                     _pruning_guard(measurements[control], measurements[treatment], plan.policy))
        contrasts.append(dict(**pair, status='paired', delta=delta, observed_pruning_guard=guard))
    return seal_record(dict(version=VERSION, plan_sha256=expected_sha256, freeze_sha256=freeze_sha256,
                            role='train_assessment', official_test_used=False, variants=variants, contrasts=contrasts))
