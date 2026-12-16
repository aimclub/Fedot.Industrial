"""Opt-in PAPER-04 search controller, separate from the production TSC campaign."""

from collections import Counter
from dataclasses import asdict, dataclass
from math import isfinite
from random import Random
import re
from statistics import mean
from time import perf_counter

from .data import canonical_bytes, digest
from .paper_dag_space import DagSpace, Shape, ShapeRejection, draw


VERSION = 'industrial_paper_dag_contrast@1'
ARMS = {
    'fixed': (Shape.TREE, 'fixed'),
    'tree_evolution': (Shape.TREE, 'evolution'),
    'dag_evolution': (Shape.DAG, 'evolution'),
    'dag_random': (Shape.DAG, 'random'),
}
ELITE_PARENTS = 2
_STATUSES = ('invalid', 'shape_rejected', 'duplicate', 'scored', 'failed', 'timed_out')


@dataclass(frozen=True)
class Budget:
    evaluations: int = 32
    proposals: int = 160

    def __post_init__(self):
        if (type(self.evaluations) is not int or type(self.proposals) is not int
                or not 4 <= self.evaluations <= self.proposals):
            raise ValueError('The common budget must cover all four starts and bound unique evaluations')


@dataclass(frozen=True)
class Plan:
    dataset: str
    space: DagSpace
    seed: int
    train_sha256: str
    development_sha256: str
    split_sha256: str
    runtime_sha256: str
    budget: Budget = Budget()

    def __post_init__(self):
        if (type(self.dataset) is not str or not self.dataset.strip() or not isinstance(self.space, DagSpace)
                or not isinstance(self.budget, Budget) or type(self.seed) is not int or not 0 <= self.seed < 2**32):
            raise ValueError('Expected a dataset, typed graph space, budget and seed')
        for value in (self.train_sha256, self.development_sha256, self.split_sha256, self.runtime_sha256):
            if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None:
                raise ValueError('The contrast requires pinned TRAIN, development, split and runtime digests')

    def record(self):
        return dict(**{**asdict(self), 'space': self.space.record()}, version=VERSION, role='train_inner',
                    objective='balanced_accuracy_loss', arms={key: (shape.value, method)
                                                              for key, (shape, method) in ARMS.items()},
                    elite_parents=ELITE_PARENTS)

    @property
    def key(self):
        return digest(canonical_bytes(self.record()))


@dataclass(frozen=True)
class Outcome:
    status: str
    seconds: float
    loss: float | None = None
    reason: str | None = None

    def __post_init__(self):
        if (self.status not in _STATUSES[3:] or type(self.seconds) not in (int, float)
                or not isfinite(self.seconds) or self.seconds < 0):
            raise ValueError('Expected a valid evaluation outcome')
        if self.status == 'scored':
            if type(self.loss) not in (int, float) or not 0 <= self.loss <= 1 or self.reason is not None:
                raise ValueError('A successful evaluation requires a balanced-accuracy loss')
        elif self.loss is not None or not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError('An unsuccessful evaluation requires a reason and no loss')


def _choose_parent(strategy, admitted, scored, rng):
    if strategy == 'evolution' and scored:
        leaders = sorted(scored, key=lambda key: (scored[key], key))[:ELITE_PARENTS]
        return admitted[rng.choice(leaders)]
    return rng.choice(tuple(admitted.values()))


def _check_plan(plan, pin):
    if plan.key != pin:
        raise ValueError('DAG contrast plan differs from its independent pin')


def run_arm(plan, plan_sha256, arm, evaluate):
    """Run a bounded arm with an injected, pre-bound TRAIN-only evaluator."""
    _check_plan(plan, plan_sha256)
    if arm not in ARMS:
        raise ValueError(f'Unknown DAG contrast arm: {arm!r}')
    shape, strategy = ARMS[arm]
    initial = plan.space.initial()
    for graph in initial:
        plan.space.validate(graph, Shape.TREE)
    evaluation_limit = 1 if strategy == 'fixed' else plan.budget.evaluations
    proposal_limit = 1 if strategy == 'fixed' else plan.budget.proposals
    rng = Random(plan.seed)
    admitted, scored, attempts = {}, {}, []
    started = perf_counter()
    for index in range(proposal_limit):
        parent = None
        if index < len(initial):
            family, graph, error = 'initial', initial[index], None
        else:
            parent = _choose_parent(strategy, admitted, scored, rng)
            family, graph, error = draw(plan.space, parent, rng, initial)
        row = dict(family=family, parent=None if parent is None else parent.key,
                   graph_sha256=None if graph is None else graph.key)
        attempts.append(row)
        if graph is None:
            row.update(status='invalid', reason=error)
            continue
        try:
            features = plan.space.validate(graph, shape)
        except ShapeRejection as exc:
            row.update(status='shape_rejected', reason=str(exc))
            continue
        except ValueError as exc:
            row.update(status='invalid', reason=str(exc))
            continue
        if graph.key in admitted:
            row.update(status='duplicate')
            continue
        admitted[graph.key] = graph
        outcome = evaluate(graph)
        if not isinstance(outcome, Outcome):
            raise TypeError('Expected an Outcome from the TRAIN evaluator')
        row.update(**asdict(outcome), structure=features, graph=graph.record())
        if outcome.status == 'scored':
            scored[graph.key] = outcome.loss
        if len(admitted) == evaluation_limit:
            break
    counts = Counter(row['status'] for row in attempts)
    best = min(scored, key=lambda key: (scored[key], key)) if scored else None
    return dict(version=VERSION, plan_sha256=plan_sha256, arm=arm, role='train_inner',
                shape=shape.value, strategy=strategy, evaluation_limit=evaluation_limit, proposal_limit=proposal_limit,
                status='complete' if len(scored) == evaluation_limit else 'incomplete',
                counts={status: counts[status] for status in _STATUSES},
                admitted=len(admitted), elapsed_seconds=perf_counter() - started,
                winner=None if best is None else dict(graph_sha256=best, loss=scored[best]), attempts=attempts)


def paired_contrasts(plan, plan_sha256, reports):
    """Report the two predeclared loss contrasts with explicit missingness."""
    _check_plan(plan, plan_sha256)
    indexed = {}
    for report in reports:
        arm = report['arm']
        if (report['version'] != VERSION or report['plan_sha256'] != plan_sha256
                or report['role'] != 'train_inner' or arm not in ARMS or arm in indexed):
            raise ValueError('DAG contrast expects one report per frozen arm on the same TRAIN plan')
        shape, strategy = ARMS[arm]
        limit = 1 if arm == 'fixed' else plan.budget.evaluations
        cap = 1 if arm == 'fixed' else plan.budget.proposals
        if ((report['shape'], report['strategy'], report['evaluation_limit'], report['proposal_limit'])
                != (shape.value, strategy, limit, cap)):
            raise ValueError('DAG contrast arm differs in shape, strategy or budget')
        attempts = report['attempts']
        counts = Counter(row['status'] for row in attempts)
        admitted = sum(counts[status] for status in _STATUSES[3:])
        if (counts.keys() - set(_STATUSES) or len(attempts) > cap or admitted > limit or admitted != report['admitted']
                or report['counts'] != {status: counts[status] for status in _STATUSES}
                or report['status'] != ('complete' if counts['scored'] == limit else 'incomplete')):
            raise ValueError('DAG contrast arm has inconsistent attempt or coverage accounting')
        scored = [(row['loss'], row['graph_sha256']) for row in attempts if row['status'] == 'scored']
        if any(type(loss) not in (int, float) or not 0 <= loss <= 1 for loss, _ in scored):
            raise ValueError('DAG contrast arm contains an invalid successful loss')
        best = min(scored, default=None)
        if report['winner'] != (dict(loss=best[0], graph_sha256=best[1]) if best else None):
            raise ValueError('DAG contrast winner does not match the recorded evaluations')
        indexed[arm] = report
    contrasts = {}
    for name, reference in (('structure', 'tree_evolution'), ('strategy', 'dag_random')):
        methods = 'dag_evolution', reference
        states = {method: indexed.get(method, {}).get('status', 'missing') for method in methods}
        delta = (indexed[methods[0]]['winner']['loss'] - indexed[reference]['winner']['loss']
                 if all(state == 'complete' for state in states.values()) else None)
        contrasts[name] = dict(methods=methods, states=states, dag_evolution_minus_reference_loss=delta)
    return dict(dataset=plan.dataset, seed=plan.seed, plan_sha256=plan_sha256, contrasts=contrasts,
                coverage={arm: indexed.get(arm, {}).get('counts') for arm in ARMS},
                elapsed_seconds={arm: indexed.get(arm, {}).get('elapsed_seconds') for arm in ARMS},
                fixed_reference=indexed.get('fixed', {}).get('winner'))


def run_on_development(plan, plan_sha256, arm, development):
    """Optional real executor, limited to the sealed inner TRAIN folds and common DAG evaluator."""
    from .dag_comparison import _evaluate_arm
    from .data import read_development
    from .execution import _folds
    from .search_journal import runtime_revision

    _check_plan(plan, plan_sha256)
    if arm not in ARMS or runtime_revision() != plan.runtime_sha256:
        raise ValueError('DAG contrast requires the frozen arm and runtime')
    panel, receipt = read_development(development, plan.development_sha256)
    if (panel.dataset, panel.features.shape[1:], receipt.get('train_sha256'), receipt.get('split_sha256')) != (
            plan.dataset, (plan.space.channels, plan.space.length), plan.train_sha256, plan.split_sha256):
        raise ValueError('Sealed TRAIN development data do not match the DAG contrast plan')
    classes, folds = tuple(receipt['classes']), _folds(panel, receipt)
    if len(classes) < 2 or not folds or any(
            set(part.target) != set(classes) for fold in folds for part in (fold.fit, fold.score)):
        raise ValueError('The classical TSC contrast requires all classes on each TRAIN fold')

    def evaluate(graph):
        started = perf_counter()
        try:
            scores = [_evaluate_arm(graph, fold, classes, plan.seed)['metrics']['balanced_accuracy']
                      for fold in folds]
        except TimeoutError as error:
            return Outcome('timed_out', perf_counter() - started, reason=str(error) or 'Evaluation timed out')
        except (RuntimeError, ValueError, ImportError) as error:
            return Outcome('failed', perf_counter() - started, reason=f'{type(error).__name__}: {error}')
        return Outcome('scored', perf_counter() - started, loss=1 - mean(scores))

    return run_arm(plan, plan_sha256, arm, evaluate)
