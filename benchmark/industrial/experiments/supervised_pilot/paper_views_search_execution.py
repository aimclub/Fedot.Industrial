"""Freeze nested TRAIN roles before adaptive or fixed-menu mixture selection."""

from dataclasses import asdict, dataclass
from random import Random

from .data import canonical_bytes, digest, read_development
from .paper_views_execution import Plan as FixedPlan
from .paper_views_execution import _checked_labels, _collect_branches
from .paper_views_search import CATALOG, FIXED_MENU, LIBRARY, STARTS, WIDTH_LIMITS, paired_score, select


VERSION = 'paper-views-search@1'


@dataclass(frozen=True)
class FoldRoles:
    outer_fit: tuple[int, ...]
    outer_score: tuple[int, ...]
    selection_fit: tuple[int, ...]
    selection_score: tuple[int, ...]
    selection_epoch_validation: tuple[int, ...]


@dataclass(frozen=True)
class Plan:
    fixed: FixedPlan
    folds: tuple[FoldRoles, ...]

    def __post_init__(self):
        if (not isinstance(self.fixed, FixedPlan) or type(self.folds) is not tuple or not self.folds
                or not all(isinstance(fold, FoldRoles) for fold in self.folds)):
            raise ValueError('Expected the fixed control plan and frozen nested folds')

    def record(self):
        return dict(version=VERSION, question='Q-VIEWS', fixed=self.fixed.record(),
                    folds=[asdict(fold) for fold in self.folds], combiner='probability_mean',
                    catalog=CATALOG, starts=STARTS, fixed_menu=FIXED_MENU, width_limits=WIDTH_LIMITS,
                    library=LIBRARY, selection_metric='accuracy', official_test_used=False)

    @property
    def key(self):
        return digest(canonical_bytes(self.record()))


def _role_keys(fold, codec, seed, index):
    outer_fit, outer_score = (tuple(map(int, panel.rows)) for panel in (fold.fit, fold.score))
    inner_score = tuple(map(int, fold.epoch_validation))
    fit_set, score_set, inner_score_set = set(outer_fit), set(outer_score), set(inner_score)
    if (not score_set or len(fit_set) != len(outer_fit) or len(score_set) != len(outer_score)
            or fit_set & score_set or len(inner_score_set) != len(inner_score) or not inner_score_set < fit_set
            or not inner_score_set):
        raise ValueError('Expected disjoint outer TRAIN roles and mixture selection wholly inside fit')
    inner_fit = tuple(key for key in outer_fit if key not in inner_score_set)
    if fold.epoch_fit and (len(fold.epoch_fit) != len(inner_fit) or set(fold.epoch_fit) != set(inner_fit)):
        raise ValueError('The sealed epoch-fit role differs from the selection-training pool')
    fit = fold.fit.take(inner_fit)
    labels = codec.encode(fit.target)
    rng = Random(f'{seed}:{index}')
    validation = []
    for label in range(len(codec.classes)):
        keys = sorted(key for key, target in zip(inner_fit, labels, strict=True) if target == label)
        if len(keys) < 2:
            raise ValueError('Every class needs at least two rows in the selection-training pool')
        validation.extend(rng.sample(keys, max(1, len(keys) // 5)))
    return FoldRoles(outer_fit, outer_score, inner_fit, inner_score, tuple(sorted(validation)))


def _load_context(fixed, development):
    from .execution import _folds
    from .runtime import ValidationFold
    from .search_journal import runtime_revision
    from .training import LabelCodec

    if not isinstance(fixed, FixedPlan) or runtime_revision() != fixed.runtime_sha256:
        raise ValueError('Expected the frozen control plan and runtime')
    panel, receipt = read_development(development, fixed.development_sha256)
    if (panel.dataset, receipt.get('train_sha256'), receipt.get('split_sha256')) != (
            fixed.dataset, fixed.train_sha256, fixed.split_sha256):
        raise ValueError('Sealed TRAIN data do not match the representation plan')
    codec, outer_folds = LabelCodec(receipt['classes']), _folds(panel, receipt)
    contexts = []
    for index, outer in enumerate(outer_folds):
        roles = _role_keys(outer, codec, fixed.seed, index)
        validation = set(roles.selection_epoch_validation)
        epoch_fit = tuple(key for key in roles.selection_fit if key not in validation)
        inner = ValidationFold(outer.fit.take(roles.selection_fit), outer.fit.take(roles.selection_score),
                               roles.selection_epoch_validation, epoch_fit)
        labels = _checked_labels(inner, codec)
        contexts.append((roles, inner, labels, outer))
    return Plan(fixed, tuple(item[0] for item in contexts)), codec, contexts


def prepare_plan(fixed, development):
    """Derive and inspect exact nested keys without running the branch fits."""
    plan, _, _ = _load_context(fixed, development)
    return plan


def _run_fold(plan, index, codec, context):
    roles, inner, inner_labels, outer = context
    branch_seeds = dict.fromkeys(LIBRARY, plan.fixed.seed)
    library, failed = _collect_branches(inner, codec, branch_seeds, plan.fixed.device)
    result = dict(fold_index=index, roles=asdict(roles), selection=dict(branches=library, failures=failed),
                  paired_rows=0)
    if failed:
        return dict(result, status='incomplete_selection')
    histories = select(plan.fixed.seed, roles.selection_score, codec.classes, inner_labels, library)
    winners = {policy: row['winner'] for policy, row in histories.items()}
    frozen = dict(plan_sha256=plan.key, fold_index=index, winners=winners)
    result['selection'].update(policies=histories, freeze={**frozen, 'sha256': digest(canonical_bytes(frozen))})

    labels = _checked_labels(outer, codec)
    library, failed = _collect_branches(outer, codec, branch_seeds, plan.fixed.device)
    result['refit'] = dict(branches=library, failures=failed)
    if failed:
        return dict(result, status='incomplete_refit')
    paired = paired_score(roles.outer_score, codec.classes, labels, library, winners)
    return {**result, **paired, 'status': 'complete'}


def run_on_development(plan, plan_sha256, development):
    from .training import training_policy

    if not isinstance(plan, Plan) or plan.key != plan_sha256:
        raise ValueError('The nested plan differs from its independent pin')
    verified, codec, contexts = _load_context(plan.fixed, development)
    if plan.key != verified.key:
        raise ValueError('Frozen nested roles differ from the sealed development data')
    return dict(plan=plan.record(), plan_sha256=plan_sha256, classes=codec.classes,
                training_policy=asdict(training_policy()), planned_branch_fits_per_phase_and_arm=len(LIBRARY),
                folds=[_run_fold(plan, i, codec, context) for i, context in enumerate(contexts)])
