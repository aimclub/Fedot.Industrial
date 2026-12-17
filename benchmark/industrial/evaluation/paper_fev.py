"""As-of covariate admission and paired development receipts for PAPER-12B."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from ..protocols.paper import _digest, _number, identity
from ..protocols.paper_fev import METRICS, Task, exposure, task_catalog, weight_catalog
from ..protocols.schema import ProtocolError, integer, string


ROLE = 'train_validation'
GROUPS = ('clean', 'known_overlap', 'unknown_overlap')


def _timestamp(value):
    string(value, 'timestamp')
    try:
        stamp = datetime.fromisoformat(value[:-1] + '+00:00' if value.endswith('Z') else value)
    except ValueError as error:
        raise ProtocolError('Expected an ISO 8601 timestamp') from error
    if stamp.utcoffset() is None:
        raise ProtocolError('Forecast timestamps must include their time zone')
    return stamp


def _ordered_subset(names, declared, role):
    if (type(names) is not tuple or any(not isinstance(name, str) for name in names)
            or names != tuple(name for name in declared if name in names)):
        raise ProtocolError(f'{role} covariates must follow the declared task columns and order')


@dataclass(frozen=True)
class FutureCovariate:
    name: str
    kind: str
    evidence_sha256: str | None = None
    issued_at: str | None = None

    def validate(self, task, cutoff):
        if self.name not in task.known:
            raise ProtocolError('A target or unknown/past-only covariate cannot be exposed in the future')
        if self.kind == 'calendar':
            if self.name not in task.deterministic_calendar or self.evidence_sha256 is not None or self.issued_at is not None:
                raise ProtocolError('Only the explicitly approved deterministic calendar may omit as-of evidence')
        elif self.kind in ('as_of_forecast', 'published_schedule'):
            _digest(self.evidence_sha256, 'as-of evidence')
            if _timestamp(self.issued_at) > cutoff:
                raise ProtocolError('Future covariate was issued after the forecast origin')
        else:
            raise ProtocolError('An upstream known-future label is not evidence of availability')


@dataclass(frozen=True)
class Information:
    past: tuple[str, ...] = ()
    future: tuple[FutureCovariate, ...] = ()
    static: tuple[str, ...] = ()

    def validate(self, task, cutoff):
        _ordered_subset(self.past, task.known + task.past, 'Historical')
        _ordered_subset(self.static, task.static, 'Static')
        if type(self.future) is not tuple or any(not isinstance(col, FutureCovariate) for col in self.future):
            raise ProtocolError('Future covariates require explicit availability evidence')
        for column in self.future:
            column.validate(task, cutoff)
        _ordered_subset(tuple(col.name for col in self.future), task.known, 'Future')


def calendar_values(task, name, timestamps):
    """Compute the admitted Rossmann feature from dates, not from future table columns."""
    if name not in task.deterministic_calendar:
        raise ProtocolError('Calendar covariate is not explicitly approved on this task')
    return tuple(_timestamp(value).isoweekday() for value in timestamps)


@dataclass(frozen=True)
class DevelopmentWindow:
    index: int
    horizon: int
    cutoff: str
    last_target: str
    development_end: str
    snapshot_sha256: str
    boundary_sha256: str
    item_target_grid_sha256: str
    information: Information
    role: str = ROLE

    def validate(self, task):
        integer(self.index, 'development window index', minimum=0)
        if (self.role != ROLE or self.index >= task.count or type(self.horizon) is not int
                or self.horizon != task.horizon):
            raise ProtocolError('Only matched TRAIN-validation windows are authorized, never official TEST')
        cutoff, last_target, dev_end = map(_timestamp, (self.cutoff, self.last_target, self.development_end))
        if not cutoff < last_target <= dev_end:
            raise ProtocolError('Target extends outside the sealed development interval')
        if (isinstance(task.initial, str)
                and dev_end.astimezone(timezone.utc).replace(tzinfo=None) > datetime.fromisoformat(task.initial)):
            raise ProtocolError('Development crosses the first explicit official cutoff')
        _digest(self.snapshot_sha256, 'development snapshot')
        _digest(self.boundary_sha256, 'development/official boundary evidence')
        _digest(self.item_target_grid_sha256, 'ordered item/target grid')
        if not isinstance(self.information, Information):
            raise ProtocolError('Explicit matched information is required')
        self.information.validate(task, cutoff)

    @property
    def key(self):
        return identity(asdict(self))


@dataclass(frozen=True)
class Arm:
    name: str
    mode: str
    recipe_sha256: str
    supports_dynamic: bool
    supports_static: bool = False

    def validate(self, weights):
        string(self.name, 'model')
        _digest(self.recipe_sha256, 'model recipe')
        if type(self.supports_dynamic) is not bool or type(self.supports_static) is not bool:
            raise ProtocolError('Declare support for the supplied information')
        if self.mode == 'local_scratch' and self.name not in weights:
            return
        model = weights.get(self.name)
        if (self.mode != 'pretrained' or model is None or identity(model) != self.recipe_sha256
                or model['supports_dynamic'] != self.supports_dynamic or model['supports_static'] != self.supports_static):
            raise ProtocolError('Pretrained arm differs from its pinned weights, recipe or capabilities')

    def supports(self, info):
        return (self.supports_dynamic or not (info.past or info.future)) and (self.supports_static or not info.static)

    @classmethod
    def pretrained(cls, name):
        weights = weight_catalog()
        if name not in weights:
            raise ProtocolError('Unknown pretrained control')
        row = weights[name]
        return cls(name, 'pretrained', identity(row), row['supports_dynamic'], row['supports_static'])


@dataclass(frozen=True)
class Plan:
    task: Task
    windows: tuple[DevelopmentWindow, ...]
    control: Arm
    treatment: Arm
    metric: str = 'SQL'

    def __post_init__(self):
        if (not isinstance(self.task, Task) or type(self.windows) is not tuple or not self.windows
                or any(not isinstance(w, DevelopmentWindow) for w in self.windows)
                or not isinstance(self.control, Arm) or not isinstance(self.treatment, Arm)
                or self.control.name == self.treatment.name or self.metric not in METRICS):
            raise ProtocolError('Pin one FEV task, metrics, development windows and two different arms')
        if task_catalog().get(self.task.name) != self.task:
            raise ProtocolError('Task differs from the published FEV release')
        weights = weight_catalog()
        for arm in (self.control, self.treatment):
            arm.validate(weights)
        for window in self.windows:
            window.validate(self.task)
        indexes = tuple(w.index for w in self.windows)
        cutoffs = tuple(_timestamp(w.cutoff) for w in self.windows)
        if indexes != tuple(sorted(set(indexes))) or cutoffs != tuple(sorted(set(cutoffs))):
            raise ProtocolError('Development windows and forecast origins must be unique and ordered')

    @property
    def key(self):
        return identity(dict(basis='paper-fev-development-comparison@1', task=self.task.key, metric=self.metric,
                             windows=[w.key for w in self.windows], control=asdict(self.control),
                             treatment=asdict(self.treatment)))


@dataclass(frozen=True)
class Result:
    plan_sha256: str
    window_sha256: str
    model: str
    model_recipe_sha256: str
    metric: str
    status: str
    value: float | None
    evidence_sha256: str

    def __post_init__(self):
        for field in ('plan_sha256', 'window_sha256', 'model_recipe_sha256', 'evidence_sha256'):
            _digest(getattr(self, field), field)
        if self.status == 'scored':
            if _number(self.value, 'metric') < 0:
                raise ProtocolError('FEV error metrics cannot be negative')
        elif self.status not in ('failed', 'unsupported') or self.value is not None:
            raise ProtocolError('An unsuccessful result cannot carry a score')


def _group(exposures):
    if 'known_overlap' in exposures:
        return 'known_overlap'
    return 'unknown_overlap' if 'unknown' in exposures else 'clean'


def compare(plan, expected_sha256, results):
    """Report matching windows, with no pooling across exposure or missingness."""
    if plan.key != expected_sha256:
        raise ProtocolError('FEV development plan differs from its independent pin')
    weights = weight_catalog()
    arms = {arm.name: arm for arm in (plan.control, plan.treatment)}
    windows = {window.key: window for window in plan.windows}
    receipts = {}
    for row in results:
        if not isinstance(row, Result):
            raise ProtocolError('Expected typed development results')
        arm, window = arms.get(row.model), windows.get(row.window_sha256)
        slot = row.window_sha256, row.model
        if (arm is None or window is None or row.plan_sha256 != expected_sha256 or row.metric != plan.metric
                or row.model_recipe_sha256 != arm.recipe_sha256 or slot in receipts):
            raise ProtocolError('Result has an unmatched window, recipe, metric or information set')
        if row.status == 'scored' and not arm.supports(window.information):
            raise ProtocolError('A model that cannot use the same information cannot supply a matched result')
        receipts[slot] = row

    def outcome(window, arm):
        if (row := receipts.get((window.key, arm.name))) is not None:
            return dict(status=row.status, value=row.value, evidence_sha256=row.evidence_sha256)
        status = 'missing' if arm.supports(window.information) else 'unsupported'
        return dict(status=status, value=None, evidence_sha256=None)

    exposures = {name: exposure(weights[name], plan.task) if arm.mode == 'pretrained' else 'no_external_pretraining'
                 for name, arm in arms.items()}
    group = _group(exposures.values())
    buckets = {key: [] for key in GROUPS}
    for window in plan.windows:
        left, right = (outcome(window, arm) for arm in arms.values())
        paired = left['status'] == right['status'] == 'scored'
        buckets[group].append(dict(index=window.index, window_sha256=window.key, cutoff=window.cutoff,
                                   information=asdict(window.information), control=left, treatment=right,
                                   status='paired' if paired else 'unavailable',
                                   delta=right['value'] - left['value'] if paired else None))
    models = {name: dict(asdict(arm), checkpoint=weights.get(name, {}).get('checkpoint'))
              for name, arm in arms.items()}
    return dict(plan_sha256=expected_sha256, task=plan.task.name, task_sha256=plan.task.key, metric=plan.metric, role=ROLE,
                official_test_used=False, control_model=plan.control.name, treatment_model=plan.treatment.name,
                models=models, exposures=exposures, windows=buckets,
                coverage={key: dict(planned=len(rows), paired=sum(row['status'] == 'paired' for row in rows))
                          for key, rows in buckets.items()})
