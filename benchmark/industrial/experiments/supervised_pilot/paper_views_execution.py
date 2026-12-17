"""Run fixed representation controls on sealed inner TRAIN folds, when authorized."""

from dataclasses import asdict, dataclass
from time import perf_counter

from .data import canonical_bytes, digest, read_development
from .paper_views import BRANCHES, fixed_design, paired_fold


VERSION = 'paper-views-fixed@1'


@dataclass(frozen=True)
class Plan:
    dataset: str
    train_sha256: str
    split_sha256: str
    development_sha256: str
    runtime_sha256: str
    seed: int
    device: str

    def __post_init__(self):
        checksums = (self.train_sha256, self.split_sha256, self.development_sha256, self.runtime_sha256)
        if (not isinstance(self.dataset, str) or not self.dataset.strip() or self.dataset != self.dataset.strip()
                or type(self.seed) is not int or not 0 <= self.seed < 2**32 - 1
                or self.device not in ('cpu', 'cuda:0')
                or any(not isinstance(value, str) or len(value) != 64
                       or set(value) - set('0123456789abcdef') for value in checksums)):
            raise ValueError('Expected a dataset, sealed TRAIN and runtime digests, seed and explicit device')

    def record(self):
        arms, contrasts = fixed_design()
        return dict(version=VERSION, **asdict(self), branches=_branch_seeds(self.seed),
                    arms=arms, contrasts=contrasts, official_test_used=False)

    @property
    def key(self):
        return digest(canonical_bytes(self.record()))


def _branch_seeds(seed):
    return {name: seed + int(name.endswith('_b')) for name in BRANCHES}


def _fit_table(fit, score, codec, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from .recurrence import RecurrenceTransform

    started = perf_counter()
    transform = RecurrenceTransform()
    train, assessment = transform.transform(fit.features), transform.transform(score.features)
    scaler = StandardScaler().fit(train)
    train, assessment = scaler.transform(train), scaler.transform(assessment)
    model = LogisticRegression(C=1., max_iter=1000, random_state=seed)
    prepared = perf_counter()
    model.fit(train, codec.encode(fit.target))
    fitted = perf_counter()
    probabilities = model.predict_proba(assessment)
    if tuple(model.classes_) != tuple(range(len(codec.classes))):
        raise ValueError('Logistic regression returned a different class map')
    return dict(preparation_seconds=prepared - started, training_seconds=fitted - prepared,
                prediction_seconds=perf_counter() - fitted, device='cpu',
                feature_count=train.shape[1], trainable_parameters=model.coef_.size + model.intercept_.size,
                probabilities=probabilities.tolist(), training=None)


def _fit_raw(fit, score, validation, codec, *, seed, device, learning_rate, batch_size):
    import torch

    from .training import NeuralClassifier

    started = perf_counter()
    config = dict(channels=fit.features.shape[1], length=fit.features.shape[2], class_count=len(codec.classes),
                  learning_rate=learning_rate, batch_size=batch_size, seed=seed, device=device,
                  fit_rows=tuple(map(int, fit.rows)), epoch_validation=validation)
    model = NeuralClassifier('tsc_resnet', config)
    if device == 'cuda:0':
        torch.cuda.synchronize(device)
    prepared = perf_counter()
    model.fit(config['fit_rows'], fit.features, codec.encode(fit.target), config)
    if device == 'cuda:0':
        torch.cuda.synchronize(device)
    fitted = perf_counter()
    probabilities = model.predict_proba(score.features)
    if device == 'cuda:0':
        torch.cuda.synchronize(device)
    return dict(preparation_seconds=prepared - started, training_seconds=fitted - prepared,
                prediction_seconds=perf_counter() - fitted, device=device,
                trainable_parameters=sum(param.numel() for param in model.model.parameters() if param.requires_grad),
                probabilities=probabilities.tolist(), training=model.trace)


def _fit_branch(name, fold, codec, *, seed, device):
    from .scalogram import ScalogramSpec, default_cwt
    from .scalogram_comparison import ImageInput, WAVELETS, _predict_branch, _require_fresh_fit
    from .training import training_policy

    score = ImageInput(fold.score.rows, fold.score.features)
    fit, validation = fold.fit, fold.epoch_validation
    if name == 'table':
        result = _fit_table(fit, score, codec, seed)
    else:
        policy = training_policy()
        recipe = dict(seed=seed, device=device, learning_rate=policy.learning_rates[0], batch_size=policy.batches[1])
        if name == 'raw':
            result = _fit_raw(fit, score, validation, codec, **recipe)
        else:
            cwt = ScalogramSpec(default_cwt().frequencies, WAVELETS) if name.startswith('cwt_') else None
            result = _predict_branch(fit, score, validation, codec, cwt, **recipe)
        _require_fresh_fit(result['training'], fold, device, 'Fixed view')
        result['device'] = device
    # Image branch results already have keys; preserve them so the report can check order.
    return {'keys': score.rows.tolist(), 'classes': codec.classes, 'seed': seed, **result}


def _checked_labels(fold, codec):
    from .scalogram_comparison import _joint_roles, _score_labels

    _joint_roles(fold, codec)
    if (fold.fit.features.ndim != 3 or fold.score.features.ndim != 3
            or fold.fit.features.shape[1:] != fold.score.features.shape[1:]
            or fold.fit.features.shape[2] < 8
            or len(fold.fit.features) != len(fold.fit.rows) or len(fold.score.features) != len(fold.score.rows)):
        raise ValueError('Fixed views require aligned time panels with at least eight points')
    if fold.epoch_fit and (len(set(fold.epoch_fit)) != len(fold.epoch_fit)
                           or set(fold.epoch_fit) != set(fold.fit.rows) - set(fold.epoch_validation)):
        raise ValueError('The epoch-fit rows do not match the complement of epoch validation')
    return _score_labels(fold.score, codec)


def _collect_branches(fold, codec, branch_seeds, device):
    from .scalogram_comparison import ImageInput
    from .runtime import ValidationFold

    blind_fold = ValidationFold(fold.fit, ImageInput(fold.score.rows, fold.score.features),
                                fold.epoch_validation, fold.epoch_fit)
    branches, failures = {}, {}
    for name, seed in branch_seeds.items():
        started = perf_counter()
        try:
            row = _fit_branch(name, blind_fold, codec, seed=seed, device=device)
        except (RuntimeError, ValueError, TimeoutError, FloatingPointError) as error:
            failures[name] = dict(seed=seed, kind=type(error).__name__, reason=str(error),
                                  elapsed_seconds=perf_counter() - started)
            continue
        if row.get('seed') != seed:
            raise ValueError('Branch result does not match the frozen seed slot')
        branches[name] = row
    return branches, failures


def _evaluate_fold(fold, codec, labels, plan):
    branches, failures = _collect_branches(fold, codec, _branch_seeds(plan.seed), plan.device)
    report = paired_fold(fold.score.rows, codec.classes, labels, branches, failures)
    return dict(fit_keys=fold.fit.rows.tolist(), epoch_validation_keys=fold.epoch_validation, **report)


def run_on_development(plan, plan_sha256, development):
    """Run only the sealed development folds; the plan and its hash are required."""
    from .execution import _folds
    from .search_journal import runtime_revision
    from .training import LabelCodec, training_policy

    if not isinstance(plan, Plan) or plan.key != plan_sha256 or runtime_revision() != plan.runtime_sha256:
        raise ValueError('The plan one intends to score and its runtime must be frozen')
    panel, receipt = read_development(development, plan.development_sha256)
    if (panel.dataset, receipt.get('train_sha256'), receipt.get('split_sha256')) != (
            plan.dataset, plan.train_sha256, plan.split_sha256):
        raise ValueError('Sealed TRAIN data do not match the representation plan')
    codec, folds = LabelCodec(receipt['classes']), _folds(panel, receipt)
    if not folds:
        raise ValueError('Expected at least one frozen TRAIN fold')
    labels = tuple(_checked_labels(fold, codec) for fold in folds)
    policy = training_policy()
    return dict(plan=plan.record(), plan_sha256=plan_sha256, training_policy=asdict(policy),
                learning_rate=policy.learning_rates[0], batch_size=policy.batches[1],
                folds=[dict(fold_index=i, **_evaluate_fold(fold, codec, target, plan))
                       for i, (fold, target) in enumerate(zip(folds, labels, strict=True))])
