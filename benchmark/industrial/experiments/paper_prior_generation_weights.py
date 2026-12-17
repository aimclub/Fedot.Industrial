"""Use a frozen, completed generation as the source of one-hop forecast donors."""

from dataclasses import dataclass, replace
from math import isfinite
from time import perf_counter

import numpy as np

from benchmark.industrial.protocols.paper import _digest, identity
from .paper_exact_weights import ExactWeightStore, IncompatibleWeights, WeightKey, check_cancelled, prefix_digest
from .paper_forecast_refit import _admit_exact, _fit_admitted, _fit_state, _validation_origins


EXACT_ONLY = 'exact-only'
EXACT_PLUS_WARM = 'exact-plus-warm'
VERSION = 'paper-previous-generation-donors@1'


@dataclass(frozen=True)
class Donor:
    plan_sha256: str
    generation: int
    candidate_id: str
    key: WeightKey
    checkpoint_sha256: str
    preparation_seconds: float

    def __post_init__(self):
        if (type(self.generation) is not int or self.generation < 0
                or not isinstance(self.candidate_id, str) or not self.candidate_id.strip()
                or not isinstance(self.key, WeightKey) or type(self.preparation_seconds) not in (int, float)
                or not isfinite(self.preparation_seconds) or self.preparation_seconds < 0):
            raise ValueError('Expected accepted generation, checkpoint key and preparation cost')
        _digest(self.plan_sha256, 'donor plan')
        _digest(self.checkpoint_sha256, 'donor checkpoint')

    def record(self):
        return dict(plan_sha256=self.plan_sha256, generation=self.generation, candidate_id=self.candidate_id,
                    key=self.key.record(),
                    checkpoint_sha256=self.checkpoint_sha256, preparation_seconds=self.preparation_seconds)


@dataclass(frozen=True)
class DonorCatalog:
    plan_sha256: str
    generation: int
    entries: tuple[Donor, ...]
    verification_seconds: float = 0.

    def __post_init__(self):
        _digest(self.plan_sha256, 'donor catalog plan')
        if (type(self.generation) is not int or self.generation < 0 or type(self.entries) is not tuple
                or any(not isinstance(item, Donor) or item.generation >= self.generation
                       or item.plan_sha256 != self.plan_sha256 for item in self.entries)):
            raise ValueError('A donor catalog requires completed earlier generations of the same plan')
        if len({(item.generation, item.candidate_id, item.key.digest) for item in self.entries}) != len(self.entries):
            raise ValueError('Duplicate donor receipt')
        if (type(self.verification_seconds) not in (int, float) or not isfinite(self.verification_seconds)
                or self.verification_seconds < 0):
            raise ValueError('Catalog verification time must be finite and nonnegative')

    def record(self):
        ordered = sorted(self.entries, key=lambda row: (row.generation, row.candidate_id, row.key.digest))
        return dict(schema=VERSION, plan_sha256=self.plan_sha256, generation=self.generation,
                    entries=[item.record() for item in ordered])

    @property
    def digest(self):
        return identity(self.record())


@dataclass(frozen=True)
class GenerationForecast:
    plan_sha256: str
    generation: int
    mode: str
    key: WeightKey
    prediction: tuple[float, ...]
    elapsed_seconds: float
    trace: dict


def _read(store, entry):
    snapshot = store.read(entry.key)
    if snapshot is None or snapshot.checksum != entry.checkpoint_sha256:
        raise IncompatibleWeights('The accepted donor checkpoint is missing or differs from its receipt')
    return snapshot


def accept_fresh_donor(result, candidate_id, store):
    """Call only for a fresh result that the generation coordinator accepted."""
    trace = result.trace
    if (trace.get('route') != 'fresh_full_refit' or trace.get('weight_key') != result.key.digest
            or trace.get('publication') not in ('created', 'already_present')):
        raise ValueError('Only a successful published fresh fit can become a donor')
    started = perf_counter()
    snapshot = store.read(result.key)
    if snapshot is None:
        raise IncompatibleWeights('Cannot accept a donor whose checkpoint is absent')
    return Donor(result.plan_sha256, result.generation, candidate_id, result.key, snapshot.checksum,
                 result.elapsed_seconds + perf_counter() - started)


def freeze_catalog(plan_sha256, generation, accepted, store):
    """Seal the coordinator's accepted receipts, never scan a checkpoint directory."""
    started = perf_counter()
    catalog = DonorCatalog(plan_sha256, generation, tuple(accepted))
    for entry in catalog.entries:
        _read(store, entry)
    return replace(catalog, verification_seconds=perf_counter() - started)


def _eligible(entries, source_generation, prefix, key, plan):
    epoch_fit_end = _validation_origins(len(prefix), plan)[0]
    admitted = getattr(plan, key.role)
    digests, compatible = {}, []
    for entry in entries:
        donor = entry.key
        if entry.generation != source_generation or donor.cutoff not in admitted or donor.cutoff > epoch_fit_end:
            continue
        if replace(donor, cutoff=key.cutoff, prefix_sha256=key.prefix_sha256) != key:
            continue
        if donor.cutoff not in digests:
            digests[donor.cutoff] = prefix_digest(prefix[:donor.cutoff])
        if donor.prefix_sha256 == digests[donor.cutoff]:
            compatible.append(entry)
    return sorted(compatible, key=lambda row: (-row.key.cutoff, row.candidate_id, row.key.digest))


def same_generation_candidates(result, history, plan, accepted):
    """Post-generation diagnostic only; not an input to the treatment."""
    if plan.key != result.plan_sha256 or prefix_digest(history) != result.key.prefix_sha256:
        raise ValueError('Diagnostic data differ from the forecast receipt')
    matches = _eligible((row for row in accepted if row.plan_sha256 == result.plan_sha256),
                        result.generation, np.asarray(history), result.key, plan)
    return tuple(dict(candidate_id=row.candidate_id, cutoff=row.key.cutoff, generation=row.generation,
                      relation='same_generation_diagnostic')
                 for row in matches)


def _warm_miss(prefix, plan, family, recipe, device, key, catalog, store, cancelled, selection):
    started = perf_counter()
    options = _eligible(catalog.entries, catalog.generation - 1, prefix, key, plan)
    if not options:
        return None
    donor = options[0]
    selection['donor'] = donor.record()
    check_cancelled(cancelled)
    snapshot = _read(store, donor)
    lookup_seconds = perf_counter() - started
    copy_seconds = 0.

    def initialize(model):
        nonlocal copy_seconds
        check_cancelled(cancelled)
        before = perf_counter()
        snapshot.restore(model)
        copy_seconds += perf_counter() - before

    state, trace = _fit_state(prefix, plan, family, recipe, device, initialize=initialize)
    return state, {**trace, 'route': 'warm_prior_generation', **selection,
                   'donor_relation': 'previous_generation', 'donor_lookup_seconds': lookup_seconds,
                   'donor_copy_seconds': copy_seconds}


def fit_generation_prefix(history, plan, pin, family, recipe, *, role, generation, mode, store,
                          catalog=None, catalog_pin=None, donor_store=None, cancelled=None, on_failure=None):
    """One exact-only or exact-plus-warm forecast for a frozen generation."""
    started = perf_counter()
    if (type(generation) is not int or generation < 0 or mode not in (EXACT_ONLY, EXACT_PLUS_WARM)
            or not isinstance(store, ExactWeightStore) or (on_failure is not None and not callable(on_failure))):
        raise ValueError('Expected an explicit exact-only or warm generation and its exact store')
    if mode == EXACT_PLUS_WARM:
        if (not isinstance(catalog, DonorCatalog) or catalog.digest != catalog_pin or catalog.plan_sha256 != pin
                or catalog.generation != generation or not isinstance(donor_store, ExactWeightStore)):
            raise ValueError('Warm fitting requires a pinned donor catalog for this generation and plan')
    elif any(value is not None for value in (catalog, catalog_pin, donor_store)):
        raise ValueError('The exact-only control does not receive a donor catalog')
    prefix, device, key = _admit_exact(history, plan, pin, family, recipe, role, store, cancelled)
    selection = (dict(donor_catalog_sha256=catalog.digest, catalog_verification_seconds=catalog.verification_seconds)
                 if mode == EXACT_PLUS_WARM else {})

    def on_miss():
        return _warm_miss(prefix, plan, family, recipe, device, key, catalog, donor_store, cancelled, selection)

    try:
        forecast, trace = _fit_admitted(prefix, plan, family, recipe, device, key, store=store, cancelled=cancelled,
                                        on_miss=on_miss if mode == EXACT_PLUS_WARM else None)
    except Exception as error:
        if on_failure is not None:
            receipt = dict(plan_sha256=pin, mode=mode, generation=generation, weight_key=key.digest,
                           status='cancelled' if isinstance(error, InterruptedError) else 'failed',
                           error_type=type(error).__name__, reason=str(error),
                           elapsed_seconds=perf_counter() - started, **selection)
            try:
                on_failure(receipt)
            except Exception as reporting_error:
                raise error from reporting_error
        raise
    return GenerationForecast(pin, generation, mode, key, tuple(forecast.tolist()), perf_counter() - started,
                              {**trace, **selection})


def compare_generation_pair(control, treatment, target):
    """Compare two completed forecasts on the same held-out TRAIN values."""
    if (control.mode != EXACT_ONLY or treatment.mode != EXACT_PLUS_WARM
            or (control.plan_sha256, control.generation, control.key) != (
                treatment.plan_sha256, treatment.generation, treatment.key)):
        raise ValueError('Expected exact-only and warm results for the same frozen candidate and window')
    x, y = control.trace, treatment.trace
    exact = (x['route'] == 'exact', y['route'] == 'exact')
    paired = exact[0] == exact[1] and (not exact[0] or x['checkpoint_sha256'] == y['checkpoint_sha256'])
    result = dict(question='Q-WARM', paired=paired, control_route=x['route'], treatment_route=y['route'])
    if not paired:
        return dict(result, reason='The arms have different initial exact checkpoint states')
    actual = np.asarray(target, dtype=float)
    predictions = np.asarray((control.prediction, treatment.prediction))
    if (actual.shape != (control.key.horizon,) or predictions.shape != (2, control.key.horizon)
            or not np.isfinite(actual).all() or not np.isfinite(predictions).all()):
        raise ValueError('Paired scoring requires one finite point on every frozen horizon step')
    rmse = np.sqrt(np.mean(np.square(predictions - actual), axis=1))
    if not np.isfinite(rmse).all():
        raise ValueError('Paired RMSE must be finite')
    donor = y.get('donor')
    charge = 0. if donor is None else donor['preparation_seconds']
    preparation = y['catalog_verification_seconds']
    full_seconds = treatment.elapsed_seconds + charge + preparation
    return dict(result, treatment_applied=donor is not None, rmse=dict(
                exact_only=float(rmse[0]), warm=float(rmse[1]), warm_minus_exact=float(rmse[1] - rmse[0])),
                wall_seconds=dict(exact_only=control.elapsed_seconds, warm=treatment.elapsed_seconds,
                                  donor_preparation=charge, catalog_verification=preparation, warm_total=full_seconds,
                                  warm_total_minus_exact=full_seconds - control.elapsed_seconds),
                donor_catalog_sha256=y['donor_catalog_sha256'],
                donor_checkpoint_sha256=None if donor is None else donor['checkpoint_sha256'])
