"""Candidate budget for the paper queues, independent of the historical pilot."""
from dataclasses import asdict, dataclass, field

from ..supervised_pilot.protocol import SearchBudget, tsc_protocol

BASE_CANDIDATE_SECONDS = 720


@dataclass(frozen=True)
class SeriesBudget(SearchBudget):
    exclude_accelerator_queue: bool = True


def series_budget() -> SeriesBudget:
    values = asdict(tsc_protocol().search)
    values.update(seeds=(42,), candidate_seconds=BASE_CANDIDATE_SECONDS)
    return SeriesBudget(**values)


@dataclass(frozen=True)
class TserBudget:
    """TSER has no aggregate deadline. Keep the candidate clock and generation limits."""
    seeds: tuple[int, ...]
    population: int
    generations: int
    elites: int
    tuning_generations: tuple[int, ...]
    candidate_seconds: int | None
    exclude_accelerator_queue: bool
    search_seconds: None = field(default=None, init=False)
    process_seconds: None = field(default=None, init=False)


def tser_budget(*, calibration=False) -> TserBudget:
    values = asdict(series_budget())
    if calibration:
        values['candidate_seconds'] = None
    return TserBudget(**{key: value for key, value in values.items()
                         if key not in ('search_seconds', 'process_seconds')})
