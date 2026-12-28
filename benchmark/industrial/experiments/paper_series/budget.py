"""Candidate budget for the paper queues, independent of the historical pilot."""
from dataclasses import asdict, dataclass

from ..supervised_pilot.protocol import SearchBudget, tsc_protocol


@dataclass(frozen=True)
class SeriesBudget(SearchBudget):
    exclude_accelerator_queue: bool = True


def series_budget() -> SeriesBudget:
    values = asdict(tsc_protocol().search)
    values.update(seeds=(42,), candidate_seconds=720)
    return SeriesBudget(**values)
