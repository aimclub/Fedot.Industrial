"""Coordinator-side FUTURE admission before expensive evaluation."""

from golem.core.optimisers.graph import OptGraph

from ..enums import IntervalTrainingMode
from .space import Candidate, SearchSpace, _BASE


def _uses_ssl(candidate):
    return _BASE[candidate.base_ix].mode is not IntervalTrainingMode.initial


class SearchAdmission:
    """One coordinator per search. Count both reserved and completed candidates against the limits."""

    def __init__(self, space: SearchSpace, limit: int, *, ssl_quota: int | None = None):
        if type(limit) is not int or limit < 1:
            raise ValueError("Expected a positive candidate limit")
        if ssl_quota is not None and (type(ssl_quota) is not int or not 0 <= ssl_quota <= limit):
            raise ValueError("Expected an SSL quota between zero and the candidate limit")
        self.space = space
        self.limit = limit
        self.ssl_quota = ssl_quota
        self._pending: set[Candidate] = set()
        self._completed: set[Candidate] = set()

    def _reason(self, candidate):
        if candidate in self._completed:
            return "already_evaluated"
        if candidate in self._pending:
            return "already_queued"
        if len(self._completed) + len(self._pending) >= self.limit:
            return "candidate_budget"
        if self.ssl_quota is not None:
            used = self._completed | self._pending
            ssl = sum(map(_uses_ssl, used))
            if _uses_ssl(candidate):
                if ssl >= self.ssl_quota:
                    return "ssl_quota"
            elif len(used) - ssl >= self.limit - self.ssl_quota:
                return "non_ssl_quota"
        return None

    def reason(self, graph: OptGraph) -> str | None:
        try:
            candidate = self.space.compile(graph)
        except ValueError:
            return "invalid_graph"
        return self._reason(candidate)

    def eligible(self, graph: OptGraph) -> bool:
        """Side-effect-free predicate for both structural and parameter mutation."""
        return self.reason(graph) is None

    def reserve(self, graph: OptGraph) -> Candidate | None:
        """Recheck the proposal at submission and reserve its canonical key if allowed."""
        try:
            candidate = self.space.compile(graph)
        except ValueError:
            return None
        if self._reason(candidate) is not None:
            return None
        self._pending.add(candidate)
        return candidate

    def finish(self, candidate: Candidate, *, success: bool) -> None:
        """Commit a completed score or release a failed fit for retry."""
        self._pending.remove(candidate)
        if success:
            self._completed.add(candidate)
