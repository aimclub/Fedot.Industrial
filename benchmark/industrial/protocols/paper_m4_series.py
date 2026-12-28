"""Execution rules for the sealed M4 paper panel. No forecasting or file access."""
from dataclasses import dataclass

from .paper_m4_short import FULL, SHORT, route, routes
from .schema import ProtocolError

# The historical control embeds HAVOK even if complex_branch is omitted.
_FORBIDDEN = frozenset({'havok', 'havok_forecaster', 'hybrid_ensemble_forecaster'})
_COUNTS = {FULL: 402, SHORT: 198}


def series_plan(seal, seal_sha256):
    rows = routes(seal, seal_sha256)
    if {method: sum(row['method'] == method for row in rows.values())
            for method in _COUNTS} != _COUNTS or len(rows) != sum(_COUNTS.values()):
        raise ProtocolError('M4 route coverage differs from the approved 402/198 panel')
    return rows


def check_search_graph(graph):
    """Check the serialized operation tree, including nested branches and defaults."""
    if not isinstance(graph, dict) or set(graph) != {'name', 'params', 'parents'}:
        raise ProtocolError('Invalid M4 search node')
    name, params, parents = graph['name'], graph['params'], graph['parents']
    if (not isinstance(name, str) or not name.strip() or not isinstance(params, dict)
            or not isinstance(parents, list)):
        raise ProtocolError('Invalid M4 search node fields')
    if (name.strip().lower() in _FORBIDDEN
            or str(params.get('complex_branch', '')).strip().lower() in _FORBIDDEN):
        raise ProtocolError('HAVOK is not eligible for M4 search')
    for parent in parents:
        check_search_graph(parent)


def check_decision(series_id, length, method, graph):
    """A failed or missing full search can never become a short-series decision."""
    plan = route(series_id, length)
    if method != plan.method:
        raise ProtocolError('M4 decision does not match the preassigned route')
    if method == FULL:
        check_search_graph(graph)
    elif graph is not None:
        raise ProtocolError('A fixed short-history decision cannot claim an evolved graph')
    return plan


@dataclass(frozen=True)
class LocalCoverage:
    ridge_window: int
    hybrid_exclusion: str | None


def local_coverage(series_id, length):
    """Mirror the pinned control's window resolution and strict calibration guard."""
    horizon = route(series_id, length).horizon
    ridge = min(12, length - horizon)

    def supports_havok(n):
        width = max(horizon + 2, min(14, n - 1))
        return n - width + 1 >= 3

    exclusion = None
    if not supports_havok(length):
        exclusion = 'insufficient_havok_states_final'
    elif length > max(3 * horizon, horizon + 12) and not supports_havok(length - horizon):
        exclusion = 'insufficient_havok_states_calibration'
    return LocalCoverage(ridge, exclusion)
