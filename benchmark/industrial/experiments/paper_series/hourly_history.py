"""One immutable identity per forecast branch, and one cache per pool and set of origins."""

from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np

from ...protocols.paper import identity
from ...protocols.paper_forecast_recipes import ARCHITECTURES, Plan
from ..supervised_pilot.execution import write_record
from . import forecast
from .budget import series_budget
from .grid_recovery import GridJournal
from .hourly_fits import calibrate, predict_neural
from .hourly_selection import rmse


@dataclass(frozen=True)
class History:
    plan: Plan
    recipes: dict[str, dict]
    winner: str
    members: dict[str, list[str]]
    branches: dict[str, forecast.Branch]
    journal: GridJournal
    path: Path


def build_history(pool, x, plan, output):
    output.mkdir()
    report, journal = calibrate(pool, x, plan, output)
    started = monotonic()
    graphs = {}
    _, winner, _ = forecast.evolve(x, plan, report, output, archive=graphs)
    recipes = report['recipe']
    branches = {identity(b.graph(recipes)): b for graph in graphs.values() for b in graph}
    members = {uid: [identity(b.graph(recipes)) for b in graph] for uid, graph in graphs.items()}
    if (len(graphs) != 74 or winner not in graphs
            or any(len(set(keys)) != len(keys) for keys in members.values())
            or any(identity(forecast.graph(graph, recipes)) != uid for uid, graph in graphs.items())):
        raise ValueError('Invalid MH100 search archive')
    elapsed = monotonic() - started
    if elapsed > series_budget().process_seconds:
        raise TimeoutError('Hourly search process expired')
    write_record(output / 'history.json', dict(
        winner=winner, members=members, plan=plan.key, recipe=recipes, search_wall=elapsed,
        branches={k: b.graph(recipes) for k, b in branches.items()}))
    return History(plan, recipes, winner, members, branches, journal, output)


def predict_stage(pool, x, history, origins, keys, stage, *, replay=False):
    """The caller supplies exactly the current prefix plus the last scoring horizon."""
    start = monotonic()
    plan = history.plan
    if (not origins or any(b - a != plan.horizon for a, b in zip(origins, origins[1:]))
            or len(x) != origins[-1] + plan.horizon
            or not set(keys).issubset(history.branches) or len(keys) != len(set(keys))):
        raise ValueError('Invalid origin or branch identity in Hourly stage')
    families = {history.branches[k].name for k in keys} & ARCHITECTURES.keys()
    neural = predict_neural(pool, x, plan, history.recipes, families, origins, history.journal,
                            stage, replay=replay)
    forecasts, seconds = {}, {}
    for key in sorted(keys):
        branch = history.branches[key]
        started = monotonic()
        if branch.name in ARCHITECTURES:
            values = [neural[branch.name, t] for t in origins]
        else:
            values = [forecast.classical(branch, x[:t].copy(), plan.horizon, plan.season)
                      for t in origins]
            seconds[key] = monotonic() - started
        prediction = np.asarray(values, dtype=float)
        if prediction.shape != (len(origins), plan.horizon) or not np.isfinite(prediction).all():
            raise ValueError('Non-finite or incomplete Hourly forecast')
        forecasts[key] = prediction
    write_record(history.path / f'{stage}.json', dict(
        origins=origins, plan=plan.key, stage_wall=monotonic() - start, classical_seconds=seconds,
        predictions={k: v.tolist() for k, v in forecasts.items()}))
    return forecasts


def history_errors(members, forecasts, truth):
    return {uid: rmse(np.mean([forecasts[b] for b in keys], axis=0), truth).tolist()
            for uid, keys in members.items()}
