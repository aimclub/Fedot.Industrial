"""Paper M4 search. All branch forecasts are indexed by training origin, never by target."""
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from random import Random
from time import monotonic

import numpy as np
from sklearn.linear_model import Ridge

from fedot_ind.core.models.ts_forecasting.branching.operations import (
    CenterWindows, DifferenceWindows, SmoothWindows,
)
from ...protocols.assets import LocalAsset
from ...protocols.paper import identity
from ...protocols.paper_forecast_recipes import (
    ADMISSION_CONTEXT, ARCHITECTURES, ORDERED_REPLAY, Plan, Recipe, admission_origins,
)
from ...protocols.paper_m4_series import FULL, SHORT, check_decision, check_search_graph, local_coverage
from ..cyclic_mutations.history import atomic_text
from ..paper_forecast_recipe_run import load_train_vector
from ..paper_forecast_refit import fit_full_prefix
from ..paper_m4_short import short_forecast
from ..server_admission.forecast import verify_screen
from ..server_admission.sweep import run
from ..supervised_pilot.execution import write_record
from .budget import series_budget


TRANSFORMS = {'center': CenterWindows(), 'difference': DifferenceWindows(), 'smooth': SmoothWindows()}
INPUTS = ('raw', *TRANSFORMS)
STATS = ('arima', 'ets', 'seasonal')


def node(name, *parents, **params):
    return dict(name=name, params=params, parents=list(parents))


@dataclass(frozen=True, order=True)
class Branch:
    name: str
    inputs: tuple = ()
    width: int = 24
    alpha: float = 1.

    def graph(self, recipes):
        if self.name in ARCHITECTURES:
            return node(self.name, **recipes[self.name], context=ADMISSION_CONTEXT)
        if self.name in STATS:
            return node(self.name)
        if self.name != 'ridge' or not self.inputs:
            raise ValueError('Not a paper M4 operation')
        window = node('hankelisation', window_size=self.width)
        parents = [window if key == 'raw' else node('forecast_window_' + key, window) for key in self.inputs]
        return node('ridge', parents[0] if len(parents) == 1 else node('forecast_feature_join', *parents),
                    alpha=self.alpha)


def graph(branches, recipes):
    parents = [branch.graph(recipes) for branch in branches]
    result = parents[0] if len(parents) == 1 else node('forecast_mean', *parents)
    check_search_graph(result)
    return result


def initial():
    return [(Branch(key),) for key in (*ARCHITECTURES, *STATS)] + [
        (Branch('ridge', (key,)),) for key in INPUTS]


def offspring(population, seen, rng, refinement):
    proposals = {}
    anchors = [item[0] for item in initial()]
    for size in (2, 3):
        anchors.extend(Branch('ridge', combo) for combo in combinations(INPUTS, size))

    def put(candidate, operation, parents):
        candidate = tuple(sorted(set(candidate)))
        if candidate not in seen and 1 <= len(candidate) <= 4:
            proposals.setdefault(candidate, (operation, parents))

    for _, key, branches in population:
        if refinement:
            for branch in branches:
                if branch.name == 'ridge':
                    rest = [item for item in branches if item != branch]
                    for width in (6, 12, 18, 24, 36):
                        for alpha in (.01, .1, 1., 10., 100.):
                            put([*rest, replace(branch, alpha=alpha, width=width)], 'refine', (key,))
            continue
        for other in anchors:
            put((*branches, other), 'add', (key,))
            for i in range(len(branches)):
                put((*branches[:i], other, *branches[i + 1:]), 'replace', (key,))
        for i in range(len(branches)):
            put(branches[:i] + branches[i + 1:], 'drop', (key,))
        for _, other, partner in population:
            if key != other:
                put((*branches[:1], *partner[1:]), 'crossover', (key, other))
    keys = sorted(proposals)
    rng.shuffle(keys)
    return [(item, *proposals[item]) for item in keys]


def classical(branch, x, horizon, lag):
    if branch.name == 'seasonal':
        return np.resize(x[-lag:], horizon)
    center, scale = x.mean(), x.std() or 1.
    z = (x - center) / scale
    if branch.name == 'arima':
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        result = SARIMAX(z, order=(1, 1, 1), trend='n').fit(disp=False, maxiter=50).forecast(horizon)
    elif branch.name == 'ets':
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        options = dict(seasonal='add', seasonal_periods=lag) if lag > 1 else {}
        result = ExponentialSmoothing(z, trend='add', damped_trend=True, **options).fit().forecast(horizon)
    elif branch.name == 'ridge':
        windows = np.lib.stride_tricks.sliding_window_view(z, branch.width)
        features = np.hstack([windows if k == 'raw' else TRANSFORMS[k].transform(windows) for k in branch.inputs])
        targets = np.lib.stride_tricks.sliding_window_view(z[branch.width:], horizon)
        model = Ridge(alpha=branch.alpha).fit(features[:-horizon], targets)
        result = model.predict(features[-1:])[0]
    else:
        raise ValueError('Unknown classical branch')
    return np.asarray(result) * scale + center


def recipe_for(recipes, key):
    cfg = recipes[key]
    return Recipe(round(cfg['learning_rate'] * 1_000_000), cfg['batch_size'])


def evaluate(branches, cache, x, plan, origin):
    for branch in branches:
        if (branch, origin) not in cache:
            cache[branch, origin] = classical(branch, x[:origin].copy(), plan.horizon, plan.season)
    forecasts = np.stack([cache[b, origin] for b in branches])
    if forecasts.shape != (len(branches), plan.horizon) or not np.isfinite(forecasts).all():
        raise ValueError('Invalid M4 branch forecast')
    return forecasts.mean(axis=0)


def history_graph(row):
    from golem.core.optimisers.graph import OptGraph, OptNode

    def build(spec):
        return OptNode(dict(name=spec['name'], params=spec['params']), nodes_from=list(map(build, spec['parents'])))

    return OptGraph(build(row))


def evolve(x, plan, report, output, *, archive=None):
    from golem.core.optimisers.fitness.fitness import SingleObjFitness
    from golem.core.optimisers.objective.objective import ObjectiveInfo
    from golem.core.optimisers.opt_history_objects.individual import Individual
    from golem.core.optimisers.opt_history_objects.opt_history import OptHistory
    from golem.core.optimisers.opt_history_objects.parent_operator import ParentOperator

    recipes = report['recipe']
    # Post-selection assessments at N-H cannot influence the winner.
    cache = {(Branch(row['family']), row['origin']): np.array(row['forecast']) for row in report['screening']
             if row['recipe'] == asdict(recipe_for(recipes, row['family']))}
    if set(cache) != {(Branch(key), t) for key in ARCHITECTURES for t in plan.screening}:
        raise ValueError('Incomplete selected TRAIN forecasts')
    budget = series_budget()
    rng, seen, native, population = Random(plan.seed), set(), {}, []
    history = OptHistory(ObjectiveInfo(metric_names=('rmse',)), default_save_dir=output)
    start = monotonic()
    ridge_anchor = None
    for generation in range(budget.generations + 1):
        kept = population[:budget.elites]
        if generation:
            refine = generation in budget.tuning_generations
            parents = list(population)
            if refine and ridge_anchor not in parents:
                parents.append(ridge_anchor)
            proposals = offspring(parents, seen, rng, refine)
        else:
            proposals = [(item, 'initial', ()) for item in initial()]
        count = budget.population - len(kept)
        if len(proposals) < count:
            raise ValueError('Insufficient unique M4 proposals')
        rows, ranked = [], list(kept)
        for branches, operator, roots in proposals[:count]:
            begin = monotonic()
            spec = graph(branches, recipes)
            key = identity(spec)
            folds = []
            for t in plan.screening:
                prediction = evaluate(branches, cache, x, plan, t)
                error = float(np.sqrt(np.mean((x[t:t + plan.horizon] - prediction) ** 2)))
                folds.append(dict(origin=t, forecast=prediction.tolist(), rmse=error))
            loss = float(np.mean([row['rmse'] for row in folds]))
            elapsed = monotonic() - begin
            if elapsed > budget.candidate_seconds or monotonic() - start > budget.search_seconds:
                raise TimeoutError('M4 graph or generation budget exhausted')
            parent = ParentOperator(operator, (operator,), tuple(native[p] for p in roots)) if roots else None
            native[key] = Individual(history_graph(spec), uid=key, parent_operator=parent,
                                     fitness=SingleObjFitness(loss))
            seen.add(branches)
            if archive is not None:
                archive[key] = branches
            rows.append(dict(graph=spec, uid=key, parents=roots, operator=operator,
                        rmse=loss, folds=folds, seconds=elapsed))
            ranked.append((loss, key, branches))
        population = sorted(ranked)
        candidates = [item for item in population if any(b.name == 'ridge' for b in item[2])]
        if candidates:
            ridge_anchor = min(candidates + ([ridge_anchor] if ridge_anchor is not None else []))
        history.add_to_history([native[k] for _, k, _ in population], generation_metadata={'index': generation})
        history.add_to_archive_history([native[k] for _, k, _ in population[:budget.elites]])
        write_record(output / f'generation-{generation:02d}.json',
                     dict(candidates=rows, carried=[k for _, k, _ in kept]))
        atomic_text(output / 'opt_history.json', history.save())
    return population[0]


def run_series(panel, seal, seal_hash, name, row, runtime, output, *, resume=None, start_deadline=None):
    from .grid_recovery import GridJournal
    n, h, s = row['length'], row['horizon'], row['season']
    asset = LocalAsset(f'{name}/forecast-train.npy', row['train_sha256'])
    x = load_train_vector(panel, asset, n)
    result = dict(method=row['method'], graph=None, coverage=asdict(local_coverage(name, n)))
    if row['method'] == SHORT:
        if resume is not None:
            raise ValueError('Short series have no grid to resume')
        if start_deadline:
            start_deadline()
        check_decision(name, n, SHORT, None)
        for role in ('assessment', 'final'):
            values = short_forecast(panel, seal, seal_hash, name, role=role)
            result[role] = values.tolist()
        return result
    plan = Plan(name, row['train_sha256'], runtime, n, h, s, ADMISSION_CONTEXT, 42,
                'cuda:0', *admission_origins(n, h), None, ORDERED_REPLAY)
    journal = GridJournal(output, plan, x, resume)
    report = run(panel, asset, plan, plan.key, journal=journal)
    write_record(output / 'grid.json', report)
    if not report['complete']:
        return None
    pin = verify_screen(plan, report)
    if any(trial['seconds'] > series_budget().candidate_seconds
           for stage in ('screening', 'screened', 'fixed') for trial in report[stage]):
        raise TimeoutError('M4 training exceeded the candidate budget')
    if start_deadline:
        start_deadline()
    loss, key, branches = evolve(x, plan, report, output)
    spec = graph(branches, report['recipe'])
    check_decision(name, n, FULL, spec)
    result.update(graph=spec, graph_sha256=key, rmse=loss, grid_sha256=pin, plan=asdict(plan))
    write_record(output / 'selection.json', result)
    cache, traces = {}, {}
    for branch in branches:
        if branch.name in ARCHITECTURES:
            choice = recipe_for(report['recipe'], branch.name)
            values, trace = fit_full_prefix(x.copy(), plan, branch.name, choice)
            if trace['device'] != 'cuda:0' or trace['full_end'] != n or trace['refit_optimizer_steps'] <= 0:
                raise ValueError('Invalid final CUDA refit')
            cache[branch, n], traces[branch.name] = values, trace
    result.update(final=evaluate(branches, cache, x, plan, n).tolist(), refits=traces)
    return result
