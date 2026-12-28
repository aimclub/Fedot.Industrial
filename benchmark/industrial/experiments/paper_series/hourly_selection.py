"""Pure MH100 decisions. No model fits, filesystem access or validation forecasts."""

from itertools import combinations

import numpy as np
from scipy.optimize import minimize

from ...protocols.paper_m4_hourly import ARM_IDS, HORIZON, RANK_RULES


def rmse(a, b):
    with np.errstate(over='raise', invalid='raise'):
        return np.sqrt(np.mean(np.square(a - b), axis=-1))


def rank_history(errors):
    """Rank the same candidates on nested suffixes of the five S windows."""
    keys = sorted(errors)
    matrix = np.array([errors[k] for k in keys], dtype=float)
    if (not keys or matrix.shape != (len(keys), 5)
            or not np.isfinite(matrix).all() or np.any(matrix < 0)):
        raise ValueError('Expected five finite nonnegative RMSEs per graph')
    report = {}
    for rule, (count, penalty) in RANK_RULES.items():
        subset = matrix[:, -count:]
        scores = subset.mean(axis=1) + penalty * subset.std(axis=1)
        if not np.isfinite(scores).all():
            raise ValueError('Invalid ranking score')
        report[rule] = dict(winner=keys[int(scores.argmin())],
                            scores=dict(zip(keys, scores.tolist())))
    return report


def _simplex_weights(residuals):
    """Minimise the mean of two RMSEs, not the RMSE of the concatenation."""
    width = residuals.shape[-1]
    uniform = np.full(width, 1 / width)
    base = np.linalg.norm(residuals @ uniform, axis=1).mean()
    if width == 1 or base == 0:
        return uniform

    # The common sqrt(horizon) factor cancels. Zero is a subgradient at zero error.
    def objective(w):
        errors = residuals @ w
        lengths = np.linalg.norm(errors, axis=1)
        dirs = np.divide(errors, lengths[:, None], out=np.zeros_like(errors), where=lengths[:, None] > 0)
        gradient = np.einsum('jhb,jh->b', residuals, dirs) / (len(lengths) * base)
        return lengths.mean() / base + .05 * np.sum((w - uniform)**2), gradient + .1 * (w - uniform)

    result = minimize(objective, uniform, jac=True, method='SLSQP', bounds=[(0., 1.)] * width,
                      constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1,
                                   'jac': lambda w: np.ones_like(w)},
                      options={'maxiter': 1000, 'ftol': 1e-12})
    w = result.x
    if (not result.success or not np.isfinite(w).all() or w.min() < -1e-8
            or abs(w.sum() - 1) > 1e-8 or not np.isfinite(result.fun) or result.fun > 1 + 1e-8):
        raise ValueError(f'Invalid simplex fit: {result.message}')
    w = np.maximum(0., w)
    return w / w.sum()


def _distances(values, truth):
    scale = truth.std(axis=1)
    errors = np.linalg.norm(values - truth[:, :, None], axis=1) / np.sqrt(HORIZON)
    pairs = {}
    for a, b in combinations(range(values.shape[-1]), 2):
        d = rmse(values[:, :, a], values[:, :, b])
        best = np.minimum(errors[:, a], errors[:, b])
        close = bool(np.all((d <= .05 * scale) & (d <= .1 * best)))
        # If scale is zero only identical forecasts are eligible on that window.
        ratio = np.divide(d, scale, out=np.zeros_like(d), where=scale > 0)
        pairs[a, b] = (close, float(ratio.max()), float(d.sum()), d.tolist())
    return pairs


def _groups(width, pairs):
    """Complete linkage: A~B and B~C must not imply A~C. Indices are in UID order."""
    groups = [(i,) for i in range(width)]
    while len(groups) > 1:
        eligible = []
        for a, b in combinations(groups, 2):
            links = [pairs[min(i, j), max(i, j)] for i in a for j in b]
            if all(link[0] for link in links):
                eligible.append((max(link[1] for link in links), tuple(sorted(a + b)), a, b))
        if not eligible:
            break
        _, merged, a, b = min(eligible)
        groups.remove(a)
        groups.remove(b)
        groups.append(merged)

    def cost(i, group):
        return sum(pairs[min(i, j), max(i, j)][2] for j in group if j != i)

    return {min(group, key=lambda i: cost(i, group)): group for group in sorted(groups)}


def fit_ensemble(forecasts, truth):
    """Each UID is a terminal forecast, never a feature preceding a Ridge head."""
    keys = tuple(sorted(forecasts))
    if not 1 <= len(keys) <= 4:
        raise ValueError('Expected one to four terminal branches')
    values = np.stack([forecasts[k] for k in keys], axis=-1).astype(float)
    truth = np.asarray(truth, dtype=float)
    if (truth.shape != (2, HORIZON) or values.shape != (*truth.shape, len(keys))
            or not np.isfinite(values).all() or not np.isfinite(truth).all()):
        raise ValueError('Expected two aligned finite W windows')
    residuals = values - truth[:, :, None]
    pairs = _distances(values, truth)
    groups = _groups(len(keys), pairs)
    policies = {}
    for name, vector in [('U', np.full(len(keys), 1 / len(keys))), ('W', _simplex_weights(residuals))]:
        kept = {keys[i]: float(vector[i]) for i in groups}
        total = sum(kept.values())
        policies[name + '-0'] = dict(zip(keys, vector.tolist()))
        policies[name + '-D'] = {k: v / total for k, v in kept.items()} if total > 0 else None
        policies[name + '-S'] = {keys[i]: float(sum(vector[j] for j in group)) for i, group in groups.items()}
    return dict(policies=policies, groups={keys[i]: [keys[j] for j in group] for i, group in groups.items()},
                pairs=[dict(a=keys[i], b=keys[j], eligible=p[0], distances=p[3]) for (i, j), p in pairs.items()])


def freeze_arms(winners, fits, late_uid, late_keys):
    arms = {}
    for arm in ARM_IDS[:-1]:
        rule, weight, merge = arm.rsplit('-', 2)
        uid = winners[rule]
        weights = fits[uid]['policies'][f'{weight}-{merge}']
        arms[arm] = dict(graph=uid, weights=weights, failure=None if weights else 'zero_retained_mass')
    arms['LATE'] = dict(graph=late_uid, weights={key: 1 / len(late_keys) for key in late_keys}, failure=None)
    return arms


def combine(weights, forecasts):
    keys = sorted(weights)
    w = np.array([weights[k] for k in keys], dtype=float)
    if not keys or not np.isfinite(w).all() or w.min() < 0 or abs(w.sum() - 1) > 1e-8:
        raise ValueError('Invalid frozen branch weights')
    if not set(keys).issubset(forecasts):
        raise ValueError('Missing a frozen branch forecast')
    values = np.asarray([forecasts[k] for k in keys], dtype=float)
    if values.shape != (len(keys), HORIZON) or not np.isfinite(values).all():
        raise ValueError('Invalid branch forecast')
    result = w @ values
    if not np.isfinite(result).all():
        raise ValueError('Invalid ensemble forecast')
    return result
