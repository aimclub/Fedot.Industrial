"""Classical supervised heads: graph indices and effective estimator settings."""

from math import isfinite
from numbers import Integral, Real


_STRENGTH = (1., .1, 10., 100.)
_TREES = (100, 32, 64, 128)
HEAD_PARAMS = {'logreg': ('C', _STRENGTH), 'pilot_rf': ('n_estimators', _TREES)}
CLASSICAL_HEADS = {**HEAD_PARAMS, 'pilot_ridge': ('alpha', _STRENGTH),
                   'pilot_regression_forest': ('n_estimators', _TREES)}


def head_params(operation, index, seed, settings=None):
    """Decode runtime values, which unlike tuning candidates may be off-grid."""
    if operation not in CLASSICAL_HEADS:
        raise ValueError('Unsupported classical head')
    name, grid = CLASSICAL_HEADS[operation]
    if type(index) is not int or index not in range(len(grid)):
        raise ValueError('Unsupported node parameter')
    if name == 'alpha':
        # Ridge has always been index-only, even for direct runtime callers.
        return {name: grid[index]}
    value = grid[index] if settings is None else settings.get(name, grid[index])
    if name == 'C':
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
            raise ValueError('C must be finite and positive')
        return {name: value}
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError('n_estimators must be a positive integer')
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32):
        raise ValueError('Invalid forest seed')
    return {name: value, 'random_state': seed}
