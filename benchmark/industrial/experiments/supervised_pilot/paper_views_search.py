"""Budget-matched selection and scoring of fixed-branch TSC mixtures."""

from collections import Counter
from itertools import combinations
from random import Random
from time import perf_counter

import numpy as np

from .paper_views import COSTS, METRICS, _branch_probabilities, _errors, _scores, fixed_design


LIBRARY = ('raw', 'table', 'recurrence_a', 'cwt_a')
WIDTH_LIMITS = {2: 5, 3: 2}
CATALOG = tuple(members for width in WIDTH_LIMITS for members in combinations(LIBRARY, width))
STARTS = (('raw', 'table'), ('raw', 'recurrence_a'), ('table', 'cwt_a'), ('raw', 'table', 'recurrence_a'))
FIXED_MENU = STARTS + tuple(members for members in CATALOG
                            if members in fixed_design()[0].values() and members not in STARTS)
POLICIES = ('fixed_menu', 'adaptive')


def _rank(members, scores):
    return -scores[members], len(members), members


def _neighbor(parent, candidate):
    # One addition, deletion, or replacement in the same mean ensemble space.
    return len(set(parent) - set(candidate)) <= 1 and len(set(candidate) - set(parent)) <= 1


def _adaptive_next(scores, left, rng):
    viable = tuple(members for members in CATALOG if members not in scores and left[len(members)] > 0)
    parents = {parent: tuple(members for members in viable if _neighbor(parent, members)) for parent in scores}
    elite = sorted((parent for parent, options in parents.items() if options),
                   key=lambda members: _rank(members, scores))[:2]
    if not elite:
        raise ValueError('The remaining search budget has no admissible neighbor')
    parent = rng.choice(elite)
    return rng.choice(parents[parent]), parent


def run_policies(seed, score):
    """Score exactly the same number of mixtures of each width in each policy."""
    policies = {}
    for policy in POLICIES:
        rng = Random(seed)
        history, scores, left = [], {}, Counter(WIDTH_LIMITS)
        started = perf_counter()
        for index in range(sum(WIDTH_LIMITS.values())):
            if policy == 'fixed_menu':
                members, parent = FIXED_MENU[index], None
            elif index < len(STARTS):
                members, parent = STARTS[index], None
            else:
                members, parent = _adaptive_next(scores, left, rng)
            if members not in CATALOG or members in scores or left[len(members)] < 1:
                raise ValueError('The policy cannot use a duplicate or exceed its width budget')
            value = score(members)
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Selection requires a finite accuracy between zero and one')
            scores[members] = float(value)
            left[len(members)] -= 1
            history.append(dict(members=members, parent=parent, accuracy=float(value)))
        policies[policy] = dict(winner=min(scores, key=lambda members: _rank(members, scores)),
                                attempts=history, elapsed_seconds=perf_counter() - started)
    return policies


def _inputs(rows, classes, encoded, library):
    if set(library) != set(LIBRARY):
        raise ValueError('A comparison requires the complete common branch library')
    if (len(rows) != len(set(rows)) or len(classes) < 2 or len(set(classes)) != len(classes)
            or encoded.shape != (len(rows),) or encoded.dtype.kind not in 'iu'
            or set(encoded) != set(range(len(classes)))):
        raise ValueError('Expected encoded targets for each ordered row and class')
    predictions = {name: _branch_probabilities(library[name], rows, classes) for name in LIBRARY}
    cwt, rec = (library[name] for name in ('cwt_a', 'recurrence_a'))
    if (cwt['image_shape'][0], cwt['trainable_parameters']) != (rec['image_shape'][0], rec['trainable_parameters']):
        raise ValueError('Expected matched CWT and recurrence CNN capacities')
    return predictions


def _mix(predictions, members):
    return np.mean([predictions[name] for name in members], axis=0)


def select(seed, rows, classes, labels, library):
    predictions = _inputs(tuple(rows), tuple(classes), labels, library)
    return run_policies(seed, lambda members: np.mean(_mix(predictions, members).argmax(axis=1) == labels))


def paired_score(rows, classes, labels, library, winners):
    """Score only the two frozen mixtures; no access to the selector here."""
    if set(winners) != set(POLICIES) or any(candidate not in CATALOG for candidate in winners.values()):
        raise ValueError('Expected one frozen winner per selection policy')
    predictions = _inputs(tuple(rows), tuple(classes), labels, library)
    combined = {policy: _mix(predictions, members) for policy, members in winners.items()}
    arms = {
        policy: dict(members=members, probabilities=combined[policy].tolist(), **_scores(labels, combined[policy]),
                     trainable_parameters=sum(library[name]['trainable_parameters'] for name in members),
                     serial_branch_seconds={key: sum(library[name][key] for name in members) for key in COSTS})
        for policy, members in winners.items()
    }
    return dict(arms=arms, paired_rows=len(rows),
                adaptive_minus_fixed={m: arms['adaptive'][m] - arms['fixed_menu'][m] for m in METRICS},
                errors=_errors(labels, combined['adaptive'], combined['fixed_menu']))
