"""Paired reports for the fixed PAPER-05 representation controls."""

from itertools import combinations

import numpy as np


BRANCHES = ('raw', 'table', 'recurrence_a', 'cwt_a', 'recurrence_b', 'cwt_b')
IMAGE_PAIRS = {
    'recurrence_pair': ('recurrence_a', 'recurrence_b'),
    'cwt_pair': ('cwt_a', 'cwt_b'),
    'mixed_rc': ('recurrence_a', 'cwt_b'),
    'mixed_cr': ('cwt_a', 'recurrence_b'),
}
METRICS = ('accuracy', 'balanced_accuracy', 'log_loss')
COSTS = ('preparation_seconds', 'training_seconds', 'prediction_seconds')


def fixed_design():
    arms = {name: (name,) for name in BRANCHES}
    arms.update(IMAGE_PAIRS)
    contrasts = [('Q-CWT', 'cwt_a', 'recurrence_a'), ('Q-CWT', 'cwt_b', 'recurrence_b')]
    for mixed in ('mixed_rc', 'mixed_cr'):
        controls = ('recurrence_pair', 'cwt_pair', *IMAGE_PAIRS[mixed])
        contrasts.extend(('Q-CWT', mixed, control) for control in controls)
    for image in ('recurrence_a', 'cwt_a'):
        members = ('raw', 'table', image)
        pairs = tuple(combinations(members, 2))
        controls = (*members, *('+'.join(pair) for pair in pairs))
        arms.update(('+'.join(pair), pair) for pair in (*pairs, members))
        contrasts.extend(('Q-VIEWS', '+'.join(members), control) for control in controls)
    return arms, tuple(contrasts)


def _branch_probabilities(branch, rows, classes):
    if tuple(branch['keys']) != rows or tuple(branch['classes']) != classes:
        raise ValueError('Branch rows or class order differs from the frozen fold')
    values = np.asarray(branch['probabilities'], dtype=np.float64)
    if (values.shape != (len(rows), len(classes)) or not np.isfinite(values).all()
            or np.any(values < 0) or np.any(values > 1)
            or not np.allclose(values.sum(axis=1), 1, atol=1e-6, rtol=0)):
        raise ValueError('Expected normalized probabilities for each fold object and class')
    if type(branch['trainable_parameters']) is not int or branch['trainable_parameters'] < 1:
        raise ValueError('Expected a positive trainable parameter count')
    return values


def _scores(labels, values):
    correct = values.argmax(axis=1) == labels
    true_probability = values[np.arange(len(labels)), labels]
    return {
        'accuracy': float(correct.mean()),
        'balanced_accuracy': float(np.mean([correct[labels == k].mean() for k in range(values.shape[1])])),
        'log_loss': float(-np.log(np.maximum(true_probability, np.finfo(float).eps)).mean()),
    }


def _errors(labels, candidate, reference):
    candidate, reference = candidate.argmax(axis=1), reference.argmax(axis=1)
    left_wrong, right_wrong = candidate != labels, reference != labels
    return dict(both_wrong=int(np.count_nonzero(left_wrong & right_wrong)),
                candidate_only_wrong=int(np.count_nonzero(left_wrong & ~right_wrong)),
                reference_only_wrong=int(np.count_nonzero(~left_wrong & right_wrong)),
                disagreement=int(np.count_nonzero(candidate != reference)))


def paired_fold(rows, classes, labels, branches, failures):
    """Report one outer fold without training or substituting missing branches."""
    rows, classes = tuple(rows), tuple(classes)
    if any(not isinstance(row, (int, np.integer)) or isinstance(row, bool) for row in rows):
        raise ValueError('Expected integer object keys')
    rows = tuple(map(int, rows))
    labels = np.asarray(labels)
    if (not rows or len(set(rows)) != len(rows) or len(classes) < 2 or len(set(classes)) != len(classes)
            or labels.shape != (len(rows),) or labels.dtype.kind not in 'iu'
            or set(labels) != set(range(len(classes)))):
        raise ValueError('Expected unique fold keys and an encoded label for every row and class')
    if set(branches) & set(failures) or set(branches) | set(failures) != set(BRANCHES):
        raise ValueError('Expected one result or failure per frozen branch')
    predictions = {name: _branch_probabilities(branch, rows, classes) for name, branch in branches.items()}
    image_capacity = {(branch['image_shape'][0], branch['trainable_parameters'])
                      for name, branch in branches.items() if name not in ('raw', 'table')}
    if len(image_capacity) > 1:
        raise ValueError('Image branches must match input planes and trainable parameters')

    arms, contrasts = fixed_design()
    results, combined = {}, {}
    for name, members in arms.items():
        missing = tuple(member for member in members if member in failures)
        if missing:
            results[name] = dict(branches=members, missing=missing)
            continue
        values = np.mean([predictions[member] for member in members], axis=0)
        combined[name] = values
        results[name] = dict(
            branches=members, missing=(), probabilities=values.tolist(), **_scores(labels, values),
            trainable_parameters=sum(branches[member]['trainable_parameters'] for member in members),
            serial_branch_seconds={key: sum(branches[member][key] for member in members) for key in COSTS},
        )

    paired = []
    for question, candidate, reference in contrasts:
        out = dict(question=question, candidate=candidate, reference=reference)
        missing = tuple(name for name in (candidate, reference) if name not in combined)
        if missing:
            paired.append(dict(**out, missing=missing, paired_rows=0))
        else:
            paired.append(dict(
                **out, missing=(), paired_rows=len(rows),
                delta={metric: results[candidate][metric] - results[reference][metric] for metric in METRICS},
                **_errors(labels, combined[candidate], combined[reference]),
            ))
    return dict(keys=rows, classes=classes, labels=labels.tolist(), branches=branches,
                failures=failures, arms=results, contrasts=paired)
