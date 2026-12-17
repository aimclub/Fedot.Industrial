"""Reconstruct point metrics from sealed, ordered exports without model access."""

from collections import Counter
from math import fsum, isclose, isfinite, log, sqrt
from sys import float_info

from .schema import ProtocolError, array, fields, integer, string


def _number(value):
    if type(value) not in (float, int) or not -float_info.max <= value <= float_info.max:
        raise ProtocolError('Expected finite numeric prediction or target')
    return float(value)


def _classification(source, prediction):
    classes = [string(label, 'class') for label in array(source['classes'], 'classes')]
    if len(classes) < 2 or len(set(classes)) != len(classes) or classes != prediction['classes']:
        raise ProtocolError('Expected identical ordered, unique classes')
    positions = {label: i for i, label in enumerate(classes)}
    counts, correct, losses = Counter(), Counter(), []
    for label, row in zip(source['values'], prediction['values'], strict=True):
        if string(label, 'target') not in positions:
            raise ProtocolError('Target absent from declared classes')
        probabilities = [_number(value) for value in array(row, 'probabilities')]
        if (len(probabilities) != len(classes) or any(not 0 <= value <= 1 for value in probabilities)
                or not isclose(fsum(probabilities), 1, rel_tol=1e-12)):
            raise ProtocolError('Invalid probability row')
        actual = positions[label]
        counts[actual] += 1
        correct[actual] += actual == probabilities.index(max(probabilities))
        losses.append(-log(max(float_info.epsilon, min(1 - float_info.epsilon, probabilities[actual]))))
    return dict(accuracy=sum(correct.values()) / len(losses),
                balanced_accuracy=fsum(correct[k] / n for k, n in counts.items()) / len(counts),
                log_loss=fsum(losses) / len(losses))


def _point_scores(task, source, prediction):
    errors = [abs(_number(y) - _number(p)) for y, p in zip(source['values'], prediction['values'], strict=True)]
    scale = max(errors)
    if not isfinite(scale):
        raise ProtocolError('Unrepresentable residual')
    scaled = [e / scale if scale else 0 for e in errors]
    result = dict(rmse=scale * sqrt(fsum(e * e for e in scaled) / len(errors)))
    if task == 'tsf':
        result['mae'] = scale * (fsum(scaled) / len(errors))
    return result


def recompute(task, source, prediction):
    """One source key per example, or per forecast step, in canonical order."""
    required = ('keys', 'values', 'classes') if task == 'tsc' else ('keys', 'values')
    for name, block in (('source', source), ('prediction', prediction)):
        fields(block, required, name)
        keys = [integer(k, 'object key', minimum=0) for k in array(block['keys'], 'keys')]
        if not keys or len(set(keys)) != len(keys) or len(array(block['values'], 'values')) != len(keys):
            raise ProtocolError('Expected one value per unique key')
    if source['keys'] != prediction['keys']:
        raise ProtocolError('Prediction key order differs from source')
    if task == 'tsc':
        return _classification(source, prediction)
    if task not in ('tser', 'tsf'):
        raise ProtocolError('Unsupported score task')
    return _point_scores(task, source, prediction)
