"""Verify the frozen row and branch identities before any combiner is fitted."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .paper import _digest, identity
from .schema import ProtocolError, array, fields, integer, string


PLAN_VERSION = 'industrial_paper_fusion_plan@1'
ARTIFACT_VERSION = 'industrial_paper_fusion_oof@1'
ROLE = 'train_only'


@dataclass(frozen=True)
class Block:
    fit: tuple[int, ...] | int
    keys: tuple[int, ...]


@dataclass(frozen=True)
class FusionPlan:
    task: str
    dataset: str
    branches: tuple[tuple[str, str], ...]
    classes: tuple[str, ...]
    tuning: tuple[Block, ...]
    assessment: Block


@dataclass(frozen=True)
class BoundPredictions:
    fit: np.ndarray
    fit_target: np.ndarray
    score: np.ndarray
    score_target: np.ndarray


def _unique(values, path):
    if not values or len(set(values)) != len(values):
        raise ProtocolError(f'{path} requires nonempty, unique entries')
    return values


def _keys(values, path):
    return _unique(tuple(integer(key, path, minimum=0) for key in array(values, path)), path)


def _classes(values, path):
    return tuple(string(value, path) for value in array(values, path))


def _tabular_block(value):
    row = fields(value, ('fit', 'keys'), 'block')
    fit, keys = _keys(row['fit'], 'fit keys'), _keys(row['keys'], 'score keys')
    if set(fit).intersection(keys):
        raise ProtocolError('Base branch fit and prediction keys must be disjoint')
    return Block(fit, keys)


def _forecast_block(value, horizon, train_length):
    row = fields(value, ('origin',), 'forecast block')
    origin = integer(row['origin'], 'forecast origin')
    if origin + horizon > train_length:
        raise ProtocolError('The forecast horizon exceeds the frozen TRAIN length')
    return Block(origin, tuple(range(origin, origin + horizon)))


def _check_roles(tuning, assessment, *, forecast):
    if not tuning:
        raise ProtocolError('Expected OOF tuning blocks and a separate assessment block')
    if forecast:
        end = 0
        for block in (*tuning, assessment):
            if block.fit < end:
                raise ProtocolError('Forecast tuning targets must be known before the next frozen origin')
            end = block.keys[-1] + 1
        if len(tuning) < 2:
            raise ProtocolError('Forecast fusion requires at least two previous tuning windows')
    else:
        development, seen = set(assessment.fit), set()
        for block in tuning:
            if set(block.fit) - development or set(block.keys) - development or seen.intersection(block.keys):
                raise ProtocolError('OOF rows must stay within development and be predicted exactly once')
            seen.update(block.keys)
        if seen != development:
            raise ProtocolError('OOF coverage must include every development row')


def check_plan(value, pin):
    row = fields(value, ('version', 'role', 'task', 'dataset', 'train_sha256', 'split_sha256', 'producer_sha256',
                         'branches', 'classes', 'horizon', 'train_length', 'tuning', 'assessment'), 'fusion plan')
    task = row['task']
    if row['version'] != PLAN_VERSION or row['role'] != ROLE or task not in ('tsc', 'tser', 'tsf'):
        raise ProtocolError('The fusion plan must describe one supported TRAIN-only task')
    for key in ('train_sha256', 'split_sha256', 'producer_sha256'):
        _digest(row[key], key)
    if identity(value) != pin:
        raise ProtocolError('The fusion plan differs from its independent pin')
    branches = []
    for item in array(row['branches'], 'branches'):
        branch = fields(item, ('id', 'graph_sha256'), 'branch')
        _digest(branch['graph_sha256'], 'graph_sha256')
        branches.append((string(branch['id'], 'branch ID'), branch['graph_sha256']))
    if len(branches) not in (2, 3) or len({name for name, _ in branches}) != len(branches):
        raise ProtocolError('A fusion contrast requires two or three distinct branch IDs')
    classes = _classes(row['classes'], 'class order')
    if task == 'tsc':
        if len(classes) < 2 or len(set(classes)) != len(classes):
            raise ProtocolError('TSC requires at least two distinct frozen classes')
    elif classes:
        raise ProtocolError('Scalar fusion must not declare classes')
    raw_tuning = array(row['tuning'], 'tuning blocks')
    if task == 'tsf':
        horizon = integer(row['horizon'], 'horizon')
        train_length = integer(row['train_length'], 'TRAIN length')
        tuning = tuple(_forecast_block(item, horizon, train_length) for item in raw_tuning)
        assessment = _forecast_block(row['assessment'], horizon, train_length)
    else:
        if row['horizon'] is not None or row['train_length'] is not None:
            raise ProtocolError('Only forecast blocks may declare a horizon and TRAIN length')
        tuning = tuple(map(_tabular_block, raw_tuning))
        assessment = _tabular_block(row['assessment'])
    _check_roles(tuning, assessment, forecast=task == 'tsf')
    return FusionPlan(task, string(row['dataset'], 'dataset'), tuple(branches), classes, tuning, assessment)


def _numbers(values, count, path):
    values = array(values, path)
    if len(values) != count:
        raise ProtocolError(f'{path}: differs from the frozen shape or horizon')
    try:
        if all(type(value) in (int, float) and isfinite(value) for value in values):
            return np.asarray(values, dtype=float)
    except OverflowError:
        pass
    raise ProtocolError(f'{path} requires finite scalar numbers')


def _target(record, keys, classes):
    row = fields(record, ('keys', 'values'), 'target')
    if _keys(row['keys'], 'target keys') != keys:
        raise ProtocolError('Target keys or order differ from the frozen role')
    if not classes:
        return _numbers(row['values'], len(keys), 'target')
    labels = _classes(row['values'], 'target labels')
    if len(labels) != len(keys) or set(labels) != set(classes):
        raise ProtocolError('Every TSC block must cover exactly the frozen classes')
    order = {label: index for index, label in enumerate(classes)}
    return np.array([order[label] for label in labels], dtype=int)


def _branch_values(record, expected_branch, block, classes):
    row = fields(record, ('id', 'graph_sha256', 'fit', 'keys', 'classes', 'values'), 'branch prediction')
    if (row['id'], row['graph_sha256']) != expected_branch:
        raise ProtocolError('Branch IDs, order or graph digest differ')
    if _classes(row['classes'], 'branch class order') != classes:
        raise ProtocolError('Branch class order differs from the plan')
    fit = integer(row['fit'], 'branch prefix') if type(block.fit) is int else _keys(row['fit'], 'branch fit keys')
    if fit != block.fit or _keys(row['keys'], 'branch prediction keys') != block.keys:
        raise ProtocolError('Branch fit scope or prediction key order differs from the frozen block')
    count = len(block.keys)
    if not classes:
        return _numbers(row['values'], count, 'branch predictions')
    entries = array(row['values'], 'probability rows')
    if len(entries) != count:
        raise ProtocolError('Expected a probability row for each frozen object')
    values = np.stack([_numbers(item, len(classes), 'class probabilities') for item in entries])
    if np.any(values < 0) or np.any(values > 1) or not np.allclose(values.sum(axis=1), 1, atol=1e-6, rtol=0):
        raise ProtocolError('Expected normalized class probabilities')
    return values


def _bind_block(record, block, plan):
    row = fields(record, ('target', 'predictions'), 'OOF block')
    branches = array(row['predictions'], 'branch predictions')
    if len(branches) != len(plan.branches):
        raise ProtocolError('The prediction block must contain every frozen branch')
    scores = [_branch_values(item, expected, block, plan.classes)
              for item, expected in zip(branches, plan.branches, strict=True)]
    return np.stack(scores, axis=1), _target(row['target'], block.keys, plan.classes)


def bind_predictions(plan, pin, artifact):
    row = fields(artifact, ('version', 'role', 'plan_sha256', 'tuning', 'assessment'), 'OOF artifact')
    if row['version'] != ARTIFACT_VERSION or row['role'] != ROLE or row['plan_sha256'] != pin:
        raise ProtocolError('The OOF artifact must match the pinned TRAIN-only plan')
    blocks = array(row['tuning'], 'OOF tuning blocks')
    if len(blocks) != len(plan.tuning):
        raise ProtocolError('The artifact must contain every frozen tuning block')
    fit, target = zip(*(_bind_block(record, block, plan)
                        for record, block in zip(blocks, plan.tuning, strict=True)))
    score, score_target = _bind_block(row['assessment'], plan.assessment, plan)
    data = BoundPredictions(np.concatenate(fit), np.concatenate(target), score, score_target)
    for values in (data.fit, data.fit_target, data.score, data.score_target):
        values.setflags(write=False)
    return data
