"""Reuse FEDOT feature outputs on one TSC split, never fitted estimators."""

import numpy as np

from .data import canonical_bytes
from .runtime import _branch_inputs, _branch_pipeline, _validate_prediction
from .space import Branch


_QUANTILE = ('quantile_extractor_torch',)
_PREFIXES = frozenset((_QUANTILE, ('fourier_basis', *_QUANTILE), ('wavelet_basis', *_QUANTILE)))


def quantile_prefix(part, job):
    if not isinstance(part, Branch) or part.head not in ('logreg', 'pilot_rf'):
        return None
    prefix = part.operations[:-1]
    if prefix not in _PREFIXES:
        return None
    settings = job.settings(part)
    return prefix, canonical_bytes([settings.get(index, {}) for index in range(len(prefix))])


def _pipeline(member, fold, codec, seed, indexes):
    job, part = member.job, member.part
    return _branch_pipeline(part, fold, codec, job.recipes, seed, job.device,
                            node_settings=job.settings(part), indexes=indexes)


def fit_prefix(member, fold, codec, seed):
    from fedot.core.data.merge.data_merger import TensorDataMerger

    training, evaluation = _branch_inputs(fold, codec)
    stop = len(member.part.operations) - 1
    prefix = _pipeline(member, fold, codec, seed, range(stop))
    try:
        train = TensorDataMerger([prefix.fit(training)]).merge()
        score = TensorDataMerger([prefix.predict(evaluation, output_mode='default')]).merge()
        if (not np.array_equal(train.idx, fold.fit.rows) or not np.array_equal(score.idx, fold.score.rows)
                or not np.array_equal(train.target, training.target) or score.target is not None):
            raise ValueError('The shared feature prefix changed object keys or targets')
        return train, score
    finally:
        prefix.unfit()


def fit_prefix_head(member, fold, codec, seed, features):
    training, evaluation = features
    head = _pipeline(member, fold, codec, seed, (len(member.part.operations) - 1,))
    try:
        head.fit(training)
        output = head.predict(evaluation, output_mode='full_probs')
        if not np.array_equal(output.idx, fold.score.rows):
            raise ValueError('The shared feature head changed the score object order')
        return _validate_prediction(np.asarray(output.predict), len(fold.score.rows), codec), None, False
    finally:
        head.unfit()
