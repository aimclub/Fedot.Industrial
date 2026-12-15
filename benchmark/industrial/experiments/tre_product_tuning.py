"""Opt-in FEDOT search spaces for the experimental SPD product nearest neighbor."""

from dataclasses import dataclass, replace
from enum import Enum
from functools import partial

import numpy as np
from fedot.core.pipelines.tuning.search_space import PipelineSearchSpace
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import TaskTypesEnum
from fedot.extensions import ExtensionManifest, ExternalModelSpec, ModelCapabilities, ModelHyperparamsSchema
from hyperopt import hp

from fedot_ind.core.optimizer.search_policy.contracts import ParameterGrid
from fedot_ind.core.optimizer.search_policy.parameters import BoundedParameterMutation
from .tre_product import aligned_block_panel, nearest_blocks
from .tre_temporal import TemporalCase, compare_cases


_TASKS = (TaskTypesEnum.classification, TaskTypesEnum.regression)


class ProductBank(str, Enum):
    covariance = 'matched_covariance'
    delay_cospectra = 'delay_cospectra'


class ProductMetric(str, Enum):
    log_exact = 'log_product'
    airm_exact = 'airm_product'
    airm_tangent = 'airm_tangent'


class WeightProfile(str, Enum):
    equal = 'equal'
    lag_heavy = 'lag_heavy'
    spectral_heavy = 'spectral_heavy'
    lag_dominant = 'lag_dominant'
    spectral_dominant = 'spectral_dominant'


_MIXES = {
    WeightProfile.equal: (.5, .5),
    WeightProfile.lag_heavy: (.75, .25),
    WeightProfile.spectral_heavy: (.25, .75),
    WeightProfile.lag_dominant: (.90, .10),
    WeightProfile.spectral_dominant: (.10, .90),
}


@dataclass(frozen=True)
class ProductSearchProfile:
    """The bank is fixed for an optimization run; only its metric and relative masses vary."""

    bank: ProductBank = ProductBank.delay_cospectra

    def __post_init__(self):
        object.__setattr__(self, 'bank', ProductBank(self.bank))

    def operation_name(self, task: TaskTypesEnum) -> str:
        if task not in _TASKS:
            raise ValueError('The SPD product supports classification and regression only')
        # FEDOT persists the operation name, not the factory that captured the bank.
        return f'tre_spd_product_{task.value}_{self.bank.value}'

    @property
    def choices(self):
        params = {'metric': tuple(m.value for m in ProductMetric)}
        if self.bank is ProductBank.delay_cospectra:
            params['weight_profile'] = tuple(w.value for w in WeightProfile)
        return params

    def manifest(self):
        models = tuple(
            ExternalModelSpec(
                self.operation_name(task),
                partial(_make_product, bank=self.bank, task=task),
                ModelCapabilities((task,), (DataTypesEnum.ts,), tags=('experimental', 'manifold'),
                                  output_data_type=DataTypesEnum.tabular),
                ModelHyperparamsSchema(optional=tuple(self.choices),
                                       defaults={k: values[0] for k, values in self.choices.items()}),
            )
            for task in _TASKS
        )
        return ExtensionManifest(f'industrial_tre_product_{self.bank.value}', '1.0.0', models=models, module=__name__)

    def search_space(self):
        params = {name: {'hyperopt-dist': hp.choice, 'sampling-scope': [list(values)], 'type': 'categorical'}
                  for name, values in self.choices.items()}
        return PipelineSearchSpace({self.operation_name(task): params for task in _TASKS},
                                   replace_default_search_space=True)

    def mutation(self):
        return BoundedParameterMutation(tuple(
            ParameterGrid(self.operation_name(task), parameter, values) for task in _TASKS
            for parameter, values in self.choices.items()
        ))


def _weighted_case(bank: ProductBank, profile: WeightProfile) -> TemporalCase:
    case = next(case for case in compare_cases() if case.name == bank.value)
    if bank is ProductBank.covariance:
        if profile is not WeightProfile.equal:
            raise ValueError('A single view cannot tune relative weights')
        return case
    views = tuple(dict(view, weight=weight) for view, weight in zip(case.views, _MIXES[profile], strict=True))
    return replace(case, views=views)


def _make_product(params, *, bank, task):
    return ProductNearest(bank=bank, task=task, **params)


class ProductNearest:
    """Fold-local SPD nearest neighbor. The estimation data never choose a metric or weight mixture."""

    def __init__(self, *, bank, task, metric=ProductMetric.log_exact, weight_profile=WeightProfile.equal):
        self._metric = ProductMetric(metric)
        self._case = _weighted_case(ProductBank(bank), WeightProfile(weight_profile))
        self._classification = task is TaskTypesEnum.classification
        self._training = None

    def fit(self, features, target):
        values = np.asarray(features)
        panel = aligned_block_panel(values, self._case)
        labels = np.asarray(target)
        if labels.shape not in {(len(values),), (len(values), 1)}:
            raise ValueError('Expected exactly one target per training series')
        if self._classification:
            if labels.dtype.kind not in 'biufU' or (labels.dtype.kind == 'f' and not np.isfinite(labels).all()):
                raise ValueError('Expected finite numeric or string class labels')
        else:
            labels = labels.astype(float)
            if not np.isfinite(labels).all():
                raise ValueError('Expected finite regression targets')
        self._training = panel, labels.ravel().copy(), values.shape[1:]
        return self

    def predict(self, features):
        if self._training is None:
            raise ValueError('SPD product model must be fitted before predict')
        panel, target, input_shape = self._training
        values = np.asarray(features)
        if values.shape[1:] != input_shape:
            raise ValueError('Prediction channels and time grid must match the fitted panel')
        indices, _ = nearest_blocks(panel, aligned_block_panel(values, self._case), metric=self._metric.value)
        return target[indices.numpy()]

    def predict_proba(self, features):
        if not self._classification:
            raise ValueError('Class probabilities require a classification model')
        prediction = self.predict(features)
        return (prediction[:, None] == np.unique(self._training[1])[None, :]).astype(float)
