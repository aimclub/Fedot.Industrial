from copy import deepcopy
from typing import Optional

import numpy as np
from fedot_ind.integration.fedot.compatibility import InputData, as_numpy, ensure_fedot_tensor_data
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.pipelines.pipeline_builder import PipelineBuilder
from pymonad.either import Either
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from fedot_ind.core.models.base_extractor import BaseExtractor
from fedot_ind.core.operation.transformation.data.park_transformation import park_transform
from fedot_ind.core.repository.constanst_repository import KERNEL_BASELINE_FEATURE_GENERATORS


class TabularExtractor(BaseExtractor):
    """Class responsible for statistical feature generator experiment.

    Attributes:
        window_size (int): size of window
        stride (int): stride for window
        var_threshold (float): threshold for variance

    Example:
    """

    def __init__(self, params: Optional[OperationParameters] = None):
        super().__init__(params)
        self.feature_domain = params.get('feature_domain', 'all')
        self.feature_params = params.get('feature_params', {})
        self.explained_dispersion = params.get('explained_dispersion', .975)
        self.reduce_dimension = params.get('reduce_dimension', True)

        self.custom_tabular_transformation = {'park_transformation': park_transform}
        self.pca_is_fitted = False
        self.scaler = StandardScaler()
        self.pca = PCA(self.explained_dispersion)
        self.raw_feature_width_ = None
        self.feature_alignment_ = {}
        self._default_pipelines = None
        self._fedot_train_data = None

    def _align_feature_width(self, features):
        if self.raw_feature_width_ is None:
            return features
        actual_width = int(features.shape[1])
        expected_width = int(self.raw_feature_width_)
        if actual_width == expected_width:
            self.feature_alignment_ = {
                'expected_width': expected_width,
                'actual_width': actual_width,
                'action': 'unchanged',
            }
            return features
        if actual_width > expected_width:
            aligned = features[:, :expected_width]
            action = 'truncated'
        else:
            padding = np.zeros((features.shape[0], expected_width - actual_width))
            aligned = np.concatenate([features, padding], axis=1)
            action = 'padded'
        self.feature_alignment_ = {
            'expected_width': expected_width,
            'actual_width': actual_width,
            'action': action,
        }
        return aligned

    def _reduce_dim(self, features, target):
        if self.pca_is_fitted:
            features = self._align_feature_width(features)
            return self.pca.transform(self.scaler.transform(features))
        else:
            self.pca_is_fitted = True
            self.raw_feature_width_ = int(features.shape[1])
            self.feature_alignment_ = {
                'expected_width': self.raw_feature_width_,
                'actual_width': self.raw_feature_width_,
                'action': 'fitted',
            }
            return self.pca.fit_transform(self.scaler.fit_transform(features, target))

    def _create_from_custom_fg(self, input_data):
        for model_name, nodes in self.feature_domain.items():
            if model_name.__contains__('custom'):
                transform_method = self.custom_tabular_transformation[nodes[0]]
                ts_representation = transform_method(input_data)
            else:
                model = PipelineBuilder()
                for node in nodes:
                    if isinstance(node, tuple):
                        model.add_node(operation_type=node[0], params=node[1])
                    else:
                        model.add_node(operation_type=node)
                model = model.build()
                ts_representation = model.fit(input_data).predict
            self.feature_list.append(ts_representation)

    def _create_from_default_fg(self, input_data):
        fitting = self._default_pipelines is None
        data = ensure_fedot_tensor_data(input_data, fit_stage=fitting, reference_data=self._fedot_train_data)
        if fitting:
            pipelines = []
            for name, template in KERNEL_BASELINE_FEATURE_GENERATORS.items():
                if 'all' not in self.feature_domain and self.feature_domain not in name:
                    continue
                builder = deepcopy(template)
                # Different branches can have equal shapes but different feature values.
                builder.heads[0].parameters.update(use_sliding_window=self.use_sliding_window, use_cache=False)
                pipelines.append(builder.build())
        else:
            pipelines = self._default_pipelines

        for model in pipelines:
            output = model.fit(data) if fitting else model.predict(data)
            # FEDOT extension transforms publish features, not model predictions.
            self.feature_list.append(as_numpy(output.features if output.predict is None else output.predict))
        if fitting:
            self._default_pipelines = pipelines
            self._fedot_train_data = data

    def create_feature_matrix(self, feature_list: list):
        return np.concatenate([x.reshape(x.shape[0], -1) for x in feature_list], axis=1)

    def _transform(self, input_data: InputData) -> np.array:
        """
        Method for feature generation for all series
        """

        feature_list = self.generate_features_from_ts(input_data)
        self.predict = self.create_feature_matrix(feature_list)
        return self.predict if not self.reduce_dimension else self._reduce_dim(self.predict, input_data.target)

    def generate_features_from_ts(self,
                                  input_data: InputData,
                                  window_length: int = None) -> InputData:
        is_custom_feature_representation = isinstance(self.feature_domain, dict)
        self.feature_list = []
        Either(value=input_data,
               monoid=[input_data,
                       is_custom_feature_representation]).either(left_function=self._create_from_default_fg,
                                                                 right_function=self._create_from_custom_fg)
        return self.feature_list
