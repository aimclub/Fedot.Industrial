"""TRAIN-fitted Riemann transforms for the new classification space."""

import numpy as np

RIEMANN_OPERATIONS = ('riemann_torch_tangent', 'riemann_torch_tangent_mdm')


def supports_riemann(channels, length):
    return 1 <= channels <= 32 and length >= 8


def riemann_view(channels, length):
    if not supports_riemann(channels, length):
        raise ValueError('TSC Riemann features require 1 to 32 channels and at least eight points')
    params = {'estimator': 'oas'}
    if channels == 1:
        params['lags'] = (0, 1, 2, 3)
        return dict(name='lagged', builder='delay_covariance', params=params)
    return dict(name='channels', builder='covariance', params=params)


class TscRiemannTransform:
    """Keep the original object order and fit only via the training call."""

    def __init__(self, operation, shape):
        from fedot_ind.core.operation.transformation.representation.manifold.multi_view import MultiViewRiemannFeatures

        if operation not in RIEMANN_OPERATIONS:
            raise ValueError('Unsupported TSC Riemann operation')
        self.shape = tuple(shape)
        self.requires_target = operation == RIEMANN_OPERATIONS[1]
        self.model = MultiViewRiemannFeatures(
            {'views': [riemann_view(*self.shape)], 'torch_device': 'cpu'},
            class_distances=self.requires_target,
        )

    def _checked(self, features):
        panel = np.asarray(features)
        if panel.ndim != 3 or panel.shape[1:] != self.shape:
            raise ValueError('Riemann input does not match the admitted panel shape')
        if not panel.flags.writeable or any(stride < 0 for stride in panel.strides):
            return panel.copy(order='C')
        return panel

    def fit_transform(self, features, target):
        return self.model.fit_transform(self._checked(features), target if self.requires_target else None).numpy()

    def transform(self, features):
        return self.model.transform(self._checked(features)).numpy()
