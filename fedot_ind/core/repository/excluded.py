EXCLUDED_OPERATION_MUTATION = {
    'regression': ['recurrence_extractor',
                   'lora_model',
                   'topological_extractor',
                   "nbeats_model",
                   'tcn_model',
                   'dummy',
                   'deepar_model'
                   ],
    'anomaly_detection': ['inception_model',
                          'resnet_model',
                          'recurrence_extractor',

                          'xgbreg',
                          'sgdr',
                          'kernel_pca',
                          'resample',
                          'inception_model',
                          'simple_imputation',
                          'channel_filtration',
                          'recurrence_extractor',
                          'quantile_extractor',
                          'riemann_extractor',
                          'minirocket_extractor',
                          'treg',
                          'knnreg',
                          'resnet_model',
                          'dtreg'
                          ],
    'ts_forecasting': [
        # exclude bad perfomance boosting
        'xgbreg',
        'lgbmreg',
        # exclude weak stat models
        'stl_arima',
        'ets',
        'cgru',
        'glm'
        # exclude weak regression models
        'sgdr',
        'treg',
        'knnreg',
        'pdl_reg',
        'dtreg',
        # exclude almost all feature transform models
        'topological_extractor',
        'kernel_pca',
        'resample',
        'simple_imputation',
        'channel_filtration',
        'recurrence_extractor',
        'quantile_extractor',
        'riemann_extractor',
        'minirocket_extractor',
        'lagged',
        'eigen_basis',
        'fourier_basis',
        'wavelet_basis',
        # exclude? unstable nn models
        'inception_model',
        'resnet_model',
        'tcn_model'
    ],
    'classification': [
        'resnet_model',
        'one_class_svm',
        'knnreg',
        'recurrence_extractor',
        'bernb',
        'qda',
    ],
    'classification_tabular': [
        'resnet_model',
        'knnreg',
        'recurrence_extractor',
        'bernb',
        'qda',
        'one_class_svm'
    ],
    'regression_tabular': ['recurrence_extractor',
                           'lora_model',
                           'topological_extractor',
                           "nbeats_model",
                           'tcn_model',
                           'dummy',
                           'deepar_model'
                           ]
}

# Exclusions are identifiers, not a second registry of executable implementations.
TEMPORARY_EXCLUDED = {
    'INDUSTRIAL_CLF_PREPROC_MODEL': ('rfe_lin_class', 'rfe_non_lin_class'),
    'FEDOT_PREPROC_MODEL': ('pca', 'fast_ica', 'poly_features', 'exog_ts', 'one_hot_encoding', 'label_encoding'),
    'FORECASTING_PREPROC': ('exog_ts',),
    'INDUSTRIAL_PREPROC_MODEL': (
        'cat_features', 'dimension_reduction', 'isolation_forest_class', 'isolation_forest_reg', 'riemann_extractor',
    ),
    'SKLEARN_REG_MODELS': ('gbr', 'rfr', 'adareg', 'linear', 'knnreg'),
    'SKLEARN_CLF_MODELS': ('bernb', 'multinb', 'knn'),
    'NEURAL_MODELS': ('dummy', 'lora_model', 'tst_model', 'xcm_model'),
}
