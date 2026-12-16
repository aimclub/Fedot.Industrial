"""Pinned local regression controls and the non-paired TS2TabPFN reference."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import json

from .paper import identity
from .schema import ProtocolError, integer


GRAPH = 'industrial_dag'
PRIMARY = 'drcif'
AEON_REVISION = '225c2b655285391b9bbd5b86ea8e42f31048e11e'
INDUSTRIAL_REVISION = '2884ac22ad991b90b20916c557c4ce61c1abde8b'


def _recipe(adapter, label, params, *, packages=None, revision=AEON_REVISION, seeded=True):
    config = dict(adapter=adapter, params=params, packages=dict(packages or {}),
                  input='sealed TSER v2 panel', seed='trial.seed' if seeded else None)
    return dict(label=label, revision=revision, config=config, config_sha256=identity(config))


def local_controls():
    aeon = {'aeon': '1.0.0', 'scikit-learn': '1.3.2'}
    rocket = dict(max_dilations_per_kernel=32, n_jobs=1, alpha=1.0)
    return {
        PRIMARY: _recipe('drcif_regressor', 'DrCIF', dict(n_estimators=200, time_limit_in_minutes=None, n_jobs=1),
                         packages=aeon),
        'freshprince': _recipe('freshprince_regressor', 'FreshPRINCE',
                               dict(default_fc_parameters='comprehensive', n_estimators=200, n_jobs=1),
                               packages={**aeon, 'tsfresh': '0.20.2'}),
        'minirocket_ridge': _recipe('minirocket_ridge_regressor', 'MiniRocket + Ridge',
                                    dict(rocket, n_kernels=10000), packages=aeon),
        'multirocket_ridge': _recipe('multirocket_ridge_regressor', 'MultiRocket + Ridge',
                                     dict(rocket, n_kernels=6250, n_features_per_kernel=4, normalise=False),
                                     packages=aeon),
        'legacy_industrial': _recipe('kernel_ensemble_regressor', 'Earlier Industrial (adaptive RBF MKL)',
                                     dict(generator_names=['statistical_summary'], kernel='rbf', gamma='scale',
                                          alpha=1.0, selector_optimizer='projected_gradient',
                                          complexity_penalty=0.01, redundancy_penalty=0.05),
                                     revision=INDUSTRIAL_REVISION, seeded=False),
        'inceptiontime': _recipe('inceptiontime_regressor', 'Standalone InceptionTime',
                                 dict(n_regressors=1, n_epochs=200, batch_size=64, loss='mean_squared_error',
                                      save_last_model=False, save_best_model=False, save_init_model=False),
                                 packages={**aeon, 'tensorflow': '2.16.2'}),
    }


def external_reference():
    return dict(method='ts2tabpfn', variant='tsfresh_tabpfn_2_5', evidence='published_resamples_only',
                datasets=55, resamples=30,
                paper='https://arxiv.org/html/2608.04174v1#S4.SS2',
                revision='70543e4912727aa73d02401aca30e16b4d0d85b9', package='tabpfn==6.3.2',
                local_status='not_admitted_without_explicit_checkpoint_and_split_receipts')


def build_control(method, seed):
    """Build the frozen adapter, not its training or scoring pipeline."""
    from ..core import ModelSpec
    from ..models.regression import build_regression_model

    seed = integer(seed, 'trial.seed', minimum=0)
    control = local_controls().get(method)
    if control is None:
        raise ProtocolError(f'{method!r} is not a local TSER v2 control')
    config = control['config']
    for package, expected in config['packages'].items():
        try:
            actual = version(package)
        except PackageNotFoundError as error:
            raise ProtocolError(f'{method} requires {package}=={expected}') from error
        if actual != expected:
            raise ProtocolError(f'{method} requires {package}=={expected}; found {actual}')
    params = dict(config['params'])
    if config['seed'] is not None:
        params['random_state'] = seed
    return build_regression_model(ModelSpec(config['adapter'], control['label'], params=params))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    print(json.dumps(dict(primary=PRIMARY, controls=local_controls(), external_reference=external_reference()),
                     indent=2))


if __name__ == '__main__':
    main()
