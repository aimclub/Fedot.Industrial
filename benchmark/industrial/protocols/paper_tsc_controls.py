"""Pinned TSC recipes and external references, not execution adapters."""

from .paper import identity


GRAPH = 'industrial_dag'
FALLBACK_METHOD = 'fallback_1nn'
PUBLISHED_MANTIS = 'mantis_published'
LOCAL_MANTIS = 'mantis_local'
PAPER_TABLES = {str(n): f'https://arxiv.org/html/2502.15637v2#A4.T{n}' for n in (18, 19)}
INDUSTRIAL_REVISION = '2884ac22ad991b90b20916c557c4ce61c1abde8b'
MANTIS_REVISION = '23ecfe493830db177546ef159947de7d79a573bd'


def _recipe(label, revision, config, *, kind='baseline'):
    return dict(label=label, kind=kind, revision=revision, config=config, config_sha256=identity(config))


def local_controls():
    return {
        FALLBACK_METHOD: _recipe('Fixed Euclidean 1-NN', INDUSTRIAL_REVISION, {
            'neighbors': 1, 'distance': 'euclidean', 'input': 'sealed UCR series', 'tuned': False,
        }, kind='fallback_1nn'),
        'minirocket_logreg': _recipe('MiniRocket + fixed logistic regression', INDUSTRIAL_REVISION, {
            'input': 'sealed UCR series', 'device': 'cpu', 'dtype': 'float32', 'requested_features': 10000,
            'max_dilations_per_kernel': 32, 'sklearn': '1.3.2',
            'classifier': 'LogisticRegression', 'C': 1.0, 'max_iter': 1000, 'random_state': 'trial.seed',
        }),
        'hivecote2': _recipe('HIVE-COTE 2.0', '225c2b655285391b9bbd5b86ea8e42f31048e11e', {
            'input': 'sealed UCR series', 'aeon': '1.0.0', 'classifier': 'HIVECOTEV2', 'n_jobs': 1,
            'time_limit_in_minutes': 0, 'random_state': 'trial.seed',
        }),
        'legacy_industrial': _recipe('Earlier Industrial (adaptive MKL)', INDUSTRIAL_REVISION, {
            'input': 'sealed UCR series',
            'preset_file': 'benchmark/experiments/kernel_learning/defaults.json',
            'preset': 'KernelEnsembleClassifier_adaptive_all_non_topological',
        }),
        LOCAL_MANTIS: _recipe('Local reproduction of the Mantis ICML recipe', MANTIS_REVISION, {
            'input': 'sealed UCR series', 'encoder': 'paris-noah/MantisV2',
            'checkpoint_revision': '99fe0f548960e272fbfa4b82fd9b5b5956779dfd',
            'weights_sha256': '49d46d9a49cccdc87c46f4e0088fa52c0a6ef7eb4c13de5cc9815426b7b17ab1',
            'dtype': 'float32', 'interpolation': 'linear', 'input_length': 512, 'align_corners': False,
            'return_transf_layer': 2, 'output_token': 'combined', 'finetune': False, 'self_ensemble': False,
            'classifier': 'RandomForestClassifier', 'sklearn': '1.3.2', 'n_estimators': 200, 'max_depth': None,
            'n_jobs': 1, 'random_state': 'trial.seed',
        }),
    }
