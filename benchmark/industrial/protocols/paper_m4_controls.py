"""Reproducible M4 control recipes; no model construction or dataset access."""

import argparse
import json

from ..evaluation.forecast_transfer import TrainingSources
from .paper import identity
from .paper_m4 import REVISION
from .schema import ProtocolError


LOCAL = 'local'
GLOBAL = 'global'
PRETRAINED = 'pretrained'
GRAPH = 'industrial_dag'
INDUSTRIAL_REVISION = '2884ac22ad991b90b20916c557c4ce61c1abde8b'
M4_TRAIN_OVERLAP = ('m4_daily', 'm4_hourly', 'm4_monthly', 'm4_weekly')


def _recipe(label, mode, entrypoint, revision, params):
    return dict(label=label, mode=mode, entrypoint=entrypoint, revision=revision, params=params)


def _checkpoint(label, entrypoint, runtime, revision, repo, commit, file, sha256, source, corpora, overlaps, params):
    recipe = _recipe(label, PRETRAINED, entrypoint, revision, params)
    return dict(recipe, runtime=runtime, checkpoint=dict(repo=repo, revision=commit, file=file, sha256=sha256),
                pretraining=dict(source=source, corpora=corpora, known_datasets=list(overlaps), complete=False))


def control_recipes():
    return {
        'autoarima': _recipe('AutoARIMA', LOCAL, 'statsforecast.models.AutoARIMA',
                             '8e16c0219e407e5152f10d7e51c7322f2c4cc934',
                             dict(runtime='statsforecast==1.7.8', ic='aicc', stepwise=True, approximation=False,
                                  season_length='m4_period', seasonal='m4_period > 1', exogenous=False)),
        'deepar': _recipe('Fixed Industrial DeepAR', LOCAL, 'deepar_model', INDUSTRIAL_REVISION,
                          dict(epochs=100, batch_size=16, learning_rate=0.001, cell_type='GRU', hidden_size=10,
                               rnn_layers=1, expected_distribution='normal', device='cpu', forecast_mode='predictions',
                               seed=42, donor=False, tuning=False)),
        'hankel_ridge': _recipe('Hankel-Ridge', LOCAL, 'lagged_ridge_forecaster', INDUSTRIAL_REVISION,
                                dict(window_size=12, stride=1, alpha=1.0, device='cpu', dtype='float32')),
        'legacy_industrial': _recipe(
            'Earlier Industrial hybrid ensemble', LOCAL, 'hybrid_ensemble_forecaster', INDUSTRIAL_REVISION,
            dict(complex_branch='havok', lagged_params=dict(window_size=12, stride=1, alpha=1.0),
                 low_rank_params=dict(window_size=12, stride=1, explained_variance=0.95),
                 complex_params=dict(window_size=14, rank=4, forcing_threshold_scale=0.85), device='cpu'),
        ),
        'naive2_local': _recipe('Reproduced Naive2', LOCAL, 'benchmark.industrial.evaluation.forecasting_protocols.m4_naive2',
                                INDUSTRIAL_REVISION, dict(period='m4_period', organizer_archive=False)),
        'autogluon_deepar': _recipe(
            'AutoGluon-TimeSeries DeepAR', GLOBAL, 'autogluon.timeseries.TimeSeriesPredictor',
            '76a36cc4bc5b61c51bbd948846acef42c371e026',
            dict(runtime='autogluon.timeseries==1.4.0', hyperparameters={'DeepAR': {'max_epochs': 20}},
                 enable_ensemble=False, num_val_windows=1, eval_metric='MASE', quantile_levels=[0.5],
                 random_seed=42, forecast='mean', tuning=False),
        ),
        'chronos2': _checkpoint(
            'Chronos-2', 'chronos.Chronos2Pipeline', 'chronos-forecasting==2.0.0',
            '7a8427d18ece106c73783e04d33d9f9d31822386',
            'amazon/chronos-2', '29ec3766d36d6f73f0696f85560a422f50e8498c', 'model.safetensors',
            'ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42',
            'https://arxiv.org/html/2510.15821v1#A1', ['Chronos corpus', 'GIFT-Eval Pretrain subset', 'synthetic data'],
            M4_TRAIN_OVERLAP, dict(context_limit=8192, cross_learning=False, forecast='median'),
        ),
        'timesfm_2_5': _checkpoint(
            'TimesFM 2.5 200M', 'timesfm.TimesFM_2p5_200M_torch', 'timesfm==2.0.2',
            '4a6c5cdae7ac73a450843e035fbfc3ffa08e9caf',
            'google/timesfm-2.5-200m-pytorch', '1d952420fba87f3c6dee4f240de0f1a0fbc790e3', 'model.safetensors',
            '2f776efe6245e42b24bc4153ffdf61810140210e4bd3b01fb21f7aa779ab6ce8',
            'https://huggingface.co/google/timesfm-2.5-200m-pytorch',
            ['checkpoint-specific M4 inclusion or exclusion not verified'], (),
            dict(context_limit=1024, normalize_inputs=True, forecast='point_forecast'),
        ),
        'tirex': _checkpoint(
            'TiRex', 'tirex.load_model', 'tirex-ts==1.4.2',
            '94475192e952ad57dc83abc8973731a8028f9e0d',
            'NX-AI/TiRex', '43ebaaff068c1390785c387b3e5178df3f4c92ca', 'model.ckpt',
            'b8c3f5a036c63272ce4b91c00187e26922a394cb6cb49d4e16db070ad0422314',
            'https://arxiv.org/html/2505.23719v2', ['Chronos corpus', 'GIFT-Eval Pretrain subset', 'synthetic GP data'],
            M4_TRAIN_OVERLAP, dict(context_limit=2048, forecast='mean'),
        ),
    }


def exposure(model, group):
    if model == GRAPH:
        return 'no_external_checkpoint'
    recipe = control_recipes().get(model)
    if recipe is None:
        raise ProtocolError(f'Unknown M4 model: {model!r}')
    if recipe['mode'] != PRETRAINED:
        return 'no_external_checkpoint'
    source = recipe['pretraining']
    training = TrainingSources(recipe['checkpoint']['revision'], source['known_datasets'], source['complete'])
    return training.overlap((f'm4_{group.lower()}',))


def catalog():
    return dict(graph=dict(method=GRAPH, mode=LOCAL, recipe='independently frozen search recipe'),
                controls={name: dict(recipe, recipe_sha256=identity(recipe))
                          for name, recipe in control_recipes().items()})


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    print(json.dumps(catalog(), indent=2))


if __name__ == '__main__':
    main()
