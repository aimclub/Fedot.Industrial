import os

import numpy as np
import pytest

from fedot_ind.core.architecture.postprocessing.results_picker import ResultsPicker
from fedot_ind.core.ensemble.rank_ensembler import DataLoader, RankEnsemble
from fedot_ind.tools.serialisation.path_lib import PROJECT_PATH


@pytest.fixture()
def get_proba_metric_dict():
    results_path = os.path.join(
        PROJECT_PATH, 'tests/data/classification_results')
    picker = ResultsPicker(path=results_path)
    proba_dict, metric_dict = picker.run()
    return proba_dict, metric_dict


def test_rank_ensemble_improves_on_best_model(monkeypatch):
    def load_data(loader):
        assert loader.dataset_name == 'tiny'
        return (None, None), (None, np.array([0, 0, 1, 2]))

    monkeypatch.setattr(DataLoader, 'load_data', load_data)
    proba_dict = {'tiny': {
        'first': np.array([[0.4, 0.5, 0.1], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.01, 0.01, 0.98]]),
        'second': np.array([[0.9, 0.05, 0.05], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.52, 0.01, 0.47]]),
    }}
    metric_dict = {'tiny': {'second': {'f1': 0.6}, 'first': {'f1': 0.778}}}
    result = RankEnsemble(dataset_name='tiny', proba_dict=proba_dict, metric_dict=metric_dict).ensemble()

    assert result['Base_metric'] == 0.778
    assert result['Base_model'] == 'first'
    assert result['Ensemble_models'] == ['first', 'second']
    assert result['Ensemble_method'] == 'MeanEnsemble'
    assert result['Best_ensemble_metric'] == pytest.approx(1.0)


def test__create_models_rank_dict(get_proba_metric_dict):
    proba_dict, metric_dict = get_proba_metric_dict
    ensembler = RankEnsemble(dataset_name='UMD',
                             proba_dict=proba_dict,
                             metric_dict=metric_dict)
    model_rank = ensembler._create_models_rank_dict(
        prediction_proba_dict=proba_dict, metric_dict=metric_dict)
    assert isinstance(model_rank, dict)


def test__sort_models(get_proba_metric_dict):
    proba_dict, metric_dict = get_proba_metric_dict
    ensembler = RankEnsemble(dataset_name='UMD',
                             proba_dict=proba_dict,
                             metric_dict=metric_dict)
    model_rank = ensembler._create_models_rank_dict(
        prediction_proba_dict=proba_dict, metric_dict=metric_dict)
    sorted_dict = ensembler._sort_models(model_rank=model_rank)
    assert isinstance(sorted_dict, dict)
