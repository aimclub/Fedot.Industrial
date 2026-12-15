import numpy as np
import pytest
import torch

from benchmark.industrial.experiments import tre_local
from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.runtime import ValidationFold
from benchmark.industrial.experiments.tre_local import _distortion, compare_charts
from benchmark.industrial.experiments.tre_product import BlockKey, WeightedBlocks


@pytest.mark.parametrize('regression', (False, True))
def test_local_and_global_experts_share_a_gate_and_do_not_use_score_targets(regression):
    features = np.random.default_rng(42).standard_normal((36, 2, 32))
    features[::2] *= 50
    labels = features.mean(axis=(1, 2)) if regression else np.array(['a', 'b', 'a', 'b', 'b', 'a'] * 6)
    panel = Panel('Modes', np.arange(len(features)), features, labels)
    classes = () if regression else ('a', 'b')
    fold = ValidationFold(panel.take(tuple(range(28))), panel.take(tuple(range(35, 27, -1))), (24, 25, 26, 27))
    result = compare_charts(fold, classes)
    assert result['keys'] == list(range(35, 27, -1))
    assert result['target_interval'] == (1, 29)
    if not regression:
        assert result['feature_widths']['class_charts'] == len(classes) * result['feature_widths']['global']
        assert result['feature_widths']['global_centroid_distances'] == result['feature_widths']['global'] + 2
        assert 'global_centroid_distances' in result['metrics']
    else:
        assert 'global_centroid_distances' not in result['metrics']
    assert len(result['clusters']) == 2
    assert not any(row['fallback'] for row in result['clusters'])
    np.testing.assert_allclose(np.asarray(result['gates']).sum(axis=1), 1)
    assert result['distortion']['pairs'] == 28
    assert result['distortion']['within']['pairs'] == 12
    assert result['distortion']['between']['pairs'] == 16
    assert {'global', 'global_ensemble', 'local_ensemble'}.issubset(result['metrics'])

    swapped = Panel(panel.dataset, fold.score.rows, fold.score.features, fold.score.target[::-1])
    permuted = compare_charts(ValidationFold(fold.fit, swapped, fold.epoch_validation), classes)
    assert permuted['gates'] == result['gates']
    assert permuted['distortion'] == result['distortion']


def test_small_degenerate_mode_uses_the_global_model_explicitly():
    x = np.ones((10, 2, 32))
    panel = Panel('Flat', np.arange(10), x, np.array(['a', 'b'] * 5))
    fold = ValidationFold(panel.take(tuple(range(6))), panel.take((6, 7, 8, 9)), (4, 5))
    result = compare_charts(fold, ('a', 'b'))
    assert result['clusters'] == [dict(objects=6, fallback=True)]
    assert result['metrics']['global'] == result['metrics']['local_ensemble']
    assert result['distortion']['pairs'] == 0
    assert result['distortion']['total_pairs'] == 6
    assert result['distortion']['zero_denominator']
    assert result['distortion']['global_error'] is None
    assert result['distortion']['between']['total_pairs'] == 0
    shared = compare_charts(fold, ('a', 'b'), test_local=False)
    assert set(shared['metrics']) == {'global', 'global_ensemble'}
    assert shared['metrics']['global_ensemble'] == result['metrics']['global_ensemble']
    assert shared['clusters'] == result['clusters']


def _scalar_bank(values):
    matrices = torch.tensor(values, dtype=torch.float64).reshape(-1, 1, 1)
    return WeightedBlocks((matrices,), (1.,), (BlockKey('scalar', 0),))


def test_class_distances_are_appended_in_label_order_from_training_only(monkeypatch):
    log_values = np.array([0., 4., 2., 6., 3., 3.])
    panel = Panel('Scalar', np.arange(6), np.exp(log_values)[:, None, None].repeat(20, axis=2),
                  np.array(['b', 'a', 'b', 'a', 'b', 'a']))
    fold = ValidationFold(panel.take((0, 1, 2, 3)), panel.take((4, 5)), (2, 3))
    monkeypatch.setattr(tre_local, 'aligned_block_panel', lambda x, _: _scalar_bank(x[:, 0, 0]))
    model = tre_local._model
    inputs = []

    def observe(x, y, classification):
        inputs.append(x)
        return model(x, y, classification)

    monkeypatch.setattr(tre_local, '_model', observe)
    result = compare_charts(fold, ('a', 'b'))
    control, = [x for x in inputs if x.shape[1] == 3]
    values = log_values[:4]
    np.testing.assert_allclose(control, np.column_stack((values - 3., abs(values - 5.), abs(values - 1.))))
    assert result['distortion']['total_pairs'] == 1
    assert result['distortion']['zero_denominator']


def test_distortion_is_a_ratio_of_sums_with_one_shared_chart_per_pair():
    bank = _scalar_bank(np.exp([0., 1., 4.]))
    charts = [np.array([[0.], [1.], [6.]]), np.array([[10.], [11.], [15.]])]
    modes = np.array([[0., 9.], [1., 4.], [9., 0.]])
    result = _distortion(bank, np.array([[0.], [2.], [4.]]), charts, modes)
    # Geodesics: 1, 4, 3. Absolute errors: global 1, 0, 1; local 0, 2, 1.
    assert result['global_error'] == pytest.approx(2 / 8)
    assert result['local_error'] == pytest.approx(3 / 8)
    assert result['within']['global_error'] == pytest.approx(1.)
    assert result['within']['local_error'] == pytest.approx(0., abs=1e-14)
    assert result['between']['global_error'] == pytest.approx(1 / 7)
    assert result['between']['local_error'] == pytest.approx(3 / 7)


def test_distortion_is_symmetric_for_large_scale_ratios():
    def measure(values):
        coords = np.log(values)[:, None]
        return _distortion(_scalar_bank(values), coords, [coords], np.zeros((2, 1)))

    forward = measure([1e-8, 1e5])
    assert forward == measure([1e5, 1e-8])
    assert forward['global_error'] == pytest.approx(0., abs=1e-14)
    assert forward['local_error'] == pytest.approx(0., abs=1e-14)
