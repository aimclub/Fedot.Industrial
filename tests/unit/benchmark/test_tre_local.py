import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.runtime import ValidationFold
from benchmark.industrial.experiments.tre_local import compare_charts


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
    assert len(result['clusters']) == 2
    assert not any(row['fallback'] for row in result['clusters'])
    np.testing.assert_allclose(np.asarray(result['gates']).sum(axis=1), 1)
    assert result['distortion']['pairs'] == 28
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
    shared = compare_charts(fold, ('a', 'b'), test_local=False)
    assert set(shared['metrics']) == {'global', 'global_ensemble'}
    assert shared['metrics']['global_ensemble'] == result['metrics']['global_ensemble']
    assert shared['clusters'] == result['clusters']
