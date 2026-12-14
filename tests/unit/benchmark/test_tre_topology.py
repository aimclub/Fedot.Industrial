import numpy as np
import pytest

from benchmark.industrial.experiments import tre_topology
from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.runtime import ValidationFold
from benchmark.industrial.experiments.tre_topology import FeatureTable, compare_topology


def test_identical_covariance_does_not_identify_persistence():
    pytest.importorskip('gtda')
    from gtda.homology import VietorisRipsPersistence

    angle = np.arange(16) * 2 * np.pi / 16
    ring = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    grid = np.stack(np.meshgrid(np.arange(4), np.arange(4)), axis=-1).reshape(16, 2)

    def whiten(points):
        x = points - points.mean(axis=0)
        eig, axes = np.linalg.eigh(np.cov(x.T))
        return x @ (axes * eig**-.5) @ axes.T

    clouds = np.stack((whiten(ring), whiten(grid)))
    np.testing.assert_allclose(np.cov(clouds[0].T), np.cov(clouds[1].T), atol=1e-14)
    diagrams = VietorisRipsPersistence(homology_dimensions=(1,), n_jobs=1).fit_transform(clouds)
    lengths = (diagrams[:, :, 1] - diagrams[:, :, 0]).max(axis=1)
    assert lengths[0] > lengths[1] > 0


def test_feature_join_rejects_reordered_rows():
    a = FeatureTable((2, 1), np.array([[3.], [4.]]))
    b = FeatureTable((1, 2), np.array([[9.], [8.]]))
    with pytest.raises(ValueError, match='keys or order'):
        a.join(b)


@pytest.mark.parametrize('width', (4, 6, 20))
def test_statistics_allocate_columns_before_computing_channel_quantiles(width):
    features = np.broadcast_to(np.arange(6)[None, :, None], (2, 6, 32))
    panel = Panel('Channels', np.array([3, 1]), features, np.array(['a', 'b']))
    table = tre_topology._statistics(panel, width)
    assert table.rows == (3, 1)
    assert table.values.shape == (2, width)
    counts = np.bincount(table.values[0].astype(int), minlength=6)
    assert counts.max() - counts.min() <= 1
    assert np.count_nonzero(counts) == min(width, 6)


def test_replacing_a_held_out_neighbor_does_not_change_features_or_prediction(monkeypatch):
    pytest.importorskip('gtda')
    features = np.random.default_rng(42).standard_normal((10, 2, 32))
    model = tre_topology.score_table
    seen = []

    def observe(x, z, fold, classes):
        seen.append(z[0].copy())
        return model(x, z, fold, classes)

    monkeypatch.setattr(tre_topology, 'score_table', observe)

    def evaluate(signals):
        panel = Panel('Neighbors', np.arange(10), signals, np.array(['a', 'b'] * 5))
        fold = ValidationFold(panel.take(tuple(range(8))), panel.take((8, 9)), (6, 7))
        return compare_topology(fold, ('a', 'b'))['results']

    first = evaluate(features)
    for neighbor in (features[9] * 100., np.zeros_like(features[9])):
        changed = features.copy()
        changed[9] = neighbor
        second = evaluate(changed)
        for before, after in zip(seen[:4], seen[-4:], strict=True):
            np.testing.assert_array_equal(before, after)
        for arm in first:
            np.testing.assert_array_equal(first[arm]['predictions'][0], second[arm]['predictions'][0])
    assert len(seen) == 12


def test_four_control_arms_match_dimensions_and_keys():
    pytest.importorskip('gtda')
    features = np.random.default_rng(42).standard_normal((12, 2, 32))
    panel = Panel('Synthetic', np.arange(len(features)), features, np.array(['a', 'b'] * 6))
    fold = ValidationFold(panel.take(tuple(range(8))), panel.take((10, 8, 11, 9)), (6, 7))
    report = compare_topology(fold, ('a', 'b'))
    assert (report['target_start'], report['target_stop']) == (1, 29)
    rows = report['results']
    assert set(rows) == {'spd', 'tda', 'spd_tda', 'spd_statistics'}
    assert rows['spd_tda']['columns'] == rows['spd_statistics']['columns']
    assert rows['spd_tda']['columns'] == rows['spd']['columns'] + rows['tda']['columns']
    assert all(row['keys'] == (10, 8, 11, 9) for row in rows.values())
    altered = features.copy()
    altered[..., 29:] += 1000.
    panels = Panel(panel.dataset, panel.rows, altered, panel.target)
    changed = ValidationFold(panels.take(tuple(range(8))), panels.take((10, 8, 11, 9)), (6, 7))
    changed_rows = compare_topology(changed, ('a', 'b'))['results']
    for arm, row in rows.items():
        np.testing.assert_array_equal(changed_rows[arm]['predictions'], row['predictions'])
