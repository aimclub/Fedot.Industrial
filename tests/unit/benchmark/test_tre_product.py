from math import log

import numpy as np
import pytest
import torch
from scipy.linalg import block_diag, eigvalsh, expm, logm

from benchmark.industrial.experiments.tre_product import (
    PRODUCT_METRICS, BlockKey, WeightedBlocks, aligned_block_panel, block_panel, nearest_blocks,
)
from benchmark.industrial.experiments.tre_temporal import compare_cases


def _panels():
    a = torch.tensor([[[2., .7], [.7, 1.]], [[4., 1.], [1., 3.]], [[1., .2], [.2, 1.3]]], dtype=torch.float64)
    b = torch.tensor([[[1.5, 0.], [0., 1.]], [[2.3, .7], [.7, 2.]]], dtype=torch.float64)
    keys = (BlockKey('covariance', 0), BlockKey('spectral', 0))
    return WeightedBlocks((a, a[:, :1, :1]), (.75, .25), keys), WeightedBlocks((b, b[:, :1, :1]), (.75, .25), keys)


def test_log_euclidean_coordinates_preserve_the_weighted_product_and_neighbors():
    train, score = _panels()
    a, d = nearest_blocks(train, score, metric='log_product', chunk=1)
    b, e = nearest_blocks(train, score, metric='log_tangent', chunk=2)
    assert torch.equal(a, b)
    torch.testing.assert_close(d, e, rtol=1e-12, atol=1e-12)


def test_affine_invariant_distance_matches_generalized_eigenvalue_reference():
    train, score = _panels()
    own_index, own_value = nearest_blocks(train, score, metric='airm_product', chunk=2)
    squares = []
    for i in range(len(score.matrices[0])):
        row = []
        for j in range(len(train.matrices[0])):
            row.append(sum(weight * np.square(np.log(eigvalsh(y[i].numpy(), x[j].numpy()))).sum()
                           for weight, x, y in zip(train.weights, train.matrices, score.matrices)))
        squares.append(row)
    np.testing.assert_array_equal(own_index.numpy(), np.argmin(squares, axis=1))
    np.testing.assert_allclose(own_value.numpy(), np.sqrt(np.min(squares, axis=1)), atol=1e-12)


def test_airm_tangent_uses_the_train_log_mean_on_noncommuting_blocks():
    train, score = _panels()
    expected = np.zeros((2, 3))
    for weight, x, y in zip(train.weights, train.matrices, score.matrices, strict=True):
        inv = expm(-.5 * np.mean([logm(row.numpy()) for row in x], axis=0))
        left = np.stack([logm(inv @ row.numpy() @ inv) for row in x])
        right = np.stack([logm(inv @ row.numpy() @ inv) for row in y])
        expected += weight * np.square(left[None, :] - right[:, None]).sum(axis=(-2, -1))
    index, distance = nearest_blocks(train, score, metric='airm_tangent', chunk=1)
    np.testing.assert_array_equal(index, expected.argmin(axis=1))
    np.testing.assert_allclose(distance, np.sqrt(expected.min(axis=1)), rtol=1e-12)


def _scalar(*values, weight=1.):
    mat = torch.tensor(values, dtype=torch.float64).reshape(-1, 1, 1)
    return WeightedBlocks((mat,), (weight,), (BlockKey('covariance', 0),))


@pytest.mark.parametrize('metric', PRODUCT_METRICS)
def test_scalar_neighbors_keep_small_positive_spectra_and_first_ties(metric):
    for chunk in (1, 2, 4):
        for values in ((1e-11, 1e-12), (1e-8, 1e-9, 1e30)):
            index, distance = nearest_blocks(_scalar(*values), _scalar(values[1], values[1] / 2),
                                             metric=metric, chunk=chunk)
            assert index.tolist() == [1, 1]
            np.testing.assert_allclose(distance, [0., log(2.)], atol=1e-13)
        for order in ((.5, 2., 3.), (2., .5, 3.)):
            index, distance = nearest_blocks(_scalar(*order), _scalar(1.), metric=metric, chunk=chunk)
            assert index.item() == 0
            assert distance.item() == pytest.approx(log(2.))


@pytest.mark.parametrize('metric', PRODUCT_METRICS)
def test_distance_need_not_have_a_representable_square(metric):
    index, distance = nearest_blocks(_scalar(1., 2., weight=1e308), _scalar(32., weight=1e308), metric=metric)
    assert index.item() == 1
    assert distance.item() == pytest.approx(1e154 * log(16.), rel=1e-12)


@pytest.mark.parametrize('metric', PRODUCT_METRICS)
def test_diagonal_blocks_do_not_collapse_small_absolute_or_relative_spectra(metric):
    def diagonal(*values):
        block = torch.diag_embed(torch.tensor([[v, 1.] for v in values], dtype=torch.float64))
        return WeightedBlocks((block,), (1.,), (BlockKey('diagonal', 0),))

    index, distance = nearest_blocks(diagonal(1e-11, 1e-12, 1e30), diagonal(1e-12, 5e-13), metric=metric)
    assert index.tolist() == [1, 1]
    np.testing.assert_allclose(distance, [0., log(2.)], atol=1e-13)


def test_airm_has_no_asymmetric_floor_for_small_relative_eigenvalues():
    small, large = _scalar(1e-8), _scalar(1e3)
    expected = abs(log(1e-8 / 1e3))
    for left, right in ((small, large), (large, small)):
        _, distance = nearest_blocks(left, right, metric='airm_product')
        assert distance.item() == pytest.approx(expected, rel=1e-12)
    for chunk in (1, 2):
        index, distance = nearest_blocks(_scalar(1e4, 1e3), small, metric='airm_product', chunk=chunk)
        assert index.tolist() == [1]
        assert distance.item() == pytest.approx(expected, rel=1e-12)


def test_duplicate_references_keep_original_order_across_chunks():
    _, score = _panels()
    duplicate = WeightedBlocks(tuple(torch.repeat_interleave(block, repeats=2, dim=0) for block in score.matrices),
                               score.weights, score.keys)
    for metric in ('log_product', 'log_tangent', 'airm_product', 'airm_tangent'):
        index, _ = nearest_blocks(duplicate, score, metric=metric, chunk=1)
        assert index.tolist() == [0, 2]


def test_close_but_distinct_neighbors_keep_the_true_winner_across_chunks():
    keys = (BlockKey('covariance', 0),)
    train = WeightedBlocks((torch.tensor([.40001, .4, -.40001], dtype=torch.float64).exp().reshape(3, 1, 1),),
                           (1.,), keys)
    score = WeightedBlocks((torch.ones((1, 1, 1), dtype=torch.float64),), (1.,), keys)
    for metric in ('log_product', 'log_tangent', 'airm_product', 'airm_tangent'):
        for chunk in (1, 2, 4):
            indices, distances = nearest_blocks(train, score, metric=metric, chunk=chunk)
            assert indices.tolist() == [1]
            assert distances.item() == pytest.approx(.4, abs=1e-12)


def test_hybrid_block_weights_keep_equal_view_budgets():
    batch = aligned_block_panel(np.random.default_rng(42).standard_normal((4, 2, 32)), compare_cases()[-1])
    assert len(batch.matrices) == 10
    assert batch.weights[0] == 1
    np.testing.assert_allclose(sum(batch.weights[1:]), 1)


def test_same_size_and_weights_do_not_hide_swapped_blocks():
    train, _ = _panels()
    a = train.matrices[0]
    reference = WeightedBlocks((a, a * 2), (1., 1.), train.keys)
    swapped = WeightedBlocks(tuple(reversed(reference.matrices)), reference.weights, tuple(reversed(reference.keys)))
    with pytest.raises(ValueError, match='ordered SPD block identities'):
        nearest_blocks(reference, swapped, metric='log_product')


def test_same_names_and_sizes_do_not_hide_incompatible_view_parameters():
    x = np.random.default_rng(42).standard_normal((4, 2, 32))
    view = dict(name='covariance', builder='covariance')
    train = block_panel(x, (dict(view, params={'estimator': 'cov'}),))
    score = block_panel(x, (dict(view, params={'estimator': 'scm'}),))
    assert train.matrices[0].shape == score.matrices[0].shape
    with pytest.raises(ValueError, match='ordered SPD block identities'):
        nearest_blocks(train, score, metric='log_product')


@pytest.mark.parametrize('bad', [
    [[1., 1.], [1., 1.]],
    [[1., 0.], [0., -1.]],
    [[2., 1.], [0., 2.]],
])
def test_non_spd_blocks_are_not_silently_regularized_at_the_distance_boundary(bad):
    with pytest.raises(ValueError, match='symmetric and positive definite'):
        WeightedBlocks((torch.tensor([bad], dtype=torch.float64),), (1.,), (BlockKey('A', 0),))


@pytest.mark.parametrize('metric', ['log_product', 'airm_product'])
def test_equal_block_weights_match_dense_diagonal_reference(metric):
    train, score = _panels()

    def equal(panel):
        return WeightedBlocks(panel.matrices, (1.,) * len(panel.keys), panel.keys)

    def dense(panel):
        values = np.stack([block_diag(*parts) for parts in zip(*panel.matrices)])
        return WeightedBlocks((torch.from_numpy(values),), (1.,), (BlockKey('dense', 0),))

    index, distance = nearest_blocks(equal(train), equal(score), metric=metric, chunk=1)
    dense_index, dense_distance = nearest_blocks(dense(train), dense(score), metric=metric, chunk=2)
    torch.testing.assert_close(index, dense_index)
    torch.testing.assert_close(distance, dense_distance, rtol=1e-8, atol=1e-10)


def test_aligning_the_hybrid_does_not_crop_the_lag_history_as_a_side_effect():
    values = np.random.default_rng(42).standard_normal((4, 2, 32))
    case = compare_cases()[-1]
    both = aligned_block_panel(values, case)
    lag = block_panel(values[..., :29], (case.views[0],))
    spectral = block_panel(values[..., 1:29], (case.views[1],))
    for actual, expected in zip(both.matrices, lag.matrices + spectral.matrices, strict=True):
        torch.testing.assert_close(actual, expected)


def test_bank_keys_cannot_match_different_time_intervals_of_the_same_block_shape():
    values = np.random.default_rng(42).standard_normal((4, 2, 33))
    case = compare_cases()[-1]
    shorter = aligned_block_panel(values[..., :32], case)
    longer = aligned_block_panel(values, case)
    assert tuple(x.shape for x in shorter.matrices) == tuple(x.shape for x in longer.matrices)
    with pytest.raises(ValueError, match='ordered SPD block identities'):
        nearest_blocks(shorter, longer, metric='log_product')


@pytest.mark.parametrize('dtype', [np.complex128, np.bool_])
def test_experimental_product_rejects_nonreal_signals(dtype):
    with pytest.raises(ValueError, match='finite real'):
        aligned_block_panel(np.ones((4, 2, 32), dtype=dtype), compare_cases()[-1])
