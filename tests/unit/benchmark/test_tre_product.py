import numpy as np
import torch
from scipy.linalg import eigvalsh

from benchmark.industrial.experiments.tre_product import WeightedBlocks, block_panel, nearest_blocks
from benchmark.industrial.experiments.tre_temporal import compare_cases


def _panels():
    a = torch.tensor([[[2., .7], [.7, 1.]], [[4., 1.], [1., 3.]], [[1., .2], [.2, 1.3]]], dtype=torch.float64)
    b = torch.tensor([[[1.5, 0.], [0., 1.]], [[2.3, .7], [.7, 2.]]], dtype=torch.float64)
    return WeightedBlocks((a, a[:, :1, :1]), (.75, .25)), WeightedBlocks((b, b[:, :1, :1]), (.75, .25))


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


def test_duplicate_references_keep_original_order_across_chunks():
    _, score = _panels()
    duplicate = WeightedBlocks(tuple(torch.repeat_interleave(block, repeats=2, dim=0) for block in score.matrices),
                               score.weights)
    for metric in ('log_product', 'log_tangent', 'airm_product', 'airm_tangent'):
        index, _ = nearest_blocks(duplicate, score, metric=metric, chunk=1)
        assert index.tolist() == [0, 2]


def test_hybrid_block_weights_keep_equal_view_budgets():
    views = compare_cases()[-1][1]
    batch = block_panel(np.random.default_rng(42).standard_normal((4, 2, 32)), views)
    assert len(batch.matrices) == 10
    assert batch.weights[0] == 1
    np.testing.assert_allclose(sum(batch.weights[1:]), 1)
