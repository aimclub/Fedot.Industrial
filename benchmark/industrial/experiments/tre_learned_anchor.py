"""Compare fixed, exponential-coordinate and Riemannian SPD anchor updates."""

import argparse
import warnings
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from fedot_ind.core.operation.transformation.representation.manifold.torch_tangent_space import (
    matrix_sqrt, mean_riemann, symmetrize, upper,
)

from .supervised_pilot.data import read_development
from .supervised_pilot.execution import _folds, write_record
from .supervised_pilot.training import LabelCodec
from .tre_local import _metrics
from .tre_product import _FLOOR, aligned_block_panel
from .tre_temporal import compare_cases, target_interval


class _SymmetricFunction(torch.autograd.Function):
    """First-order Frechet derivative, including repeated eigenvalues."""

    @staticmethod
    def forward(ctx, value, operation):
        if not bool(torch.isfinite(value).all()):
            raise ValueError('The SPD matrix must be finite')
        eigenvalues, axes = torch.linalg.eigh(symmetrize(value))
        if not bool((eigenvalues > 0).all()):
            raise ValueError('A positive definite matrix is required')
        ctx.operation = operation
        ctx.save_for_backward(eigenvalues, axes)
        spectrum = eigenvalues.log() if operation == 'log' else eigenvalues.rsqrt()
        return (axes * spectrum.unsqueeze(-2)) @ axes.transpose(-2, -1)

    @staticmethod
    def backward(ctx, grad):
        eigenvalues, axes = ctx.saved_tensors
        a, b = eigenvalues.unsqueeze(-1), eigenvalues.unsqueeze(-2)
        if ctx.operation == 'log':
            delta = a - b
            close = delta.abs() <= (a + b) * 1e-8
            divisor = torch.where(close, torch.ones_like(delta), delta)
            divided = torch.where(close, 2 / (a + b), (a.log() - b.log()) / divisor)
        else:
            p, q = a.sqrt(), b.sqrt()
            divided = -1 / (p * q * (p + q))
        transposed = axes.transpose(-2, -1)
        return axes @ (divided * (transposed @ symmetrize(grad) @ axes)) @ transposed, None


def spd_log(matrix):
    return _SymmetricFunction.apply(matrix, 'log')


def _coordinates(block, reference):
    inverse = _SymmetricFunction.apply(reference, 'invsqrt')
    return upper(spd_log(symmetrize(inverse @ block @ inverse)))


def _initial_anchor(block):
    tolerance = 1e-9
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='Riemannian mean did not converge', category=RuntimeWarning)
        try:
            initial = mean_riemann(block, eigenvalue_floor=_FLOOR, tol=tolerance)
        except RuntimeWarning as error:
            raise ValueError('The common Frechet mean did not converge') from error
    # A small solver step alone does not establish the Karcher equation.
    residual = float(torch.linalg.vector_norm(_coordinates(block, initial).mean(dim=0)))
    if not np.isfinite(residual) or residual > tolerance:
        raise ValueError(f'The common Frechet mean has residual {residual} above tolerance {tolerance}')
    return initial, residual


def riemannian_step(anchor, gradient, rate):
    root = matrix_sqrt(anchor)
    step = torch.linalg.matrix_exp(symmetrize(root @ (-rate * gradient) @ root))
    result = symmetrize(root @ step @ root)
    if not bool(torch.isfinite(result).all()) or torch.linalg.cholesky_ex(result).info.item() != 0:
        raise ValueError('Rejected nonfinite or indefinite anchor step')
    return result


@dataclass(frozen=True)
class AnchorFit:
    anchor: torch.Tensor
    weights: torch.Tensor
    bias: torch.Tensor
    losses: tuple[float, ...]
    rejected: str | None


def _admitted(anchor, weights, bias):
    return (all(bool(torch.isfinite(value).all()) for value in (anchor, weights, bias))
            and torch.linalg.cholesky_ex(anchor).info.item() == 0)


def _objective(features, weights, bias, target, classes):
    prediction = features @ weights + bias
    if not bool(torch.isfinite(prediction).all()):
        raise ValueError('Rejected nonfinite prediction')
    loss = F.cross_entropy(prediction, target) if classes else F.mse_loss(prediction, target)
    loss = loss + 1e-3 * weights.square().sum()
    if not torch.isfinite(loss):
        raise ValueError('Rejected nonfinite loss')
    return loss


def fit_anchor(block, target, classes, initial, *, route, steps=60, head_rate=.03, anchor_rate=.001):
    if route not in ('fixed', 'exponential', 'riemannian') or type(steps) is not int or steps < 1:
        raise ValueError('Unknown anchor route or invalid step budget')
    if not all(np.isfinite(rate) and rate > 0 for rate in (head_rate, anchor_rate)):
        raise ValueError('Anchor and model rates must be positive and finite')
    x = _coordinates(block, initial)
    center, scale = x.mean(dim=0), x.std(dim=0, unbiased=False).clamp_min(.05)
    dim = len(center)
    outputs = classes or 1
    weights, bias = block.new_zeros((dim, outputs)), block.new_zeros(outputs)
    anchor = initial.detach().clone()
    latent = spd_log(anchor) if route == 'exponential' else None
    losses = []
    rejected = None
    target = target if classes else target.reshape(-1, 1)

    for _ in range(steps):
        parameter = None
        try:
            if route == 'exponential':
                parameter = latent.detach().requires_grad_(True)
                reference = symmetrize(torch.linalg.matrix_exp(symmetrize(parameter)))
            elif route == 'riemannian':
                parameter = anchor.detach().requires_grad_(True)
                reference = parameter
            else:
                reference = anchor
            w, b = weights.detach().requires_grad_(True), bias.detach().requires_grad_(True)
            features = (_coordinates(block, reference) - center) / scale
            loss = _objective(features, w, b, target, classes)
            variables = (w, b) if parameter is None else (w, b, parameter)
            grad = torch.autograd.grad(loss, variables)
            if not all(bool(torch.isfinite(item).all()) for item in grad):
                raise ValueError('Rejected nonfinite gradient')
            with torch.no_grad():
                new_w, new_b, new_anchor, new_latent = w - head_rate * grad[0], b - head_rate * grad[1], anchor, latent
                if route == 'exponential':
                    new_latent = symmetrize(parameter - anchor_rate * grad[2])
                    if not bool(torch.isfinite(new_latent).all()):
                        raise ValueError('Rejected nonfinite exponential parameter')
                    new_anchor = symmetrize(torch.linalg.matrix_exp(new_latent))
                elif route == 'riemannian':
                    new_anchor = riemannian_step(reference, grad[2], anchor_rate)
                if not _admitted(new_anchor, new_w, new_b):
                    raise ValueError('Rejected nonfinite or indefinite candidate state')
                new_coordinates = (_coordinates(block, new_anchor) - center) / scale
                if not bool(torch.isfinite(new_coordinates).all()):
                    raise ValueError('Rejected nonfinite anchor coordinates')
                _objective(new_coordinates, new_w, new_b, target, classes)
                anchor, weights, bias, latent = new_anchor, new_w, new_b, new_latent
            losses.append(float(loss.detach()))
        except (ValueError, RuntimeError) as error:
            rejected = f'{type(error).__name__}: {error}'
            break
    return AnchorFit(anchor, weights, bias, tuple(losses), rejected), center, scale


def compare_anchors(fold, classes):
    if fold.fit.features.shape[1:] != fold.score.features.shape[1:]:
        raise ValueError('Anchor comparisons require matching channel and time axes')
    case = next(case for case in compare_cases() if case.name == 'delay_covariance')
    fit, = aligned_block_panel(fold.fit.features, case).matrices
    score, = aligned_block_panel(fold.score.features, case).matrices
    initial, residual = _initial_anchor(fit)
    if classes:
        target = torch.tensor(LabelCodec(classes).encode(fold.fit.target), dtype=torch.long)
        location, spread = 0., 1.
    else:
        target = torch.as_tensor(fold.fit.target, dtype=fit.dtype)
        location, spread = float(target.mean()), max(float(target.std(unbiased=False)), 1e-12)
        target = (target - location) / spread
    results = {}
    for route in ('fixed', 'exponential', 'riemannian'):
        started = perf_counter()
        state, center, scale = fit_anchor(fit, target, len(classes), initial, route=route)
        receipt = dict(seconds=perf_counter() - started, training_losses=state.losses, rejected=state.rejected)
        if state.rejected is None:
            logits = ((_coordinates(score, state.anchor) - center) / scale) @ state.weights + state.bias
            if not bool(torch.isfinite(logits).all()):
                raise ValueError('Rejected nonfinite held-out logits')
            prediction = logits.softmax(dim=1).numpy() if classes else logits.reshape(-1).numpy() * spread + location
            if not np.isfinite(prediction).all():
                raise ValueError('Rejected nonfinite held-out prediction')
            anchor_shift = torch.linalg.norm(state.anchor - initial) / torch.linalg.norm(initial)
            receipt.update(metrics=_metrics(fold, classes, prediction), anchor=state.anchor.tolist(),
                           relative_anchor_shift=float(anchor_shift), predictions=prediction.tolist())
        results[route] = receipt
    return dict(results=results, keys=fold.score.rows.tolist(), initial=initial.tolist(), initial_residual=residual,
                target_interval=target_interval(fold.fit.features.shape[-1], case))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', required=True, type=Path)
    parser.add_argument('--receipt-sha256', required=True)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    panel, receipt = read_development(args.development, args.receipt_sha256)
    folds = _folds(panel, receipt)
    if not 0 <= args.fold < len(folds):
        parser.error('Choose an existing TRAIN fold by its zero-based index')
    result = compare_anchors(folds[args.fold], tuple(receipt['classes']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_record(args.output, dict(protocol='tre_learned_anchor@3', dataset=panel.dataset, official_test_used=False,
                                   fold=args.fold,
                                   development_sha256=args.receipt_sha256, **result))
    return 0 if all(value['rejected'] is None for value in result['results'].values()) else 2


if __name__ == '__main__':
    raise SystemExit(main())
