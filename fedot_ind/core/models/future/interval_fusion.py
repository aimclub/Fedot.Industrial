"""Fuse FUTURE's aligned local streams without pooling the interval axis."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

from fedot_ind.core.multimodal.data_bundle import MultimodalDataBundle
from fedot_ind.core.multimodal.enums import MultimodalModality as Modality
from fedot_ind.neural.fusion import BottleneckLatentBlock, FiLMFusion, RawCenteredResidualFusion
from fedot_ind.neural.fusion.rules import validate_divisible, validate_positive_int

from .enums import IntervalFusionMethod
from .intervals import INTERVAL_COUNT
from .local_tokens import _positions


def _layout(bundle: MultimodalDataBundle):
    return tuple((key, tensor.shape[1:]) for key, tensor in bundle.modalities.items())


class IntervalContextFusion(nn.Module):
    """Infer the ordered stream widths from an A3 bundle without retaining its samples."""

    def __init__(
        self,
        example: MultimodalDataBundle,
        family: IntervalFusionMethod | str = IntervalFusionMethod.bottleneck,
        **options,
    ):
        super().__init__()
        try:
            self.family = IntervalFusionMethod(family)
        except ValueError as exc:
            raise ValueError(f"Unknown fusion family: {family!r}") from exc
        names = example.available_modalities
        expected = [Modality.raw, Modality.stats] + [m for m in (Modality.mtf, Modality.gaf) if m in names]
        if names != expected:
            raise ValueError("Expected ordered modalities: raw, stats, optional mtf, optional gaf")
        self.layout = _layout(example)
        if any(len(shape) != 2 or shape[0] != INTERVAL_COUNT or not shape[1] for _, shape in self.layout):
            raise ValueError(f"Expected [batch, {INTERVAL_COUNT}, width] with positive widths")
        if not example.dtype.is_floating_point:
            raise TypeError("Expected floating-point streams")

        width = example.modalities[Modality.raw].shape[-1]
        self._strategy = _FUSIONS[self.family]
        if self._strategy.validate is not None:
            self._strategy.validate(width, options)
        self.projections = nn.ModuleList(nn.Linear(shape[-1], width) for _, shape in self.layout[1:])
        self._strategy.initialize(self, width, **options)
        self.to(device=example.device, dtype=example.dtype)

    def forward(self, bundle: MultimodalDataBundle) -> torch.Tensor:
        """Return one fused token per interval, with the same shape as the raw stream."""
        if _layout(bundle) != self.layout:
            raise ValueError("Expected the same ordered modalities and interval shapes as at construction")
        tokens, *features = bundle.modalities.values()
        contexts = [layer(x) for layer, x in zip(self.projections, features, strict=True)]
        return self._strategy.fuse(self, tokens, contexts)


def _init_film(model: IntervalContextFusion, width: int, **options):
    model.block = FiLMFusion(len(model.projections), width, **options)
    for branch in (model.block.gamma_mlp, model.block.beta_mlp):
        nn.init.normal_(branch[-2].weight, std=1e-3)
        nn.init.zeros_(branch[-2].bias)


def _init_residual(model: IntervalContextFusion, width: int, **options):
    model.block = RawCenteredResidualFusion(len(model.projections), width, **options)
    nn.init.constant_(model.block.alpha_mlp[-2].bias, -4.0)


def _pointwise(model, tokens, contexts):
    # Treat each interval as a separate sample for the pointwise v1 blocks.
    fused = model.block(tokens.flatten(0, 1), *(x.flatten(0, 1) for x in contexts))
    return fused.reshape_as(tokens)


def _validate_bottleneck(width, options):
    heads = options.get("num_heads", 4)
    validate_positive_int("num_heads", heads)
    validate_divisible("width", width, "num_heads", heads)


def _init_bottleneck(model: IntervalContextFusion, width: int, **options):
    model.block = BottleneckLatentBlock(width, **options)
    model.output_norm = nn.LayerNorm(width)
    model.modality_embedding = nn.Parameter(torch.zeros(len(model.projections), width))
    model.register_buffer("positions", _positions(width)[:, :width])


def _bottleneck(model, tokens, contexts):
    # Keys and values are ordered by interval, then by modality.
    bank = torch.stack(contexts, dim=2) + model.positions[:, None, :] + model.modality_embedding
    return model.output_norm(model.block(tokens, bank.flatten(1, 2)))


@dataclass(frozen=True)
class _FusionStrategy:
    """Register weights directly on the model to preserve v2 checkpoint keys."""

    initialize: Callable[..., None]
    fuse: Callable[[IntervalContextFusion, torch.Tensor, list[torch.Tensor]], torch.Tensor]
    validate: Callable[[int, dict], None] | None = None


_FUSIONS = {
    IntervalFusionMethod.film: _FusionStrategy(_init_film, _pointwise),
    IntervalFusionMethod.residual: _FusionStrategy(_init_residual, _pointwise),
    IntervalFusionMethod.bottleneck: _FusionStrategy(_init_bottleneck, _bottleneck, _validate_bottleneck),
}
