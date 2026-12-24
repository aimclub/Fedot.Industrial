"""Fuse FUTURE's aligned local streams without pooling the interval axis."""

import torch
from torch import nn

from fedot_ind.core.multimodal.data_bundle import MultimodalDataBundle
from fedot_ind.core.multimodal.enums import MultimodalModality as Modality
from fedot_ind.neural.fusion import BottleneckLatentBlock, FiLMFusion, RawCenteredResidualFusion
from fedot_ind.neural.fusion.rules import validate_choice, validate_divisible, validate_positive_int

from .intervals import INTERVAL_COUNT
from .local_tokens import _positions


def _layout(bundle: MultimodalDataBundle):
    return tuple((key, tensor.shape[1:]) for key, tensor in bundle.modalities.items())


class IntervalContextFusion(nn.Module):
    """Infer the ordered stream widths from an A3 bundle without retaining its samples."""

    def __init__(self, example: MultimodalDataBundle, family: str = "bottleneck", **options):
        super().__init__()
        validate_choice("fusion family", family, ("film", "residual", "bottleneck"))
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
        if family == "bottleneck":
            heads = options.get("num_heads", 4)
            validate_positive_int("num_heads", heads)
            validate_divisible("width", width, "num_heads", heads)

        self.family = family
        self.projections = nn.ModuleList(nn.Linear(shape[-1], width) for _, shape in self.layout[1:])
        # Preserve the v2 initialization order without changing the shared neural blocks.
        if family == "film":
            self.block = FiLMFusion(len(self.projections), width, **options)
            for branch in (self.block.gamma_mlp, self.block.beta_mlp):
                nn.init.normal_(branch[-2].weight, std=1e-3)
                nn.init.zeros_(branch[-2].bias)
        elif family == "residual":
            self.block = RawCenteredResidualFusion(len(self.projections), width, **options)
            nn.init.constant_(self.block.alpha_mlp[-2].bias, -4.0)
        else:
            self.block = BottleneckLatentBlock(width, **options)
            self.output_norm = nn.LayerNorm(width)
            self.modality_embedding = nn.Parameter(torch.zeros(len(self.projections), width))
            self.register_buffer("positions", _positions(width)[:, :width])
        self.to(device=example.device, dtype=example.dtype)

    def forward(self, bundle: MultimodalDataBundle) -> torch.Tensor:
        """Return one fused token per interval, with the same shape as the raw stream."""
        if _layout(bundle) != self.layout:
            raise ValueError("Expected the same ordered modalities and interval shapes as at construction")
        tokens, *features = bundle.modalities.values()
        contexts = [layer(x) for layer, x in zip(self.projections, features, strict=True)]
        if self.family == "bottleneck":
            # Keys and values are ordered by interval, then by modality.
            bank = torch.stack(contexts, dim=2) + self.positions[:, None, :] + self.modality_embedding
            return self.output_norm(self.block(tokens, bank.flatten(1, 2)))

        # Treat each interval as a separate sample for the pointwise v1 blocks.
        fused = self.block(tokens.flatten(0, 1), *(x.flatten(0, 1) for x in contexts))
        return fused.reshape_as(tokens)
