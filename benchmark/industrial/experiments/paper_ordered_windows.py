"""Execution profile for the three pinned forecast anchors, without changing Torch settings."""

import torch
from torch import nn
from torch.nn import functional as F


class WindowProjection(nn.Module):
    """The original cross-correlation with an explicit row per temporal window."""

    def __init__(self, layer: nn.Conv1d):
        super().__init__()
        if (type(layer) is not nn.Conv1d or layer.groups != 1 or layer.stride != (1,)
                or layer.dilation != (1,) or layer.padding_mode != 'zeros'
                or not isinstance(layer.padding, tuple) or not isinstance(layer.weight, nn.Parameter)):
            raise ValueError('Expected a plain, ungrouped, unit-stride Conv1d with integer zero padding')
        self.padding, = layer.padding
        self.weight = layer.weight
        self.bias = layer.bias

    def forward(self, inputs):
        if self.padding:
            inputs = F.pad(inputs, (self.padding, self.padding))
        # [N,C,T] -> [N,windows,C,K]. The last two dimensions follow the kernel order.
        rows = inputs.unfold(2, self.weight.size(-1), 1).transpose(1, 2).flatten(2)
        return F.linear(rows, self.weight.flatten(1), self.bias).transpose(1, 2).contiguous()


def replace_convolutions(model):
    """Convert only the freshly initialized forecast anchor, preserving its state keys."""
    for name, child in model.named_children():
        if isinstance(child, nn.Conv1d):
            setattr(model, name, WindowProjection(child))
        else:
            replace_convolutions(child)


def ordered_batches(inputs, targets, batch_size):
    """These unshuffled windows stay on the same device throughout the fit."""
    if len(inputs) != len(targets) or not len(targets):
        raise ValueError('Expected aligned, non-empty training tensors')
    return tuple(zip(inputs.contiguous().split(batch_size), targets.contiguous().split(batch_size), strict=True))


class RecordedTraining(nn.Module):
    """Replay only the training forward/backward. Keep refits, losses and AdamW outside capture."""

    def __init__(self, model, sample):
        super().__init__()
        self.shape = sample.shape
        # Capture mutates its static input and warms up BatchNorm. Neither effect
        # may change the next batch or count as a training update.
        buffers = [(value, value.clone()) for value in model.buffers()]
        try:
            self.step = torch.cuda.make_graphed_callables(nn.Sequential(model), (sample.clone(),))
        finally:
            with torch.no_grad():
                for value, saved in buffers:
                    value.copy_(saved)

    def forward(self, inputs):
        if inputs.shape != self.shape:
            return self.step[0](inputs)
        return self.step(inputs)
