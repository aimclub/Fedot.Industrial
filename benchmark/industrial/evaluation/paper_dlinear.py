"""DLinear for the PAPER-12A development prefix. No TEST reader or runner."""

from dataclasses import dataclass
import re

import torch
from torch import nn
from torch.nn import functional as F

from ..protocols.paper_ltsf import LOOKBACK, Protocol
from ..protocols.schema import ProtocolError
from .paper_ltsf import Development, Prediction, Score, score_batch


class DLinear(nn.Module):
    """A 25-point decomposition and two shared direct horizon projections."""

    def __init__(self, protocol):
        super().__init__()
        self.channels = len(protocol.release.channels)
        self.kernel = protocol.recipe.moving_average
        self.seasonal = nn.Linear(LOOKBACK, protocol.horizon, dtype=torch.float32, device='cpu')
        self.trend = nn.Linear(LOOKBACK, protocol.horizon, dtype=torch.float32, device='cpu')

    def forward(self, history):
        if history.ndim != 3 or tuple(history.shape[1:]) != (LOOKBACK, self.channels):
            raise ProtocolError('DLinear expects [batch, 96, channels] in the pinned channel order')
        values = history.transpose(1, 2)
        half = self.kernel // 2
        trend = F.avg_pool1d(F.pad(values, (half, half), mode='replicate'), self.kernel, stride=1)
        return (self.seasonal(values - trend) + self.trend(trend)).transpose(1, 2)


def build_dlinear(protocol, *, device='cpu'):
    if not isinstance(protocol, Protocol):
        raise ProtocolError('DLinear requires a frozen Electricity/Weather protocol')
    if not isinstance(device, str) or not re.fullmatch(r'cpu|cuda:(0|[1-9][0-9]*)', device):
        raise ProtocolError('Use CPU or an explicit CUDA device')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(protocol.recipe.seed)
        model = DLinear(protocol)
    return model.to(device)


def _tensor(values, device):
    return torch.tensor(values, dtype=torch.float32, device=device)


def _fit_epoch(data, model, optim, device, generator):
    model.train()
    origins = data.protocol.origins('train')
    size = data.protocol.recipe.batch_size
    permutation = torch.randperm(len(origins), generator=generator).tolist()
    used = len(origins) // size * size
    if not used:
        raise ProtocolError('TRAIN does not provide a complete DLinear batch')
    for start in range(0, used, size):
        batch = data.batch('train', (origins[index] for index in permutation[start:start + size]))
        optim.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(_tensor(batch.history, device)), _tensor(batch.truth, device))
        if not torch.isfinite(loss).item():
            raise ProtocolError('DLinear training loss is not finite')
        loss.backward()
        optim.step()


def _validate(data, model, device):
    model.eval()
    total, squared, absolute = 0, 0., 0.
    with torch.no_grad():
        for batch in data.validation_batches(data.protocol.recipe.batch_size):
            values = model(_tensor(batch.history, device)).cpu().numpy()
            measured = score_batch(batch, Prediction(batch.key, values))
            total += measured.values
            squared += measured.mse * measured.values
            absolute += measured.mae * measured.values
    if not total:
        raise ProtocolError('No complete DLinear validation windows')
    return Score(squared / total, absolute / total, total)


@dataclass(frozen=True)
class DLinearFit:
    model: DLinear
    best_epoch: int
    validation: tuple[Score, ...]


def fit_dlinear(data, *, device='cpu'):
    """Fit the frozen baseline; choose the earliest best checkpoint on validation only."""
    if not isinstance(data, Development):
        raise ProtocolError('DLinear fits only the authorized development protocol')
    model = build_dlinear(data.protocol, device=device)
    recipe = data.protocol.recipe
    generator = torch.Generator(device='cpu').manual_seed(recipe.seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=recipe.initial_lr)
    history, best, best_epoch, state = [], float('inf'), 0, None
    for epoch in range(1, recipe.epochs + 1):
        for group in optimizer.param_groups:
            group['lr'] = recipe.lr(epoch)
        _fit_epoch(data, model, optimizer, device, generator)
        score = _validate(data, model, device)
        history.append(score)
        if score.mse < best:
            best, best_epoch = score.mse, epoch
            state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        if epoch - best_epoch >= recipe.patience:
            break
    model.load_state_dict(state)
    return DLinearFit(model.eval(), best_epoch, tuple(history))
