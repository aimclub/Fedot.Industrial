"""Chronological epoch selection and a fresh, full-prefix forecast refit."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from benchmark.industrial.protocols.paper_forecast_recipes import ARCHITECTURES, EPOCH_POLICY
from fedot_ind.neural.training import TrainingPlan, TrainingSession


def _network(family, context, horizon):
    _, width, depth = ARCHITECTURES[family]
    if family == 'deepar':
        from fedot_ind.core.models.nn.network_impl.forecasting_model.deepar import DeepARModule

        class PointDeepAR(DeepARModule):
            def forward(self, history):
                params, state = self._decode_whole_seq(history.unsqueeze(-1), None)
                if self.training:
                    return params[:, -horizon:]
                predictions = []
                for step in range(horizon):
                    point = self.distribution.map_x_to_distribution(params[:, -1:]).mean
                    predictions.append(point)
                    if step + 1 < horizon:
                        params, state = self._decode_whole_seq(point.unsqueeze(-1), state)
                return torch.cat(predictions, dim=1)

        model = PointDeepAR('LSTM', 1, width, depth, dropout=0., distribution='normal')
        return model, model.distribution()
    if family == 'inception':
        from fedot_ind.core.models.nn.network_modules.layers.special import InceptionBlock

        layers = (InceptionBlock(input_dim=1, number_of_filters=width, depth=depth, ks=16),
                  nn.Flatten(start_dim=1), nn.Linear(4 * width * context, horizon))
    else:
        from fastai.layers import ResBlock

        layers = (nn.Conv1d(1, width, 5, padding=2, bias=False), nn.BatchNorm1d(width), nn.ReLU(),
                  *(ResBlock(expansion=1, ni=width, nf=width, ndim=1) for _ in range(depth)),
                  nn.Flatten(start_dim=1), nn.Linear(width * context, horizon))
    return nn.Sequential(*layers), nn.MSELoss()


@dataclass(frozen=True)
class Scale:
    center: float
    spread: float

    @classmethod
    def of(cls, values):
        mean, std = float(values.mean()), float(values.std())
        if not isfinite(mean) or not isfinite(std):
            raise ValueError('Forecast normalization is not finite')
        return cls(mean, std or 1.)

    def normalize(self, values, device):
        return torch.as_tensor(np.array((values - self.center) / self.spread, dtype=np.float32), device=device)


@dataclass
class _Run:
    model: nn.Module
    optimizer: object
    session: TrainingSession
    x_scale: Scale
    y_scale: Scale
    rows: int
    batches: int
    raw: bool
    device: torch.device

    def predict(self, windows):
        self.model.eval()
        with torch.inference_mode():
            inputs = self.x_scale.normalize(windows, self.device)
            output = self.model(inputs if self.raw else inputs[:, None, :]).cpu().numpy()
        output = output.astype(float) * self.y_scale.spread + self.y_scale.center
        if not np.isfinite(output).all():
            raise ValueError('Non-finite point forecast')
        return output


def _new_run(history, family, plan, recipe, device, epochs):
    raw = family == 'deepar'
    windows = np.lib.stride_tricks.sliding_window_view(history, plan.context + plan.horizon)
    past, target = windows[:, :plan.context], windows[:, plan.context:]
    x_scale = Scale.of(history if raw else past)
    y_scale = x_scale if raw else Scale.of(target)
    x, y = x_scale.normalize(past, device), y_scale.normalize(target, device)
    # DeepAR receives the preceding target only during teacher-forced training.
    inputs = torch.cat((x, y[:, :-1]), dim=1) if raw else x[:, None, :]
    batches = DataLoader(TensorDataset(inputs, y), batch_size=recipe.batch_size, shuffle=False, drop_last=False,
                         generator=torch.Generator().manual_seed(plan.seed))
    devices = [device.index] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(plan.seed)
        if devices:
            torch.cuda.default_generators[device.index].manual_seed(plan.seed)
        model, criterion = _network(family, plan.context, plan.horizon)
        model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.learning_rate)
    session = TrainingSession(TrainingPlan(epochs), model, optimizer, criterion.to(device), batches)
    return _Run(model, optimizer, session, x_scale, y_scale, len(windows), len(batches), raw, device)


def _validation_origins(end, plan):
    windows = min(2, (end - max(48, plan.context + plan.horizon)) // plan.horizon)
    if windows < 1:
        raise ValueError('The prefix cannot supply a chronological epoch-selection window')
    return tuple(range(end - windows * plan.horizon, end, plan.horizon))


def _select(run, history, origins, plan):
    cfg = EPOCH_POLICY
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        run.optimizer, mode='min', patience=cfg['scheduler_patience'], factor=cfg['factor'],
        threshold=cfg['threshold'], threshold_mode='rel', cooldown=cfg['cooldown'], min_lr=cfg['min_lr'])
    past = np.stack([history[origin - plan.context:origin] for origin in origins])
    target = np.stack([history[origin:origin + plan.horizon] for origin in origins])
    rate = run.optimizer.param_groups[0]
    rates, losses, last_drop, significant_epoch = [], [], None, 0
    significant_loss = float('inf')
    stop = 'maximum_epochs'
    for epoch in range(1, cfg['maximum'] + 1):
        rates.append(float(rate['lr']))
        run.session.run(until_epoch=epoch)
        forecast = run.predict(past)
        if forecast.shape != target.shape:
            raise ValueError('Forecast shape differs from chronological validation targets')
        rmse = float(np.sqrt(np.mean(np.square(forecast - target))))
        if not isfinite(rmse):
            raise ValueError('Chronological validation RMSE is not finite')
        losses.append(rmse)
        if rmse < significant_loss * (1 - cfg['threshold']):
            significant_epoch, significant_loss = epoch, rmse
        scheduler.step(rmse)
        if rate['lr'] < rates[-1]:
            last_drop = epoch
        if (last_drop is not None and epoch >= cfg['minimum'] and epoch - last_drop >= cfg['grace']
                and epoch - significant_epoch >= cfg['patience']):
            stop = 'plateau'
            break
    best = min(range(len(losses)), key=losses.__getitem__) + 1
    return tuple(rates[:best]), tuple(losses), stop


def fit_full_prefix(history, plan, family, recipe):
    """Return one point forecast and a scalar trace, never a trained state."""
    device = torch.device(plan.device)
    if device.type == 'cuda' and (not torch.cuda.is_available() or device.index >= torch.cuda.device_count()):
        raise ValueError('The explicitly selected forecast CUDA device is unavailable')
    if history.ndim != 1 or not np.isfinite(history).all():
        raise ValueError('Expected finite univariate TRAIN prefix data')
    origins = _validation_origins(len(history), plan)
    first = _new_run(history[:origins[0]], family, plan, recipe, device, EPOCH_POLICY['maximum'])
    schedule, losses, stop = _select(first, history, origins, plan)
    first_rows, selection_steps = first.rows, first.batches * len(losses)
    del first
    refit = _new_run(history, family, plan, recipe, device, len(schedule))
    for epoch, lr in enumerate(schedule, 1):
        refit.optimizer.param_groups[0]['lr'] = lr
        refit.session.run(until_epoch=epoch)
    result = refit.predict(history[None, -plan.context:])[0]
    return result, dict(route='fresh_full_refit', validation_origins=origins, validation_rmse=losses,
                        selected_epoch=len(schedule), learning_rates=schedule, stop=stop,
                        selection_end=origins[0], selection_rows=first_rows, selection_optimizer_steps=selection_steps,
                        full_end=len(history), full_rows=refit.rows, refit_optimizer_steps=refit.batches * len(schedule))
