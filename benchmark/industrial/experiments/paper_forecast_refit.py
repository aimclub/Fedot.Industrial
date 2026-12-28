"""Chronological epoch selection and a fresh, full-prefix forecast refit."""

from dataclasses import dataclass
from math import isfinite
import os
import platform
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from benchmark.industrial.protocols.paper import identity
from benchmark.industrial.protocols.paper_forecast_recipes import ARCHITECTURES, EPOCH_POLICY, ORDERED_REPLAY, Plan, grid
from fedot_ind.neural.training import TrainingPlan, TrainingSession
from .paper_exact_weights import ROLES, ExactWeightStore, FitEvidence, WeightKey, check_cancelled, prefix_digest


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
        return _point_forecast(self.model, windows, self.x_scale, self.y_scale, self.raw, self.device)


def _point_forecast(model, windows, x_scale, y_scale, raw, device):
    model.eval()
    with torch.inference_mode():
        inputs = x_scale.normalize(windows, device)
        output = model(inputs if raw else inputs[:, None, :]).cpu().numpy()
    output = output.astype(float) * y_scale.spread + y_scale.center
    if not np.isfinite(output).all():
        raise ValueError('Non-finite point forecast')
    return output


def _model_for_run(family, plan, device):
    devices = [device.index] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(plan.seed)
        if devices:
            torch.cuda.default_generators[device.index].manual_seed(plan.seed)
        model, criterion = _network(family, plan.context, plan.horizon)
        if plan.fit_profile != 'native' and family != 'deepar':
            from .paper_ordered_windows import replace_convolutions

            replace_convolutions(model)
        return model.to(device), criterion.to(device)


def _new_run(history, family, plan, recipe, device, epochs, *, initialize=None):
    raw = family == 'deepar'
    windows = np.lib.stride_tricks.sliding_window_view(history, plan.context + plan.horizon)
    past, target = windows[:, :plan.context], windows[:, plan.context:]
    x_scale = Scale.of(history if raw else past)
    y_scale = x_scale if raw else Scale.of(target)
    x, y = x_scale.normalize(past, device), y_scale.normalize(target, device)
    # DeepAR receives the preceding target only during teacher-forced training.
    inputs = torch.cat((x, y[:, :-1]), dim=1) if raw else x[:, None, :]
    if plan.fit_profile != 'native':
        from .paper_ordered_windows import ordered_batches

        batches = ordered_batches(inputs, y, recipe.batch_size)
    else:
        batches = DataLoader(TensorDataset(inputs, y), batch_size=recipe.batch_size, shuffle=False, drop_last=False,
                             generator=torch.Generator().manual_seed(plan.seed))
    model, criterion = _model_for_run(family, plan, device)
    if initialize is not None:
        initialize(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.learning_rate)
    train_model = model
    if plan.fit_profile == ORDERED_REPLAY:
        from .paper_ordered_windows import RecordedTraining

        train_model = RecordedTraining(model, batches[0][0])
    session = TrainingSession(TrainingPlan(epochs), train_model, optimizer, criterion, batches)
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


def _device(plan):
    device = torch.device(plan.device)
    if device.type == 'cuda' and (not torch.cuda.is_available() or device.index >= torch.cuda.device_count()):
        raise ValueError('The explicitly selected forecast CUDA device is unavailable')
    return device


def _fit_state(history, plan, family, recipe, device, *, initialize=None):
    if history.ndim != 1 or not np.isfinite(history).all():
        raise ValueError('Expected finite univariate TRAIN prefix data')
    origins = _validation_origins(len(history), plan)
    options = {} if initialize is None else dict(initialize=initialize)
    started = perf_counter()
    first = _new_run(history[:origins[0]], family, plan, recipe, device, EPOCH_POLICY['maximum'], **options)
    schedule, losses, stop = _select(first, history, origins, plan)
    first_rows, selection_steps = first.rows, first.batches * len(losses)
    del first
    selected = perf_counter()
    refit = _new_run(history, family, plan, recipe, device, len(schedule), **options)
    for epoch, lr in enumerate(schedule, 1):
        refit.optimizer.param_groups[0]['lr'] = lr
        refit.session.run(until_epoch=epoch)
    return refit, dict(route='fresh_full_refit', validation_origins=origins, validation_rmse=losses,
                       selected_epoch=len(schedule), learning_rates=schedule, stop=stop,
                       selection_end=origins[0], selection_rows=first_rows, selection_optimizer_steps=selection_steps,
                       full_end=len(history), full_rows=refit.rows, refit_optimizer_steps=refit.batches * len(schedule),
                       selection_seconds=selected - started, refit_seconds=perf_counter() - selected)


def fit_full_prefix(history, plan, family, recipe):
    """Return one point forecast and a scalar trace, never a trained state."""
    state, trace = _fit_state(history, plan, family, recipe, _device(plan))
    trace['device'] = str(next(state.model.parameters()).device)
    if plan.fit_profile != 'native':
        trace['fit_profile'] = plan.fit_profile
    return state.predict(history[None, -plan.context:])[0], trace


def _numerics(device):
    hardware = (platform.machine(), platform.processor())
    if device.type == 'cuda':
        properties = torch.cuda.get_device_properties(device)
        hardware += (properties.name, properties.major, properties.minor, properties.total_memory)
    if hasattr(torch, 'get_autocast_dtype'):
        autocast = torch.is_autocast_enabled(device.type)
        autocast_dtype = torch.get_autocast_dtype(device.type)
    elif device.type == 'cpu':
        autocast = torch.is_autocast_cpu_enabled()
        autocast_dtype = torch.get_autocast_cpu_dtype()
    else:
        autocast = torch.is_autocast_enabled()
        autocast_dtype = torch.get_autocast_gpu_dtype()
    return dict(device=str(device), hardware=hardware, torch=str(torch.__version__), cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), dtype=str(torch.get_default_dtype()),
                default_device=str(torch.empty(0).device), mkldnn=torch.backends.mkldnn.enabled,
                threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                deterministic=torch.are_deterministic_algorithms_enabled(),
                deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_tf32=torch.backends.cudnn.allow_tf32, matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                fp16_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
                bf16_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                matmul_precision=torch.get_float32_matmul_precision(),
                autocast=autocast, autocast_dtype=str(autocast_dtype))


def _weight_key(prefix, plan, family, recipe, role, device):
    _, width, depth = ARCHITECTURES[family]
    architecture = dict(family=family, width=width, depth=depth, version=1)
    if plan.fit_profile != 'native':
        architecture['fit_profile'] = plan.fit_profile
    return WeightKey(task=plan.task, role=role, train_sha256=plan.train_sha256,
                     split_sha256=identity(dict(screening=plan.screening, assessment=plan.assessment)),
                     prefix_sha256=prefix_digest(prefix), cutoff=len(prefix), family=family,
                     architecture_sha256=identity(architecture),
                     inputs_sha256=identity(dict(representation='raw_univariate@1', dtype='float32')),
                     context=plan.context, horizon=plan.horizon, recipe=recipe, seed=plan.seed,
                     epoch_policy_sha256=identity(EPOCH_POLICY), runtime_sha256=plan.runtime_sha256,
                     numerics_sha256=identity(_numerics(device)))


def _refit_evidence(state, trace):
    if trace['route'] != 'fresh_full_refit':
        raise ValueError('Only a successful fresh full-prefix fit can publish weights')
    return FitEvidence(trace['full_end'], trace['full_rows'], trace['selected_epoch'], trace['refit_optimizer_steps'],
                       state.x_scale.center, state.x_scale.spread, state.y_scale.center, state.y_scale.spread)


def _admit_exact(history, plan, pin, family, recipe, role, store, cancelled):
    from .paper_forecast_recipe_run import _runtime

    check_cancelled(cancelled)
    if not isinstance(plan, Plan) or plan.key != pin or _runtime() != plan.runtime_sha256:
        raise ValueError('Expected the independently pinned exact replay plan and runtime')
    if (role not in ROLES or len(history) not in getattr(plan, role)
            or (family, recipe) not in grid() or (store is not None and not isinstance(store, ExactWeightStore))):
        raise ValueError('Exact weights require the admitted TRAIN role, prefix and recipe')
    prefix = np.array(history, copy=True, order='C')
    prefix.setflags(write=False)
    device = _device(plan)
    return prefix, device, _weight_key(prefix, plan, family, recipe, role, device)


def _fit_admitted(prefix, plan, family, recipe, device, key, *, store, cancelled, on_miss=None):
    lookup = perf_counter()
    snapshot = None if store is None else store.read(key)
    costs = dict(lookup_seconds=perf_counter() - lookup, restore_seconds=0., publication_seconds=0.)
    check_cancelled(cancelled)
    window = prefix[None, -plan.context:]
    if snapshot is not None:
        start = perf_counter()
        model, _ = _model_for_run(family, plan, device)
        snapshot.restore(model)
        costs['restore_seconds'] = perf_counter() - start
        check_cancelled(cancelled)
        fit = snapshot.evidence
        predictions = _point_forecast(model, window, Scale(fit.x_center, fit.x_spread),
                                      Scale(fit.y_center, fit.y_spread), family == 'deepar', device)
        trace = dict(route='exact', full_end=fit.full_end, full_rows=fit.full_rows, selected_epoch=fit.selected_epoch,
                     selection_optimizer_steps=0, refit_optimizer_steps=0, checkpoint_sha256=snapshot.checksum)
    else:
        fitted = None if on_miss is None else on_miss()
        state, trace = _fit_state(prefix, plan, family, recipe, device) if fitted is None else fitted
        if trace['route'] not in ('fresh_full_refit', 'warm_prior_generation'):
            raise ValueError('Unexpected fitting route for an exact-cache miss')
        check_cancelled(cancelled)
        predictions = state.predict(window)
    if predictions.shape != (1, plan.horizon) or not np.isfinite(predictions).all():
        raise ValueError('Expected a finite forecast on the complete frozen horizon')
    check_cancelled(cancelled)
    publication = 'not_requested'
    if trace['route'] == 'fresh_full_refit' and store is not None:
        start = perf_counter()
        created = store.publish(key, state.model, _refit_evidence(state, trace), cancelled=cancelled)
        publication = 'created' if created else 'already_present'
        costs['publication_seconds'] = perf_counter() - start
    return predictions[0], {**trace, 'weight_key': key.digest, 'publication': publication, **costs}


def fit_exact_prefix(history, plan, pin, family, recipe, *, role, store=None, cancelled=None):
    """Replay exact weights or fit fresh on a previously admitted TRAIN prefix."""
    prefix, device, key = _admit_exact(history, plan, pin, family, recipe, role, store, cancelled)
    return _fit_admitted(prefix, plan, family, recipe, device, key, store=store, cancelled=cancelled)
