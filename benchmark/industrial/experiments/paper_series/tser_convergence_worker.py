"""One AustraliaRainfall TRAIN fold, using the original optimizer, scheduler and refit."""
from dataclasses import dataclass
import json
from math import ceil, sqrt
import os
from pathlib import Path
from time import monotonic, time

import numpy as np
import torch

from ...protocols.paper_forecast_recipes import ORDERED_WINDOWS
from ..supervised_pilot.regression import NeuralRegressor, _REGRESSION_FAMILIES
from ..supervised_pilot.training import _training_numerics
from .locks import save


@dataclass
class EpochLog:
    session: object
    optimizer: object
    stage: str
    stream: object

    def run(self, *, until_epoch):
        lr = self.optimizer.param_groups[0]['lr']
        started = monotonic()
        progress = self.session.run(until_epoch=until_epoch)
        loss = progress.losses[-1]
        entry = dict(stage=self.stage, epoch=progress.completed_epochs, lr=lr, best=progress.best_epoch,
                     train_rmse=sqrt(loss.train), validation_rmse=None if loss.validation is None
                     else sqrt(loss.validation), seconds=monotonic() - started, wall=time())
        print(json.dumps(entry, allow_nan=False), file=self.stream, flush=True)
        return progress


class TracedRegressor(NeuralRegressor):
    """Observe completed epochs without changing the model or the training loop."""

    def __init__(self, family, params, stream):
        super().__init__(_REGRESSION_FAMILIES[family], params)
        self.stream = stream
        self.starts = {}

    def _session(self, x, y, *, epochs, validation=None):
        stage = 'selection' if validation is not None else 'refit'
        self.starts[stage] = monotonic()
        model, optimizer, session = super()._session(x, y, epochs=epochs, validation=validation)
        return model, optimizer, EpochLog(session, optimizer, stage, self.stream)


@dataclass(frozen=True)
class Trial:
    family: str
    grid: str
    split: str
    learning_rate: float
    batch_size: int

    @property
    def key(self):
        return f'{self.family}-{self.grid}-{self.learning_rate}-{self.batch_size}-{self.split}'


def train_fold(trial, *, inputs, output, reserve, numerics):
    start = monotonic()
    work = Path(output) / trial.key
    work.mkdir()
    folder = Path(inputs) / trial.split
    params = json.loads((folder / 'params.json').read_text(encoding='utf-8'))
    params.update(learning_rate=trial.learning_rate, batch_size=trial.batch_size, fit_profile=ORDERED_WINDOWS)
    x, y, score = (np.load(folder / f'{name}.npy', mmap_mode='c') for name in ('fit', 'target', 'score'))
    device = torch.device('cuda:0')
    if params['device'] != str(device) or _training_numerics(device) != numerics:
        raise RuntimeError('Unexpected training device or Torch configuration')
    save(work / 'start.json', dict(pid=os.getpid(), wall=time(), device=str(device), numerics=numerics))
    with torch.cuda.device(device), (work / 'epochs.jsonl').open('x', encoding='utf-8') as stream:
        torch.cuda.reset_peak_memory_stats()
        learner = TracedRegressor(trial.family, params, stream)
        fit_start = monotonic()
        learner.fit(params['fit_rows'], x, y, params)
        torch.cuda.synchronize()
        fit_end = monotonic()
        predictions = learner.predict(score)
        torch.cuda.synchronize()
        stop = monotonic()
        peak = torch.cuda.max_memory_reserved() / 1024**2
    trace = learner.trace
    if (trace['device'] != str(device) or trace['route'] != 'refit' or trace['fit_profile'] != ORDERED_WINDOWS
            or not 0 < peak <= reserve or _training_numerics(device) != numerics):
        raise RuntimeError('Invalid refit, peak memory or Torch configuration')
    batch = trial.batch_size
    searched, selected = trace['searched_epochs'], trace['selected_epoch']
    if (not learner.policy.min_epochs <= searched <= learner.policy.max_epochs or not 1 <= selected <= searched
            or trace['optimizer_steps'] != selected * ceil(len(x) / batch)):
        raise ValueError('Invalid epoch count or optimizer steps')
    return dict(predictions=predictions, pid=os.getpid(), device=trace['device'], peak_mib=peak,
                start=start, stop=stop, epochs=searched, selected=selected, reason=trace['stop_reason'],
                selection_steps=searched * ceil((len(x) - len(params['epoch_validation'])) / batch),
                refit_steps=trace['optimizer_steps'], fit_seconds=fit_end - fit_start,
                selection_seconds=learner.starts['refit'] - fit_start,
                refit_seconds=fit_end - learner.starts['refit'], predict_seconds=stop - fit_end)
