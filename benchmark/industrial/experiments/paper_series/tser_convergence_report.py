"""Plot the frozen pair, never treating a refit training loss as validation."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from .locks import read
from .tser_convergence import FOLDS, ORDER


def curves(folder, pair):
    decision = read(folder / 'freeze.json', pair['freeze_sha256'])
    for grid, choice in decision['choices'].items():
        if choice != pair['choices'][grid]:
            raise ValueError('Different winning configuration')
        for split in (*FOLDS, 'assessment'):
            key = f"{decision['family']}-{grid}-{choice['learning_rate']}-{choice['batch_size']}-{split}"
            directory = folder / key
            row = (read(directory / 'done.json', decision['evidence'][key]) if split in FOLDS
                   else pair['assessment'][grid])
            raw = (directory / 'epochs.jsonl').read_bytes()
            if sha256(raw).hexdigest() != row['epochs_sha256']:
                raise ValueError('Unverified training history')
            trace = [json.loads(line) for line in raw.splitlines()]
            selection = [s['validation_rmse'] for s in trace if s['stage'] == 'selection']
            refit = [s['train_rmse'] for s in trace if s['stage'] == 'refit']
            if (len(selection) != row['epochs'] or len(refit) != row['selected']
                    or selection[row['selected'] - 1] != min(selection)):
                raise ValueError('Epoch history and refit disagree')
            yield grid, split, selection, refit, row


def render(folder):
    from matplotlib.figure import Figure

    pair = json.loads((folder / 'paired.json').read_text(encoding='utf-8'))
    figure = Figure(figsize=(14, 8), layout='constrained')
    axes = figure.subplots(2, 4)
    for grid, split, selection, refit, result in curves(folder, pair):
        col = (*FOLDS, 'assessment').index(split)
        train, repeat = axes[:, col]
        color = '#146197' if grid == 'small' else '#aa481f'
        recipe = pair['choices'][grid]
        label = f"{grid}: LR {recipe['learning_rate']}, batch {recipe['batch_size']}"
        train.plot(range(1, len(selection) + 1), selection, label=label, color=color)
        train.scatter(result['selected'], min(selection), color=color, zorder=4)
        repeat.plot(range(1, len(refit) + 1), refit, color=color)
        train.set_title('Final fit' if col == 3 else f'Fold {col + 1}')
    axes[0, 0].set_ylabel('Validation RMSE')
    axes[1, 0].set_ylabel('Refit: training RMSE')
    for axis in axes.flat:
        axis.set_xlabel('Epoch')
        axis.grid(alpha=.22)
    axes[0, 0].legend(fontsize=8)
    figure.suptitle(f"{pair['family']}  |  AustraliaRainfall TRAIN  |  "
                    f"held-out RMSE: {pair['assessment']['small']['rmse']:.4f} to "
                    f"{pair['assessment']['large']['rmse']:.4f}  |  grid speedup: {pair['grid_speedup']:.2f}x")
    figure.savefig(folder / 'convergence.png', dpi=140)


if __name__ == '__main__':
    for name in ORDER:
        directory = Path(sys.argv[1]) / name
        if (directory / 'paired.json').is_file():
            render(directory)
