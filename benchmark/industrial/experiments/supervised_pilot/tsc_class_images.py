"""Export class-wise CWT or recurrence summaries from a sealed development panel."""

import argparse
import json
from pathlib import Path

import numpy as np

from fedot_ind.tools.class_image_summary import select_class_rows, summarize_class_images

from .data import read_development
from .recurrence import MAX_POINTS, METRICS, WINDOW, RecurrenceTransform


def _representation(panel, kind):
    channels, length = panel.features.shape[1:]
    if kind == 'cwt':
        from .scalogram import default_cwt, scalograms

        spec = default_cwt()
        batch = scalograms(panel, spec)
        return batch.values, dict(planes=[dict(wavelet=name, channel=i) for name, i in batch.planes],
                                  frequencies=list(batch.frequencies), x_axis='time_index',
                                  y_axis='cycles_per_sample', value='log1p_wavelet_power_before_normalization')
    if kind != 'recurrence':
        raise ValueError('Expected cwt or recurrence representation')
    operation = RecurrenceTransform(image=True, channels=channels, length=length)
    batch = operation.layout.unpack(operation.transform(panel.features))
    return batch, dict(planes=[dict(metric=name, channel=i) for i in range(channels) for name in METRICS],
                       x_axis='window_index', y_axis='window_index', value='encoded_distance_intensity',
                       resample_max_points=MAX_POINTS, window=WINDOW)


def _plane_preview(directory, plane, rows, representation):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.colors import Normalize

    level = Normalize(min(float(min(row.median[plane].min(), row.representative[plane].min())) for row in rows),
                      max(float(max(row.median[plane].max(), row.representative[plane].max())) for row in rows))
    variability = Normalize(0, max(float(row.iqr[plane].max()) for row in rows))
    for start in range(0, len(rows), 6):
        page = rows[start:start + 6]
        figure = Figure(figsize=(10.2, 1.8 + len(page) * 2.3), layout='constrained')
        canvas = FigureCanvasAgg(figure)
        axes = figure.subplots(len(page), 3, squeeze=False)
        for i, row in enumerate(page):
            plots = (row.median[plane], row.representative[plane], row.iqr[plane])
            for col, image in enumerate(plots):
                axis = axes[i, col]
                options = dict(cmap='viridis' if col < 2 else 'magma', norm=level if col < 2 else variability)
                if 'frequencies' in representation:
                    track = np.arange(image.shape[1])
                    plotted = axis.pcolormesh(track, representation['frequencies'], image, **options)
                    axis.set_yscale('log')
                else:
                    plotted = axis.imshow(image, origin='lower', **options)
                if not i:
                    axis.set_title(('Median', 'TRAIN example', 'IQR')[col])
                if not col:
                    axis.set_ylabel(f'{row.label} ({len(row.rows)}/{row.available})', wrap=True)
                if col == 1:
                    axis.set_xlabel(f'TRAIN key {row.representative_row}')
                figure.colorbar(plotted, ax=axis, shrink=.72)
        canvas.print_png(directory / f'plane-{plane:02d}-{start // 6:02d}.png')


def export_class_images(panel, directory, *, representation, train_sha256, limit=32, seed=42, preview_planes=3):
    """Write an NPZ, provenance JSON and a bounded set of per-plane previews."""
    if type(preview_planes) is not int or preview_planes < 0:
        raise ValueError('Expected a nonnegative plane preview limit')
    labels = dict(zip(map(int, panel.rows), map(str, panel.target), strict=True))
    if len(labels) != len(panel.rows):
        raise ValueError('Duplicate TRAIN object keys')
    sample = select_class_rows(labels, limit=limit, seed=seed)
    selected = panel.take([key for _, _, group in sample for key in group])
    values, axes = _representation(selected, representation)
    summary = summarize_class_images(values, tuple(map(int, selected.rows)), labels, limit=limit, seed=seed)
    directory.mkdir(parents=True, exist_ok=False)
    names = ('median', 'representative', 'iqr')
    np.savez_compressed(directory / 'classes.npz', **{
        name: np.stack([getattr(row, name) for row in summary]) for name in names
    })
    previews = min(preview_planes, len(axes['planes']))
    for i in range(previews):
        _plane_preview(directory, i, summary, axes)
    metadata = dict(version='tsc_train_class_images@1', dataset=panel.dataset,
                    source='development_train', development_sha256=train_sha256,
                    representation=representation, axes=axes, limit=limit, seed=seed, preview_planes=previews,
                    classes=[dict(label=row.label, available=row.available, sample=list(row.rows),
                                  representative_row=row.representative_row) for row in summary])
    (directory / 'classes.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', required=True, type=Path)
    parser.add_argument('--development-sha256', required=True)
    parser.add_argument('--representation', required=True, choices=('cwt', 'recurrence'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--limit', type=int, default=32)
    parser.add_argument('--preview-planes', type=int, default=3)
    args = parser.parse_args(argv)
    panel, _ = read_development(args.development, args.development_sha256)
    export_class_images(panel, args.output, representation=args.representation,
                        train_sha256=args.development_sha256, limit=args.limit, preview_planes=args.preview_planes)


if __name__ == '__main__':
    main()
