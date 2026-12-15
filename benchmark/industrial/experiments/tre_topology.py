"""Control topology's contribution separately from feature count."""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from fedot_ind.core.operation.transformation.representation.manifold.multi_view import MultiViewRiemannFeatures
from fedot_ind.core.operation.transformation.representation.topological.topological_extractor import TopologicalExtractor

from .supervised_pilot.data import read_development
from .supervised_pilot.execution import _folds, write_record
from .tre_temporal import aligned_views, compare_cases, score_table, target_interval


@dataclass(frozen=True)
class FeatureTable:
    rows: tuple[int, ...]
    values: np.ndarray

    def __post_init__(self):
        if (self.values.ndim != 2 or not all(self.values.shape) or len(self.rows) != len(self.values)
                or len(set(self.rows)) != len(self.rows) or not np.isfinite(self.values).all()):
            raise ValueError('Feature tables require finite values and unique, aligned object keys')

    def join(self, other):
        if self.rows != other.rows:
            raise ValueError('Feature table object keys or order differ')
        return FeatureTable(self.rows, np.concatenate((self.values, other.values), axis=1))


def _signals(panel):
    features = np.asarray(panel.features, dtype=float)
    if features.ndim != 3 or not all(features.shape) or features.shape[-1] < 4:
        raise ValueError('Topology requires regular panels of at least four observations')
    return features[..., np.linspace(0, features.shape[-1] - 1, num=min(48, features.shape[-1]), dtype=int)]


def _topology(model, panel):
    frame = model.generate_features_from_ts(_signals(panel))
    values = frame.to_numpy()
    replaced = int((~np.isfinite(values)).sum())
    # Match the existing extractor's explicit empty-diagram convention.
    values = np.nan_to_num(values, nan=0., posinf=0., neginf=0.)
    return FeatureTable(tuple(map(int, panel.rows)), values), tuple(frame.columns), replaced


def _statistics(panel, width):
    x = _signals(panel)
    base, extra = divmod(width, x.shape[1])
    columns = []
    for channel in range(min(width, x.shape[1])):
        count = base + (channel < extra)
        levels = np.linspace(0, 1, count + 2)[1:-1]
        columns.append(np.quantile(x[:, channel], levels, axis=-1).T)
    return FeatureTable(tuple(map(int, panel.rows)), np.concatenate(columns, axis=1))


def compare_topology(fold, classes):
    if fold.fit.features.shape[1:] != fold.score.features.shape[1:]:
        raise ValueError('Topology comparisons require matching channel and time axes')
    case = next(case for case in compare_cases() if case.name == 'delay_cospectra')
    start, stop = target_interval(fold.fit.features.shape[-1], case)
    timing = perf_counter()
    fit_tables, score_tables = [], []
    for (view, fit_input), (_, score_input) in zip(
            aligned_views(fold.fit.features, case), aligned_views(fold.score.features, case), strict=True):
        spd = MultiViewRiemannFeatures(dict(views=(view,), tangent_metric='logeuclid',
                                            centroid_params=dict(eigenvalue_floor=1e-10)))
        fit_tables.append(spd.fit_transform(fit_input).cpu().numpy())
        score_tables.append(spd.transform(score_input).cpu().numpy())
    x = FeatureTable(tuple(map(int, fold.fit.rows)), np.concatenate(fit_tables, axis=1))
    z = FeatureTable(tuple(map(int, fold.score.rows)), np.concatenate(score_tables, axis=1))
    spd_seconds = perf_counter() - timing
    fit_panel = replace(fold.fit, features=fold.fit.features[..., start:stop])
    score_panel = replace(fold.score, features=fold.score.features[..., start:stop])
    # score_table fits the scaler on TRAIN. Diagram normalization would also
    # rescale each held-out row by the maximum over its evaluation batch.
    topology = TopologicalExtractor(dict(multivariate_strategy='joint', max_homology_dimension=1,
                                         window_size_as_share=.125, backend='gtda', normalize=False))
    timing = perf_counter()
    x_tda, fit_names, dropped_fit = _topology(topology, fit_panel)
    z_tda, score_names, dropped_score = _topology(topology, score_panel)
    tda_seconds = perf_counter() - timing
    width = x_tda.values.shape[1]
    if fit_names != score_names or width != z_tda.values.shape[1]:
        raise ValueError('Topology did not preserve the training feature schema')
    timing = perf_counter()
    x_stats, z_stats = _statistics(fit_panel, width), _statistics(score_panel, width)
    stats_seconds = perf_counter() - timing
    configurations = {
        'spd': (x, z, spd_seconds),
        'tda': (x_tda, z_tda, tda_seconds),
        'spd_tda': (x.join(x_tda), z.join(z_tda), spd_seconds + tda_seconds),
        'spd_statistics': (x.join(x_stats), z.join(z_stats), spd_seconds + stats_seconds),
    }
    results = {}
    for name, (fit, score, duration) in configurations.items():
        started = perf_counter()
        metrics, prediction = score_table(fit.values, score.values, fold, classes)
        results[name] = dict(metrics=metrics, seconds=duration + perf_counter() - started, columns=fit.values.shape[1],
                             predictions=prediction.tolist(), keys=score.rows)
    return dict(results=results, target_start=start, target_stop=stop,
                empty_diagram_values_replaced=dropped_fit + dropped_score)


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
    result = compare_topology(folds[args.fold], tuple(receipt['classes']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_record(args.output, dict(protocol='tre_topology@3', dataset=panel.dataset, official_test_used=False,
                                   fold=args.fold,
                                   development_sha256=args.receipt_sha256, **result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
