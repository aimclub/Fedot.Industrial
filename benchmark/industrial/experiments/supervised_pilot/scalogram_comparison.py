"""Compare recurrence and one or multiple wavelet families with the same CNN."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from fedot import create_data
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss

from benchmark.industrial.experiments.supervised_pilot.data import read_development
from benchmark.industrial.experiments.supervised_pilot.execution import _folds, read_record, write_record
from benchmark.industrial.experiments.supervised_pilot.protocol import TSC_VERSION
from benchmark.industrial.experiments.supervised_pilot.recurrence import METRICS, RecurrenceTransform
from benchmark.industrial.experiments.supervised_pilot.scalogram import (
    ScalogramNormalization, ScalogramSpec, integer_keys, scalograms,
)
from benchmark.industrial.experiments.supervised_pilot.training import LabelCodec, NeuralClassifier, training_policy


WAVELETS = ('morl', 'mexh', 'cmor1.5-1.0')


class ScalogramClassifier(NeuralClassifier):
    def _features(self, features):
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 4 or x.shape[1:] != tuple(self.params['image_shape']) or not np.isfinite(x).all():
            raise ValueError('CNN expected the exact CWT image shape and finite inputs')
        return np.ascontiguousarray(x)


@dataclass(frozen=True)
class ImageInput:
    rows: np.ndarray
    features: np.ndarray


def _images(fit_panel, score_panel, epoch_validation, spec, *, fit_target):
    if spec is None:
        fit_data = create_data(fit_panel.features, target=fit_target, task='classification', data_type='ts',
                               use_cache=False)
        score_data = create_data(score_panel.features, from_data=fit_data, use_cache=False)
        transform = RecurrenceTransform(True, *fit_data.features.shape[1:])
        fit = transform.transform(fit_data.features)
        score = transform.transform(score_data.features)
        return fit, score, transform.layout.image_shape
    fit, score = scalograms(fit_panel, spec), scalograms(score_panel, spec)
    if fit.rows != tuple(fit_panel.rows) or score.rows != tuple(score_panel.rows):
        raise ValueError('The scalogram cannot change object order')
    validation = set(epoch_validation)
    normalizer = ScalogramNormalization.fit(fit, tuple(row for row in fit.rows if row not in validation))
    return normalizer.transform(fit), normalizer.transform(score), fit.values.shape[1:]


def _predict_branch(fit_panel, score_panel, epoch_validation, codec, spec, *, device, seed, learning_rate, batch_size):
    prep = perf_counter()
    fit_target = codec.encode(fit_panel.target)
    fit, score, image_shape = _images(fit_panel, score_panel, epoch_validation, spec, fit_target=fit_target)
    prep_seconds = perf_counter() - prep
    config = dict(channels=fit_panel.features.shape[1], length=fit_panel.features.shape[2],
                  class_count=len(codec.classes),
                  image_shape=image_shape, learning_rate=learning_rate, batch_size=batch_size, seed=seed,
                  device=device, fit_rows=tuple(map(int, fit_panel.rows)), epoch_validation=epoch_validation)
    model_class = NeuralClassifier if spec is None else ScalogramClassifier
    model = model_class('cnn2d_classifier', config)
    cuda = device == 'cuda:0'
    if cuda:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    model.fit(config['fit_rows'], fit, fit_target, config)
    if cuda:
        torch.cuda.synchronize(device)
    fitted = perf_counter()
    probabilities = model.predict_proba(score)
    if cuda:
        torch.cuda.synchronize(device)
    finished = perf_counter()
    peak = torch.cuda.max_memory_reserved(device) / 1024**2 if cuda else None
    return dict(preparation_seconds=prep_seconds, training_seconds=fitted - started,
                prediction_seconds=finished - fitted, training_and_prediction_seconds=finished - started,
                peak_reserved_mib=peak, image_shape=image_shape, input_bytes=fit.nbytes + score.nbytes,
                trainable_parameters=sum(param.numel() for param in model.model.parameters() if param.requires_grad),
                keys=score_panel.rows.tolist(), classes=codec.classes, seed=seed, training=model.trace,
                probabilities=probabilities.tolist())


def _probabilities(result, rows, classes):
    if tuple(result['keys']) != rows or tuple(result['classes']) != classes:
        raise ValueError('Prediction object order or class order differs from the fold')
    values = np.asarray(result['probabilities'], dtype=np.float32)
    if (values.shape != (len(rows), len(classes)) or not np.isfinite(values).all()
            or np.any(values < 0) or not np.allclose(values.sum(axis=1), 1, atol=1e-6)):
        raise ValueError('Expected normalized probabilities for each fold object and class')
    return values


def _metrics(labels, probabilities):
    predictions = probabilities.argmax(axis=1)
    return dict(accuracy=float(accuracy_score(labels, predictions)),
                balanced_accuracy=float(balanced_accuracy_score(labels, predictions)),
                log_loss=float(log_loss(labels, probabilities, labels=np.arange(probabilities.shape[1]))))


def _require_fresh_fit(trace, fold, device, comparison):
    if (trace['device'] != device or trace['route'] != 'refit' or trace['optimizer_steps'] < 1
            or tuple(trace['fit_rows']) != tuple(fold.fit.rows)
            or tuple(trace['epoch_validation']) != fold.epoch_validation):
        raise ValueError(f'{comparison} comparison requires a fresh fit on the declared device and TRAIN rows')


def _evaluate(fold, classes, spec, device, seed, learning_rate, batch_size):
    codec = LabelCodec(classes)
    _joint_roles(fold, codec)
    score = ImageInput(fold.score.rows, fold.score.features)
    result = _predict_branch(fold.fit, score, fold.epoch_validation, codec, spec, device=device, seed=seed,
                             learning_rate=learning_rate, batch_size=batch_size)
    _require_fresh_fit(result['training'], fold, device, 'Single')
    probabilities = _probabilities(result, tuple(score.rows), codec.classes)
    return {**result, **_metrics(_score_labels(fold.score, codec), probabilities)}


def _joint_roles(fold, codec):
    fit, score = integer_keys(fold.fit.rows), integer_keys(fold.score.rows)
    validation = set(integer_keys(fold.epoch_validation))
    if (fold.fit.dataset != fold.score.dataset or not fit or not score or len(set(fit)) != len(fit)
            or len(set(score)) != len(score) or set(fit).intersection(score)
            or not validation or len(validation) != len(fold.epoch_validation) or not validation < set(fit)):
        raise ValueError('Expected disjoint TRAIN fit and score rows, with epoch validation inside fit')
    targets = codec.encode(fold.fit.target)
    selection = np.isin(fit, fold.epoch_validation)
    classes = set(range(len(codec.classes)))
    if len(targets) != len(fit) or set(targets[selection]) != classes or set(targets[~selection]) != classes:
        raise ValueError('Both epoch selection roles must contain all frozen classes')


def _score_labels(score, codec):
    labels = codec.encode(score.target)
    if len(labels) != len(score.rows) or set(labels) != set(range(len(codec.classes))):
        raise ValueError('Score rows must contain all frozen classes and one label per object')
    return labels


def compare_joint(fold, classes, spec, *, device, seed, learning_rate, batch_size):
    """Pair two seed slots per representation on one frozen TRAIN fold."""
    codec = LabelCodec(classes)
    _joint_roles(fold, codec)
    if len(spec.wavelets) != len(METRICS):
        raise ValueError('Joint comparison requires equal recurrence and CWT input channels')
    score = ImageInput(fold.score.rows, fold.score.features)
    branches, predictions = {}, {}
    for name, branch_spec, branch_seed in (('recurrence_a', None, seed), ('cwt_a', spec, seed),
                                           ('recurrence_b', None, seed + 1), ('cwt_b', spec, seed + 1)):
        if device == 'cuda:0':
            torch.cuda.empty_cache()
        row = _predict_branch(fold.fit, score, fold.epoch_validation, codec, branch_spec, device=device,
                              seed=branch_seed, learning_rate=learning_rate, batch_size=batch_size)
        _require_fresh_fit(row['training'], fold, device, 'Joint')
        predictions[name] = _probabilities(row, tuple(score.rows), codec.classes)
        branches[name] = row
    capacity = {row['trainable_parameters'] for row in branches.values()}
    if len(capacity) != 1 or min(capacity) < 1 or len({row['image_shape'][0] for row in branches.values()}) != 1:
        raise ValueError('Joint controls must match trainable parameters and image channels per branch')

    labels = _score_labels(fold.score, codec)
    arms = dict(recurrence=('recurrence_a',), cwt=('cwt_b',), joint=('recurrence_a', 'cwt_b'),
                recurrence_pair=('recurrence_a', 'recurrence_b'), cwt_pair=('cwt_a', 'cwt_b'))
    results = {}
    for name, members in arms.items():
        started = perf_counter()
        values = (predictions[members[0]] if len(members) == 1
                  else (predictions[members[0]] + predictions[members[1]]) / 2)
        fusion_seconds = perf_counter() - started if len(members) == 2 else 0.
        results[name] = dict(branches=members, fusion_seconds=fusion_seconds,
                             trainable_parameters=sum(branches[member]['trainable_parameters'] for member in members),
                             probabilities=values.tolist(), **_metrics(labels, values))
    return dict(fit_keys=fold.fit.rows.tolist(), score_keys=score.rows.tolist(),
                epoch_validation_keys=fold.epoch_validation, branches=branches, results=results)


def _sealed_development(bundle, dataset):
    seal = read_record(bundle / 'seal.json')
    if seal.get('official_test_used') is not False or seal.get('protocol') != TSC_VERSION:
        raise ValueError('A compatible TRAIN-only classification bundle is required')
    records = tuple(row for row in seal['datasets'] if row['dataset'] == dataset)
    if len(records) != 1 or not dataset or Path(dataset).name != dataset or dataset in {'.', '..'}:
        raise ValueError('Expected one named dataset in the TRAIN bundle')
    checksum = records[0]['development']
    panel, receipt = read_development(bundle / dataset / 'development', checksum)
    if panel.dataset != dataset:
        raise ValueError('Development receipt names a different dataset than the TRAIN bundle')
    return panel, receipt, checksum


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), required=True)
    parser.add_argument('--joint', action='store_true', help='Compare mixed and same-representation CNN pairs')
    parser.add_argument('--fold-index', action='append', type=int, help='Zero-based TRAIN fold for --joint; repeatable')
    args = parser.parse_args(argv)
    if args.fold_index is not None and not args.joint:
        parser.error('--fold-index requires --joint')
    if args.output.exists():
        raise FileExistsError(args.output)
    panel, receipt, checksum = _sealed_development(args.bundle, args.dataset)
    classes = tuple(receipt['classes'])
    if not classes:
        raise ValueError('The CWT image comparison currently requires classification')
    folds = _folds(panel, receipt)
    frequencies = tuple(np.geomspace(.025, .25, num=12).tolist())
    policy = training_policy()
    rate, batch_size = policy.learning_rates[0], policy.batches[1]
    report = dict(dataset=panel.dataset, seed=args.seed, development_sha256=checksum, official_test_used=False,
                  frequencies=frequencies, training_policy=asdict(policy), learning_rate=rate, batch_size=batch_size)
    if args.joint:
        indices = tuple(range(len(folds))) if args.fold_index is None else tuple(args.fold_index)
        if not indices or len(set(indices)) != len(indices) or any(not 0 <= i < len(folds) for i in indices):
            raise ValueError('Expected distinct valid TRAIN fold indices')
        spec = ScalogramSpec(frequencies, WAVELETS)
        report.update(mode='joint', wavelets=spec.wavelets, device=args.device, classes=classes,
                      folds=[dict(fold_index=i, **compare_joint(folds[i], classes, spec, device=args.device,
                                                                seed=args.seed, learning_rate=rate, batch_size=batch_size))
                             for i in indices])
    else:
        results = {}
        for label, spec in (('recurrence', None), ('cwt_morlet', ScalogramSpec(frequencies)),
                            ('cwt_multifamily', ScalogramSpec(frequencies, WAVELETS))):
            if args.device == 'cuda:0':
                torch.cuda.empty_cache()
            results[label] = _evaluate(folds[0], classes, spec, args.device, args.seed, rate, batch_size)
        report['results'] = results
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_record(args.output, report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
