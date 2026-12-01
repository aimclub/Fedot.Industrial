"""Compare recurrence and one or multiple wavelet families with the same CNN."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss

from .data import read_development
from .execution import _folds, write_record
from .recurrence import RecurrenceTransform
from .scalogram import ScalogramNormalization, ScalogramSpec, scalograms
from .training import LabelCodec, NeuralClassifier, training_policy


class ScalogramClassifier(NeuralClassifier):
    def _features(self, features):
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 4 or x.shape[1:] != tuple(self.params['image_shape']) or not np.isfinite(x).all():
            raise ValueError('CNN expected the exact CWT image shape and finite inputs')
        return np.ascontiguousarray(x)


def _images(fold, spec):
    if spec is None:
        transform = RecurrenceTransform(True, *fold.fit.features.shape[1:])
        fit = transform.transform(fold.fit.features)
        score = transform.transform(fold.score.features)
        return fit, score, transform.layout.image_shape
    fit, score = scalograms(fold.fit, spec), scalograms(fold.score, spec)
    if fit.rows != tuple(fold.fit.rows) or score.rows != tuple(fold.score.rows):
        raise ValueError('The scalogram cannot change object order')
    validation = set(fold.epoch_validation)
    normalizer = ScalogramNormalization.fit(fit, tuple(row for row in fit.rows if row not in validation))
    return normalizer.transform(fit), normalizer.transform(score), fit.values.shape[1:]


def _evaluate(fold, classes, spec, device, seed, learning_rate, batch_size):
    prep = perf_counter()
    fit, score, image_shape = _images(fold, spec)
    prep_seconds = perf_counter() - prep
    codec = LabelCodec(classes)
    config = dict(channels=fold.fit.features.shape[1], length=fold.fit.features.shape[2], class_count=len(classes),
                  image_shape=image_shape, learning_rate=learning_rate, batch_size=batch_size, seed=seed,
                  device=device, fit_rows=tuple(map(int, fold.fit.rows)), epoch_validation=fold.epoch_validation)
    model_class = NeuralClassifier if spec is None else ScalogramClassifier
    model = model_class('cnn2d_classifier', config)
    cuda = device == 'cuda:0'
    if cuda:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    model.fit(config['fit_rows'], fit, codec.encode(fold.fit.target), config)
    probabilities = model.predict_proba(score)
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - started
    peak = torch.cuda.max_memory_reserved(device) / 1024**2 if cuda else None
    labels = codec.encode(fold.score.target)
    predictions = probabilities.argmax(axis=1)
    return dict(preparation_seconds=prep_seconds, training_and_prediction_seconds=elapsed, peak_reserved_mib=peak,
                image_shape=image_shape, input_bytes=fit.nbytes + score.nbytes, keys=fold.score.rows.tolist(),
                training=model.trace, accuracy=float(accuracy_score(labels, predictions)),
                balanced_accuracy=float(balanced_accuracy_score(labels, predictions)),
                log_loss=float(log_loss(labels, probabilities, labels=np.arange(len(classes)))),
                probabilities=probabilities.tolist())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', required=True, type=Path)
    parser.add_argument('--receipt-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    panel, receipt = read_development(args.development, args.receipt_sha256)
    classes = tuple(receipt['classes'])
    if not classes:
        raise ValueError('The CWT image comparison currently requires classification')
    fold = _folds(panel, receipt)[0]
    frequencies = tuple(np.geomspace(.025, .25, num=12).tolist())
    policy = training_policy()
    rate, batch_size = policy.learning_rates[0], policy.batches[1]
    results = {}
    for label, spec in (('recurrence', None), ('cwt_morlet', ScalogramSpec(frequencies)),
                        ('cwt_multifamily', ScalogramSpec(frequencies, ('morl', 'mexh', 'cmor1.5-1.0')))):
        if args.device == 'cuda:0':
            torch.cuda.empty_cache()
        results[label] = _evaluate(fold, classes, spec, args.device, args.seed, rate, batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_record(args.output, dict(dataset=panel.dataset, seed=args.seed, development_sha256=args.receipt_sha256,
                                   official_test_used=False, frequencies=frequencies, results=results))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
