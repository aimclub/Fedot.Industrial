"""Weights-only inference checkpoints for one interval encoder and its fitted heads."""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier
from sklearn.neighbors import NearestCentroid
from sklearn.preprocessing import LabelBinarizer, StandardScaler

from fedot_ind.core.multimodal.data_bundle import MultimodalDataBundle
from fedot_ind.core.multimodal.enums import MultimodalModality

from ._hydra import SCALES
from .enums import IntervalClassifierHead as Head
from .interval_classification import IntervalClassifier, _PoolClassifier
from .interval_config import IntervalModelConfig
from .interval_forecasting import IntervalForecaster
from .interval_fusion import IntervalContextFusion
from .interval_readout import IntervalFeatures
from .interval_ssl import IntervalFit
from .intervals import GRID_LENGTH, INTERVAL_COUNT
from .local_tokens import LocalTokenizer

_SCHEMA = 2
_GRID = (INTERVAL_COUNT, GRID_LENGTH, SCALES)
_FIXED_CLASSIFIERS = {
    Head.ridge: RidgeClassifier,
    Head.logistic: LogisticRegression,
    Head.centroid: NearestCentroid,
}


def _fixed_state(head):
    # Only inference parameters cross the boundary. Exclude CV paths and training scores.
    scalers = [(torch.from_numpy(s.mean_), torch.from_numpy(s.scale_)) for s in head.features.scalers]
    if isinstance(head.model, NearestCentroid):
        return dict(scalers=scalers, centroids=torch.from_numpy(head.model.centroids_))
    return dict(scalers=scalers, coef=torch.as_tensor(head.model.coef_), bias=torch.as_tensor(head.model.intercept_))


def _restore_fixed(state, readout, shape, model):
    scalers = []
    for mean, scale in state["scalers"]:
        scaler = StandardScaler()
        scaler.mean_, scaler.scale_ = mean.numpy(), scale.numpy()
        scaler.n_features_in_ = len(mean)
        scalers.append(scaler)
    model.n_features_in_ = sum(s.n_features_in_ for s in scalers)
    if isinstance(model, NearestCentroid):
        model.centroids_ = state["centroids"].numpy()
    else:
        model.coef_, model.intercept_ = state["coef"].numpy(), state["bias"].numpy()
    return IntervalFeatures(readout, tuple(scalers), shape)


def _classifier_state(head):
    classes = head.classes
    # tolist() can retain NumPy scalars, while object arrays store pointers in their raw bytes.
    if classes.dtype.hasobject:
        labels = [label.item() if isinstance(label, np.generic) else label for label in classes]
    else:
        labels = classes.tobytes()
    state = dict(classes=labels, dtype=classes.dtype.str, norm=float(head.norm))
    if head.features is not None:
        state.update(_fixed_state(head))
    elif head.model is not None:
        state["pool"] = head.model.state_dict()
    return state


def _restore_classifier(state, config, shape):
    labels = state["classes"]
    if isinstance(labels, bytes):
        classes = np.frombuffer(labels, dtype=state["dtype"]).copy()
    else:  # Version 1 and object labels.
        classes = np.asarray(labels, dtype=state["dtype"])
    readout = config.classification_readout
    if len(classes) == 1:
        return IntervalClassifier(shape, classes, None)
    if config.classifier_head is Head.linear:
        center = state["pool"]["center"]
        model = _PoolClassifier(center.new_zeros(1, 1, shape[-1]), len(classes), readout).to(center)
        model.load_state_dict(state["pool"])
        return IntervalClassifier(shape, classes, model.eval())
    model = _FIXED_CLASSIFIERS[config.classifier_head]()
    if config.classifier_head is Head.ridge:
        # sklearn's RidgeClassifier reads classes_ through its label binarizer.
        model._label_binarizer = LabelBinarizer(neg_label=-1).fit(classes)
    else:
        model.classes_ = classes
    features = _restore_fixed(state, readout, shape, model)
    return IntervalClassifier(shape, classes, model, features, state["norm"])


def save_checkpoint(model, path):
    encoder = model.encoder
    state = dict(
        schema=_SCHEMA, grid=_GRID, config=model.config.to_dict(),
        prefix_length=model.prefix_length, horizon=model.horizon,
        layout=[(key.value, tuple(shape)) for key, shape in encoder.fusion.layout],
        tokenizer=encoder.tokenizer.state_dict(), fusion=encoder.fusion.state_dict(),
        best_epoch=encoder.best_epoch, validation_losses=encoder.validation_losses,
        classifier=None if model.classifier is None else _classifier_state(model.classifier),
        forecaster=None if model.forecaster is None else _fixed_state(model.forecaster),
    )
    torch.save(state, path)


def load_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["schema"] not in (1, _SCHEMA) or state["grid"] != _GRID:
        raise ValueError("Incompatible FUTURE interval checkpoint schema or grid")
    if state["classifier"] is None and state["forecaster"] is None:
        raise ValueError("Expected at least one fitted task head")
    horizon = None if state["forecaster"] is None else state["forecaster"]["coef"].shape[0]
    if state["horizon"] != horizon:
        raise ValueError("Inconsistent checkpoint horizon")
    config = IntervalModelConfig.from_dict(state["config"])
    tokenizer = LocalTokenizer(config.tokenizer)
    tokenizer.load_state_dict(state["tokenizer"], assign=True)
    if not tokenizer.is_fitted:
        raise ValueError("Expected a fitted tokenizer")
    dtype = state["fusion"]["projections.0.weight"].dtype
    streams = {MultimodalModality(key): torch.zeros(1, *shape, dtype=dtype) for key, shape in state["layout"]}
    shape = streams[MultimodalModality.raw].shape[1:]
    with torch.random.fork_rng(devices=[]):
        fusion = IntervalContextFusion(MultimodalDataBundle(streams), config.family, **config.fusion_options)
        fusion.load_state_dict(state["fusion"])
        encoder = IntervalFit(tokenizer, fusion.eval().requires_grad_(False), state["best_epoch"],
                              state["validation_losses"])
        classifier = forecaster = None
        if state["classifier"] is not None:
            classifier = _restore_classifier(state["classifier"], config, shape)
        if state["forecaster"] is not None:
            model = Ridge()
            features = _restore_fixed(state["forecaster"], config.forecast_readout, shape, model)
            forecaster = IntervalForecaster(config.protocol, features, model)
    return dict(config=config, encoder=encoder, prefix_length=state["prefix_length"],
                classifier=classifier, forecaster=forecaster)
