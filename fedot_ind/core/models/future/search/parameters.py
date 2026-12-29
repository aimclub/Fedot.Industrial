"""Conditional FUTURE v2 grids derived exclusively from TRAIN fit subsets."""

from dataclasses import replace
from enum import Enum

import numpy as np

from fedot_ind.core.optimizer.search_policy import ParameterGrid

from .._interval_masks import _edge_patterns
from ..enums import IntervalFusionMethod as Fusion, IntervalTokenizerKind as Tokenizer, IntervalTrainingMode as Mode
from ..interval_ssl_config import IntervalSSLConfig
from ..intervals import INTERVAL_COUNT
from ..local_tokens import InsufficientSVDRank, LocalTokenizer, _TOKENIZERS
from . import graphs


class SearchProfile(str, Enum):
    """Base representations, joint prefix tuning or full-series classification."""

    base = "base"
    joint = "joint"
    full_series = "full_series"


# Names and order are part of the v2 evaluation records. One choice may change two coupled fields.
_FUSION = {
    Fusion.film: {
        "film_scale": dict(gamma_scale=0.25, beta_scale=0.25),
        "film_mlp": dict(context_hidden_dim=64, film_hidden_dim=64),
    },
    Fusion.residual: {
        "res_scalar": dict(alpha_is_vector=False),
        "res_mlp": dict(context_hidden_dim=64, delta_hidden_dim=64),
    },
    Fusion.bottleneck: {
        "attention_heads": dict(num_heads=2),
        "attention_ffn": dict(mlp_ratio=2.0),
    },
}
_DROPOUT = {
    Fusion.film: ("lower_dropout", 0.1),
    Fusion.residual: ("lower_dropout", 0.1),
    Fusion.bottleneck: ("attention_dropout", 0.2),
}
_SSL = {
    "lower_lr": dict(learning_rate=0.0005),
    "lighter_mask": dict(mask_fraction=0.20),
    **{f"batch{n}": dict(batch_size=n) for n in (32, 16, 8)},
}
_CONTEXT = {
    "compact_lags": dict(max_lags=2), "lags4": dict(max_lags=4),
    "fine_mtf": dict(mtf_states=6), "mtf8": dict(mtf_states=8), "coarse_gaf": dict(gaf_bins=4),
}


def _change(family, name):
    if name in _SSL:
        return "ssl_config", _SSL[name]
    if name in _CONTEXT:
        return "context_options", _CONTEXT[name]
    dropout, rate = _DROPOUT[family]
    options = dict(dropout=rate) if name == dropout else _FUSION[family][name]
    return "fusion_options", options


def apply_choices(base, choices):
    """Resolve active v2 aliases into the model's typed options."""
    options = dict(ssl_config={}, fusion_options={}, context_options={})
    for name in choices:
        group, fields = _change(base.family, name)
        options[group].update(fields)
    ssl = replace(base.ssl_config, **options["ssl_config"])
    return replace(base, ssl_config=ssl, fusion_options=options["fusion_options"], **options["context_options"])


def matches(config, name):
    group, fields = _change(config.family, name)
    options = getattr(config, group)
    if group == "ssl_config":
        options = vars(options)
    return all(options.get(key) == value for key, value in fields.items())


def excluded_layouts(folds, seed):
    """Only numerical rank failure makes a projection unavailable. Propagate other fit errors."""
    excluded = {}
    for kind, spec in _TOKENIZERS.items():
        if not spec.rotated_svd:
            continue
        for i, inputs in enumerate(folds, 1):
            try:
                LocalTokenizer(kind).fit(inputs, seed)
            except InsufficientSVDRank as error:
                excluded[kind.value] = dict(fold=i, fit_rows=len(inputs.signal), reason=str(error))
                break
    return excluded


def _extra_grids(folds, seed):
    def grid(operation, name, *choices):
        return ParameterGrid(operation, "hp_" + name, ("", *choices))

    yield grid(graphs._SOURCE, "lr", "lower_lr")
    largest = max(len(f.signal) for f in folds)
    sizes = [n for n in (32, 16) if largest > n]
    if 8 < largest <= 16:
        sizes.append(8)
    if sizes:
        yield grid(graphs._SOURCE, "batch", *(f"batch{n}" for n in sizes))

    length = folds[0].signal.shape[1]
    spans = [row[row >= 0].numpy() for row in folds[0].indices]
    default = _edge_patterns(spans, length, IntervalSSLConfig(), seed)
    lighter = _edge_patterns(spans, length, IntervalSSLConfig(**_SSL["lighter_mask"]), seed)
    if not np.array_equal(default, lighter):
        yield grid(graphs._SOURCE, "mask", "lighter_mask")

    if length > 2 * INTERVAL_COUNT:
        caps = ("compact_lags", "lags4") if length > 4 * INTERVAL_COUNT else ("compact_lags",)
        for kind in (Tokenizer.lags, Tokenizer.hydra_lags):
            yield grid(graphs._TOKEN_NODES[kind][0], "lags", *caps)
    yield grid(graphs._CONTEXT, "mtf", "fine_mtf", "mtf8")
    yield grid(graphs._CONTEXT, "gaf", "coarse_gaf")
    for family, variants in _FUSION.items():
        op = graphs._FUSION_NODES[family]
        for name in variants:
            yield grid(op, name, name)
        yield grid(op, "dropout", _DROPOUT[family][0])


def parameter_grids(folds, seed, profile, excluded):
    for grid in graphs.GRIDS:
        if grid.parameter == "mode" and profile is SearchProfile.full_series:
            grid = replace(grid, values=tuple(v for v in grid.values if v != Mode.hybrid))
        if grid.parameter == "layout":
            grid = replace(grid, values=tuple(v for v in grid.values if v not in excluded))
        yield grid
    if profile is not SearchProfile.base:
        yield from _extra_grids(folds, seed)


def active(grid, base):
    if grid.parameter in ("hp_lr", "hp_batch", "hp_mask", "hp_dropout"):
        return base.mode is not Mode.initial
    if grid.parameter in ("hp_mtf", "hp_gaf"):
        return graphs._context_flags(base)[grid.parameter[3:]]
    return True
