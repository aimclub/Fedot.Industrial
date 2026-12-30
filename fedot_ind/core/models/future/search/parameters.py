"""Conditional FUTURE v2 grids derived exclusively from TRAIN fit subsets."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np

from fedot_ind.core.optimizer.search_policy import ParameterGrid

from .._interval_masks import _edge_patterns
from ..enums import IntervalFusionMethod as Fusion, IntervalTokenizerKind as Tokenizer, IntervalTrainingMode as Mode
from ..interval_config import IntervalModelConfig
from ..interval_ssl_config import IntervalSSLConfig
from ..intervals import INTERVAL_COUNT
from ..local_tokens import InsufficientSVDRank, LocalTokenizer, _TOKENIZERS
from . import graphs


class SearchProfile(str, Enum):
    """Base representations, joint prefix tuning or full-series classification."""

    base = "base"
    joint = "joint"
    full_series = "full_series"


def _always(base):
    return True


def _ssl_enabled(base):
    return base.mode is not Mode.initial


def _mtf_enabled(base):
    return base.mtf_states is not None


def _gaf_enabled(base):
    return base.gaf_bins is not None


@dataclass(frozen=True)
class SearchParameter:
    """One mutation in the v2 graph and its effect on the serialized model config.

    A choice pairs a stable v2 alias with the scalar written to all target fields.
    The empty alias always keeps the base settings.
    """

    operation: str
    name: str
    target: str | tuple[str, ...]
    choices: tuple[tuple[str, float | int | bool], ...]
    active: Callable[[IntervalModelConfig], bool] = _always

    @property
    def parameter(self):
        return "hp_" + self.name

    @property
    def aliases(self):
        return ("", *(alias for alias, _ in self.choices))

    def grid(self):
        return ParameterGrid(self.operation, self.parameter, self.aliases)

    def fields(self, options):
        """Resolve the same field paths when reading and writing IntervalModelConfig.to_dict()."""
        paths = (self.target,) if isinstance(self.target, str) else self.target
        for path in paths:
            group, _, field = path.rpartition(".")
            yield (options[group] if group else options), field

    def selected(self, options):
        for alias, value in self.choices:
            if all(data.get(key) == value for data, key in self.fields(options)):
                return alias
        return ""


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


def search_parameters(folds, seed):
    """Declare active options in the order used by v2 parameter mutations."""
    source = graphs._SOURCE
    yield SearchParameter(source, "lr", "ssl_config.learning_rate", (("lower_lr", 0.0005),), _ssl_enabled)

    largest = max(len(f.signal) for f in folds)
    sizes = [n for n in (32, 16) if largest > n]
    if 8 < largest <= 16:
        sizes.append(8)
    if sizes:
        batches = tuple((f"batch{n}", n) for n in sizes)
        yield SearchParameter(source, "batch", "ssl_config.batch_size", batches, _ssl_enabled)

    length = folds[0].signal.shape[1]
    spans = [row[row >= 0].numpy() for row in folds[0].indices]
    fraction = 0.20
    default = _edge_patterns(spans, length, IntervalSSLConfig(), seed)
    lighter = _edge_patterns(spans, length, IntervalSSLConfig(mask_fraction=fraction), seed)
    if not np.array_equal(default, lighter):
        yield SearchParameter(source, "mask", "ssl_config.mask_fraction", (("lighter_mask", fraction),), _ssl_enabled)

    if length > 2 * INTERVAL_COUNT:
        caps = (("compact_lags", 2),)
        if length > 4 * INTERVAL_COUNT:
            caps += (("lags4", 4),)
        for kind in (Tokenizer.lags, Tokenizer.hydra_lags):
            yield SearchParameter(graphs._TOKEN_NODES[kind][0], "lags", "max_lags", caps)

    context = graphs._CONTEXT
    yield SearchParameter(context, "mtf", "mtf_states", (("fine_mtf", 6), ("mtf8", 8)), _mtf_enabled)
    yield SearchParameter(context, "gaf", "gaf_bins", (("coarse_gaf", 4),), _gaf_enabled)

    film = graphs._FUSION_NODES[Fusion.film]
    yield SearchParameter(film, "film_scale", ("fusion_options.gamma_scale", "fusion_options.beta_scale"),
                          (("film_scale", 0.25),))
    yield SearchParameter(film, "film_mlp", ("fusion_options.context_hidden_dim", "fusion_options.film_hidden_dim"),
                          (("film_mlp", 64),))
    yield SearchParameter(film, "dropout", "fusion_options.dropout", (("lower_dropout", 0.1),), _ssl_enabled)

    residual = graphs._FUSION_NODES[Fusion.residual]
    yield SearchParameter(residual, "res_scalar", "fusion_options.alpha_is_vector", (("res_scalar", False),))
    yield SearchParameter(residual, "res_mlp", ("fusion_options.context_hidden_dim", "fusion_options.delta_hidden_dim"),
                          (("res_mlp", 64),))
    yield SearchParameter(residual, "dropout", "fusion_options.dropout", (("lower_dropout", 0.1),), _ssl_enabled)

    bottleneck = graphs._FUSION_NODES[Fusion.bottleneck]
    yield SearchParameter(bottleneck, "attention_heads", "fusion_options.num_heads", (("attention_heads", 2),))
    yield SearchParameter(bottleneck, "attention_ffn", "fusion_options.mlp_ratio", (("attention_ffn", 2.0),))
    yield SearchParameter(bottleneck, "dropout", "fusion_options.dropout", (("attention_dropout", 0.2),), _ssl_enabled)


def base_grids(profile, excluded):
    for grid in graphs.GRIDS:
        if grid.parameter == "mode" and profile is SearchProfile.full_series:
            grid = replace(grid, values=tuple(v for v in grid.values if v != Mode.hybrid))
        if grid.parameter == "layout":
            grid = replace(grid, values=tuple(v for v in grid.values if v not in excluded))
        yield grid
