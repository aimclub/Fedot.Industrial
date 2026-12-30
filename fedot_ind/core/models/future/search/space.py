"""Fold-specific FUTURE search space with stable v2 candidate identities."""

from dataclasses import replace
from itertools import islice, product
from typing import Iterable, Iterator, NamedTuple

from golem.core.optimisers.graph import OptGraph

from fedot_ind.core.optimizer.evaluation.preparation import PreparedEvaluationGraph, canonical_json

from ..enums import IntervalTokenizerKind as Tokenizer, IntervalTrainingMode as Mode
from ..interval_config import IntervalModelConfig
from ..interval_ssl import _validate_seed
from ..intervals import IntervalInputs
from . import graphs
from .parameters import SearchProfile, base_grids, excluded_layouts, search_parameters


class Candidate(NamedTuple):
    """Absolute index in the original 216, followed by non-default choices in role order."""

    base_ix: int
    params: tuple[str, ...] = ()


def _key(config):
    return config.tokenizer, config.family, config.mode, *graphs._context_flags(config).values()


_BASE = graphs.catalog()
_INDEX = {_key(base): i for i, base in enumerate(_BASE)}


class SearchSpace:
    """Build once from the fit rows of each TRAIN fold. No rows are retained.

    Args:
        fit_folds: Prepared fit-only prefixes or complete series, excluding checkpoint and query rows.
        seed: Same seed used to fit the encoder and generate edge masks.
        profile: 'base' for untuned records, 'joint' for prefixes with suffixes,
            or 'full_series' for classification without Hybrid.
    """

    def __init__(self, fit_folds: Iterable[IntervalInputs], *, seed: int = 42, profile=SearchProfile.joint):
        folds = tuple(fit_folds)
        if not folds or len({fold.signal.shape[1] for fold in folds}) != 1:
            raise ValueError("Expected TRAIN fit folds of the same length")
        if any(fold.signal.device.type != "cpu" for fold in folds):
            raise ValueError("FUTURE search expects CPU fit folds")
        self.seed = _validate_seed(seed)
        self.profile = SearchProfile(profile)
        self.excluded_layouts = excluded_layouts(folds, self.seed)
        parameters = () if self.profile is SearchProfile.base else tuple(search_parameters(folds, self.seed))
        self.grids = (*base_grids(self.profile, self.excluded_layouts), *(p.grid() for p in parameters))
        self._active = {}
        for ix, base in enumerate(_BASE):
            if base.tokenizer in self.excluded_layouts or (
                self.profile is SearchProfile.full_series and base.mode is Mode.hybrid
            ):
                continue
            self._active[ix] = tuple(
                p for op in graphs._operations(base).values() for p in parameters
                if p.operation == op and p.active(base)
            )

    def catalog(self) -> Iterator[Candidate]:
        """Yield all eligible defaults first, then expand each base lazily."""
        for ix in self._active:
            yield Candidate(ix)
        for ix, parameters in self._active.items():
            variants = product(*(p.aliases for p in parameters))
            for choices in islice(variants, 1, None):
                yield Candidate(ix, tuple(filter(None, choices)))

    def compile(self, graph: OptGraph) -> Candidate:
        """Validate every supplied value, then discard settings for disabled components."""
        nodes = graphs._nodes_by_role(graph)
        operations = {role: node.name for role, node in nodes.items()}
        values = {node.name: graphs._parameters(node, self.grids) for node in nodes.values()}
        base = graphs._decode(operations, {
            role: {k: v for k, v in values[name].items() if not k.startswith("hp_")}
            for role, name in operations.items()
        })
        ix = _INDEX[_key(base)]
        params = (values[p.operation][p.parameter] for p in self._active[ix])
        return Candidate(ix, tuple(filter(None, params)))

    def _settings(self, candidate):
        ix = candidate.base_ix
        if type(ix) is not int or ix not in self._active:
            raise ValueError("Unavailable FUTURE base candidate")
        settings = []
        for param in self._active[ix]:
            selected = next(((k, v) for k, v in param.choices if k in candidate.params), ("", None))
            settings.append((param, *selected))
        if tuple(alias for _, alias, _ in settings if alias) != candidate.params:
            raise ValueError("Expected active FUTURE parameters in canonical order")
        return settings

    def config(self, candidate: Candidate) -> IntervalModelConfig:
        """Materialize the model recipe with the same seed as the rank check."""
        settings = self._settings(candidate)
        options = _BASE[candidate.base_ix].to_dict()
        options["seed"] = self.seed
        for param, alias, value in settings:
            if alias:
                for data, key in param.fields(options):
                    data[key] = value
        return IntervalModelConfig.from_dict(options)

    def graph(self, candidate: Candidate) -> OptGraph:
        settings = self._settings(candidate)
        graph = graphs._build_graph(_BASE[candidate.base_ix])
        nodes = {node.name: node for node in graph.nodes}
        for param, alias, _ in settings:
            nodes[param.operation].content["params"][param.parameter] = alias
        return graph

    def from_graph(self, graph: OptGraph) -> IntervalModelConfig:
        return self.config(self.compile(graph))

    def to_graph(self, config: IntervalModelConfig) -> OptGraph:
        """Encode only settings that can be restored exactly in this space."""
        ix = _INDEX[_key(config)]
        if ix not in self._active:
            raise ValueError("Unavailable FUTURE tokenizer or training mode")
        options = config.to_dict()
        params = tuple(filter(None, (p.selected(options) for p in self._active[ix])))
        graph = self.graph(Candidate(ix, params))
        restored = self.from_graph(graph)
        if config != restored:
            lost = graphs._changed_fields(options, restored.to_dict())
            raise ValueError(f"Unsupported fields in FUTURE search configuration: {', '.join(lost)}")
        return graph

    def prepare(self, graph: OptGraph) -> PreparedEvaluationGraph:
        candidate = self.compile(graph)
        record = graphs._record(_BASE[candidate.base_ix])
        if self.profile is not SearchProfile.base:
            record.update(base_ix=candidate.base_ix, params=list(candidate.params))
        return PreparedEvaluationGraph(self.graph(candidate), canonical_json(record))

    def _valid(self, graph):
        try:
            self.compile(graph)
        except ValueError:
            return False
        return True

    def verifier(self):
        """Use the local C1 capabilities with this space's restricted parameter grids."""
        return graphs.graph_verifier(candidate_check=self._valid)

    def starting_graphs(self) -> tuple[OptGraph, ...]:
        """Adapt only the six initial seeds. Explicit unavailable proposals remain invalid."""
        initial = []
        for graph in graphs.starting_graphs():
            base = graphs.from_graph(graph)
            if self.profile is SearchProfile.full_series and base.mode is Mode.hybrid:
                base = replace(base, mode=Mode.values)
            if base.tokenizer in self.excluded_layouts:
                base = replace(base, tokenizer=Tokenizer.hydra)
            initial.append(_INDEX[_key(base)])
        # Two unavailable SVD seeds can collapse to one random projection.
        plain = (Tokenizer.hydra, Tokenizer.hydra_lags, Tokenizer.lags)
        fallback = (
            ix for ix in self._active
            if _BASE[ix].mode is Mode.values and _BASE[ix].tokenizer in plain
        )
        unique = dict.fromkeys([*initial, *fallback])
        return tuple(self.graph(Candidate(ix)) for ix in islice(unique, len(initial)))
