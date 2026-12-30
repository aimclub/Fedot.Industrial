"""Conditional FUTURE v2 profiles and coordinator-side proposal filtering."""

import json
from dataclasses import replace

import pytest
import torch

from fedot_ind.core.models.future.intervals import prepare_intervals
from fedot_ind.core.models.future.local_tokens import InsufficientSVDRank, LocalTokenizer
from fedot_ind.core.models.future.search import graphs, space as search_space
from fedot_ind.core.models.future.search.admission import SearchAdmission
from fedot_ind.core.models.future.search.parameters import SearchParameter, _ssl_enabled
from fedot_ind.core.models.future.search.space import Candidate, SearchSpace
from fedot_ind.core.optimizer.search_policy.parameters import BoundedParameterMutation


def _fold(rows=11, length=384):
    x = torch.arange(rows * length, dtype=torch.float32).view(rows, length)
    return prepare_intervals(x, torch.ones_like(x, dtype=torch.bool))


@pytest.fixture
def space(monkeypatch):
    # SVD fitting is covered separately. The catalog tests do not require aeon.
    monkeypatch.setattr(LocalTokenizer, "fit", lambda self, inputs, seed: self)
    return SearchSpace([_fold()])


def _params(graph, op):
    return next(n for n in graph.nodes if n.name == "future_" + op).parameters


def test_one_declaration_adds_an_optional_ssl_parameter(space, monkeypatch):
    # Exercise an extension without adding it to the historical grids.
    extra = SearchParameter(
        graphs._SOURCE, "weight_decay", "ssl_config.weight_decay",
        (("weak_decay", 1e-5), ("strong_decay", 1e-3)), active=_ssl_enabled,
    )
    original = search_space.search_parameters

    def extended(folds, seed):
        yield from original(folds, seed)
        yield extra

    monkeypatch.setattr(search_space, "search_parameters", extended)
    tuned = SearchSpace([_fold()])
    assert tuned.grids == (*space.grids, extra.grid())
    initial, values, *_ = tuned.starting_graphs()
    _params(initial, "observed_series")["hp_weight_decay"] = "strong_decay"
    assert tuned.compile(initial) == Candidate(0)
    for alias, value in extra.choices:
        _params(values, "observed_series")["hp_weight_decay"] = alias
        config = tuned.from_graph(values)
        assert config.ssl_config.weight_decay == value
        assert tuned.compile(tuned.to_graph(config)) == Candidate(162, (alias,))
        assert not space.verifier()(values)


def test_active_parameters_have_unambiguous_aliases_and_targets(space):
    # Different operations can reuse aliases only if they cannot be active together.
    for parameters in space._active.values():
        aliases = [name for p in parameters for name, _ in p.choices]
        targets = [path for p in parameters for path in ((p.target,) if isinstance(p.target, str) else p.target)]
        assert len(aliases) == len(set(aliases))
        assert len(targets) == len(set(targets))


def test_joint_catalog_order_and_active_parameters(space):
    catalog = list(space.catalog())
    assert len(catalog) == len(set(catalog)) == 47520
    assert catalog[:216] == [Candidate(i) for i in range(216)]
    # BeetleFly, first joint TRAIN fold in v2. Includes both coupled FiLM settings.
    candidate = catalog[21519]
    assert candidate == Candidate(151, (
        "lower_lr", "batch8", "lighter_mask", "lags4", "mtf8", "coarse_gaf",
        "film_scale", "film_mlp", "lower_dropout",
    ))
    graph = space.graph(candidate)
    assert space.verifier()(graph)
    config = space.from_graph(graph)
    assert config.context_options == dict(max_lags=4, mtf_states=8, gaf_bins=4)
    assert config.fusion_options == dict(
        gamma_scale=0.25, beta_scale=0.25, context_hidden_dim=64, film_hidden_dim=64, dropout=0.1,
    )
    assert config.ssl_config.learning_rate == 0.0005
    assert config.ssl_config.batch_size == 8
    assert config.ssl_config.mask_fraction == 0.2
    assert space.compile(space.to_graph(config)) == candidate
    snapshot = space.prepare(graph)
    assert json.loads(snapshot.configuration_json)["params"] == list(candidate.params)
    _params(graph, "context_optional")["hp_mtf"] = "fine_mtf"
    assert space.prepare(graph).configuration_id != snapshot.configuration_id
    assert space.from_graph(graph).mtf_states == 6
    assert space.compile(snapshot.graph) == candidate


@pytest.mark.parametrize("ix,params,options", [
    (203, ("res_scalar", "res_mlp"), dict(alpha_is_vector=False, context_hidden_dim=64, delta_hidden_dim=64)),
    (143, ("attention_heads", "attention_ffn", "attention_dropout"), dict(num_heads=2, mlp_ratio=2., dropout=0.2)),
])
def test_family_specific_options(space, ix, params, options):
    candidate = Candidate(ix, params)
    config = space.config(candidate)
    assert config.fusion_options == options
    assert space.compile(space.to_graph(config)) == candidate


def test_profiles_preserve_distinct_v2_records(space):
    base = SearchSpace([_fold()], profile="base")
    graph = graphs.starting_graphs()[0]
    assert base.grids == graphs.GRIDS
    assert list(base.catalog()) == [Candidate(i) for i in range(216)]
    assert base.prepare(graph).configuration_id == graphs.prepare(graph).configuration_id
    record = json.loads(space.prepare(graph).configuration_json)
    assert record == dict(json.loads(graphs.prepare(graph).configuration_json), base_ix=0, params=[])


def test_rank_failure_only_removes_affected_layouts_and_preserves_absolute_indices(monkeypatch):
    seen = []

    def fit(self, inputs, seed):
        seen.append((self.kind, len(inputs.signal), seed))
        if len(inputs.signal) == 8:
            raise InsufficientSVDRank("rank 127")

    monkeypatch.setattr(LocalTokenizer, "fit", fit)
    space = SearchSpace([_fold(9, 345), _fold(8, 345)], profile="full_series", seed=17)
    assert seen == [(kind, rows, 17) for kind in ("rotate", "unit") for rows in (9, 8)]
    assert space.excluded_layouts == {k: dict(fold=2, fit_rows=8, reason="rank 127") for k in ("rotate", "unit")}
    catalog = list(space.catalog())
    assert len(catalog) == len(set(catalog)) == 19584
    assert [catalog.index(space.compile(g)) for g in space.starting_graphs()] == [0, 62, 89, 40, 20, 8]
    assert len([c for c in catalog if not c.params]) == 96
    assert space.config(catalog[20]).seed == 17
    assert all(v not in ("rotate", "unit", "hybrid") for g in space.grids for v in g.values)
    for ix in (120, 140):
        assert not space.verifier()(graphs.to_graph(graphs.catalog()[ix]))
        with pytest.raises(ValueError, match="Unavailable"):
            space.graph(Candidate(ix))


def test_full_series_excludes_hybrid_even_with_full_rank(space):
    full = SearchSpace([_fold(12, 512)], profile="full_series")
    catalog = list(full.catalog())
    assert len(catalog) == 24480
    assert [catalog.index(full.compile(g)) for g in full.starting_graphs()] == [0, 110, 137, 88, 92, 36]
    assert not full.verifier()(graphs.starting_graphs()[4])


def test_unrelated_fit_errors_propagate(monkeypatch):
    def fail(*args):
        raise ValueError("invalid features")

    monkeypatch.setattr(LocalTokenizer, "fit", fail)
    with pytest.raises(ValueError, match="invalid features"):
        SearchSpace([_fold()])


@pytest.mark.parametrize("rows,length,batches,lags", [
    (8, 4, None, None), (16, 32, ("", "batch8"), None),
    (32, 64, ("", "batch16"), ("", "compact_lags")),
    (33, 65, ("", "batch32", "batch16"), ("", "compact_lags", "lags4")),
])
def test_grids_follow_effective_fit_size_and_span(space, rows, length, batches, lags):
    current = SearchSpace([_fold(8, length), _fold(rows, length)])
    grids = {g.parameter: g.values for g in current.grids}
    assert grids.get("hp_batch") == batches
    assert grids.get("hp_lags") == lags
    if length == 4:
        assert "hp_mask" not in grids


def test_inactive_choices_collapse_but_unsupported_values_fail(space):
    graph = space.starting_graphs()[0]
    original = space.prepare(graph)
    _params(graph, "context_optional").update(hp_mtf="mtf8", hp_gaf="coarse_gaf")
    _params(graph, "observed_series").update(hp_lr="lower_lr", hp_batch="batch8", hp_mask="lighter_mask")
    _params(graph, "fusion_film")["hp_dropout"] = "lower_dropout"
    assert space.prepare(graph).configuration_id == original.configuration_id
    assert space.compile(graph) == Candidate(0)
    _params(graph, "context_optional")["hp_mtf"] = "unknown"
    assert not space.verifier()(graph)
    admission = SearchAdmission(space, 1)
    assert admission.reason(graph) == "invalid_graph"
    assert admission.reserve(graph) is None


def test_invalid_or_unrepresentable_choices_are_not_silently_lost(space):
    for params in (("mtf8",), ("film_mlp", "film_scale"), ("film_mlp", "film_mlp"), ("res_scalar",)):
        with pytest.raises(ValueError, match="canonical order"):
            space.config(Candidate(0, params))
    config = space.config(Candidate(0))
    for changes, field in ((dict(mtf_states=5), "mtf_states"), (dict(seed=17), "seed"),
                           (dict(fusion_options={"gamma_scale": 0.25}), "gamma_scale")):
        with pytest.raises(ValueError, match=field):
            space.to_graph(replace(config, **changes))


def test_pending_failed_and_completed_reservations(space):
    initial, values, other, _, hybrid, _ = space.starting_graphs()
    admission = SearchAdmission(space, 2, ssl_quota=1)
    assert admission.eligible(values) and admission.eligible(values)
    key = admission.reserve(values)
    assert admission.reason(values) == "already_queued"
    assert admission.reason(hybrid) == "ssl_quota"
    assert admission.reserve(hybrid) is None
    admission.finish(key, success=False)
    admission.finish(admission.reserve(hybrid), success=True)
    assert admission.reason(hybrid) == "already_evaluated"
    assert admission.reason(values) == "ssl_quota"
    key = admission.reserve(initial)
    assert admission.reason(other) == "candidate_budget"
    admission.finish(key, success=True)
    _params(initial, "context_optional")["hp_mtf"] = "mtf8"
    assert admission.reason(initial) == "already_evaluated"


def test_historical_quota_and_unrestricted_budget(space):
    base = SearchSpace([_fold()], profile="base")
    balanced = SearchAdmission(base, 16, ssl_quota=8)
    free = SearchAdmission(base, 16)
    for ix in range(8):
        for gate in (balanced, free):
            gate.finish(gate.reserve(base.graph(Candidate(ix))), success=True)
    ninth = base.graph(Candidate(8))
    assert balanced.reason(ninth) == "non_ssl_quota"
    assert free.eligible(ninth)
    for ix in range(16, 24):
        balanced.finish(balanced.reserve(base.graph(Candidate(ix))), success=True)
    assert balanced.reason(ninth) == "candidate_budget"


def test_parameter_mutation_skips_inactive_and_quota_blocked_proposals(space):
    graph, _, other, *_ = space.starting_graphs()
    admission = SearchAdmission(space, 2, ssl_quota=1)
    admission.finish(admission.reserve(graph), success=True)
    assert admission.reason(other) == "non_ssl_quota"
    inactive = tuple(g for g in space.grids if g.parameter == "hp_mtf")
    assert not BoundedParameterMutation(inactive, admission.eligible).has_candidates(graph)
    change = BoundedParameterMutation(space.grids, admission.eligible)
    assert change.has_candidates(graph)
    assert space.from_graph(change(graph)).mode in ("values", "hybrid")
    assert space.from_graph(graph).mode == "initial"
