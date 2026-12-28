"""FUTURE interval training, independent of benchmark data and the optional Hydra bank."""

import pytest
import torch

from fedot_ind.core.models.future import interval_ssl as ssl
from fedot_ind.core.models.future._interval_masks import make_masks
from fedot_ind.core.models.future.enums import IntervalMasking, IntervalTokenizerKind, IntervalTrainingMode
from fedot_ind.core.models.future.interval_ssl import IntervalSSLConfig
from fedot_ind.core.models.future.intervals import prepare_intervals
from fedot_ind.core.models.future.local_tokens import LocalTokenizer


@pytest.fixture
def data():
    x = torch.randn(8, 61, generator=torch.Generator().manual_seed(8))
    return x, torch.ones_like(x, dtype=torch.bool)


def test_edge_draws_match_v2_including_rng_between_views(data):
    x, visible = data
    indices = prepare_intervals(x, visible).indices
    train, valid = make_masks(indices, visible[:6], visible[6:], IntervalSSLConfig(), 42)
    assert [v[0].nonzero().flatten().tolist() for v in [*train, valid]] == [
        [0, 4, 11, 15, 19, 30, 34, 46, 57],
        [3, 14, 26, 41, 45, 49, 56, 60],
        [3, 18, 26, 37, 45, 49, 56, 60],
        [3, 18, 26, 37, 45, 49, 56, 60],
    ]
    _, other = make_masks(indices, visible[:3], visible[6:], IntervalSSLConfig(masking="edge"), 42)
    assert valid.equal(other)


@pytest.mark.parametrize(("length", "fraction"), [(37, 0.25), (2, 0.99)])
def test_short_edge_masks_leave_context_even_without_a_matching_whole_interval(length, fraction):
    x = torch.zeros(20, length)
    visible = torch.ones_like(x, dtype=torch.bool)
    config = IntervalSSLConfig(mask_fraction=fraction)
    masks, valid = make_masks(prepare_intervals(x, visible).indices, visible[:18], visible[18:], config, 42)
    for mask in [*masks, valid]:
        assert mask.any(1).all() and (~mask).any(1).all()


def test_only_hidden_observations_reach_loss_and_none_reach_inputs(data):
    x, visible = data
    visible[:, ::3] = False
    x[~visible] = torch.nan
    indices = prepare_intervals(x, visible).indices
    config = IntervalSSLConfig(masking="observed")
    masks, valid = make_masks(indices, visible[:6], visible[6:], config, 17)
    hidden = torch.cat([masks[0], valid])
    assert not (hidden & ~visible).any()
    assert (hidden.sum(1) == 10).all()

    def encode(values):
        return ssl._masked_view(values, visible, hidden, LocalTokenizer("lags"), dict(mtf_states=4, gaf_bins=8))

    a, b = encode(x), encode(x + 3 * hidden)
    for key, stream in a.inputs.modalities.items():
        assert stream.equal(b.inputs.modalities[key])
    assert a.hidden.sum() == hidden.sum()
    assert not a.hidden[:, indices < 0].any()
    assert (a.target[a.hidden] != b.target[b.hidden]).all()
    with torch.random.fork_rng(devices=[]):
        fusion = ssl.IntervalContextFusion(a.inputs).eval()
        objective = ssl._Values(a)
        rows = torch.arange(len(x))
        loss = objective(fusion, a, rows)
        predicted = objective.decoder(fusion(a.inputs))
        expected = torch.nn.functional.smooth_l1_loss(predicted[a.hidden], a.target[a.hidden])
        torch.testing.assert_close(loss, expected)


def test_initial_skips_masks_optimizer_and_checkpoint(data, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("initial must not run SSL")

    monkeypatch.setattr(ssl, "make_masks", unexpected)
    monkeypatch.setattr(torch.optim, "AdamW", unexpected)
    rng = torch.get_rng_state()
    result = ssl.fit_interval_fusion(*data, range(6), tokenizer=IntervalTokenizerKind.lags, mode="initial", epochs=0)
    assert torch.get_rng_state().equal(rng)
    assert result.best_epoch == 0 and result.validation_losses == ()
    assert not result.fusion.training


def test_values_matches_v2_cpu_reference_without_optional_dependencies():
    # c4e3c688, seed 42. Disable dropout for portability across CPU backends.
    x = torch.arange(8 * 61, dtype=torch.float32).reshape(8, 61) % 17 - 8
    result = ssl.fit_interval_fusion(
        x, torch.ones_like(x, dtype=torch.bool), range(6), [6, 7],
        tokenizer="lags", family="film", fusion_options={"dropout": 0.0}, seed=42,
        ssl_config=IntervalSSLConfig(epochs=4, batch_size=4),
    )
    assert result.validation_losses == pytest.approx(
        (0.43180943, 0.39236644, 0.38552073, 0.40240026), rel=1e-4, abs=1e-6
    )
    assert result.best_epoch == 3


@pytest.mark.parametrize("family", ["film", "residual", "bottleneck"])
def test_values_restores_best_weights_and_preserves_rng(data, family):
    def fit(epochs):
        return ssl.fit_interval_fusion(*data, range(6), [6, 7], tokenizer="lags", family=family,
                                       mode=IntervalTrainingMode.values, epochs=epochs, batch_size=4)

    assert set(ssl._OBJECTIVES) == set(IntervalTrainingMode)
    rng = torch.get_rng_state()
    result = fit(6)
    assert torch.get_rng_state().equal(rng)
    assert len(result.validation_losses) == 6
    best, epoch = float("inf"), 0
    for i, loss in enumerate(result.validation_losses, 1):
        if loss < best - 1e-5:
            best, epoch = loss, i
    assert result.best_epoch == epoch
    assert not result.fusion.training
    replay = fit(epoch)
    assert result.validation_losses[:epoch] == replay.validation_losses
    for key, weight in result.fusion.state_dict().items():
        assert weight.equal(replay.fusion.state_dict()[key])


def test_checkpoint_affects_loss_but_never_the_training_step(data, monkeypatch):
    x, visible = data
    original = LocalTokenizer.fit

    def fit_only(self, inputs, seed):
        assert inputs.signal.equal(prepare_intervals(x[:6], visible[:6]).signal)
        return original(self, inputs, seed)

    monkeypatch.setattr(LocalTokenizer, "fit", fit_only)
    a = ssl.fit_interval_fusion(x, visible, range(6), [6, 7], tokenizer="lags", epochs=1)
    x[6:] = 0
    b = ssl.fit_interval_fusion(x, visible, range(6), [6, 7], tokenizer="lags", epochs=1)
    assert a.validation_losses != b.validation_losses
    for key, weight in a.fusion.state_dict().items():
        assert weight.equal(b.fusion.state_dict()[key])


def test_observed_excludes_gaps_and_unused_rows(data):
    x, visible = data
    visible[:, ::2] = False

    def fit(values):
        return ssl.fit_interval_fusion(values, visible, [3, 0, 1], [4, 5], tokenizer="lags",
                                       masking=IntervalMasking.observed, epochs=2)

    a = fit(x)
    x[~visible] = torch.nan
    x[[2, 6, 7]] = torch.inf
    b = fit(x)
    assert a.validation_losses == b.validation_losses
    for key, weight in a.fusion.state_dict().items():
        assert weight.equal(b.fusion.state_dict()[key])


@pytest.mark.parametrize(("checkpoint", "options", "message"), [
    (None, {}, "requires checkpoint"),
    ([1], {}, "disjoint"),
    ([-1], {}, "indices"),
    ([6, 6], {}, "unique"),
    ([8], {}, "indices"),
    ([7], {"mode": "other"}, "IntervalTrainingMode"),
    ([7], {"seed": -1}, "seed"),
    ([7], {"seed": 2**64 - 503}, "seed"),
    ([7], {"epochs": 0}, "epochs"),
    ([7], {"batch_size": True}, "batch_size"),
    ([7], {"mask_fraction": 1}, "mask_fraction"),
    ([7], {"learning_rate": float("nan")}, "learning_rate"),
])
def test_invalid_training_requests(data, checkpoint, options, message):
    with pytest.raises(ValueError, match=message):
        ssl.fit_interval_fusion(*data, [0, 1], checkpoint, tokenizer="lags", **options)


def test_insufficient_observations(data):
    x, visible = data
    visible[7, 2:] = False
    with pytest.raises(ValueError, match="complete"):
        ssl.fit_interval_fusion(x, visible, [0, 1], [7], tokenizer="lags")
    with pytest.raises(ValueError, match="three"):
        ssl.fit_interval_fusion(x, visible, [0, 1], [7], tokenizer="lags", masking="observed")


def test_fit_validates_inputs_before_row_selection(data):
    x, visible = data
    with pytest.raises(ValueError, match="matching"):
        ssl.fit_interval_fusion(x, visible[:-1], [0], [1])
    with pytest.raises(TypeError, match="float32"):
        ssl.fit_interval_fusion(x.long(), visible, [0], [1])
    with pytest.raises(TypeError, match="boolean"):
        ssl.fit_interval_fusion(x, visible.float(), [0], [1])
    with pytest.raises(ValueError, match="CPU"):
        ssl.fit_interval_fusion(x.to("meta"), visible.to("meta"), [0], [1])


@pytest.mark.parametrize(("field", "value"), [
    ("masking", "unknown"), ("min_visible_run", 0), ("min_visible_run", 17),
    ("num_views", 0), ("num_views", 1.5), ("batch_size", False), ("epochs", -1),
    ("mask_fraction", 0), ("mask_fraction", float("nan")), ("learning_rate", True),
    ("learning_rate", 0), ("weight_decay", -0.1), ("weight_decay", float("inf")),
])
def test_config_rejects_invalid_parameters(field, value):
    with pytest.raises(ValueError, match="IntervalMasking" if field == "masking" else field):
        IntervalSSLConfig(**{field: value})


def test_edge_run_changes_mask_coverage_and_views_keep_checkpoint_independent():
    x = torch.zeros(8, 256)
    visible = torch.ones_like(x, dtype=torch.bool)
    indices = prepare_intervals(x, visible).indices

    def draw(**options):
        return make_masks(indices, visible[:6], visible[6:], IntervalSSLConfig(**options), 42)

    defaults, _ = draw()
    views, valid = draw(min_visible_run=14, num_views=5)
    first, other = draw(min_visible_run=14, num_views=1)
    assert len(views) == 5 and len(first) == 1
    assert first[0].equal(views[0]) and valid.equal(other)
    assert (defaults[0].sum(1) == 64).all()
    for mask in [*views, valid]:
        # At native length 256 every interval can hide two of its sixteen points.
        assert (mask.reshape(len(mask), 16, 16).sum(-1) == 2).all()


def test_config_and_individual_options_train_the_same_model(data):
    options = dict(masking="observed", num_views=2, epochs=3, batch_size=3, learning_rate=0.002, weight_decay=0)
    config = IntervalSSLConfig(**options)
    assert config.masking is IntervalMasking.observed

    def fit(**kwargs):
        return ssl.fit_interval_fusion(*data, range(6), [6, 7], tokenizer="lags", family="film", **kwargs)

    a = fit(ssl_config=config)
    b = fit(**options)
    assert a.validation_losses == b.validation_losses
    assert a.validation_losses != fit(**dict(options, weight_decay=0.5)).validation_losses
    assert a.validation_losses != fit(**dict(options, num_views=1)).validation_losses
    with pytest.raises(TypeError, match="either"):
        fit(ssl_config=config, epochs=2)
    with pytest.raises(TypeError, match="IntervalSSLConfig"):
        fit(ssl_config=options)
