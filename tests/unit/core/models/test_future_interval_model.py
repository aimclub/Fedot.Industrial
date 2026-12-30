"""Integration boundaries for the standalone FUTURE interval model."""

import json
import os
import subprocess
import sys
from io import BytesIO

import numpy as np
import pytest
import torch

from fedot_ind.core.models.future.enums import IntervalFusionMethod, IntervalTokenizerKind, IntervalTrainingMode
from fedot_ind.core.models.future.interval_classification import CLASSIFICATION_PAIRS, PoolingConfig
from fedot_ind.core.models.future.interval_config import IntervalModelConfig
from fedot_ind.core.models.future.interval_forecasting import FORECAST_PAIRS, ForecastConfig
from fedot_ind.core.models.future.interval_model import FutureIntervalModel
from fedot_ind.core.models.future.interval_ssl_config import IntervalSSLConfig


@pytest.fixture
def windows():
    g = torch.Generator().manual_seed(7)
    return torch.randn(12, 48, generator=g), torch.randn(12, 4, generator=g), torch.randn(3, 48, generator=g)


def _config(**options):
    return IntervalModelConfig(
        tokenizer="lags", family="film", ssl_config=IntervalSSLConfig(epochs=1, num_views=1), **options,
    )


def _reload(model):
    file = BytesIO()
    model.save_checkpoint(file)
    file.seek(0)
    state = torch.get_rng_state()
    loaded = FutureIntervalModel.load_checkpoint(file)
    assert torch.equal(state, torch.get_rng_state())
    assert loaded.config == model.config
    assert loaded.horizon == model.horizon
    return loaded


def test_recipe_roundtrip_and_v2_catalog():
    recipes = set()
    for kind in IntervalTokenizerKind:
        for family in IntervalFusionMethod:
            for mode in IntervalTrainingMode:
                for mtf, gaf in ((None, None), (4, None), (None, 8), (4, 8)):
                    cfg = IntervalModelConfig(tokenizer=kind, family=family, mode=mode, mtf_states=mtf, gaf_bins=gaf)
                    text = json.dumps(cfg.to_dict(), sort_keys=True)
                    assert IntervalModelConfig.from_dict(json.loads(text)) == cfg
                    recipes.add(text)
    assert len(recipes) == 216
    assert IntervalModelConfig().tokenizer is IntervalTokenizerKind.rotate
    assert IntervalModelConfig(protocol="history").forecast_head == "ridge"


@pytest.mark.parametrize("bad", [
    dict(tokenizer="unknown"), dict(forecast_readout="content"), dict(classification_readout="uniform"),
    dict(pooling_config=PoolingConfig()), dict(max_lags=0), dict(mtf_states=1), dict(gaf_bins=5),
])
def test_invalid_recipe_fails_before_training(bad):
    with pytest.raises(ValueError):
        IntervalModelConfig(**bad)


@pytest.mark.parametrize("readout,head", CLASSIFICATION_PAIRS)
def test_shared_encoder_and_all_head_checkpoints(windows, readout, head):
    x, suffix, q = windows
    cfg = _config(
        mode="initial", classification_readout=readout, classifier_head=head,
        pooling_config=PoolingConfig(max_iter=4) if head == "linear" else None,
        mtf_states=3, gaf_bins=6, max_lags=2, fusion_options={"dropout": 0.1},
    )
    model = FutureIntervalModel.fit(x, fit_rows=range(12), labels=["b", "a", "c"] * 4, suffix=suffix, config=cfg)
    assert not model.encoder.fusion.training and not any(p.requires_grad for p in model.encoder.fusion.parameters())
    calls = []
    hook = model.encoder.fusion.register_forward_hook(lambda *_: calls.append(1))
    labels, forecast = model.predict(q)
    hook.remove()
    assert calls == [1]
    assert labels.shape == (3,) and forecast.shape == (3, 4)
    loaded = _reload(model)
    assert torch.equal(model.encode(q), loaded.encode(q))
    np.testing.assert_array_equal(loaded.predict(q).labels, labels)
    np.testing.assert_array_equal(loaded.predict(q).forecast, forecast)


@pytest.mark.parametrize("readout,head", FORECAST_PAIRS)
def test_history_only_ignores_masked_samples(windows, readout, head):
    x, suffix, q = windows
    cfg = _config(mode="initial", protocol="history", forecast_readout=readout, forecast_head=head,
                  forecast_config=ForecastConfig(regularization=2.0))
    visible = torch.ones_like(x, dtype=torch.bool)
    visible[:, ::5] = False
    model = FutureIntervalModel.fit(x, fit_rows=range(12), visible=visible, suffix=suffix[:, :1], config=cfg)
    loaded = _reload(model)
    mask = visible[:3]
    expected = model.predict(q, visible=mask)
    assert expected.labels is None and expected.forecast.shape == (3, 1)
    q[~mask] = torch.nan
    np.testing.assert_array_equal(loaded.predict(q, visible=mask).forecast, expected.forecast)


def test_authorized_labels_and_suffix_isolation(windows):
    x, suffix, q = windows
    args = dict(fit_rows=range(9), checkpoint_rows=range(9, 12), labeled_rows=[7, 0, 11], config=_config())
    model = FutureIntervalModel.fit(x, labels=[1, 2, 1], suffix=suffix, **args)
    changed = FutureIntervalModel.fit(x, labels=[1, 2, 1], suffix=suffix + 10, **args)
    relabeled = FutureIntervalModel.fit(x, labels=[9, 9, 9], suffix=suffix, **args)
    tokens = model.encode(x)
    assert torch.equal(tokens, changed.encode(x)) and torch.equal(tokens, relabeled.encode(x))
    scaler = model.classifier.features.scalers[0]
    np.testing.assert_allclose(scaler.mean_, tokens[[7, 0, 11]].flatten(1).double().mean(0).numpy())
    assert model.forecaster.features.scalers[0].n_samples_seen_ == len(x)
    np.testing.assert_array_equal(model.predict(q).labels, changed.predict(q).labels)
    np.testing.assert_array_equal(model.predict(q).forecast, relabeled.predict(q).forecast)
    assert not np.allclose(model.predict(q).forecast, changed.predict(q).forecast)
    np.testing.assert_array_equal(_reload(relabeled).predict(q).labels, [9, 9, 9])


def test_hybrid_excludes_ineligible_suffix_and_other_queries(windows):
    x, suffix, q = windows
    x[0] = 1
    args = dict(fit_rows=range(9), checkpoint_rows=range(9, 12), config=_config(mode="hybrid"))
    first = FutureIntervalModel.fit(x, suffix=suffix, **args)
    suffix[0] = torch.nan
    second = FutureIntervalModel.fit(x, suffix=suffix, **args)
    assert first.encoder.validation_losses == second.encoder.validation_losses
    assert torch.equal(first.encode(q), second.encode(q))
    expected = first.predict(q).forecast
    q[1:] += 1000
    np.testing.assert_allclose(second.predict(q).forecast[0], expected[0], atol=1e-6)
    with pytest.raises(ValueError, match="prefix length"):
        first.predict(torch.cat((q, suffix[:3].nan_to_num()), dim=1))


@pytest.fixture
def fixed_hydra_filters(monkeypatch):
    monkeypatch.setattr(
        "fedot_ind.core.models.future.local_tokens.make_filters",
        lambda seed: torch.randn(5, 2, 128, 1, 9, generator=torch.Generator().manual_seed(seed)),
    )


@pytest.mark.parametrize("tokenizer", ["hydra", "hydra_lags", "rotate"])
def test_checkpoint_preserves_tokenizer_dtypes_across_default_change(windows, fixed_hydra_filters, tokenizer):
    x, suffix, q = windows
    config = IntervalModelConfig(tokenizer=tokenizer, family="film", mode="initial")
    model = FutureIntervalModel.fit(x, fit_rows=range(len(x)), labels=[1, 2] * 6, suffix=suffix, config=config)
    tokens, expected = model.encode(q), model.predict(q)
    file = BytesIO()
    model.save_checkpoint(file)
    file.seek(0)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        restored = FutureIntervalModel.load_checkpoint(file)
        assert torch.get_default_dtype() == torch.float64
        buffers = dict(restored.encoder.tokenizer.named_buffers())
        for name, original in model.encoder.tokenizer.named_buffers():
            assert buffers[name].dtype == original.dtype
        assert torch.equal(restored.encode(q), tokens)
        actual = restored.predict(q)
        np.testing.assert_array_equal(actual.labels, expected.labels)
        np.testing.assert_array_equal(actual.forecast, expected.forecast)
    finally:
        torch.set_default_dtype(previous)


def test_hybrid_history_ignores_hidden_train_values_and_fits_bank_on_fit_rows_only(windows, fixed_hydra_filters):
    x, suffix, q = windows
    cfg = IntervalModelConfig(
        tokenizer="hydra_lags", family="residual", mtf_states=4, gaf_bins=8, mode="hybrid", protocol="history",
        ssl_config=IntervalSSLConfig(masking="observed", epochs=1, num_views=1),
    )
    mask = torch.ones_like(x, dtype=torch.bool)
    mask[:, ::7] = False
    args = dict(fit_rows=range(9), checkpoint_rows=[9, 10, 11], visible=mask, suffix=suffix, config=cfg)
    original = FutureIntervalModel.fit(x, **args)
    x[~mask] = torch.nan
    hidden = FutureIntervalModel.fit(x, **args)
    assert original.encoder.validation_losses == hidden.encoder.validation_losses
    assert torch.equal(original.encode(q), hidden.encode(q))
    x[9:] = x[9:].flip(1).nan_to_num()
    held = FutureIntervalModel.fit(x, **args)
    # With one epoch there is no choice of weights. Checkpoint rows only score the encoder.
    assert torch.equal(original.encoder.tokenizer.mean, held.encoder.tokenizer.mean)
    assert torch.equal(original.encode(q), held.encode(q))


@pytest.mark.parametrize("kwargs,match", [
    (dict(fit_rows=range(8)), "cover"),
    (dict(checkpoint_rows=[0, 10, 11]), "disjoint"),
    (dict(labels=None, labeled_rows=[0]), "labeled_rows requires labels"),
    (dict(labels=None), "Supply TRAIN labels or suffixes"),
    (dict(labeled_rows=[0, 0]), "unique"),
    (dict(labeled_rows=[0, 12]), "within"),
    (dict(labeled_rows=[0, 2]), "only the labels"),
    (dict(config=_config(mode="hybrid")), "suffix"),
    (dict(suffix=torch.ones(11, 4)), "suffix"),
])
def test_reject_inconsistent_train_boundaries(windows, kwargs, match):
    args = dict(fit_rows=range(9), checkpoint_rows=[9, 10, 11], labels=[1, 2] * 6, config=_config())
    with pytest.raises(ValueError, match=match):
        FutureIntervalModel.fit(windows[0], **{**args, **kwargs})


@pytest.mark.parametrize("readout,head", [("combined", "ridge"), ("uniform", "linear")])
@pytest.mark.parametrize("labels", [
    np.array([0, 1] * 6, dtype=np.longdouble),
    np.array([np.str_("a"), np.str_("b")] * 6, dtype=object),
], ids=["longdouble", "object-strings"])
def test_weights_only_checkpoint_preserves_class_labels(windows, readout, head, labels):
    x, _, q = windows
    config = _config(mode="initial", classification_readout=readout, classifier_head=head)
    model = FutureIntervalModel.fit(x, labels=labels, fit_rows=range(len(x)), config=config)
    restored = _reload(model)
    assert restored.classifier.classes.dtype == labels.dtype
    np.testing.assert_array_equal(restored.classifier.classes, model.classifier.classes)
    np.testing.assert_array_equal(restored.predict(q).labels, model.predict(q).labels)


def test_load_version_one_class_list(windows, tmp_path):
    x, _, q = windows
    labels = np.array([2, 5] * 6, dtype=np.int32)
    model = FutureIntervalModel.fit(x, labels=labels, fit_rows=range(len(x)), config=_config(mode="initial"))
    path = tmp_path / "legacy.pt"
    model.save_checkpoint(path)
    payload = torch.load(path, weights_only=True)
    payload["schema"] = 1
    payload["classifier"]["classes"] = [2, 5]
    torch.save(payload, path)
    restored = FutureIntervalModel.load_checkpoint(path)
    assert restored.classifier.classes.dtype == labels.dtype
    np.testing.assert_array_equal(restored.predict(q).labels, model.predict(q).labels)


def test_classifier_only_and_checkpoint_version(windows, tmp_path):
    x, _, q = windows
    model = FutureIntervalModel.fit(x, labels=[1, 2] * 6, fit_rows=range(12), config=_config(mode="initial"))
    assert _reload(model).predict(q).forecast is None
    path = tmp_path / "model.pt"
    model.save_checkpoint(path)
    payload = torch.load(path, weights_only=True)
    payload["schema"] += 1
    torch.save(payload, path)
    with pytest.raises(ValueError, match="schema"):
        FutureIntervalModel.load_checkpoint(path)


def test_clean_process_needs_only_the_checkpoint_and_prefixes(windows, tmp_path):
    x, suffix, q = windows
    model = FutureIntervalModel.fit(
        x, fit_rows=range(9), checkpoint_rows=[9, 10, 11], labels=[2, 5] * 6, suffix=suffix,
        config=_config(mode="hybrid"),
    )
    model.save_checkpoint(tmp_path / "model.pt")
    np.save(tmp_path / "query.npy", q.numpy())
    code = """
import sys
import numpy as np
import torch
sys.modules['aeon'] = None
from fedot_ind.core.models.future.interval_model import FutureIntervalModel
torch.manual_seed(103)
model = FutureIntervalModel.load_checkpoint('model.pt')
q = torch.from_numpy(np.load('query.npy'))
labels, forecast = model.predict(q)
np.savez('result.npz', labels=labels, forecast=forecast, tokens=model.encode(q).numpy())
assert 'benchmark' not in sys.modules and 'fedot_ind.core.optimizer' not in sys.modules
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(os.path.abspath(p) for p in sys.path))
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True, timeout=120)
    with np.load(tmp_path / "result.npz") as result:
        labels, forecast = model.predict(q)
        np.testing.assert_array_equal(result["labels"], labels)
        np.testing.assert_allclose(result["tokens"], model.encode(q).numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(result["forecast"], forecast, rtol=1e-5, atol=1e-6)
