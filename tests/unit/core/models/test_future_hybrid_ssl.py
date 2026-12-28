"""Hybrid SSL parity and separation of prefixes, fit targets and checkpoint targets."""

import pytest
import torch

from fedot_ind.core.models.future import interval_ssl as ssl
from fedot_ind.core.models.future.enums import IntervalTrainingMode
from fedot_ind.core.models.future.interval_ssl import HybridTarget, IntervalSSLConfig, fit_interval_fusion

_FIT = [4, 3, 0, 5, 1, 2]
_CHECKPOINT = [7, 6]


@pytest.fixture
def data():
    x = torch.arange(8 * 61, dtype=torch.float32).reshape(8, 61) % 17 - 8
    suffix = torch.arange(8 * 5, dtype=torch.float32).reshape(8, 5) % 11 - 6
    valid = torch.tensor([True, False, True, True, False, True, False, True])
    return x, torch.ones_like(x, dtype=torch.bool), HybridTarget(suffix, valid)


def _fit(x, visible, target, *, mode="hybrid", epochs=1, batch_size=3, **options):
    return fit_interval_fusion(
        x, visible, _FIT, _CHECKPOINT, tokenizer="lags", family="film", fusion_options={"dropout": 0.0},
        mode=mode, hybrid_target=target, ssl_config=IntervalSSLConfig(epochs=epochs, batch_size=batch_size),
        **options,
    )


def _same_weights(a, b):
    return all(torch.equal(v, b.fusion.state_dict()[k]) for k, v in a.fusion.state_dict().items())


def test_hybrid_matches_v2_with_nonconsecutive_eligible_rows(data, monkeypatch):
    # c4e3c688, CPU, seed 42. The first calibration rows are 3, 0 and 5 in that order.
    weights = []
    calibrate = ssl._Hybrid.calibrate

    def record(self, fusion, view, batch_size):
        calibrate(self, fusion, view, batch_size)
        weights.append(self.weight)

    monkeypatch.setattr(ssl._Hybrid, "calibrate", record)
    state = torch.get_rng_state()
    trained = _fit(*data, mode=IntervalTrainingMode.hybrid, epochs=4)
    assert torch.get_rng_state().equal(state)
    assert weights == pytest.approx([1.43853199], rel=1e-4)
    assert trained.validation_losses == pytest.approx(
        (1.14314008, 0.79001474, 0.73229146, 0.68268162), rel=1e-4, abs=1e-6
    )
    assert trained.best_epoch == 4
    assert not trained.fusion.training
    initial = _fit(*data[:2], None, mode="initial")
    assert trained.fusion.state_dict().keys() == initial.fusion.state_dict().keys()
    assert not _same_weights(trained, initial)


def test_checkpoint_targets_only_affect_scoring(data):
    x, visible, target = data
    a = _fit(x, visible, target)
    target.suffix[7] += 100
    b = _fit(x, visible, target)
    assert a.validation_losses != b.validation_losses
    # A single epoch removes the legitimate influence of checkpoint selection.
    assert _same_weights(a, b)


def test_suffix_changes_loss_without_changing_either_fusion_input(data, monkeypatch):
    x, visible, target = data
    calls = []
    forward = ssl.IntervalContextFusion.forward

    def capture(self, bundle):
        assert bundle.target is None
        calls.append(torch.cat(list(bundle.modalities.values()), dim=-1).detach().clone())
        return forward(self, bundle)

    monkeypatch.setattr(ssl.IntervalContextFusion, "forward", capture)
    a = _fit(x, visible, target, mtf_states=4, gaf_bins=8)
    before = calls.copy()
    calls.clear()
    target.suffix[3] += 50
    b = _fit(x, visible, target, mtf_states=4, gaf_bins=8)
    assert before and len(before) == len(calls)
    assert all(torch.equal(left, right) for left, right in zip(before, calls, strict=True))
    assert not _same_weights(a, b)


def test_ineligible_and_unused_targets_cannot_affect_training(data):
    x, visible, target = data
    valid = target.valid.clone()
    valid[2:6] = False  # Only one eligible fit row. Some batches use reconstruction alone.
    x = torch.cat((x, x[:1]))
    visible = torch.cat((visible, visible[:1]))
    suffix = torch.cat((target.suffix, target.suffix[:1]))
    target = HybridTarget(suffix, torch.cat((valid, torch.tensor([True]))))
    a = _fit(x, visible, target, batch_size=2, epochs=2)
    target.suffix[~target.valid] = torch.nan
    target.suffix[-1] = torch.inf
    x[-1] = torch.inf
    b = _fit(x, visible, target, batch_size=2, epochs=2)
    assert a.validation_losses == b.validation_losses
    assert _same_weights(a, b)


def test_observed_masks_exclude_gaps_and_detach_suffixes(data):
    x, visible, target = data
    visible[:, ::3] = False
    target.suffix.requires_grad_()
    options = dict(tokenizer="lags", mode="hybrid", hybrid_target=target, masking="observed", epochs=2)
    a = fit_interval_fusion(x, visible, _FIT, _CHECKPOINT, **options)
    b = fit_interval_fusion(x.masked_fill(~visible, torch.nan), visible, _FIT, _CHECKPOINT, **options)
    assert target.suffix.grad is None
    assert a.validation_losses == b.validation_losses and _same_weights(a, b)


@pytest.mark.parametrize("mode", ["initial", "values"])
def test_other_modes_reject_suffixes(data, mode):
    with pytest.raises(ValueError, match="Only Hybrid"):
        _fit(*data, mode=mode)


@pytest.mark.parametrize(("rows", "part"), [(_FIT, "fit"), (_CHECKPOINT, "checkpoint")])
def test_hybrid_requires_usable_finite_targets_in_each_part(data, rows, part):
    x, visible, target = data
    target.valid[rows] = False
    with pytest.raises(ValueError, match=part):
        _fit(x, visible, target)
    target.valid[rows[0]] = True
    target.suffix[rows[0], 0] = torch.inf
    with pytest.raises(ValueError, match=part):
        _fit(x, visible, target)


def test_hybrid_checks_target_contract(data):
    x, visible, (suffix, valid) = data
    with pytest.raises(TypeError, match="HybridTarget"):
        _fit(x, visible, None)
    for invalid in (suffix[:-1], suffix[:, :0], suffix[:, 0]):
        with pytest.raises(ValueError, match="horizon"):
            _fit(x, visible, HybridTarget(invalid, valid))
    for invalid in (valid[:, None], valid[:-1], valid.float()):
        with pytest.raises(ValueError, match="boolean"):
            _fit(x, visible, HybridTarget(suffix, invalid))
    with pytest.raises(TypeError, match="tensors"):
        _fit(x, visible, HybridTarget(suffix, None))
    for target in (HybridTarget(suffix.to("meta"), valid), HybridTarget(suffix, valid.to("meta"))):
        with pytest.raises(ValueError, match="same device"):
            _fit(x, visible, target)
    with pytest.raises(TypeError, match="floating"):
        _fit(x, visible, HybridTarget(suffix.long(), valid))
