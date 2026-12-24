"""Fusion of aligned FUTURE intervals, including the v2 initialization contract."""

import pytest
import torch

from fedot_ind.core.models.future.enums import IntervalFusionMethod
from fedot_ind.core.models.future.interval_fusion import IntervalContextFusion
from fedot_ind.core.models.future.intervals import prepare_intervals
from fedot_ind.core.models.future.local_context import prepare_local_bundle
from fedot_ind.core.models.future.local_tokens import LocalTokenizer
from fedot_ind.core.multimodal.data_bundle import MultimodalDataBundle
from fedot_ind.core.multimodal.enums import MultimodalModality as M


@pytest.fixture(autouse=True)
def _seed_cpu():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        yield


def _bundle(**options):
    x = torch.randn(3, 61, generator=torch.Generator().manual_seed(17))
    return prepare_local_bundle(prepare_intervals(x, x > -1), LocalTokenizer("lags"), **options)


@pytest.mark.parametrize("family", list(IntervalFusionMethod))
def test_fusion_trains_all_streams_and_reloads_for_another_batch(family):
    data = _bundle(mtf_states=5, gaf_bins=3)
    for stream in data.modalities.values():
        stream.requires_grad_()
    model = IntervalContextFusion(data, family)
    result = model(data)
    assert result.shape == (3, 16, 136)
    result[..., 0].square().mean().backward()
    for tensor in (*data.modalities.values(), *model.parameters()):
        assert tensor.grad is not None and tensor.grad.isfinite().all()
    for stream in data.modalities.values():
        assert stream.grad.count_nonzero() > 0
    torch.optim.AdamW(model.parameters()).step()

    query = data.with_modalities({key: x[:1].detach() for key, x in data.modalities.items()})
    restored = IntervalContextFusion(query, family.value)
    assert restored.family is family
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored.eval()(query), model.eval()(query))


@pytest.mark.parametrize("family", ["film", "residual"])
def test_pointwise_correction_stays_in_its_own_interval(family):
    data = _bundle(gaf_bins=8)
    model = IntervalContextFusion(data, family).eval()
    changed = data.modalities[M.gaf].clone()
    changed[1, 6] += 10
    other = data.with_modalities({**data.modalities, M.gaf: changed})
    diff = (model(other) - model(data)).abs().sum(-1)
    assert diff.nonzero().tolist() == [[1, 6]]


def test_film_and_residual_start_near_identity():
    data = _bundle()
    film = IntervalContextFusion(data, "film").block
    for branch in (film.gamma_mlp, film.beta_mlp):
        assert branch[-2].bias.count_nonzero() == 0
        assert branch[-2].weight.std().item() == pytest.approx(1e-3, rel=0.1)
    for vector, size in ((False, 1), (True, 136)):
        gate = IntervalContextFusion(data, "residual", alpha_is_vector=vector).block.alpha_mlp[-2]
        torch.testing.assert_close(gate.bias, torch.full((size,), -4.))


def test_bottleneck_orders_keys_by_interval_then_modality():
    data = _bundle(mtf_states=4, gaf_bins=8).to(dtype=torch.float64)
    model = IntervalContextFusion(data, num_heads=2, mlp_ratio=2).eval()
    with torch.no_grad():
        model.modality_embedding[:, 0] = torch.arange(3)
    calls = []
    model.block.register_forward_pre_hook(lambda _, args: calls.append(args))
    output = model(data)
    [(queries, bank)] = calls
    assert queries is data.modalities[M.raw]
    assert bank.shape == (3, 48, 136)
    for i, name in enumerate((M.stats, M.mtf, M.gaf)):
        projected = model.projections[i](data.modalities[name])
        torch.testing.assert_close(bank[:, i::3], projected + model.positions + model.modality_embedding[i])
    assert output.dtype == torch.float64
    torch.testing.assert_close(output.mean(-1), torch.zeros_like(output[..., 0]), atol=1e-12, rtol=0)


def test_layout_rejects_swapped_or_substituted_maps_of_equal_width():
    data = _bundle(mtf_states=4, gaf_bins=8)
    swapped = {key: data.modalities[key] for key in (M.raw, M.stats, M.gaf, M.mtf)}
    with pytest.raises(ValueError, match="ordered modalities"):
        IntervalContextFusion(data.with_modalities(swapped))
    model = IntervalContextFusion(_bundle(mtf_states=4))
    for incompatible in (_bundle(gaf_bins=8), _bundle(), data):
        with pytest.raises(ValueError, match="ordered modalities"):
            model(incompatible)


def test_rejects_invalid_geometry_and_unknown_family():
    data = _bundle()
    raw = data.modalities[M.raw]
    with pytest.raises(ValueError, match="16"):
        IntervalContextFusion(MultimodalDataBundle({M.raw: raw, M.stats: raw[:, :-1]}))
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match="divisible"):
        IntervalContextFusion(data, num_heads=3)
    assert torch.equal(torch.get_rng_state(), rng)
    with pytest.raises(TypeError, match="floating-point"):
        IntervalContextFusion(data.to(dtype=torch.int64))
    with pytest.raises(ValueError, match="fusion family"):
        IntervalContextFusion(data, "unknown")
