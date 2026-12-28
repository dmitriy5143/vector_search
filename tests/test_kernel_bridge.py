"""Parity of the unchanged trained reader and opt-in GDN preparation."""

import copy
import importlib.util

import pytest
import torch
from torch.nn import functional as F

from src.effdl.kernel_bridge import _direct, _other_model, set_prep
from src.effdl.model import build_model, delta_rule


def _published(layer, x):
    """The original GDN branch, with no optional hook."""
    b, t, d = x.shape
    qkv = layer._convolve((layer.q_proj(x), layer.k_proj(x), layer.v_proj(x)))
    q, k, v = (z.view(b, t, layer.h, layer.dh).transpose(1, 2) for z in qkv)
    beta = layer.b_proj(x).sigmoid().transpose(1, 2)
    g = (-layer.A_log.exp() * F.softplus(layer.a_proj(x) + layer.dt_bias)).transpose(1, 2)
    y, _ = delta_rule(F.normalize(q, dim=-1), F.normalize(k, dim=-1), v, beta, g)
    gate = layer.g_proj(x).reshape(b, t, layer.h, layer.dh).transpose(1, 2)
    y = layer.o_norm(y) * F.silu(gate)
    return layer.o_proj(y.transpose(1, 2).reshape(b, t, d))


def test_restore_default_is_bitwise_and_preserves_parameters_and_gradients():
    torch.manual_seed(42)
    model = build_model("gated_deltanet", inputs=8, width=32)
    saved = copy.deepcopy(model.state_dict())
    layer = model.blocks[0].mixer.inner
    x = torch.randn(2, 67, 32, requires_grad=True)
    inputs = [x, *layer.parameters()]
    expected = _published(layer, x)
    grad = torch.autograd.grad(expected.sum(), inputs)
    torch.testing.assert_close(layer(x), expected, atol=0, rtol=0)
    set_prep(model, "reference")
    assert all(b.mixer.inner.gdn_prep is not None for b in model.blocks)
    set_prep(model, "torch")
    actual = layer(x)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), inputs), grad, atol=0, rtol=0)
    torch.testing.assert_close(model.state_dict(), saved, atol=0, rtol=0)


@pytest.mark.parametrize("size,length", [(1, 32), (8, 64), (1, 128), (8, 256)])
def test_preparation_consumes_strided_views_and_matches_independent_formula(size, length):
    torch.manual_seed(42)
    model = set_prep(build_model("gated_deltanet", 7), "reference")
    baseline = _other_model(model, _direct)
    x = torch.randn(size, length, 7)
    layer = model.blocks[0].mixer.inner
    calls = []
    fn = layer.gdn_prep

    def trace(q, k, raw, *, beta_scale):
        calls.append(q.shape)
        assert q.stride(1) == k.stride(1) == 384
        assert raw.shape == (size, length, 4)
        return fn(q, k, raw, beta_scale=beta_scale)

    layer.gdn_prep = trace
    with torch.inference_mode():
        torch.testing.assert_close(model(x), baseline(x), atol=1e-5, rtol=1e-5)
    assert calls == [(size, length, 4, 32)]
    assert model.state_bytes(x) == baseline.state_bytes(x)


def test_tiny_vectors_require_distinct_normalization_rules():
    layer = set_prep(build_model("gated_deltanet", 7), "reference").blocks[0].mixer.inner
    q = torch.zeros(1, 2, 4, 32)
    q[0, 0, :, 0] = 1e-6
    actual = layer.gdn_prep(q, q, torch.zeros(q.shape[:-1]))
    assert F.normalize(q, dim=-1)[0, 0, 0, 0] == 1
    assert actual[0][0, 0, 0, 0] == pytest.approx(0.001, abs=1e-8)
    assert not actual[0][0, 1].any()
    assert (actual[-1] == 0.5).all()


def test_explicit_mode_rejects_unsupported_device_and_architecture():
    model = build_model("gated_deltanet", 7)
    with pytest.raises(RuntimeError, match="CUDA"):
        set_prep(model, "triton")
    with pytest.raises(ValueError):
        set_prep(model, "auto")
    with pytest.raises(ValueError, match="Gated DeltaNet"):
        set_prep(build_model("full_attn", 7), "reference")
    assert all(b.mixer.inner.gdn_prep is None for b in model.blocks)


@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("triton") is None,
    reason="Requires optional NVIDIA Triton runtime",
)
def test_cuda_strided_reader_forward():
    torch.manual_seed(42)
    model = build_model("gated_deltanet", 7).cuda()
    x = torch.randn(3, 69, 7, device="cuda")
    with torch.inference_mode():
        ref = set_prep(model, "reference")(x)
        actual = set_prep(model, "triton")(x)
    torch.testing.assert_close(actual, ref, rtol=1e-4, atol=1e-4)


def test_released_bridge_checks_cover_all_shapes_and_both_tasks():
    import json
    from pathlib import Path

    root = Path("results/effdl")
    report = json.loads((root / "bridge_cpu.json").read_text())
    assert report["device"] == "cpu"
    assert {(x["length"], x["batch"]) for x in report["shapes"]} == {
        (length, batch) for length in (32, 64, 128, 256) for batch in (1, 8)
    }
    for row in report["shapes"]:
        assert "timing" not in row
        assert row["q_stride"][1:] == [384, 32, 1]
        diff = row["max_abs_vs_reference"]["direct"]
        assert max(diff["prepare"]) < 2e-6 and diff["reader"] < 1e-3
    report = json.loads((root / "bridge_quality_cpu.json").read_text())
    assert report["limit"] is None and report["seeds"] == [42, 43, 44, "ensemble"]
    for task, queries, pairs, measure in [
        ("validation", 5036, 5036, "em_f1"),
        ("routed", 1295, 7770, "hit1"),
    ]:
        section = report[task]
        assert (section["questions"], section["pairs"]) == (queries, pairs)
        modes = section["results"]
        assert modes["reference"]["changed"] == [0] * 4
        assert modes["reference"]["max_abs_token_logit_delta"] > 0
        assert modes["torch"][measure] == modes["reference"][measure]
