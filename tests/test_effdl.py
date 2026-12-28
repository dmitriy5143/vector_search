"""Numerical checks of the portable EffDL models without CUDA or FLA at runtime."""

import pytest
import torch
from torch.nn import functional as F

from src.effdl import build_lm, build_model
from src.effdl.model import delta_rule, linear_rule
from src.effdl.synthetic import BATCH, EVAL_BATCHES, LENGTHS, frequent_value, make_batch

ARCHS = ("full_attn", "linear_attn", "gated_deltanet")


def _recurrent(q, k, v, beta=None, g=None):
    """Independent step-by-step definition, with no chunk algebra or triangular solve."""
    state = q.new_zeros(*q.shape[:2], q.size(-1), v.size(-1))
    outputs = []
    for t in range(q.shape[2]):
        key, value = k[:, :, t, :, None], v[:, :, t, None, :]
        if beta is not None:
            state = state * g[:, :, t, None, None].exp()
            value = (value - key.transpose(-2, -1) @ state) * beta[:, :, t, None, None]
        state = state + key @ value
        outputs.append((q[:, :, t, None, :] @ state) / q.size(-1) ** 0.5)
    return torch.cat(outputs, dim=2), state


@pytest.mark.parametrize("chunk", [1, 8, 64])
@pytest.mark.parametrize("delta", [False, True])
def test_chunk_output_final_state_and_backward(chunk, delta):
    torch.manual_seed(55)
    q, k, v = [torch.randn(2, 2, 19, 8, dtype=torch.float64) for _ in range(3)]
    if delta:
        beta, g = (torch.randn(2, 2, 19, dtype=q.dtype) for _ in range(2))
        inputs = [F.normalize(q, dim=-1), F.normalize(k, dim=-1), v, beta.sigmoid(), -F.softplus(g)]
    else:
        inputs = [1 + F.elu(q), 1 + F.elu(k), v]
    for x in inputs:
        x.requires_grad_()
    expected = _recurrent(*inputs)
    actual = (delta_rule if delta else linear_rule)(*inputs, chunk=chunk)
    probe = [torch.randn_like(t) for t in expected]
    reference = torch.autograd.grad(expected, inputs, probe)
    grads = torch.autograd.grad(actual, inputs, probe)
    for result, target in zip((*actual, *grads), (*expected, *reference), strict=True):
        torch.testing.assert_close(result, target, atol=1e-10, rtol=1e-10)


def test_large_negative_gate_is_finite():
    torch.manual_seed(7)
    q, k, v = [torch.randn(1, 2, 67, 8, requires_grad=True) for _ in range(3)]
    g = torch.full((1, 2, 67), -60.0, requires_grad=True)
    output, state = delta_rule(
        F.normalize(q, dim=-1), F.normalize(k, dim=-1), v, torch.sigmoid(g * 0), g
    )
    (output.sum() + state.sum()).backward()
    for x in (output, state, q.grad, k.grad, v.grad, g.grad):
        assert torch.isfinite(x).all()


@pytest.mark.parametrize("arch", ARCHS)
def test_no_future_information_and_span_interface(arch):
    torch.manual_seed(9)
    model = build_model(arch, inputs=11, width=64)
    x = torch.randn(2, 96, 11)
    alternative = x.clone()
    alternative[:, 70:] = torch.randn_like(x[:, 70:])
    y = model(x)
    assert y.shape == (2, 96, 2)
    torch.testing.assert_close(y[:, :70], model(alternative)[:, :70])
    y.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize(
    ("arch", "params", "state_kib"),
    [("full_attn", 264192, 192), ("linear_attn", 264256, 32), ("gated_deltanet", 302160, 44)],
)
def test_original_synth_geometry_and_fp32_state(arch, params, state_kib):
    model = build_lm(arch, vocab=64)
    x = torch.randint(0, 64, (2, 96))
    assert model.non_embedding_params() == params
    assert model.state_bytes(x) == state_kib * 1024
    assert model(x).shape == (2, 96, 64)


def test_short_conv_matches_three_padded_depthwise_convolutions():
    layer = build_model("gated_deltanet", 7, width=32).blocks[0].mixer.inner
    kernels = layer.q_conv1d, layer.k_conv1d, layer.v_conv1d
    signals = tuple(torch.randn(2, 15, 32) for _ in kernels)
    for conv, x, actual in zip(kernels, signals, layer._convolve(signals), strict=True):
        expected = F.silu(conv(F.pad(x.transpose(1, 2), (3, 0))).transpose(1, 2))
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("length", [64, 128, 256])
def test_only_four_targets_and_correct_associations(length):
    gen = torch.Generator().manual_seed(7)
    x, y = make_batch("mqar", length, gen)
    assert ((y != -100).sum(1) == 4).all()
    for row, labels in zip(x.tolist(), y.tolist(), strict=True):
        lookup = dict(zip(row[:8:2], row[1:8:2], strict=True))
        assert len(lookup) == 4
        for key, target in zip(row, labels, strict=True):
            if target != -100:
                assert lookup[key] == target
    x, y = make_batch("selective_copy", length, gen)
    assert (y[:, :-4] == -100).all()
    assert (x[:, -4:] == 1).all()
    torch.testing.assert_close(x[x > 1].view(-1, 4), y[:, -4:])


@pytest.mark.parametrize("task", ["mqar", "selective_copy"])
def test_frequent_value_uses_only_entries_before_queries(task):
    gen = torch.Generator().manual_seed(2)
    control = frequent_value(task)
    for length in LENGTHS:
        hits = 0
        for _ in range(EVAL_BATCHES):
            x, y = make_batch(task, length, gen)
            for row, labels in zip(x.tolist(), y.tolist(), strict=True):
                first = next(i for i, label in enumerate(labels) if label != -100)
                entries = row[1:8:2] if task == "mqar" else [v for v in row[:first] if v > 1]
                assert len(entries) == 4
                mode = max(sorted(entries), key=entries.count)
                hits += labels.count(mode)
        total = EVAL_BATCHES * BATCH * 4
        assert control[str(length)] == {"hits": hits, "targets": total, "accuracy": hits / total}


def test_against_effdl_and_fla_references(monkeypatch):
    """Optional exact MHA check and FLA-core checks. See docs/effdl_port.md."""
    import os
    import runpy
    from pathlib import Path

    source = os.getenv("EFFDL_REFERENCE_DIR")
    wheels = os.getenv("FLA_REFERENCE_DIR")
    if not source or not wheels:
        pytest.skip("Set EFFDL_REFERENCE_DIR and FLA_REFERENCE_DIR for upstream comparisons")
    monkeypatch.syspath_prepend(source)
    monkeypatch.syspath_prepend(wheels)
    from synth.model import SynthLM as Original
    from synth.tasks import mqar, selective_copy

    ours = torch.Generator().manual_seed(2)
    source_gen = torch.Generator().manual_seed(2)
    for length in LENGTHS:
        for task, generator, args in (
            ("mqar", mqar, (64, 4, 4)),
            ("selective_copy", selective_copy, (16, 4)),
        ):
            torch.testing.assert_close(
                make_batch(task, length, ours),
                generator(BATCH, length, *args, "cpu", source_gen),
            )

    torch.manual_seed(0)
    model = build_lm("full_attn", vocab=64)
    config = {
        "d_model": 128,
        "heads": 4,
        "head_dim": 32,
        "n_layers": 2,
        "mlp_ratio": 2,
        "init": "gpt",
    }
    torch.manual_seed(0)
    reference = Original("full_attn", "sdpa", config, 64, "cpu")
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)
    ids, _ = mqar(2, 64, 64, 4, 4, "cpu", torch.Generator().manual_seed(7))
    torch.testing.assert_close(model(ids), reference(ids), rtol=0, atol=0)
    assert model.state_bytes(ids) == reference.state_bytes(ids)

    folder = Path(wheels) / "fla" / "ops"
    gdn = runpy.run_path(str(folder / "gated_delta_rule/naive.py"))[
        "naive_recurrent_gated_delta_rule"
    ]
    linear = runpy.run_path(str(folder / "linear_attn/naive.py"))["naive_recurrent_linear_attn"]
    for length in (64, 96, 128):
        torch.manual_seed(length)
        q, k, v = [torch.randn((2, 4, length, 32), requires_grad=True) for _ in range(3)]
        b, g = [torch.randn((2, 4, length), requires_grad=True) for _ in range(2)]
        for op, ref, inp in (
            (
                delta_rule,
                gdn,
                (F.normalize(q, dim=-1), F.normalize(k, dim=-1), v, b.sigmoid(), -F.softplus(g)),
            ),
            (linear_rule, linear, (F.elu(q) + 1, F.elu(k) + 1, v)),
        ):
            out, state = op(*inp)
            expected, s = ref(*(a.transpose(1, 2) for a in inp), output_final_state=True)
            expected = expected.transpose(1, 2)
            probes = torch.randn_like(out), torch.randn_like(state)
            actual_grads = torch.autograd.grad([out, state], inp, probes)
            expected_grads = torch.autograd.grad([expected, s], inp, probes)
            for x, y in zip(
                (out, state, *actual_grads), (expected, s, *expected_grads), strict=True
            ):
                torch.testing.assert_close(x, y, atol=2e-4, rtol=2e-5)


@pytest.mark.parametrize("device", ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"])
def test_nearly_constant_keys_like_a_long_padded_tail(device):
    # A power-series inverse may be non-finite here even though the recurrence is stable.
    torch.manual_seed(42)
    key = F.normalize(torch.randn(1, 2, 1, 16), dim=-1).expand(1, 2, 256, 16).contiguous()
    args = [
        key,
        key,
        torch.randn_like(key),
        torch.full((1, 2, 256), 0.98),
        torch.full((1, 2, 256), -0.001),
    ]
    ref, state_ref = _recurrent(*args)
    inputs = [x.to(device).detach().requires_grad_() for x in args]
    out, state = delta_rule(*inputs)
    torch.testing.assert_close(out.cpu(), ref, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(state.cpu(), state_ref, atol=1e-5, rtol=1e-4)
    derivatives = torch.autograd.grad(out.square().mean() + state.square().mean(), inputs)
    assert all(t.isfinite().all() for t in derivatives)
