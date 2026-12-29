"""Numerical, shape and optional hardware checks for the one-step associative update."""

import os
import runpy
from pathlib import Path

import pytest
import torch

from scripts import assoc_triton as step


def _matrix_formula(state, key, value, alpha, erase, write):
    # Independent transition-matrix form of eq. 10. Run in double precision.
    identity = torch.eye(16, device=state.device, dtype=state.dtype)
    transition = identity - torch.einsum("...i,...j->...ij", key, erase * key)
    decayed = torch.diag_embed(alpha.expand_as(key)) @ state
    return transition @ decayed + torch.einsum("...i,...j->...ij", key, write * value)


@pytest.mark.parametrize("channels", [1, 16])
def test_transition_and_no_inplace(channels):
    operands = step._inputs(3, channels, "cpu")
    args = [x.double().requires_grad_() for x in operands]
    before = args[0].detach().clone()
    actual = step.torch_update(*args)
    expected = _matrix_formula(*args)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(before, args[0], rtol=0, atol=0)
    assert actual.data_ptr() != args[0].data_ptr()
    a, b = (torch.autograd.grad(z.square().sum(), args) for z in (actual, expected))
    for left, right in zip(a, b, strict=True):
        torch.testing.assert_close(left, right, rtol=1e-12, atol=1e-12)


def test_separate_erase_write_and_masked_decay():
    state, key, value, _, _, _ = step._inputs(1, 16, "cpu")
    key.zero_()
    key[:, :, 3] = 1
    alpha = torch.ones_like(key)
    erase, write = torch.zeros_like(key), torch.zeros_like(key)
    alpha[:, 0, 5] = 0  # clear a single key channel on the first head
    erase[:, 0, 3] = 1
    write[:, 0, 7] = 1
    write[:, 1, 2] = 1  # the other head retains its previous value
    expected = state.clone()
    expected[:, 0, [3, 5], :] = 0
    expected[:, 0, 3, 7] = value[:, 0, 7]
    expected[:, 1, 3, 2] += value[:, 1, 2]
    torch.testing.assert_close(step.torch_update(state, key, value, alpha, erase, write), expected)
    zeros = torch.zeros_like(write)
    preserved = step.torch_update(state, key, value, torch.ones_like(alpha), zeros, zeros)
    torch.testing.assert_close(preserved, state, rtol=0, atol=0)


def test_scalar_is_tied_channel_update():
    state, k, v, alpha, e, w = step._inputs(7, 1, "cpu")
    assert e is w
    expected = state * alpha.unsqueeze(-1)
    delta = e * (v - (k.unsqueeze(-1) * expected).sum(-2))
    expected = expected + k.unsqueeze(-1) * delta.unsqueeze(-2)
    torch.testing.assert_close(step.torch_update(state, k, v, alpha, e, w), expected)
    expanded = [a.expand_as(k) for a in (alpha, e, w)]
    torch.testing.assert_close(step.torch_update(state, k, v, *expanded), expected)


def test_unsupported_layout_and_no_silent_fallback():
    state, k, v, a, e, w = step._inputs(2, 1, "cpu")
    for args in (
        (state[..., 1:], k, v, a, e, w),
        (state, k[:1], v, a, e, w),
        (state, k, v, a, e, w.expand(2, 2, 7)),
        (state, k.double(), v, a, e, w),
    ):
        with pytest.raises(ValueError):
            step.update(*args)
    with pytest.raises(ValueError, match="Inference"):
        step.update(state.requires_grad_(), k, v, a, e, w)
    with pytest.raises(RuntimeError, match="CUDA"):
        step.update(state.detach(), k, v, a, e, w)


def test_fla_recurrent_if_available():
    root = os.environ.get("FLA_REFERENCE_DIR")
    if not root:
        pytest.skip("Optional FLA 0.6.0 comparison via FLA_REFERENCE_DIR")
    reference = runpy.run_path(str(Path(root) / "fla/ops/gdn2/naive.py"))["naive_recurrent_gdn2"]
    for channels in (1, 16):
        initial, k, v, a, e, w = step._inputs(3, channels, "cpu")
        steps = 5
        seq = [
            torch.stack([x.roll(t, dims=-1) for t in range(steps)], dim=1) for x in (k, v, a, e, w)
        ]
        keys, values, alpha, erase, write = seq
        query = keys.flip(1)
        log_decay = alpha.log()
        ref_out, ref_state = reference(
            query,
            keys,
            values,
            log_decay.expand_as(keys),
            erase.expand_as(keys),
            write.expand_as(values),
            initial_state=initial,
            output_final_state=True,
        )
        state = initial
        for t in range(steps):
            state = step.torch_update(
                state, keys[:, t], values[:, t], log_decay[:, t].exp(), erase[:, t], write[:, t]
            )
            out = (state * (query[:, t] * 0.25).unsqueeze(-1)).sum(-2)
            torch.testing.assert_close(out, ref_out[:, t], rtol=1e-5, atol=2e-6)
        torch.testing.assert_close(state, ref_state, rtol=1e-5, atol=2e-6)


def _selector_parity(device, update):
    from src.effdl.associative import Selector, rollout

    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261230)
        for arch in ("gdn", "gdn2"):
            model = Selector(arch, 10, 5).to(device).eval()
            for n in (20, 50):
                nodes = torch.randn(4, n, 10).to(device)
                links = torch.randn(4, n, n, 5).to(device)
                valid = torch.ones(4, n, dtype=torch.bool, device=device)
                valid[0, 2:7] = False
                args = ([model], nodes, links, valid)
                expected, ref = rollout(*args)
                actual, out = rollout(*args, update=update)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(out, ref, atol=2e-5, rtol=2e-5)


def test_torch_reference_matches_model():
    _selector_parity("cpu", step.torch_update)


@pytest.mark.skipif(
    step.triton is None or not torch.cuda.is_available(), reason="CUDA and Triton required"
)
def test_triton_strided_and_graph():
    _selector_parity("cuda", step.update)
    with torch.inference_mode():
        for channels in (1, 16):
            state, k, v, a, e, w = step._inputs(3, channels, "cuda")

            def strided(x):
                return torch.stack((torch.zeros_like(x), x), dim=-1)[..., 1]

            args = tuple(strided(t) for t in (state, k, v, a, e, w))
            assert not any(t.is_contiguous() for t in args)
            step._compare(args)
            out = step.update(*args)
            assert out.data_ptr() != args[0].data_ptr() and out.is_contiguous()
        report = step.run_kernel_benchmark(trials=2, inner=4, warmup=2)
        assert len(report["rows"]) == 6
        for row in report["rows"]:
            for mode in ("graph", "eager"):
                assert row[mode]["median_paired_speedup"] > 0
                assert len(row[mode]["triton_us"]) == 2
