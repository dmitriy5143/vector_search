"""One inference update of a 16 × 16 associative state, FP32.

The inputs use activated gates. An ordinary GDN supplies scalar alpha and
a shared scalar erase/write per head. GDN-2 supplies separate vectors.
No imports from the project are required for use in a Jupyter notebook.
"""

import json
import statistics

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def torch_update(state, k, v, alpha, erase, write):
    """Differentiable reference for eq. 9 of arXiv:2605.22791, without the output read."""
    prior = state * alpha.unsqueeze(-1)
    old = ((erase * k).unsqueeze(-1) * prior).sum(-2)
    return prior + k.unsqueeze(-1) * (write * v - old).unsqueeze(-2)


if triton is not None:

    @triton.jit
    def _step(
        S,
        K,
        V,
        A,
        E,
        W,
        OUT,
        SS: tl.constexpr,
        SK: tl.constexpr,
        SV: tl.constexpr,
        SA: tl.constexpr,
        SE: tl.constexpr,
        SW: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
    ):
        # A whole matrix fits in one program. No partial tiles or padded elements.
        pid = tl.program_id(0).to(tl.int64)
        b, h = pid // H, pid % H
        i = tl.arange(0, D)
        j = tl.arange(0, D)
        s0 = b * SS[0] + h * SS[1]
        s = tl.load(S + s0 + i[:, None] * SS[2] + j[None, :] * SS[3])
        key = tl.load(K + b * SK[0] + h * SK[1] + i * SK[2])
        value = tl.load(V + b * SV[0] + h * SV[1] + j * SV[2])
        # Scalar gates use zero last stride, including views into packed tensors.
        alpha = tl.load(A + b * SA[0] + h * SA[1] + i * SA[2])
        erase = tl.load(E + b * SE[0] + h * SE[1] + i * SE[2])
        write = tl.load(W + b * SW[0] + h * SW[1] + j * SW[2])
        prior = s * alpha[:, None]
        old = tl.sum(prior * (key * erase)[:, None], axis=0)
        new_state = prior + key[:, None] * (value * write - old)[None, :]
        tl.store(OUT + pid * D * D + i[:, None] * D + j[None, :], new_state)


def _validate(state, k, v, alpha, erase, write):
    args = (state, k, v, alpha, erase, write)
    if state.ndim != 4 or state.shape[2:] != (16, 16) or min(state.shape[:2]) < 1:
        raise ValueError("state must be [batch, heads, 16, 16], with positive batch and heads")
    b, h = state.shape[:2]
    if k.shape != (b, h, 16) or v.shape != k.shape:
        raise ValueError("k and v must be [batch, heads, 16]")
    if any(t.shape not in ((b, h, 1), (b, h, 16)) for t in (alpha, erase, write)):
        raise ValueError("gates must be [batch, heads, 1 or 16]")
    if any(t.device != state.device or t.dtype != torch.float32 for t in args):
        raise ValueError("All inputs must be FP32 tensors on the same device")
    if torch.is_grad_enabled() and any(t.requires_grad for t in args):
        raise ValueError("Inference only. Use torch_update for training.")


def _gate_stride(x):
    return (*x.stride()[:2], 0 if x.size(-1) == 1 else x.stride(-1))


def update(state, k, v, alpha, erase, write):
    """Launch one Triton program per head, returning fresh contiguous storage."""
    _validate(state, k, v, alpha, erase, write)
    if triton is None or not state.is_cuda:
        raise RuntimeError("update requires CUDA and Triton. Use torch_update on CPU or MPS.")
    b, h, d, _ = state.shape
    out = torch.empty_like(state, memory_format=torch.contiguous_format)
    with torch.cuda.device(state.device):
        _step[(b * h,)](
            state,
            k,
            v,
            alpha,
            erase,
            write,
            out,
            state.stride(),
            k.stride(),
            v.stride(),
            _gate_stride(alpha),
            _gate_stride(erase),
            _gate_stride(write),
            h,
            d,
            num_warps=1,
        )
    return out


def _inputs(batch, channels, device):
    rng = torch.Generator(device=device).manual_seed(20261230 + batch + channels)

    def draw(*shape):
        return torch.randn(*shape, generator=rng, device=device, dtype=torch.float32)

    state = draw(batch, 2, 16, 16)
    k = torch.nn.functional.normalize(draw(batch, 2, 16), dim=-1)
    v = draw(batch, 2, 16)
    a, e, w = draw(3, batch, 2, channels).sigmoid().unbind(0)
    return state, k, v, a, e, e if channels == 1 else w


def _compare(args, steps=5):
    """Check first update and the drift of a sequence with varying inputs."""
    original = args[0].clone()
    expected = actual = args[0]
    max_error = 0.0
    for i in range(steps):
        rest = args[1:] if i == 0 else tuple(t.roll(i, dims=-1) for t in args[1:])
        expected = torch_update(expected, *rest)
        actual = update(actual, *rest)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        max_error = max(max_error, (actual - expected).abs().max().item())
    torch.testing.assert_close(original, args[0], rtol=0, atol=0)
    return max_error


def _loop(func, args, inner):
    value = args[0]
    for _ in range(inner):
        value = func(value, *args[1:])
    return value


def _measure(args, graph_mode, trials, inner, warmup):
    """Interleave paired AB/BA timings on the same stream with CUDA events."""
    funcs = (torch_update, update)
    for _ in range(warmup):
        for func in funcs:
            func(*args)
    torch.cuda.synchronize()
    if graph_mode:
        runners, captured = [], []
        for func in funcs:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                value = _loop(func, args, inner)
            runners.append(graph.replay)
            captured.append(value)
        for replay in runners:
            replay()
        torch.testing.assert_close(captured[0], captured[1], rtol=2e-5, atol=2e-6)
    else:
        runners = [lambda func=f: _loop(func, args, inner) for f in funcs]
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    end.record()
    end.synchronize()
    samples = [[], []]
    for j in range(trials):
        for i in (j % 2, 1 - j % 2):
            start.record()
            runners[i]()
            end.record()
            end.synchronize()
            elapsed = 1000.0 * start.elapsed_time(end) / inner
            if elapsed <= 0:
                raise RuntimeError("Invalid event interval. Increase inner.")
            samples[i].append(elapsed)
    ratios = [a / b for a, b in zip(*samples, strict=True)]
    return {
        "torch_us": samples[0],
        "triton_us": samples[1],
        "torch_median_us": statistics.median(samples[0]),
        "triton_median_us": statistics.median(samples[1]),
        "median_paired_speedup": statistics.median(ratios),
    }


@torch.inference_mode()
def run_kernel_benchmark(*, trials=40, inner=32, warmup=50):
    """Time isolated state updates in eager mode and inside an unrolled CUDA graph."""
    if triton is None or not torch.cuda.is_available():
        raise RuntimeError("The kernel benchmark requires NVIDIA CUDA and Triton.")
    if min(trials, inner, warmup) < 1:
        raise ValueError("Timing counts must be positive")
    result = {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "dtype": "float32",
        "trials": trials,
        "updates_per_trial": inner,
        "warmup": warmup,
        "heads": 2,
        "head_size": 16,
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for batch in (1, 32, 128):
            for channels in (1, 16):
                args = _inputs(batch, channels, "cuda")
                error = _compare(args)
                row = {"batch": batch, "gate_channels": channels, "max_abs_error_5_steps": error}
                for mode in ("eager", "graph"):
                    row[mode] = _measure(args, mode == "graph", trials, inner, warmup)
                result["rows"].append(row)
    return result


if __name__ == "__main__":
    print(json.dumps(run_kernel_benchmark(), allow_nan=False, indent=2))
