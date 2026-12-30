"""One Triton program per head over an already known history. See protocol.md."""

import argparse
import hashlib
import itertools
import json
import random
from pathlib import Path

import numpy as np
import torch

from experiments.cycle2.scaling import run as base
from src.effdl.associative import delta_step

if torch.cuda.is_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _prefill(KV, A, E, W, OUT, T: tl.constexpr):
        pid = tl.program_id(0)
        batch = pid // 2
        head = pid % 2
        c = tl.arange(0, 16)
        state = tl.zeros((16, 16), tl.float32)
        for t in range(T):
            z = (batch * T + t) * 32
            idx = z + head * 16 + c
            k = tl.load(KV + 2 * z + head * 16 + c)
            v = tl.load(KV + 2 * z + 32 + head * 16 + c)
            a = tl.load(A + idx)
            e = tl.load(E + idx)
            w = tl.load(W + idx)
            retained = state * a[:, None]
            old = tl.sum(retained * (e * k)[:, None], axis=0)
            state = retained + k[:, None] * (w * v - old)[None, :]
        tl.store(OUT + pid * 256 + c[:, None] * 16 + c[None, :], state)


HERE = Path(__file__).parent
LENGTHS = (16, 64, 256, 1024)
BATCHES = (1, 16)
REPEATS = 15
NAMES = ("gate", "torch_scan", "triton_scan", "read", "torch_total", "triton_total", "attention")
INNER = (5, 1, 5, 20, 1, 5, 10)


def inputs(batch, length, mode, device):
    data = base.evaluation_batch(length, mode)
    return (
        data.pairs[:batch].contiguous().to(device),
        data.queries[:batch].contiguous().to(device),
        data.labels[:batch].to(device),
    )


def project(pairs, model):
    return tuple(t.contiguous() for t in model(*pairs.unbind(2)))


def scan(pairs, coeff):
    state = base.initial(pairs, "gdn2")
    for x, a, e, w in zip(pairs.unbind(1), *[part.unbind(1) for part in coeff], strict=True):
        state = delta_step(state, *x.unbind(1), a, e, w)
    return state


def fused(pairs, coeff):
    b, t = pairs.shape[:2]
    if (
        pairs.shape[2:] != (2, 2, 16)
        or not pairs.is_cuda
        or pairs.dtype != torch.float32
        or not pairs.is_contiguous()
    ):
        raise ValueError("Require contiguous CUDA FP32 pairs")
    if len(coeff) != 3 or any(
        v.shape != (b, t, 2, 16)
        or not v.is_contiguous()
        or v.dtype != torch.float32
        or v.device != pairs.device
        for v in coeff
    ):
        raise ValueError("Require contiguous CUDA FP32 gates")
    state = pairs.new_empty(b, 2, 16, 16)
    _prefill[(2 * b,)](pairs, *coeff, state, T=t, num_warps=1)
    return state


def memory_read(state, q):
    return base.read(state, q, "gdn2", 0)


def attention(kv, q):
    return base.read(kv, q, "attention", kv.size(-2))


def max_err(a, b):
    return (a - b).abs().max().item()


def check_tensors(x, y):
    torch.testing.assert_close(x, y, atol=1e-4, rtol=1e-4)
    return max_err(x, y)


def validate_cpu(pairs, queries, model):
    step = base.write(pairs, "gdn2", model, base.initial(pairs, "gdn2"))
    chunk = scan(pairs, project(pairs, model))
    logits = [memory_read(s, queries) for s in (step, chunk)]
    return {
        "state_max": check_tensors(step, chunk),
        "logits_max": check_tensors(*logits),
        "flips": int((logits[0].argmax(-1) != logits[1].argmax(-1)).sum()),
    }


def validate_gpu(ref, compiled, queries, kv, labels):
    logits = [memory_read(t, queries) for t in (ref, compiled)]
    choices = [x.argmax(-1) for x in (*logits, attention(kv, queries))]
    return {
        "state_max": check_tensors(ref, compiled),
        "logits_max": check_tensors(*logits),
        "flips": int((choices[0] != choices[1]).sum()),
        "correct": [int((p == labels).sum()) for p in choices],
        "queries": labels.numel(),
    }


def times(ops, seed):
    rng = random.Random(seed)
    peaks = {}
    values = {name: [] for name in NAMES}
    for op in ops:
        for _ in range(3):
            op()
    torch.cuda.synchronize()
    for name, op in zip(NAMES, ops, strict=True):
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        op()
        torch.cuda.synchronize()
        peaks[name] = torch.cuda.max_memory_allocated() - start
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    end.record()
    end.synchronize()
    for _ in range(REPEATS):
        for i in rng.sample(range(len(ops)), len(ops)):
            op = ops[i]
            start.record()
            for _ in range(INNER[i]):
                op()
            end.record()
            end.synchronize()
            values[NAMES[i]].append(start.elapsed_time(end) * 1000 / INNER[i])
    return {"us": values, "peak_extra_bytes": peaks}


def summary(rows):
    out = []
    expected = list(itertools.product(base.MODES, BATCHES, LENGTHS))
    if [(r["mode"], r["batch"], r["length"]) for r in rows] != expected:
        raise ValueError("Incomplete run")
    for r in rows:
        t = {k: np.asarray(r["us"][k]) for k in NAMES}
        if any(len(v) != REPEATS or not np.isfinite(v).all() or v.min() <= 0 for v in t.values()):
            raise ValueError("Incomplete measurements")
        if r["check"]["queries"] != r["batch"] * base.NQUERY:
            raise ValueError("Wrong validation sample")
        item = {k: r[k] for k in ("mode", "length", "batch", "check", "peak_extra_bytes")}
        item["median_us"] = {k: float(np.median(v)) for k, v in t.items()}
        for name in ("scan", "total"):
            ratio = t[f"torch_{name}"] / t[f"triton_{name}"]
            item[name + "_speedup"] = float(np.median(ratio))
            item[name + "_wins"] = int((ratio > 1).sum())
        out.append(item)
    return out


def hashes():
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (
            Path(__file__),
            base.ROOT / "run.py",
            base.ROOT / "weights.npz",
            HERE.parents[2] / "src" / "effdl" / "associative.py",
        )
    }


def operations(pairs, q, model, coeff, reference, kv):
    return (
        lambda: project(pairs, model),
        lambda: scan(pairs, coeff),
        lambda: fused(pairs, coeff),
        lambda: memory_read(reference, q),
        lambda: memory_read(scan(pairs, project(pairs, model)), q),
        lambda: memory_read(fused(pairs, project(pairs, model)), q),
        lambda: attention(kv, q),
    )


@torch.inference_mode()
def run(device):
    model = base.load_model(base.ROOT, "gdn2", 42, device)
    rows = []
    for i, (mode, batch, length) in enumerate(itertools.product(base.MODES, BATCHES, LENGTHS)):
        pairs, q, labels = inputs(batch, length, mode, device)
        row = {"mode": mode, "batch": batch, "length": length}
        if device == "cpu":
            row["check"] = validate_cpu(pairs, q, model)
        else:
            coeff = project(pairs, model)
            reference = scan(pairs, coeff)
            output = fused(pairs, coeff)
            kv = pairs.permute(0, 2, 3, 1, 4)
            row["check"] = validate_gpu(reference, output, q, kv, labels)

            row.update(times(operations(pairs, q, model, coeff, reference, kv), 730 + i))
        rows.append(row)
        print(mode, batch, length, row["check"], flush=True)
    env = {"torch": str(torch.__version__), "device": device}
    if device == "cuda":
        env.update(
            model=torch.cuda.get_device_name(), triton=triton.__version__, cuda=torch.version.cuda
        )
    return {
        "environment": env,
        "sha256": hashes(),
        "repetitions": REPEATS,
        "inner": dict(zip(NAMES, INNER, strict=True)),
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), required=True)
    opt = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    result = run(opt.device)
    if opt.device == "cuda":
        summary(result["rows"])
    (HERE / f"{opt.device}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
