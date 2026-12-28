"""One-GPU, forward-only latency probe. No fitted weights, qrels, span labels or training."""

import argparse
import copy
import hashlib
import json
import re
import statistics
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from src.effdl import kernel_bridge as bridge
from src.effdl.model import build_model

REVISION = "10e84c49c62a703744e15477894e10e5ecda8035"
FILES = {
    "corpus": ("dfad07fa234ade2cf53ed315756ba561250dc752e87178a88005e4edb7482cc5", 240),
    "queries": ("71287692e0ef160e620ce085e7ba2cad5f626ca9076cfc948fbe7786a9dcbedf", 1190),
}
SEED = 42
LENGTHS = (32, 64, 128, 256)
PREP = ("torch", "v1", "v2")
READERS = ("torch", "v1", "v2", "linear", "mha")
SAMPLES = 30


def download(name):
    digest, n = FILES[name]
    for rev in (REVISION, REVISION, "main"):
        url = f"https://huggingface.co/datasets/kaengreg/rus-xquad/resolve/{rev}/{name}.jsonl"
        try:
            with urllib.request.urlopen(url, timeout=20) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"{name} checksum mismatch")
            rows = {r["_id"]: r["text"] for r in map(json.loads, raw.splitlines())}
            if len(rows) != n:
                raise ValueError(f"Unknown {name} split")
            return rows
        except OSError:
            if rev == "main":
                raise
            time.sleep(1)


def features(corpus, queries):
    """One question, five long candidates. No relevance information is used."""

    def tokens(text):
        return re.findall(r"\w+|[^\w\s]", text.casefold())

    query_id = sorted(queries)[SEED % len(queries)]
    words = tokens(queries[query_id])
    terms = {w for w in words if len(w) > 2}
    passages = {i: tokens(s) for i, s in corpus.items()}
    ranked = sorted(
        passages,
        key=lambda i: (-min(256, len(passages[i])), -len(terms.intersection(passages[i])), i),
    )[:5]
    if len(ranked) != 5:
        raise ValueError("Need five candidate documents")
    # Seeded random token vectors to exercise the exact input width, without E5.
    rng = np.random.default_rng(SEED)
    vocabulary = sorted(set(words).union(*(set(passages[i][:256]) for i in ranked)))
    vectors = {w: rng.standard_normal(384).astype(np.float32) for w in vocabulary}
    x = np.zeros((5, 256, 392), dtype=np.float32)
    question = np.mean([vectors[w] for w in words], axis=0)
    for i, idx in enumerate(ranked):
        for j, w in enumerate(passages[idx][:256]):
            x[i, j, :384] = vectors[w] + question
            x[i, j, 384:] = (
                w in terms,
                w.isalpha(),
                w.isdigit(),
                len(w) / 20,
                j / 256,
                j == 0,
                w in words,
                1,
            )
    return torch.from_numpy(x), {
        "query": query_id,
        "passages": ranked,
        "tokens": [len(passages[i]) for i in ranked],
        "features_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
    }


def models(device, dtype):
    torch.manual_seed(SEED)

    def create(arch):
        return build_model(arch, 392).eval().to(device=device, dtype=dtype)

    gdn = bridge.set_prep(create("gated_deltanet"), "reference")
    result = {"torch": gdn, "linear": create("linear_attn"), "mha": create("full_attn")}
    if device == "cuda":
        result["v1"] = bridge._other_model(gdn, bridge._contiguous())
        result["v2"] = bridge.set_prep(copy.deepcopy(gdn), "triton")
    return result


def operations(models_by_name, x):
    m = models_by_name["torch"]
    layer = m.blocks[0].mixer.inner
    h = m.blocks[0].norm1(m.embedding(x))
    qkv = layer._convolve((layer.q_proj(h), layer.k_proj(h), layer.v_proj(h)))
    q, k, _ = [a.reshape(*x.shape[:2], layer.h, layer.dh) for a in qkv]
    beta = layer.b_proj(h)
    if q.stride(1) != 384 or k.stride(1) != 384 or q.dtype != x.dtype or beta.dtype != x.dtype:
        raise RuntimeError(
            f"Unexpected strided layout or dtype: {q.stride()} {q.dtype} {beta.dtype}"
        )
    prep = {
        name: bridge._operations(models_by_name[name], x, h, (q, k, beta))["prepare"]
        for name in PREP
        if name in models_by_name
    }
    full = {name: (lambda m=m: m(x)) for name, m in models_by_name.items()}
    return {"prepare": prep, "reader": full}, list(q.stride())


def check(ops, scope, half):
    tol = (1e-3 if half else 2e-6) if scope == "prepare" else (2e-2 if half else 1e-3)
    errors = {}
    outputs = {}
    for name, op in ops.items():
        out = op()
        tensors = out if isinstance(out, tuple) else (out,)
        if not all(t.isfinite().all() for t in tensors):
            raise FloatingPointError(f"Nonfinite {scope}/{name}")
        outputs[name] = tensors
        if name in ("v1", "v2"):
            delta = [
                float((t.float() - r.float()).abs().max())
                for t, r in zip(tensors, outputs["torch"], strict=True)
            ]
            if max(delta) > tol:
                raise AssertionError(f"{scope}/{name} errors {delta} exceed {tol}")
            errors[name] = delta
    return {"max_abs": errors, "atol": tol}


def timings(ops, inner):
    names = list(ops)
    rotations = [names[i:] + names[:i] for i in range(len(names))]
    orders = rotations + [o[::-1] for o in rotations]
    for op in ops.values():
        for _ in range(5):
            op()
    torch.cuda.synchronize()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    stop.record()
    stop.synchronize()
    raw = {name: [] for name in names}
    for i in range(SAMPLES):
        for name in orders[i % len(orders)]:
            op = ops[name]
            start.record()
            for _ in range(inner):
                op()
            stop.record()
            stop.synchronize()
            raw[name].append(start.elapsed_time(stop) * 1000 / inner)
    if not all(np.isfinite(t).all() and min(t) > 0 for t in raw.values()):
        raise FloatingPointError("Invalid event time")
    ratios = {}
    picks = np.random.default_rng(2025).integers(SAMPLES, size=(2000, SAMPLES))
    for base in ("torch", "v1"):
        values = np.asarray(raw[base]) / raw["v2"]
        lo, hi = np.quantile(np.median(values[picks], axis=1), [0.025, 0.975])
        ratios[base] = [float(np.median(values)), float(lo), float(hi)]
    return {
        "inner": inner,
        "us": raw,
        "median_us": {k: statistics.median(v) for k, v in raw.items()},
        "paired_over_v2_median_ci95": ratios,
    }


def compact(row):
    values = [row["dtype"], row["batch"], row["length"]]
    if "error" in row:
        return values + [row["error"][:120]]
    for scope, names in (("prepare", PREP), ("reader", READERS)):
        record = row[scope]
        values.extend(round(record["median_us"][n], 2) for n in names)
        values.extend(round(x, 4) for x in record["paired_over_v2_median_ci95"]["torch"])
        values.append(float(f"{max(record['max_abs']['v2']):.4g}"))
    return values


@torch.inference_mode()
def run(path, cpu=False):
    device = "cpu" if cpu else "cuda"
    if not cpu and not torch.cuda.is_available():
        raise RuntimeError("Enable an NVIDIA GPU in Colab before running this cell")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    meta = {
        "torch": str(torch.__version__),
        "device": device,
        "features": "random-token+lexical",
        "model": "untrained 2x128 H4 D32, input 392",
        "seed": SEED,
        "revision": REVISION,
        "files": FILES,
        "samples": SAMPLES,
        "warmup": 5,
        "numpy": np.__version__,
    }
    if not cpu:
        import triton

        meta.update(
            gpu=torch.cuda.get_device_name(),
            cuda=torch.version.cuda,
            triton=triton.__version__,
            capability=torch.cuda.get_device_capability(),
        )
    print("GDN_START", device, meta.get("gpu"), flush=True)
    inputs, meta["data"] = features(download("corpus"), download("queries"))
    hashes = Path(__file__).with_name("sources.json")
    if hashes.exists():
        meta["sources"] = json.loads(hashes.read_text())
    rows = []
    for half in (False, True):
        dtype = torch.float16 if half else torch.float32
        layers = models(device, dtype)
        for b in (1, 5):
            for t in LENGTHS:
                row = {"dtype": "fp16_amp" if half else "fp32", "batch": b, "length": t}
                try:
                    x = inputs[:b, :t].contiguous().to(device=device, dtype=dtype)
                    with torch.autocast(device, dtype=torch.float16, enabled=half):
                        ops, row["stride"] = operations(layers, x)
                        for scope in ("prepare", "reader"):
                            row[scope] = check(ops[scope], scope, half)
                            if not cpu:
                                row[scope].update(
                                    timings(ops[scope], 20 if scope == "prepare" else 2)
                                )
                except (
                    RuntimeError,
                    ValueError,
                    TypeError,
                    AssertionError,
                    ArithmeticError,
                    ImportError,
                ) as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                    print("GDN_ERROR", row["dtype"], b, t, row["error"][:300], flush=True)
                rows.append(row)
                path.write_text(json.dumps({"meta": meta, "rows": rows}, allow_nan=False))
            print("GDN_GROUP", row["dtype"], b, flush=True)
    failures = sum("error" in row for row in rows)
    print("GDN_RAW", path, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    if not cpu:
        summary = {
            "gpu": meta["gpu"],
            "torch": meta["torch"],
            "triton": meta["triton"],
            "seed": SEED,
            "untrained": True,
            "failed": failures,
            "columns": "dtype B T prep_us(torch,v1,v2) prep_ratio(torch/v2,lo,hi) prep_err reader_us(torch,v1,v2,linear,mha) reader_ratio(torch/v2,lo,hi) reader_err",
            "rows": [compact(row) for row in rows],
        }
        print("GDN_JSON " + json.dumps(summary, separators=(",", ":"), allow_nan=False), flush=True)
    if failures:
        raise RuntimeError(f"{failures}/16 failed. Check GDN_ERROR and raw rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cpu-check", action="store_true", help="Check all inputs and Torch paths, no GPU timings"
    )
    args = parser.parse_args()
    run(args.out, args.cpu_check)
