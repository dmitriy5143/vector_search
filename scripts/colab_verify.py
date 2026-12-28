"""Recompute compact GPU summaries from either raw Colab JSON without running inference."""

import argparse
import hashlib
import itertools
import json
import statistics
from pathlib import Path

import numpy as np

from experiments.colab import benchmark as bench
from experiments.colab import qa_gpu

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_timings(point, names, inner, tol, slots):
    """The ith observation for every method is one matched rotation."""
    require(point["inner"] == inner, "wrong inner repeat count")
    require(set(point["us"]) == set(names), "missing timing series")
    require(point["atol"] == tol, "incorrect tolerance")
    for impl in ("v1", "v2"):
        errors = point["max_abs"][impl]
        require(
            len(errors) == slots and all(0 <= v <= tol for v in errors), "invalid parity result"
        )
    samples = {}
    for name in names:
        series = np.asarray(point["us"][name], dtype=np.float64)
        require(series.shape == (bench.SAMPLES,), "wrong number of observations")
        require(np.isfinite(series).all() and (series > 0).all(), "invalid timing")
        value = statistics.median(series.tolist())
        require(point["median_us"][name] == value, f"inconsistent median for {name}")
        point["median_us"][name] = value
        samples[name] = series
    index = np.random.default_rng(2025).integers(bench.SAMPLES, size=(2000, bench.SAMPLES))
    for base in ("torch", "v1"):
        ratios = samples[base] / samples["v2"]
        lo, hi = np.quantile(np.median(ratios[index], axis=1), [0.025, 0.975])
        values = [float(np.median(ratios)), float(lo), float(hi)]
        saved = point["paired_over_v2_median_ci95"][base]
        require(
            np.shape(saved) == (3,) and np.allclose(values, saved, atol=1e-10, rtol=1e-10),
            f"incorrect paired ratio or interval for {base}",
        )
        point["paired_over_v2_median_ci95"][base] = values


def verify_scan(data):
    """Check all independent eager and graph measurements against the same source snapshots."""
    meta, rows = data["meta"], data["rows"]
    require(meta["device"] == "cuda" and meta.get("gpu"), "need CUDA observations")
    require(meta["T"] == 128 and meta["dtype"] == "fp32", "invalid specialization")
    require(meta["inner"] == 3 and meta["samples"] == 30 and meta["warmup"] == 5, "invalid repeats")
    source = json.loads((ROOT / "results/colab/gdn_qa_raw.json").read_text())["meta"]
    for field in (
        "input_sha256",
        "checkpoint_sha256",
        "source_sha256",
        "run_sha256",
        "pairs",
        "seed",
    ):
        require(meta[field] == source[field], f"different QA payload: {field}")
    for path in ("gdn_scan.py", "scan_kernel.py"):
        checksum = hashlib.sha256((ROOT / "experiments/colab" / path).read_bytes()).hexdigest()
        require(meta["scan_sources"][path] == checksum, f"source changed: {path}")
    for path, digest in meta["source_sha256"].items():
        require(
            hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest,
            f"source changed: {path}",
        )
    for path, digest in (
        ("results/effdl/gated_deltanet_42.safetensors", meta["checkpoint_sha256"]),
        ("results/xquad_primary_full.trec.gz", meta["run_sha256"]),
    ):
        require(
            hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, f"changed: {path}"
        )
    grid = list(itertools.product(("eager", "graph"), (1, 5)))
    require([(r["mode"], r["batch"]) for r in rows] == grid, "expected complete grid with graphs")
    names = ("native", "packed", "scan")
    output = []
    picks = np.random.default_rng(2025).integers(30, size=(2000, 30))
    for row in rows:
        require("error" not in row, str(row.get("error")))
        for scope in ("reader", "mixer"):
            point = row[scope]
            times = {}
            for name in names:
                v = np.asarray(point["us"][name])
                require(
                    v.shape == (30,) and np.isfinite(v).all() and (v > 0).all(),
                    "invalid scan timing",
                )
                require(float(np.median(v)) == point["median_us"][name], "invalid median")
                mx, rel = point["errors"][name]
                require(0 <= mx <= 1e-3 and 0 <= rel <= 2e-4, "failed numerical parity")
                times[name] = v
            brief = [
                row["mode"],
                row["batch"],
                scope,
                *[round(float(np.median(times[k])), 3) for k in names],
            ]
            for base in names[:2]:
                r = times[base] / times["scan"]
                values = [np.median(r), *np.quantile(np.median(r[picks], axis=1), [0.025, 0.975])]
                require(
                    np.allclose(point["over_scan"][base], values, atol=1e-10, rtol=1e-10),
                    "wrong scan interval",
                )
                brief.extend(round(float(v), 4) for v in values)
            output.append(brief + point["errors"]["scan"])
    return {
        "gpu": meta["gpu"],
        "columns": "mode B scope native_us packed_us scan_us native_over_scan median_lo_hi packed_over_scan median_lo_hi max_abs rel_l2",
        "rows": output,
    }


def verify(data):
    meta, rows = data["meta"], data["rows"]
    trained = bool(meta.get("trained"))
    require(meta["device"] == "cuda" and meta.get("gpu"), "need CUDA observations")
    require(meta["revision"] == bench.REVISION and meta["seed"] == 42, "wrong data or seed")
    require(meta["samples"] == bench.SAMPLES and meta["warmup"] == 5, "wrong timing protocol")
    expected = itertools.product(("fp32", "fp16_amp"), (1, 5), (128,) if trained else bench.LENGTHS)
    require([(r["dtype"], r["batch"], r["length"]) for r in rows] == list(expected), "wrong grid")
    hashes = meta["source_sha256" if trained else "sources"]
    for path in (
        "experiments/gdn_prep/kernel.py",
        "experiments/gdn_prep/reference.py",
        "src/effdl/model.py",
        "src/effdl/kernel_bridge.py",
        "experiments/colab/benchmark.py",
    ):
        require(
            hashes[path] == hashlib.sha256((ROOT / path).read_bytes()).hexdigest(),
            f"source changed: {path}",
        )
    if trained:
        for path, digest in (
            ("experiments/colab/qa_gpu.py", hashes["experiments/colab/qa_gpu.py"]),
            ("src/effdl/features.py", hashes["src/effdl/features.py"]),
            ("results/effdl/gated_deltanet_42.safetensors", meta["checkpoint_sha256"]),
            ("results/xquad_primary_full.trec.gz", meta["run_sha256"]),
        ):
            require(
                hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, f"changed: {path}"
            )
        require(meta["input_shape"] == [5, 128, 392] and len(meta["pairs"]) == 5, "wrong E5 inputs")
    scopes = qa_gpu.SCOPES if trained else (("prepare", 20), ("reader", 2))
    for row in rows:
        require("error" not in row, str(row.get("error")))
        require(row["stride"][1:] == [384, 32, 1], "unexpected QKV layout")
        half = row["dtype"] == "fp16_amp"
        for scope, inner in scopes:
            prep = scope == "prepare"
            tol = (1e-3 if half else 2e-6) if prep else (2e-2 if half else 1e-3)
            names = bench.PREP if trained or prep else bench.READERS
            verify_timings(row[scope], names, inner, tol, 3 if prep else 1)
    summary = {
        "gpu": meta["gpu"],
        "torch": meta["torch"],
        "triton": meta["triton"],
        "failed": 0,
        "seed": 42,
    }
    if trained:
        summary.update(
            cuda=meta["cuda"],
            checkpoint_sha256=meta["checkpoint_sha256"],
            input_sha256=meta["input_sha256"],
            T=128,
            columns="dtype B then for prepare,mixer,reader: median_us(torch,v1,v2), torch_over_v2(median,lo,hi), max_abs_v2",
            rows=[qa_gpu.short_row(row) for row in rows],
        )
    else:
        summary.update(
            untrained=True,
            columns="dtype B T prep_us(torch,v1,v2) prep_ratio(torch/v2,lo,hi) prep_err reader_us(torch,v1,v2,linear,mha) reader_ratio(torch/v2,lo,hi) reader_err",
            rows=[bench.compact(row) for row in rows],
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--sha256", help="Digest printed after GDN_RAW or GDN_QA_RAW")
    args = parser.parse_args()
    raw = args.raw.read_bytes()
    if args.sha256:
        require(hashlib.sha256(raw).hexdigest() == args.sha256, "raw file checksum mismatch")
    data = json.loads(raw)
    if "scan_sources" in data["meta"]:
        summary = verify_scan(data)
        label = "GDN_SCAN_JSON"
    else:
        summary = verify(data)
        label = "GDN_JSON" if summary.get("untrained") else "GDN_QA_JSON"
    print(label, json.dumps(summary, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
