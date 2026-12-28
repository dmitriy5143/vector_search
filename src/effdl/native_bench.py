"""Paired latency at real QA shapes and agreement of two native GDN inference paths."""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from scripts.xquad_blind import sources
from src.experiment.encoder import Encoder

from .evaluate import intervals
from .features import inputs
from .native_scan import FLAGS, accelerate
from .train import RUN, SEEDS, load, score
from .xquad_route import baseline, build_inputs, doc_scores, document_model

REPORT = RUN / "native_bench.json"
SEED = 2025
REPEATS = 41
LENGTHS = (32, 64, 128, 256)


def compare(device, tensors):
    _, x, bounds, passages, spans = tensors
    results = {}
    for task in ("reader", "document"):
        ordinary = []
        optimized = []
        values = {}
        for seed in SEEDS:
            original = (load if task == "reader" else document_model)("gated_deltanet", seed).to(
                device
            )
            fast = accelerate(original)
            if task == "reader":
                a, b = [score(m, passages, {"bounds": spans}, device) for m in (original, fast)]
            else:
                a, b = [doc_scores(m, x, bounds[:, :, 1] > 0, device) for m in (original, fast)]
            ordinary.append(a)
            optimized.append(b)
        for label, a, b in zip(
            [*map(str, SEEDS), "ensemble"],
            ordinary + [np.mean(ordinary, 0)],
            optimized + [np.mean(optimized, 0)],
            strict=True,
        ):
            if task == "reader":
                decisions = [intervals(v, {"bounds": spans}) for v in (a, b)]
                changed = np.any(decisions[0] != decisions[1], 1)
                mask = spans[:, :, 1] > 0
                error = np.abs(a[mask] - b[mask])
            else:
                changed = a.argmax(1) != b.argmax(1)
                error = np.abs(a - b)
            if not np.isfinite(error).all() or error.max() > 1e-3:
                raise ValueError(f"{device} {task} {label}: numerical mismatch {error.max()}")
            values[label] = {
                "max_abs": float(error.max()),
                "mae": float(error.mean()),
                "changed": int(changed.sum()),
                "n": len(changed),
            }
        results[task] = values
    return results


def summaries(timings):
    """Nested lists are times per invocation in nanoseconds, paired by row."""
    out = {}
    for shape, t in timings.items():
        s = {}
        base = np.asarray(t["gated_deltanet"], float)
        for k, values in t.items():
            a = np.asarray(values, float)
            if len(a) != REPEATS or not np.isfinite(a).all() or min(a) <= 0:
                raise ValueError("Invalid timing series")
            s[k] = {
                "p50_ms": float(np.median(a) / 1e6),
                "p95_ms": float(np.quantile(a, 0.95) / 1e6),
            }
        ratio = base / np.asarray(t["native"])
        bootstrap = np.random.default_rng(SEED).choice(ratio, size=(2000, len(ratio)), replace=True)
        s["paired"] = {
            "median_speedup": float(np.median(ratio)),
            "wins": int(sum(ratio > 1)),
            "ci95": np.quantile(np.median(bootstrap, 1), [0.025, 0.975]).tolist(),
        }
        out[shape] = s
    return out


def features(encoder):
    docs, _, questions, _ = sources()
    wide, forward, rows = baseline()
    # Fixed real batches, independent of correctness. Recompute boundary features at each limit.
    chosen = np.random.default_rng(SEED).choice(rows, size=REPEATS + 6, replace=False)
    for length in LENGTHS:
        for task in ("reader", "document"):
            if task == "reader":
                idx = chosen
                passages = forward[chosen, 0]
            else:
                idx = np.repeat(chosen, 5)
                passages = wide[chosen, :5].ravel()
            pieces = []
            for pos in range(0, len(idx), 32):
                data, _ = inputs(
                    encoder,
                    [questions[i] for i in idx[pos : pos + 32]],
                    [docs[i] for i in passages[pos : pos + 32]],
                    length,
                )
                pieces.append(data)
            yield (
                task,
                length,
                torch.from_numpy(np.concatenate(pieces))
                .float()
                .reshape(len(chosen), -1, length, 392),
            )


def timed(device, batches):
    timings = {}
    rng = np.random.default_rng(SEED)
    for task, length, features in batches:
        factory = load if task == "reader" else document_model
        names = ("linear_attn", "full_attn", "hybrid", "gated_deltanet")
        models = {k: factory(k, 42).to(device).eval() for k in names}
        models["native"] = accelerate(models["gated_deltanet"])
        samples = defaultdict(list)
        for step, x in enumerate(features):
            batch = x.to(device).contiguous()
            if device == "mps":
                torch.mps.synchronize()
            for k in rng.permutation(list(models)):
                model = models[str(k)]
                t = perf_counter_ns()
                result = model(batch)
                if device == "mps":
                    torch.mps.synchronize()
                delta = perf_counter_ns() - t
                del result
                if step >= 6:
                    samples[str(k)].append(delta)
        key = f"{task}_{length}"
        timings[key] = dict(samples)
        print(
            device, key, {k: round(np.median(v) / 1e6, 3) for k, v in samples.items()}, flush=True
        )
    return timings


def hardware():
    cc = shutil.which("clang++") or shutil.which("g++")
    cpu = platform.processor()
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu": cpu,
        "torch": torch.__version__,
        "compiler": subprocess.check_output([cc, "--version"], text=True).splitlines()[0],
        "flags": list(FLAGS),
    }


def digest():
    return {
        f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
        for f in ("cpu_scan.cpp", "native_scan.metal", "native_scan.py")
    }


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    mps = torch.backends.mps.is_available()
    encoder = Encoder(device="mps" if mps else "cpu")
    tensors = build_inputs(encoder)
    batches = list(features(encoder))
    info = {
        "seed": SEED,
        "repeats": REPEATS,
        "warmup": 6,
        "threads": torch.get_num_threads(),
        "hardware": hardware(),
        "kernel_sha256": digest(),
        "devices": {},
    }
    for dev in ["cpu", "mps"] if mps else ["cpu"]:
        numeric = compare(dev, tensors)
        print(dev, numeric, flush=True)
        raw = timed(dev, batches)
        info["devices"][dev] = {"agreement": numeric, "raw_ns": raw, "stats": summaries(raw)}
    REPORT.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


def verify():
    d = json.loads(REPORT.read_text())
    assert d["kernel_sha256"] == digest()
    assert d["repeats"] == REPEATS and d["threads"] == 2
    for device, results in d["devices"].items():
        assert device in ("cpu", "mps")
        assert set(results["raw_ns"]) == {
            f"{task}_{length}" for task in ("reader", "document") for length in LENGTHS
        }
        np.testing.assert_equal(summaries(results["raw_ns"]), results["stats"])
        for task, values in results["agreement"].items():
            for seed, v in values.items():
                assert seed in {"42", "43", "44", "ensemble"} and v["n"] == (
                    1190 if task == "reader" else 93
                )
                assert v["max_abs"] <= 1e-3 and 0 <= v["changed"] <= v["n"]
    print("Verified raw latency samples, kernel digests and numerical tolerances")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    if p.parse_args().verify:
        verify()
    else:
        run()
