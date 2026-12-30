"""Portable GPU benchmark for the frozen history-conditioned evidence selectors.

The standalone launcher adds only three small source modules and losslessly
compressed NumPy arrays. It requires PyTorch, NumPy and Triton, and never uses
network access, a mounted Google Drive, model downloads or pickle.
"""

import base64
import hashlib
import importlib
import io
import json
import lzma
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

METHODS = ("graph_contrast", "graph_attention", "gdn", "gdn2")
SPLITS = {"multiq": (16, 5), "proof": (32, 8)}
SEEDS = (42, 43, 44)


def load_pack(blob, digest):
    compressed = base64.b64decode(blob)
    if hashlib.sha256(compressed).hexdigest() != digest:
        raise ValueError("Invalid benchmark payload checksum")
    with np.load(io.BytesIO(lzma.decompress(compressed)), allow_pickle=False) as archive:
        data = dict(archive)
    for task in SPLITS:
        key = task + ".edges"
        data[key] = data[key].transpose(1, 2, 3, 0).copy()
    return data


def inputs(data, task, batch, device):
    count, _ = SPLITS[task]
    index = np.arange(batch) % count
    return tuple(
        torch.from_numpy(data[task + "." + k][index]).to(device) for k in ("x", "edges", "valid")
    )


def runner(chain, step_fn, data, task, name, args):
    """Both paths reuse exactly the same selector code and move only the delta update."""

    class Model(chain.ChainSelector):
        def advance(self, encoded, state, choice, mode="full"):
            return super().advance(encoded, state, choice, mode, update=step_fn)

    nets = []
    for seed in SEEDS:
        prefix = f"{task}.{name}.{seed}."
        net = Model(name, args[0].size(-1), args[1].size(-1))
        weights = {
            k[len(prefix) :]: torch.from_numpy(v) for k, v in data.items() if k.startswith(prefix)
        }
        net.load_state_dict(weights)
        nets.append(net.eval().to(args[0].device))
    return lambda: chain.select(nets, *args, SPLITS[task][1])


def compare_outputs(ref, candidate):
    torch.testing.assert_close(ref[0], candidate[0], atol=0, rtol=0)
    torch.testing.assert_close(ref[1], candidate[1], atol=5e-5, rtol=5e-5)
    return float((candidate[1] - ref[1]).abs().max())


def measure(functions, refs, rounds, warmup, graph):
    """Alternate variants with full GPU synchronization, in milliseconds per batch."""
    captured = []
    if graph:
        for fn, ref in zip(functions, refs, strict=True):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                value = fn()
            g.replay()
            compare_outputs(ref, value)
            captured.append((g, value))
        functions = [g.replay for g, _ in captured]
    for _ in range(warmup):
        for fn in functions:
            fn()
    torch.cuda.synchronize()
    rows = [[] for _ in functions]
    for i in range(rounds):
        order = range(len(functions))
        for j in order if i % 2 == 0 else reversed(order):
            start = time.perf_counter_ns()
            functions[j]()
            torch.cuda.synchronize()
            rows[j].append((time.perf_counter_ns() - start) / 1e6)
    result = {}
    for name, samples in zip(("torch", "triton"), rows):
        result[name] = {
            "p50_ms": statistics.median(samples),
            "p95_ms": float(np.quantile(samples, 0.95)),
            "samples_ms": samples,
        }
    if len(rows) > 1:
        result["paired_speedup"] = statistics.median(a / b for a, b in zip(*rows, strict=True))
    return result


def selection_row(chain, step, assoc, data, task, name, batch, device, rounds, warmup):
    args = inputs(data, task, batch, device)
    functions = [runner(chain, assoc.delta_step, data, task, name, args)]
    ref = functions[0]()
    archived = torch.from_numpy(
        data[f"{task}.reference.{name}"][np.arange(batch) % SPLITS[task][0]]
    )
    changed = int((ref[0].cpu() != archived).any(1).sum())
    if not torch.isfinite(ref[1]).all():
        raise FloatingPointError("Non-finite selection logits")
    row = {
        "task": task,
        "arch": name,
        "batch": batch,
        "distinct_inputs": min(batch, SPLITS[task][0]),
        "candidates": args[0].size(1),
        "steps": SPLITS[task][1],
        "changed_vs_mps_archive": changed,
    }
    refs = [ref]
    if name != "graph_attention":
        op = step.update if device == "cuda" else step.torch_update
        other = runner(chain, op, data, task, name, args)
        result = other()
        row["max_abs_logit_error"] = compare_outputs(ref, result)
        if device == "cuda":
            functions.append(other)
            refs.append(result)
    if device == "cuda":
        row["eager"] = measure(functions, refs, rounds, warmup, False)
        row["graph"] = measure(functions, refs, rounds, warmup, True)
    return row


def compact(row, key, unit):
    v = row[key]
    if unit == "ms":
        a = v["torch"]["p50_ms"]
        if "triton" not in v:
            return f"{a:.3f} / -- / --"
        b, r = v["triton"]["p50_ms"], v["paired_speedup"]
    else:
        a, b, r = v["torch_median_us"], v["triton_median_us"], v["median_paired_speedup"]
    return f"{a:.3f} / {b:.3f} / {r:.3f}"


@torch.inference_mode()
def run(chain, step, assoc, data, destination, digest, rounds=20, warmup=5, check_cpu=False):
    if not check_cpu and (not torch.cuda.is_available() or step.triton is None):
        raise RuntimeError("Select an NVIDIA GPU runtime with Triton")
    device = "cpu" if check_cpu else "cuda"
    selection = {
        "device": device,
        "torch": str(torch.__version__),
        "dtype": "float32",
        "seeds": SEEDS,
        "rounds": rounds,
        "warmup": warmup,
        "geometry": [2, 16, 16],
        "sample": "MultiQ fold 0, first 16 twice; ProofWriter dev, first 32",
        "rows": [],
    }
    report = {"selection": selection, "kernel": None, "payload_sha256": digest, "errors": []}

    def save():
        if destination is not None:
            Path(destination).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    if not check_cpu:
        selection.update(
            gpu=torch.cuda.get_device_name(),
            triton=step.triton.__version__,
            cuda=torch.version.cuda,
        )
        print(
            selection["gpu"],
            selection["torch"],
            selection["cuda"],
            selection["triton"],
            "FP32",
            flush=True,
        )
        print(
            "Kernel us | B channels | eager and CUDA Graph: torch / Triton / paired ratio",
            flush=True,
        )
        report["kernel"] = step.run_kernel_benchmark(trials=30, inner=24, warmup=30)
        save()
        for row in report["kernel"]["rows"]:
            print(
                "K",
                row["batch"],
                row["gate_channels"],
                *(compact(row, k, "us") for k in ("eager", "graph")),
                flush=True,
            )
        print(
            "Selector ms | task model B | eager and CUDA Graph: torch / Triton / paired ratio",
            flush=True,
        )
    for task in SPLITS:
        for name in METHODS:
            for batch in (1, 32):
                try:
                    row = selection_row(
                        chain, step, assoc, data, task, name, batch, device, rounds, warmup
                    )
                except Exception as error:
                    if check_cpu:
                        raise
                    message = f"{task} {name} {batch}: {type(error).__name__} {str(error)[:350]}"
                    report["errors"].append(message)
                    print("ERROR", message, flush=True)
                    save()
                    continue
                selection["rows"].append(row)
                if not check_cpu:
                    print(
                        task,
                        name,
                        batch,
                        *(compact(row, k, "ms") for k in ("eager", "graph")),
                        flush=True,
                    )
                save()
    rows = selection["rows"]
    print(
        "checked rows",
        len(rows),
        "errors",
        len(report["errors"]),
        "max logit diff",
        max((r.get("max_abs_logit_error", 0.0) for r in rows), default=0),
        "vs MPS changed rows (incl. repeats)",
        sum(r["changed_vs_mps_archive"] for r in rows),
        flush=True,
    )
    if report["errors"] or len(rows) != 16:
        raise RuntimeError("Incomplete report, see errors in output JSON")
    return report


def launch(sources, blob, digest, check_cpu=False, destination="/content/final_graph.json"):
    """Use real source files for Triton JIT, including when launched using exec."""
    data = load_pack(blob, digest)
    with tempfile.TemporaryDirectory(prefix="selectors_") as temporary:
        package = Path(temporary) / "bench"
        package.mkdir()
        (package / "__init__.py").write_text("")
        for name, source in sources.items():
            (package / (name + ".py")).write_text(source)
        token = Path(temporary).name
        sys.path.insert(0, str(Path(temporary).parent))
        try:
            chain, step, assoc = (
                importlib.import_module(token + ".bench." + m)
                for m in ("chain", "assoc_triton", "associative")
            )
        finally:
            sys.path.pop(0)
        if check_cpu:
            return run(chain, step, assoc, data, None, digest, check_cpu=True)
        if not torch.cuda.is_available():
            raise RuntimeError("This benchmark requires an NVIDIA GPU")
        old = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.cuda.synchronize()
            with torch.cuda.stream(torch.cuda.Stream()):
                return run(chain, step, assoc, data, destination, digest)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old
