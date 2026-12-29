"""Portable timing helper for the local/Jupyter selector benchmark."""

import platform
import statistics
import time

import numpy as np
import torch


def nets_for(module, pack, task, arch, device):
    models = []
    for seed in (42, 43, 44):
        prefix = f"{task}.{arch}.{seed}."
        net = module.Selector(arch, pack[task + ".x"].shape[2], pack[task + ".edges"].shape[-1])
        net.load_state_dict(
            {
                k[len(prefix) :]: torch.from_numpy(value)
                for k, value in pack.items()
                if k.startswith(prefix)
            }
        )
        models.append(net.to(device).eval())
    return models


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()
    if device == "mps":
        torch.mps.synchronize()


def measure(functions, device, rounds, warmup, graph=False):
    """Synchronized wall time per batch. Reverse the order on alternate trials."""
    for _ in range(warmup):
        for fn in functions:
            fn()
    synchronize(device)
    captured = []
    if graph:
        for fn in functions:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                value = fn()
            captured.append((g, value))
        functions = [g.replay for g, _ in captured]
        for fn in functions:
            fn()
        synchronize(device)
        if len(captured) == 2:
            torch.testing.assert_close(captured[0][1][0], captured[1][1][0])
    rows = [[] for _ in functions]
    for i in range(rounds):
        order = list(range(len(functions)))
        for j in order if i % 2 == 0 else order[::-1]:
            start = time.perf_counter_ns()
            functions[j]()
            synchronize(device)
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


@torch.inference_mode()
def run(module, step, pack, device, rounds=30, warmup=7):
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    report = {
        "device": device,
        "torch": str(torch.__version__),
        "dtype": "float32",
        "system": platform.system() + " " + platform.machine(),
        "rounds": rounds,
        "warmup": warmup,
        "model_count": 3,
        "geometry": [2, 16, 16],
        "rows": [],
    }
    if device == "cuda":
        report.update(
            gpu=torch.cuda.get_device_name(),
            cuda=torch.version.cuda,
            triton=step.triton.__version__,
        )
    for task in ("multiq", "musique"):
        data = [torch.from_numpy(pack[task + "." + k]).to(device) for k in ("x", "edges", "valid")]
        for arch in module.ARCHS:
            models = nets_for(module, pack, task, arch, device)
            for batch in (1, 32):
                inputs = [v[:batch] for v in data]

                def forward(update=module.delta_step, models=models, inputs=inputs):
                    return module.rollout(models, *inputs, update=update)

                runners = [forward]
                selection, scores = forward()
                previous = torch.from_numpy(pack[f"{task}.reference.{arch}"][:batch])
                changed = int((selection.cpu() != previous).any(dim=1).sum())
                entry = {
                    "task": task,
                    "arch": arch,
                    "batch": batch,
                    "candidates": inputs[0].size(1),
                    "changed_vs_mps_archive": changed,
                }
                if arch in ("gdn", "gdn2"):
                    plugin = step.update if device == "cuda" else step.torch_update
                    other, z = forward(plugin)
                    torch.testing.assert_close(selection, other)
                    torch.testing.assert_close(scores, z, atol=5e-5, rtol=5e-5)
                    entry["max_abs_logit_error"] = float((scores - z).abs().max())
                    if device == "cuda":
                        runners.append(lambda f=forward, op=plugin: f(op))
                entry["eager"] = measure(runners, device, rounds, warmup)
                if device == "cuda":
                    entry["graph"] = measure(runners, device, rounds, warmup, graph=True)
                report["rows"].append(entry)
                print(
                    task,
                    arch,
                    batch,
                    round(entry["eager"]["torch"]["p50_ms"], 3),
                    "ms",
                    "archive disagreements",
                    changed,
                    flush=True,
                )
    return report
