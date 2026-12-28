"""Inference latency for the exact trained reader. No labels or downloads."""

import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.effdl.model import delta_rule

from .qa_gpu import load_payload

N = 30
INNER = 3
ORDER = ("native", "packed", "scan")


class Packed(nn.Module):
    """Same six projections with or without the fused recurrence."""

    def __init__(self, m, op):
        super().__init__()
        if m.arch != "gated_deltanet" or (m.h, m.dh) != (4, 32) or m.gdn_prep is not None:
            raise ValueError("Only native GDN 4x32 supported")
        self.base, self.op = m, op
        layers = (m.q_proj, m.k_proj, m.v_proj, m.g_proj, m.b_proj, m.a_proj)
        self.register_buffer("projection", torch.cat([p.weight.detach() for p in layers]))
        self.register_buffer(
            "filters",
            torch.cat(
                [p.weight[:, 0] for p in (m.q_conv1d, m.k_conv1d, m.v_conv1d)]
            ).T.contiguous(),
        )
        self.register_buffer("rate", m.A_log.detach().exp())

    def forward(self, x):
        if (
            self.training
            or torch.is_grad_enabled()
            or x.shape[1:] != (128, 128)
            or x.dtype != torch.float32
        ):
            raise RuntimeError("Only FP32 inference on [B,128,128]")
        m = self.base
        z = F.linear(x, self.projection)
        if self.op is None:
            q, k, v, gate, raw_beta, a = z.split((128, 128, 128, 128, 4, 4), dim=-1)
            q, k, v = (s.reshape(-1, 128, 4, 32).transpose(1, 2) for s in m._convolve((q, k, v)))
            g = (-self.rate * F.softplus(a + m.dt_bias)).transpose(1, 2)
            y, _ = delta_rule(
                F.normalize(q, dim=-1),
                F.normalize(k, dim=-1),
                v,
                raw_beta.sigmoid().transpose(1, 2),
                g,
            )
            y = m.o_norm(y.transpose(1, 2)).reshape(-1, 128, 128) * F.silu(gate)
        else:
            y = self.op(z, self.filters, self.rate, m.dt_bias, m.o_norm.weight)
        return m.o_proj(y)


def variant(model, op):
    result = copy.deepcopy(model)
    for block in result.blocks:
        block.mixer = Packed(block.mixer.inner, op)
    return result.eval()


def compare(ops):
    values = {k: fn() for k, fn in ops.items()}
    ref = values["native"]
    errors = {}
    for name, y in values.items():
        if not (torch.isfinite(y).all() and y.shape == ref.shape):
            raise ValueError(f"{name}: output shape or finite check failed")
        diff = y - ref
        mx, rel = float(diff.abs().max()), float(diff.norm() / ref.norm().clamp_min(1e-12))
        if mx > 1e-3 or rel > 2e-4:
            raise AssertionError(f"{name}: max_abs={mx}, relative_l2={rel}")
        errors[name] = [mx, rel]
    return errors


def capture(fn):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(5):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        static = fn()
    expected = fn()
    graph.replay()
    torch.testing.assert_close(static, expected, rtol=1e-5, atol=1e-5)

    def replay():
        graph.replay()
        return static

    return replay


def measure(ops):
    orders = list(itertools.permutations(ORDER))
    data = {n: [] for n in ORDER}
    for fn in ops.values():
        for _ in range(5):
            fn()
    torch.cuda.synchronize()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    stop.record()
    stop.synchronize()
    for i in range(N):
        for name in orders[i % len(orders)]:
            fn = ops[name]
            start.record()
            for _ in range(INNER):
                fn()
            stop.record()
            stop.synchronize()
            data[name].append(start.elapsed_time(stop) * 1000 / INNER)
    if not all(np.isfinite(v).all() and min(v) > 0 for v in data.values()):
        raise FloatingPointError("Invalid timing")
    picks = np.random.default_rng(2025).integers(N, size=(2000, N))
    ratios = {}
    for name in ORDER[:2]:
        r = np.array(data[name]) / data["scan"]
        ratios[name] = [
            float(np.median(r)),
            *np.quantile(np.median(r[picks], axis=1), [0.025, 0.975]).tolist(),
        ]
    return {
        "us": data,
        "median_us": {n: float(np.median(v)) for n, v in data.items()},
        "over_scan": ratios,
    }


@torch.inference_mode()
def run(path, cpu=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    model, inputs, meta = load_payload(Path(__file__).with_name("payload.npz"))
    device = "cpu" if cpu else "cuda"
    model = model.to(device)
    readers = {"native": model, "packed": variant(model, None)}
    meta.update(
        device=device,
        torch=str(torch.__version__),
        dtype="fp32",
        inner=INNER,
        samples=N,
        warmup=5,
        T=128,
        scan_sources={
            k: hashlib.sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()
            for k in ("gdn_scan.py", "scan_kernel.py")
        },
    )
    if not cpu:
        import triton

        from .scan_kernel import scan

        readers["scan"] = variant(model, scan)
        meta.update(
            gpu=torch.cuda.get_device_name(), triton=triton.__version__, cuda=torch.version.cuda
        )
    print("GDN_SCAN_START", device, meta.get("gpu"), flush=True)
    rows = []
    for mode in ("cpu",) if cpu else ("eager", "graph"):
        for batch in (1, 5):
            x = inputs[:batch].to(device=device, dtype=torch.float32)
            h = model.blocks[0].norm1(model.embedding(x))
            row = {"mode": mode, "batch": batch}
            for scope in ("reader", "mixer"):
                if scope == "reader":
                    ops = {k: (lambda fn=m, a=x: fn(a)) for k, m in readers.items()}
                else:
                    ops = {k: (lambda fn=m.blocks[0].mixer, a=h: fn(a)) for k, m in readers.items()}
                try:
                    if mode == "graph":
                        ops = {k: capture(fn) for k, fn in ops.items()}
                    info = {"errors": compare(ops)}
                    if not cpu:
                        info.update(measure(ops))
                    row[scope] = info
                except (RuntimeError, ValueError, AssertionError, ArithmeticError) as exc:
                    if mode != "graph":
                        raise
                    row["error"] = str(exc)[:350]
                    print("GDN_GRAPH_SKIPPED", row["error"], flush=True)
                    break
            rows.append(row)
            path.write_text(json.dumps({"meta": meta, "rows": rows}, allow_nan=False))
            print("GDN_SCAN_GROUP", mode, batch, flush=True)
            if "error" in row:
                break
    compact = []
    for row in rows:
        for scope in ("reader", "mixer"):
            if scope in row and not cpu:
                rec = row[scope]
                compact.append(
                    [
                        row["mode"],
                        row["batch"],
                        scope,
                        *[round(rec["median_us"][k], 3) for k in ORDER],
                        *[round(x, 4) for k in ORDER[:2] for x in rec["over_scan"][k]],
                        *rec["errors"]["scan"],
                    ]
                )
    print("GDN_SCAN_RAW", path, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    if not cpu:
        print(
            "GDN_SCAN_JSON",
            json.dumps(
                {
                    "gpu": meta["gpu"],
                    "columns": "mode B scope native_us packed_us scan_us native_over_scan median_lo_hi packed_over_scan median_lo_hi max_abs rel_l2",
                    "rows": compact,
                },
                separators=(",", ":"),
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu-check", action="store_true")
    args = parser.parse_args()
    run(args.out, args.cpu_check)
