"""Alternate stock and fused GDN implementations on the same CUDA inputs and keep the raw event times.

Every sample runs each implementation once, in a rotating order. With --graph each callable is captured once as a
CUDA graph and replayed, which removes Python / Triton launch overhead and measures GPU execution alone; without it
the timings include the host-side launch cost of eager PyTorch. Peak-allocation deltas are always measured eagerly.

Mode "prep" times only the preparation on Q/K sliced from a fused [B, T, 3 * H * D] buffer, as the layer hands
them over: stock = contiguous copies + l2norm_fwd x2 + fused_beta_sigmoid_fwd, fused_prep = copies + fused_qk_beta,
fused_strided = fused_qk_beta_strided in place.
"""

import argparse
import itertools
import json
from pathlib import Path

import torch

from .adapter import GatedDeltaNetPrepAdapter


def grid(cfg):
    """Expand only the single-layer sweeps used by the upstream paired benchmark."""
    points = {}
    for sweep in cfg["sweeps"].values():
        for value in sweep["values"]:
            params = {**cfg["base"], **sweep.get("fixed", {}), sweep["axis"]: value}
            params.setdefault("d_model", params["heads"] * params["head_dim"])
            points[tuple(sorted(params.items()))] = params
    return list(points.values())


def cap_vram(headroom_gb):
    free, total = torch.cuda.mem_get_info()
    fraction = max(0.05, (free - headroom_gb * 2**30) / total)
    torch.cuda.set_per_process_memory_fraction(fraction)
    return fraction * total


def callbacks(params, mode, dtype, device, impls):
    b, t, h, d = (params[key] for key in ("batch_size", "seq_len", "heads", "head_dim"))
    if mode == "prep":
        from fla.modules.norm.l2norm import l2norm_fwd
        from fla.ops.common.gate import fused_beta_sigmoid_fwd

        from . import kernel

        fused_projection = torch.randn((b, t, 3, h * d), device=device, dtype=dtype)
        q, k = (fused_projection[:, :, i].unflatten(-1, (h, d)) for i in (0, 1))
        beta = torch.randn((b, t, h), device=device, dtype=dtype)
        ops = {
            "fla": lambda: (
                l2norm_fwd(q.contiguous()),
                l2norm_fwd(k.contiguous()),
                fused_beta_sigmoid_fwd(beta),
            ),
            "fused_prep": lambda: kernel.fused_qk_beta(q.contiguous(), k.contiguous(), beta),
            "fused_strided": lambda: kernel.fused_qk_beta_strided(q, k, beta),
        }
        return {impl: ops[impl] for impl in impls}

    adapters = {impl: GatedDeltaNetPrepAdapter(params, impl, device, dtype) for impl in impls}
    weights = adapters[impls[0]].module.state_dict()
    for adapter in adapters.values():
        adapter.module.load_state_dict(weights, strict=True)
    x = torch.randn((b, t, h * d), device=device, dtype=dtype)
    if mode == "train":
        x.requires_grad_()
        incoming = torch.randn_like(x)

        def train(adapter):
            inputs = (x, *adapter.module.parameters())
            return lambda: torch.autograd.grad(adapter.forward(x), inputs, incoming)

        return {impl: train(adapter) for impl, adapter in adapters.items()}
    for adapter in adapters.values():
        adapter.module.eval()
    if mode == "prefill":
        return {impl: (lambda a=adapter: a.prefill(x)) for impl, adapter in adapters.items()}
    return {impl: (lambda a=adapter: a.forward(x)) for impl, adapter in adapters.items()}


def capture(operation):
    """Warm up on a side stream, capture one call as a CUDA graph, and return its replay."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            operation()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_output = operation()

    def replay(
        keepalive=(graph, static_output),
    ):  # the graph replays into its captured output buffers
        keepalive[0].replay()

    return replay


def measure(operations, warmup, samples, use_graph=False):
    labels = list(operations)
    deltas = []
    for label in labels:
        operations[label]()  # autotune and compile before the allocation measurement
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        result = operations[label]()
        torch.cuda.synchronize()
        deltas.append(torch.cuda.max_memory_allocated() - before)
        del result
    runs = [capture(operations[label]) if use_graph else operations[label] for label in labels]

    n = len(runs)
    orders = [[(i + shift) % n for i in range(n)] for shift in range(n)]
    orders += [
        order[::-1] for order in orders
    ]  # every implementation in every position, both directions
    for sample in range(warmup):
        for i in orders[sample % len(orders)]:
            runs[i]()
    torch.cuda.synchronize()
    pairs = [
        [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in runs]
        for _ in range(samples)
    ]
    for sample, events in enumerate(pairs):
        for i in orders[sample % len(orders)]:
            start, end = events[i]
            start.record()
            result = runs[i]()
            end.record()
            del result
    torch.cuda.synchronize()

    result = {}
    for i, label in enumerate(labels):
        times = [events[i][0].elapsed_time(events[i][1]) for events in pairs]
        quantiles = torch.tensor(times, dtype=torch.float64).quantile(
            torch.tensor([0.5, 0.95], dtype=torch.float64)
        )
        result[label] = {
            "samples_ms": times,
            "p50_ms": quantiles[0].item(),
            "p95_ms": quantiles[1].item(),
            "peak_allocated_delta_bytes": deltas[i],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("paired.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--quick", action="store_true", help="Single short-context probe, H=4 D=32 B=1 T=128"
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("prep", "forward", "train", "prefill"),
        default=("prep", "forward", "train", "prefill"),
    )
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--impls",
        nargs="+",
        choices=("fla", "fused_prep", "fused_strided"),
        default=("fla", "fused_prep", "fused_strided"),
    )
    parser.add_argument(
        "--graph", action="store_true", help="replay CUDA graphs instead of eager calls"
    )
    args = parser.parse_args()
    if args.samples < 20 or args.warmup < 1:
        parser.error("use at least 20 samples and one warmup pair")
    if "fla" not in args.impls:
        parser.error("include fla: it is the baseline every implementation is compared with")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for paired timings")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("The paired benchmark requires a CUDA device with BF16")
    if len(set(args.impls)) != len(args.impls) or len(set(args.modes)) != len(args.modes):
        parser.error("please give unique implementations and modes")
    import yaml

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda")
    dtype = getattr(torch, cfg["dtype"])
    vram_cap = cap_vram(cfg["vram_headroom_gb"])
    torch.backends.cuda.matmul.allow_tf32 = True  # Matches the stock layer benchmark.
    torch.manual_seed(cfg["seed"])
    points = grid(cfg)
    if args.quick:
        points = [{"batch_size": 1, "seq_len": 128, "heads": 4, "head_dim": 32, "d_model": 128}]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        meta = {
            "kind": "meta",
            "gpu": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "dtype": cfg["dtype"],
            "seed": cfg["seed"],
            "warmup_pairs": args.warmup,
            "samples": args.samples,
            "vram_cap_bytes": vram_cap,
            "impls": list(args.impls),
            "graph": args.graph,
        }
        file.write(json.dumps(meta) + "\n")
        for params, mode in itertools.product(points, args.modes):
            row = {"kind": "point", "params": params, "mode": mode}
            try:
                context = torch.enable_grad if mode == "train" else torch.inference_mode
                with context():
                    operations = callbacks(params, mode, dtype, device, list(args.impls))
                    row.update(
                        status="ok",
                        implementations=measure(operations, args.warmup, args.samples, args.graph),
                    )
            except torch.cuda.OutOfMemoryError:
                row["status"] = "oom"
            finally:
                operations = None
                torch.cuda.empty_cache()
            file.write(json.dumps(row) + "\n")
            file.flush()
            print(
                f"H={params['heads']} D={params['head_dim']} B={params['batch_size']} T={params['seq_len']} {mode}: "
                f"{row['status']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
