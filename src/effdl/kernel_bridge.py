"""Opt-in GDN preparation inside actual trained readers. See docs/kernel_bridge.md."""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .model import Mixer


def set_prep(model, mode):
    """Select preparation on every GDN layer in-place, preserving all parameters."""
    layers = [m for m in model.modules() if isinstance(m, Mixer) and m.arch == "gated_deltanet"]
    if not layers:
        raise ValueError("This model contains no Gated DeltaNet layers")
    if mode == "torch":
        op = None
    elif mode == "reference":
        from experiments.gdn_prep.reference import prepare_qk_beta as op
    elif mode == "triton":
        if torch.version.cuda is None or not all(m.q_proj.weight.is_cuda for m in layers):
            raise RuntimeError("The strided Triton kernel requires a model on CUDA")
        from experiments.gdn_prep.kernel import fused_qk_beta_strided as op
    else:
        raise ValueError("Choose torch, reference or triton")
    for layer in layers:
        layer.gdn_prep = op
    return model


def _encode(encoder, rows, passages, length):
    from .features import WIDTH, inputs

    n = len(rows)
    x = np.empty((n, length, WIDTH), dtype=np.float16)
    bounds = np.empty((n, length, 2), dtype=np.int32)
    order = sorted(
        range(n), key=lambda i: len(passages[i][: length * 8]) + len(rows[i]["question"])
    )
    for start in range(0, n, 24):
        idx = order[start : start + 24]
        x[idx], bounds[idx] = inputs(
            encoder, [rows[i]["question"] for i in idx], [passages[i] for i in idx], length
        )
    if not np.isfinite(x).all():
        raise FloatingPointError("Nonfinite E5 features")
    return x, {"bounds": bounds}


def _reader(task, seed, device):
    from safetensors.torch import load_file

    from .train import RUN, make

    prefix = "document_" if task == "routed" else ""
    model = make("gated_deltanet")
    model.load_state_dict(load_file(RUN / f"{prefix}gated_deltanet_{seed}.safetensors"))
    return model.eval().to(device)


def _deltas(a, b):
    abs_diff = np.abs(a - b)
    return {"max": float(abs_diff.max()), "mean": float(abs_diff.mean())}


@torch.inference_mode()
def quality(task, encoder, device, limit=None):
    """Stream real SberQuAD examples without changing features or fitted weights."""
    from .documents import relevance
    from .evaluate import intervals, metrics
    from .features import examples
    from .train import SEEDS, score

    rows, passages, docs = examples(task)
    routed = task == "routed"
    group_size = 6 if routed else 1
    n = len(rows) // group_size
    if limit is None:
        chosen = np.arange(n)
    else:
        chosen = np.random.default_rng(2025).permutation(n)[:limit]
    indices = (chosen[:, None] * group_size + np.arange(group_size)).ravel()
    if routed:
        with (
            np.load("results/local_cascade.npz") as pool,
            np.load("results/retrieval_top10.npz") as ref,
        ):
            routed_ids = np.flatnonzero(pool["depth"] > 0)[chosen]
            gold = ref["gold"][routed_ids]
            pool_docs = pool["ids"][routed_ids, :6]
            np.testing.assert_array_equal(pool_docs.ravel(), docs[indices])
            np.testing.assert_array_equal(
                ref["qid"][routed_ids], [rows[i]["id"] for i in indices[::6]]
            )
    models = [_reader(task, seed, device) for seed in SEEDS]
    modes = ["torch", "reference"] + (["triton"] if device == "cuda" else [])
    outputs = {mode: [] for mode in modes}
    max_logit_delta = dict.fromkeys(modes[1:], 0.0)
    for start in range(0, len(indices), 192):
        idx = indices[start : start + 192]
        x, info = _encode(encoder, [rows[i] for i in idx], [passages[i] for i in idx], 128)
        valid = torch.from_numpy(info["bounds"][:, :, 1] > 0)
        previous = None
        for mode in modes:
            logits = np.stack([score(set_prep(m, mode), x, info, device) for m in models])
            if previous is not None:
                max_logit_delta[mode] = max(
                    max_logit_delta[mode], float(abs(logits - previous).max())
                )
            previous = logits
            if routed:
                values = np.stack([relevance(torch.from_numpy(a), valid).numpy() for a in logits])
                values = values.reshape(len(SEEDS), -1, 6)
                outputs[mode].append(np.concatenate([values, values.mean(0, keepdims=True)]))
            else:
                outputs[mode].append(
                    np.stack([intervals(t, info) for t in (*logits, logits.mean(0))])
                )
        if start % 960 == 0:
            print(task, start, "/", len(indices), file=sys.stderr, flush=True)
    by_mode = {name: np.concatenate(chunks, 1) for name, chunks in outputs.items()}
    report = {"questions": len(chosen), "pairs": len(indices), "results": {}}
    if routed:
        report["gold_in_six"] = int((pool_docs == gold[:, None]).any(1).sum())
    else:
        texts, items = [passages[i] for i in indices], [rows[i] for i in indices]
    for i, mode in enumerate(modes):
        data = by_mode[mode]
        if routed:
            picked = np.argmax(data, -1)
            top = pool_docs[np.arange(len(gold)), picked]
            summary = {"hit1": (top == gold).mean(1).tolist()}
        else:
            summary = {"em_f1": [metrics(texts, items, p).mean(0).tolist() for p in data]}
        if i:
            before = by_mode[modes[i - 1]]
            if routed:
                changed = np.argmax(before, -1) != picked
                summary["abs_document_score_delta"] = _deltas(data, before)
            else:
                changed = (before != data).any(-1)
            summary["compared_to"] = modes[i - 1]
            summary["changed"] = changed.sum(1).tolist()
            summary["max_abs_token_logit_delta"] = max_logit_delta[mode]
        report["results"][mode] = summary
    return report


def run_quality(encoder, device, limit=None):
    return {
        "device": device,
        "torch": torch.__version__,
        "seeds": [42, 43, 44, "ensemble"],
        "encoder": "E5 CPU float32, features stored as float16, readers in float32",
        "limit": limit,
        "validation": quality("validation", encoder, device, limit),
        "routed": quality("routed", encoder, device, limit),
    }


def _direct(q, k, beta_raw, *, beta_scale=1.0):
    """Independent FP32 oracle: division, as opposed to multiplication by rsqrt."""

    def norm(a):
        return a / torch.sqrt(torch.sum(a * a, -1, keepdim=True) + 1e-6)

    return norm(q), norm(k), torch.sigmoid(beta_raw) * beta_scale


def _contiguous():
    from experiments.gdn_prep.kernel import fused_qk_beta

    def op(q, k, beta_raw, *, beta_scale=1.0):
        return fused_qk_beta(q.contiguous(), k.contiguous(), beta_raw, beta_scale=beta_scale)

    return op


def _other_model(model, prepare):
    clone = copy.deepcopy(model)
    for layer in clone.modules():
        if isinstance(layer, Mixer) and layer.arch == "gated_deltanet":
            layer.gdn_prep = prepare
    return clone


def _timings(operations, inner, repeats=30):
    """Counterbalance every ordering on the same device-resident input."""
    from itertools import permutations

    orders = list(permutations(operations))
    samples = {name: [] for name in operations}
    for op in operations.values():
        for _ in range(5):
            op()
    torch.cuda.synchronize()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    stop.record()
    stop.synchronize()
    for i in range(repeats):
        for name in orders[i % len(orders)]:
            op = operations[name]
            start.record()
            for _ in range(inner):
                op()
            stop.record()
            stop.synchronize()
            samples[name].append(start.elapsed_time(stop) * 1000 / inner)
    timings = {k: np.array(v) for k, v in samples.items()}
    if not all((np.isfinite(t) & (t > 0)).all() for t in timings.values()):
        raise FloatingPointError("Invalid CUDA timing")
    picks = np.random.default_rng(2025).integers(repeats, size=(2000, repeats))
    relative = {}
    for baseline in ("reference", "contiguous"):
        ratios = timings[baseline] / timings["triton"]
        relative[baseline] = {
            "median": float(np.median(ratios)),
            "ci95": np.quantile(np.median(ratios[picks], axis=1), [0.025, 0.975]).tolist(),
        }
    return {
        "calls_per_sample": inner,
        "samples_us": samples,
        "median_us": {k: float(np.median(v)) for k, v in timings.items()},
        "paired_baseline_over_strided": relative,
    }


def _operations(model, batch, hidden, args):
    layer = model.blocks[0].mixer.inner
    op = layer.gdn_prep
    return {
        "prepare": lambda: op(*args, beta_scale=1.0),
        "mixer": lambda: layer(hidden),
        "reader": lambda: model(batch),
    }


def _diff(reference, alternative, tol):
    a, b = reference(), alternative()
    pairs = zip(a, b, strict=True) if isinstance(a, tuple) else [(a, b)]
    result = []
    for expected, actual in pairs:
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
        result.append(float((expected - actual).abs().max()))
    return result if len(result) > 1 else result[0]


@torch.inference_mode()
def benchmark(encoder, device):
    from .features import examples

    rows, passages, _ = examples("validation")
    indices = np.random.default_rng(2025).permutation(len(rows))[:8]
    rows = [rows[i] for i in indices]
    passages = [passages[i] for i in indices]
    model = _reader("validation", 42, device)
    first = model.blocks[0]
    layer = first.mixer.inner
    models = {
        "reference": set_prep(copy.deepcopy(model), "reference"),
        "direct": _other_model(model, _direct),
    }
    result = {
        "device": device,
        "torch": torch.__version__,
        "dtype": "float32",
        "seed": 42,
        "qid": [r["id"] for r in rows],
        "shapes": [],
    }
    if device == "cuda":
        models["triton"] = set_prep(copy.deepcopy(model), "triton")
        models["contiguous"] = _other_model(model, _contiguous())
        import triton

        result.update(
            gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, triton=triton.__version__
        )
    for length in (32, 64, 128, 256):
        x, info = _encode(encoder, rows, passages, length)
        for size in (1, 8):
            batch = torch.from_numpy(x[:size]).to(device=device, dtype=torch.float32)
            hidden = first.norm1(model.embedding(batch))
            qkv = layer._convolve(
                (layer.q_proj(hidden), layer.k_proj(hidden), layer.v_proj(hidden))
            )
            q, k, _ = (a.reshape(size, length, layer.h, layer.dh) for a in qkv)
            if q.stride(1) != 3 * layer.h * layer.dh or k.stride(1) != q.stride(1):
                raise ValueError("Expected the strided views of real short-convolution outputs")
            args = q, k, layer.b_proj(hidden)
            ops = {name: _operations(m, batch, hidden, args) for name, m in models.items()}
            drift = (model(batch) - ops["reference"]["reader"]()).abs()
            valid = torch.from_numpy(info["bounds"][:size, :, 1] > 0).to(device)
            row = {
                "batch": size,
                "length": length,
                "q_stride": list(q.stride()),
                "valid_tokens": int(valid.sum()),
                "native_vs_reference_max_abs_logits": float(drift.max()),
                "native_vs_reference_valid_max_abs_logits": float(drift[valid].max()),
                "max_abs_vs_reference": {},
            }
            for name in sorted(ops.keys() - {"reference"}):
                row["max_abs_vs_reference"][name] = {
                    scope: _diff(ops["reference"][scope], op, 2e-6 if scope == "prepare" else 1e-3)
                    for scope, op in ops[name].items()
                }
            if device == "cuda":
                row["timing"] = {
                    scope: _timings({k: v[scope] for k, v in ops.items() if k != "direct"}, inner)
                    for scope, inner in (("prepare", 20), ("mixer", 5), ("reader", 2))
                }
            result["shapes"].append(row)
            print("Checked", device, size, length, file=sys.stderr, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--quality", action="store_true", help="evaluate both frozen tasks at T=128"
    )
    parser.add_argument("--limit", type=int, help="sample this many queries per task for --quality")
    parser.add_argument("--output", type=Path, help="write JSON here, otherwise print it")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. No Triton run has been performed.")
    if args.limit is not None and (not args.quality or args.limit < 1):
        parser.error("--limit requires --quality and must be positive")
    from src.experiment.data import download
    from src.experiment.encoder import Encoder

    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.set_float32_matmul_precision("highest")
    download(("e5", "sberquad"))
    encoder = Encoder("cpu")
    if args.quality:
        result = run_quality(encoder, args.device, args.limit)
    else:
        result = benchmark(encoder, args.device)
    payload = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(payload + "\n")
    else:
        print(payload)


if __name__ == "__main__":
    main()
