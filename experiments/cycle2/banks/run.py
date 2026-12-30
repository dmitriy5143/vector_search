"""Cross-head addressing of banked delta matrices. No fitting on diagnostic streams."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.cycle2.scaling import run as base
from src.effdl.associative import DIM, HEADS, delta_step

ROOT = Path(__file__).parent
BANKS = (1, 4, 16, 64)
LENGTH = 1024
TRIALS = 128
METHODS = ("gdn", "gdn2", "delta", "kv", "fresh")
Q = ("exact", "noisy")


def address(x, banks):
    """For head 0 use sign bits of head 1 and vice versa, without a learned index."""
    if banks not in BANKS or x.shape[-2:] != (HEADS, DIM):
        raise ValueError("Invalid address space or key dimensions")
    bits = banks.bit_length() - 1
    powers = 2 ** torch.arange(bits, device=x.device)
    return ((x[..., :bits] >= 0).long() * powers).sum(-1).flip(-1)


def delta_store(pairs, model, banks):
    batch = len(pairs)
    rows = torch.arange(batch)[:, None]
    heads = torch.arange(HEADS)
    keys, values = pairs.unbind(2)
    places = address(keys, banks)
    state = pairs.new_zeros(batch, HEADS, banks, DIM, DIM)
    one = pairs.new_ones((1, 1, 1))
    for k, v, index in zip(keys.unbind(1), values.unbind(1), places.unbind(1), strict=True):
        args = model(k, v) if model is not None else (one, one, one)
        state[rows, heads, index] = delta_step(state[rows, heads, index], k, v, *args)
    return state


def delta_read(state, queries):
    places = address(queries, state.size(2))
    sub = state[torch.arange(len(state))[:, None, None], torch.arange(HEADS), places]
    return (queries.unsqueeze(-2) @ sub).squeeze(-2).mean(-2)


def buffer(pairs, banks):
    # No wrap-around index required: input length is a multiple of capacity.
    n = banks * 8
    if len(pairs[0]) % n:
        raise ValueError("Use full ring periods")
    return pairs[:, -n:].permute(0, 2, 3, 1, 4).contiguous()


def score_buffer(state, queries, method):
    return base.read(state, queries, "attention" if method == "kv" else "fresh", state.size(-2))


def make_stream(index):
    d = base.sample(
        TRIALS, LENGTH, base.MODES[index], torch.Generator().manual_seed(1200000 + index)
    )
    noise = torch.randn(d.queries.shape, generator=torch.Generator().manual_seed(1200100 + index))
    return d, (d.queries, F.normalize(d.queries + 0.10 * noise, dim=-1))


@torch.inference_mode()
def run():
    data = {}
    for i, mode in enumerate(base.MODES):
        stream, queries = make_stream(i)
        data[f"labels_{mode}"] = stream.labels.numpy().astype(np.uint8)
        for banks in (*BANKS, LENGTH // 8):
            matched = buffer(stream.pairs, banks)
            for method in METHODS:
                if banks not in BANKS and method not in ("kv", "fresh"):
                    continue
                votes = []
                for seed in base.SEEDS if method in ("gdn", "gdn2") else (None,):
                    if method in ("kv", "fresh"):
                        results = [score_buffer(matched, q, method) for q in queries]
                    else:
                        model = (
                            base.load_model(base.ROOT, method, seed) if seed is not None else None
                        )
                        state = delta_store(stream.pairs, model, banks)
                        if state.numel() != matched.numel():
                            raise ValueError("Budget mismatch")
                        results = [delta_read(state, q) for q in queries]
                    if any(not t.isfinite().all() for t in results):
                        raise ArithmeticError
                    votes.append(torch.stack(results).argmax(-1))
                data[f"{mode}_{banks}_{method}"] = torch.stack(votes).numpy().astype(np.uint8)
            print("finished", mode, banks, flush=True)
    return data


def summary(data):
    rng = np.random.default_rng(2025)
    sample = rng.integers(TRIALS, size=(5000, TRIALS))
    results = {}
    for index, mode in enumerate(base.MODES):
        stream, queries = make_stream(index)
        y = data[f"labels_{mode}"]
        np.testing.assert_array_equal(y, stream.labels.numpy())
        for j, q in enumerate(Q):
            table = {}
            for banks in (*BANKS, LENGTH // 8):
                for method in METHODS:
                    if banks not in BANKS and method not in ("kv", "fresh"):
                        continue
                    p = data[f"{mode}_{banks}_{method}"]
                    expected = 3 if method in ("gdn", "gdn2") else 1
                    if p.shape != (expected, 2, TRIALS, base.NQUERY) or p.max() >= DIM:
                        raise ValueError("Bad predictions")
                    table[f"{method}_{banks}"] = (p[:, j] == y).mean((0, 2))
            intervals = {}
            for other in ("gdn2_1", "kv_16", "fresh_16", "gdn_16", "delta_16"):
                delta = table["gdn2_16"] - table[other]
                intervals[other] = {
                    "delta": float(delta.mean()),
                    "ci95": np.quantile(delta[sample].mean(1), [0.025, 0.975]).tolist(),
                }
            results[f"{mode}_{q}"] = {
                "accuracy": {k: float(v.mean()) for k, v in table.items()},
                "gdn2_16_minus": intervals,
                "same_address_fraction": {
                    str(b): float(
                        (address(queries[0], b) == address(queries[j], b)).double().mean()
                    )
                    for b in BANKS
                },
            }
    return {
        "streams": TRIALS,
        "length": LENGTH,
        "queries_per_stream": base.NQUERY,
        "seeds": list(base.SEEDS),
        "weight_digest": hashlib.sha256((base.ROOT / "weights.npz").read_bytes()).hexdigest(),
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="store_true", help="Recompute all decisions from frozen gates"
    )
    parser.add_argument("--write", action="store_true", help="Replace local outputs after --run")
    args = parser.parse_args()
    torch.set_num_threads(2)
    archive = ROOT / "predictions.npz"
    report = ROOT / "summary.json"
    if args.write and not args.run:
        parser.error("--write requires --run")
    if args.run:
        predictions = run()
        if args.write:
            np.savez_compressed(archive, **predictions)
        else:
            with np.load(archive) as s:
                if set(s.files) != set(predictions):
                    raise ValueError("Prediction inventory")
                for key, arr in predictions.items():
                    np.testing.assert_array_equal(arr, s[key])
    with np.load(archive) as s:
        output = summary(s)
    if args.write:
        report.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    elif json.loads(report.read_text()) != output:
        raise ValueError("Unexpected metrics")
    for mode, t in output["results"].items():
        print(
            mode,
            {
                k: round(v, 5)
                for k, v in t["accuracy"].items()
                if k.endswith("_16") or k in ("gdn2_1", "fresh_128")
            },
        )
