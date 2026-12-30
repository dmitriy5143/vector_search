"""Fixed-state factorial diagnostics. The oracle variants are for attribution only."""

import argparse
import json

import numpy as np
import torch

from .run import ROOT, TRIALS, Q, address, base, delta_store, make_stream

B = 16
ARCHIVE = ROOT / "routing.npz"
TABLE = ROOT / "routing.json"


def routes(q, count, uniform=False):
    """Product approximation to the bit probabilities, with a deterministic tie order."""
    if count not in (1, 2, B) or (uniform and count != B):
        raise ValueError("Invalid probe count")
    ids = address(q, B)
    if count == 1:
        return ids.unsqueeze(-1), torch.ones_like(ids, dtype=q.dtype).unsqueeze(-1)
    bits = torch.arange(B.bit_length() - 1)
    masks = torch.arange(B)
    flips = ((masks[:, None] >> bits) & 1).bool()
    keep = torch.special.ndtr(q[..., : len(bits)].flip(-2).abs().double() / 0.1).unsqueeze(-2)
    mass = torch.where(flips, 1 - keep, keep).prod(-1)
    chosen = torch.argsort(mass, dim=-1, descending=True, stable=True)[..., :count]
    weights = mass.gather(-1, chosen)
    if uniform:
        weights = torch.ones_like(weights)
    weights = weights / weights.sum(-1, keepdim=True)
    return (chosen ^ ids.unsqueeze(-1)), weights.to(q.dtype)


def read(state, vectors, route):
    heads = torch.arange(base.HEADS).view(1, 1, -1, 1)
    rows = torch.arange(len(state)).view(-1, 1, 1, 1)
    places, weights = route
    matrices = state[rows, heads, places]
    votes = (vectors.unsqueeze(-2).unsqueeze(-2) @ matrices).squeeze(-2)
    return (votes * weights.unsqueeze(-1)).sum(-2).mean(-2)


@torch.inference_mode()
def run():
    data = {}
    for i, mode in enumerate(base.MODES):
        stream, qs = make_stream(i)
        plans = {}
        for j, name in enumerate(Q):
            for k, label in enumerate(Q):
                plans[f"{name}_{label}"] = (qs[k], routes(qs[j], 1))
            for n in (2, B):
                plans[f"{name}_probes{n}"] = (qs[j], routes(qs[j], n))
            plans[f"{name}_uniform"] = (qs[j], routes(qs[j], B, True))
        for seed in base.SEEDS:
            model = base.load_model(base.ROOT, "gdn2", seed)
            state = delta_store(stream.pairs, model, B)
            for name, (v, route) in plans.items():
                scores = read(state, v, route)
                if not torch.isfinite(scores).all():
                    raise ValueError("Non-finite score")
                data.setdefault(mode + "_" + name, []).append(
                    scores.argmax(-1).numpy().astype(np.uint8)
                )
    return {k: np.stack(v) for k, v in data.items()}


def summary(data, original):
    rng = np.random.default_rng(2025)
    picks = rng.integers(TRIALS, size=(5000, TRIALS))

    def interval(x):
        return {
            "pp": float(100 * x.mean()),
            "ci95_pp": (100 * np.quantile(x[picks].mean(1), [0.025, 0.975])).tolist(),
        }

    result = {}
    for mode in base.MODES:
        for i, name in enumerate(Q):
            np.testing.assert_array_equal(
                data[f"{mode}_{name}_{name}"], original[f"{mode}_16_gdn2"][:, i]
            )
        y = original[f"labels_{mode}"]
        acc = {}
        for key in data:
            if key.startswith(mode + "_"):
                a = data[key]
                if (
                    a.shape != (len(base.SEEDS), TRIALS, base.NQUERY)
                    or a.dtype != np.uint8
                    or a.max() >= base.DIM
                ):
                    raise ValueError("Malformed predictions")
                acc[key.removeprefix(mode + "_")] = (a == y).mean(axis=(0, 2))
        if len(acc) != 10:
            raise ValueError("Incomplete design")
        cc, cn, nc, nn = [acc[a + "_" + v] for a in Q for v in Q]
        addr, vec = (cc - nc + cn - nn) / 2, (cc - cn + nc - nn) / 2
        np.testing.assert_allclose(addr + vec, cc - nn, atol=1e-14)
        result[mode] = {
            "accuracy": {k: float(v.mean()) for k, v in acc.items()},
            "loss_address": interval(addr),
            "loss_vector": interval(vec),
            "delta_vs_single": {
                k: interval(acc[k] - acc[a + "_" + a])
                for a in Q
                for k in (f"{a}_probes2", f"{a}_probes16", f"{a}_uniform")
            },
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.write and not args.run:
        p.error("Use --run with --write")
    if args.run:
        fresh = run()
        if args.write:
            np.savez_compressed(ARCHIVE, **fresh)
        else:
            with np.load(ARCHIVE) as frozen:
                for k, v in fresh.items():
                    np.testing.assert_array_equal(frozen[k], v)
    with np.load(ARCHIVE) as data, np.load(ROOT / "predictions.npz") as original:
        output = summary(data, original)
    if args.write:
        TABLE.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    else:
        saved = json.loads(TABLE.read_text())
        for mode, entry in output.items():
            assert entry["accuracy"] == saved[mode]["accuracy"]
            for key in ("loss_address", "loss_vector", "delta_vs_single"):
                for sub in entry[key]:
                    observed, expected = entry[key][sub], saved[mode][key][sub]
                    if isinstance(observed, dict):
                        for m in observed:
                            np.testing.assert_allclose(observed[m], expected[m], atol=1e-10, rtol=0)
                    else:
                        np.testing.assert_allclose(observed, expected, atol=1e-10, rtol=0)
    print(json.dumps(output, indent=2))
