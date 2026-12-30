"""Recompute strict retrieval scores from per-ID orders without any data downloads."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.chain_scores import hits
from scripts.pool_bge import correct_pvalues, sign_test
from src.experiment.metrics import paired

from .fit import BASE, CONTROLS, FIELDS, HERE, MODELS, PRIMARY, STEPS
from .sources import SOURCES

ORDER = MODELS + CONTROLS


def strict_and_full(order, valid, gold):
    need = gold.sum(1)
    if np.any((need < 2) | (need > STEPS)) or np.any(gold & ~valid):
        raise ValueError("Invalid supporting set")
    count = hits(order, valid, gold, STEPS)
    return count[np.arange(len(gold)), need - 1] == need, count[:, -1] == need


def outcomes(data):
    ids, group, valid, gold = data["ids"], data["group"], data["valid"], data["gold"]
    n = len(ids)
    if set(data) != set(FIELDS) | set(ORDER) or not n or len(np.unique(ids)) != n:
        raise ValueError("Wrong keys or nonunique IDs")
    if group.shape != (n,) or gold.shape != (n, 10) or valid.shape != gold.shape:
        raise ValueError("Masks or grouping invalid")
    if (
        valid.dtype != bool
        or gold.dtype != bool
        or data["fresh"].dtype != bool
        or data["fresh"].shape != (n,)
    ):
        raise ValueError("Invalid masks")
    strict = {}
    full = {}
    seeds = {}
    for key in ORDER:
        if data[key].shape != (4, n, STEPS):
            raise ValueError("Missing ensemble or individual seeds")
        scores = [strict_and_full(a, valid, gold) for a in data[key]]
        seeds[key] = [int(s[0].sum()) for s in scores[:-1]]
        strict[key], full[key] = scores[-1]
    for key in CONTROLS:
        if not np.array_equal(data[key][:, :, 0], data[PRIMARY][:, :, 0]):
            raise ValueError("Ablation changed first choice")
    return strict, full, seeds


def scores(data):
    tight, full, seeds = outcomes(data)
    group = data["group"]
    ids, counts = np.unique(group, return_counts=True)
    largest = ids[counts.argmax()]
    result = {
        "n": len(group),
        "groups": len(ids),
        "largest": int(counts.max()),
        "strict": {k: int(a.sum()) for k, a in tight.items()},
        "full4": {k: int(a.sum()) for k, a in full.items()},
        "seed_strict": seeds,
        "by_subset": {},
    }
    need = data["gold"].sum(1)
    masks = {f"k{int(k)}": need == k for k in np.unique(need)}
    masks.update(fresh=data["fresh"], without_largest=group != largest)
    for name, mask in masks.items():
        result["by_subset"][name] = {
            "n": int(mask.sum()),
            "strict": {k: int(a[mask].sum()) for k, a in tight.items()},
        }
    result["paired"] = {}
    for key in ORDER[1:]:
        a, b = tight[PRIMARY], tight[key]
        diff = paired(a, b, group)
        if key == BASE:
            diff["p"] = sign_test(a.astype(int) - b.astype(int), group)
        diff["changed_prefixes"] = int(
            np.any(
                (data[PRIMARY][-1] != data[key][-1]) & (np.arange(STEPS)[None, :] < need[:, None]),
                axis=1,
            ).sum()
        )
        result["paired"][key] = diff
    return result


def summarize(root=HERE):
    summary = {}
    for task in SOURCES:
        with np.load(root / f"{task}.npz", allow_pickle=False) as file:
            result = scores(dict(file))
        log = json.loads((root / f"{task}.json").read_text())
        if (
            log["protocol_sha256"]
            != hashlib.sha256((HERE / "protocol.md").read_bytes()).hexdigest()
        ):
            raise ValueError("Protocol changed")
        if result["n"] != log["data"]["dev"]["valid"]:
            raise ValueError("Sample size changed")
        result["sha256"] = {
            suffix: hashlib.sha256((root / f"{task}.{suffix}").read_bytes()).hexdigest()
            for suffix in ("npz", "safetensors", "json")
        }
        summary[task] = result
    tests = [r["paired"][BASE] for r in summary.values()]
    correct_pvalues(tests)
    for test in tests:
        test["passes"] = test["p_holm"] < 0.05 and test["delta"] >= 0.01
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    file = args.output / "scores.json"
    summary = summarize(args.output)
    if args.save:
        file.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    elif summary != json.loads(file.read_text()):
        raise ValueError("Archive or score mismatch")
    for task, result in summary.items():
        print(task, result["n"], result["strict"], result["paired"][BASE])
