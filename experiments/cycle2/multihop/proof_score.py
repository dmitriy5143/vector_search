"""ProofWriter post-hoc comparison with training without matrix state."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.chain_holdout import OUT, WEIGHTS
from scripts.pool_bge import correct_pvalues, sign_test
from src.experiment.metrics import paired

from .fit import BASE, HERE
from .state_score import indicators

ARCHIVED = ("plain_gates", "score_only", "contrast", "graph_mlp", "graph_attention")


def report(output=HERE):
    source = OUT / "proof_test.npz"
    with np.load(source) as file:
        old = dict(file)
    with np.load(output / "proof_orders.npz") as file:
        new = dict(file)
    group = old["group"]
    np.testing.assert_array_equal(group, old["rows"] // 10000)
    if len(group) != 862 or len(np.unique(group)) != 643:
        raise ValueError("Unexpected ProofWriter population")
    if set(new) != {"frozen", "off", "cold", "full_cpu"} or any(
        arr.shape != (4, 862, 8) for arr in new.values()
    ):
        raise ValueError("Malformed predictions")
    np.testing.assert_array_equal(old[BASE], new["frozen"])
    np.testing.assert_array_equal(old["zero"], new["off"][-1])
    np.testing.assert_array_equal(new["frozen"][:, :, 0], new["off"][:, :, 0])
    orders = {
        **new,
        **{name: old[name] if old[name].ndim == 3 else old[name][None] for name in ARCHIVED},
    }
    outcomes = {
        name: [indicators(o, old["valid"], old["gold"]) for o in runs]
        for name, runs in orders.items()
    }
    result = {
        "n": len(group),
        "theories": len(np.unique(group)),
        "train": 2990,
        "seed": [42, 43, 44],
        "counts": {},
        "contrasts": {},
    }
    previous = json.loads((OUT / "proof_test.json").read_text())
    for name, runs in outcomes.items():
        stats = {k: int(a.sum()) for k, a in runs[-1].items()}
        stats["seed_strict"] = [int(v["strict"].sum()) for v in runs[:-1]]
        stats["seed_all"] = [int(v["all"].sum()) for v in runs[:-1]]
        archive_name = {"frozen": BASE, "off": "zero"}.get(name, name)
        if archive_name in previous["scores"]:
            ref = previous["scores"][archive_name]
            if stats["strict"] != ref["tight_all"] or stats["all"] != ref["all"]:
                raise ValueError("History does not match archived report")
        result["counts"][name] = stats
    tests = []
    for field in ("strict", "all"):
        rows = {}
        for left, right in [
            ("frozen", "cold"),
            ("full_cpu", "cold"),
            ("frozen", "off"),
            ("frozen", "full_cpu"),
            *(("frozen", k) for k in ARCHIVED),
        ]:
            main = outcomes[left][-1][field]
            ref = outcomes[right][-1][field]
            contrast = paired(main, ref, group)
            if field == "strict" and right == "cold":
                contrast["p"] = min(1.0, sign_test(main.astype(int) - ref.astype(int), group))
                tests.append(contrast)
            rows[f"{left}_minus_{right}"] = contrast
        result["contrasts"][field] = rows
    correct_pvalues(tests)
    result["sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [
            source,
            OUT / "proof.safetensors",
            OUT / "proof_test.json",
            HERE / "proof_protocol.md",
            output / "proof_cpu.safetensors",
            output / "proof_orders.npz",
        ]
    }
    if result["sha256"]["proof.safetensors"] != WEIGHTS:
        raise ValueError("Original model replaced")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--output", type=Path, default=HERE)
    args = p.parse_args()
    file = args.output / "proof_scores.json"
    result = report(args.output)
    if args.save:
        file.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    elif result != json.loads(file.read_text()):
        raise ValueError("Unexpected scores")
    for name, data in result["counts"].items():
        print(name, data["strict"], data["all"])
    for k, row in result["contrasts"]["strict"].items():
        if k.endswith("_cold"):
            print(k, row)
