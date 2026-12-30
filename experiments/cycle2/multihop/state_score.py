"""Recompute the original GDN-2 ablation, independently from the new strength gate."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.chain_scores import hits
from scripts.pool_bge import correct_pvalues, sign_test
from src.experiment.metrics import paired

from .fit import BASE, HERE, MODELS, STEPS
from .sources import SOURCES

ORDER = (*MODELS, "off", "cold")


def indicators(order, valid, gold):
    need = gold.sum(1)
    length = order.shape[1]
    if np.any((need < 2) | (need > length)) or np.any(gold & ~valid):
        raise ValueError("Invalid labels")
    count = hits(order, valid, gold, length)
    positive = count[np.arange(len(gold)), need - 1]
    return {
        "strict": positive == need,
        "all": count[:, -1] == need,
        "false_k": need - positive,
        "false_budget": length - count[:, -1],
    }


def summarize(task, old, data):
    if task == "extra":
        valid, gold = data["extra_valid"], data["extra_gold"]
        order = {k: data[f"extra_{k}"] for k in ORDER}
        steps = 2
    else:
        valid, gold = old["valid"], old["gold"]
        order = {k: old[k] if k in MODELS else data[f"{task}_{k}"] for k in ORDER}
        steps = STEPS
    n = len(valid)
    if any(v.shape != (4, n, steps) for v in order.values()):
        raise ValueError("Wrong number of decisions")
    if not np.array_equal(order[BASE][:, :, 0], order["off"][:, :, 0]):
        raise ValueError("Empty history should give the same first action")
    need = gold.sum(1)
    values = {k: [indicators(z, valid, gold) for z in v] for k, v in order.items()}
    success = {k: np.stack([r["strict"] for r in rows]) for k, rows in values.items()}

    def summary(mask):
        return {
            "n": int(mask.sum()),
            "strict": {k: int(a[-1, mask].sum()) for k, a in success.items()},
        }

    result = summary(np.ones(n, dtype=bool))
    if task == "extra":
        if len(set(np.concatenate([old["ids"], data["extra_ids"]]))) != 7405:
            raise ValueError("HotpotQA sample incomplete")
        if (
            not (need == 2).all()
            or n != 28
            or (valid.sum(1) == 2).sum() != 21
            or (valid.sum(1) == 3).sum() != 7
        ):
            raise ValueError("Short-pool census")
        result["sizes"] = {str(i): summary(valid.sum(1) == i) for i in [2, 3]}
        return result
    groups = old["group"]
    keys, count = np.unique(groups, return_counts=True)
    result["groups"] = len(keys)
    result["largest"] = int(count.max())
    result["subsets"] = {f"k{int(i)}": summary(need == i) for i in np.unique(need)}
    result["subsets"]["fresh"] = summary(old["fresh"])
    result["subsets"]["without_largest"] = summary(groups != keys[count.argmax()])
    result["slots_k"] = int(need.sum())
    result["slots_4"] = 4 * n
    result["counts"] = {
        k: {field: int(a.sum()) for field, a in rows[-1].items()} for k, rows in values.items()
    }
    result["paired"] = {}
    for key in ["off", "cold", "graph_mlp", "graph_attention"]:
        a, b = success[BASE], success[key]
        diff = paired(a[-1], b[-1], groups)
        if key == "off":
            diff["p"] = sign_test(a[-1].astype(int) - b[-1].astype(int), groups)
        diff["per_seed"] = [
            {
                "full": int(x.sum()),
                "other": int(y.sum()),
                "wins": int((x & ~y).sum()),
                "losses": int((~x & y).sum()),
            }
            for x, y in zip(a[:-1], b[:-1], strict=True)
        ]
        diff["all_seed_wins"] = int((a[:-1] & ~b[:-1]).all(0).sum())
        diff["all_seed_losses"] = int((~a[:-1] & b[:-1]).all(0).sum())
        diff["both_correct"] = int((a[-1] & b[-1]).sum())
        diff["both_wrong"] = int((~a[-1] & ~b[-1]).sum())
        diff["changed_prefixes"] = int(
            np.any(
                (order[BASE][-1] != order[key][-1]) & (np.arange(STEPS)[None, :] < need[:, None]),
                axis=1,
            ).sum()
        )
        result["paired"][key] = diff
    return result


def report(output=HERE):
    with np.load(output / "state.npz") as packed:
        data = dict(packed)
    result = {}
    for task in SOURCES:
        with np.load(HERE / f"{task}.npz") as pack:
            old = dict(pack)
        result[task] = summarize(task, old, data)
        if task == "hotpot":
            result["extra"] = summarize("extra", old, data)
            result["all_hotpot"] = {
                "n": 7405,
                "strict": {
                    k: result[task]["strict"][k] + result["extra"]["strict"][k] for k in ORDER
                },
            }
    correct_pvalues([result[t]["paired"]["off"] for t in SOURCES])
    result["sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [
            HERE / "state_protocol.md",
            output / "state.npz",
            output / "state.safetensors",
            *(
                HERE / f"{task}.{suffix}"
                for task in SOURCES
                for suffix in ("npz", "safetensors", "json")
            ),
        ]
    }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--output", type=Path, default=HERE)
    args = p.parse_args()
    file = args.output / "state.json"
    result = report(args.output)
    if args.save:
        file.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    elif result != json.loads(file.read_text()):
        raise ValueError("Unexpected ablation results")
    for task in SOURCES:
        print(task, result[task]["strict"], result[task]["paired"]["off"])
    print("HotpotQA sensitivity", result["extra"], result["all_hotpot"])
