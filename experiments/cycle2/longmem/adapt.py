"""Post-hoc cross-fitted adaptation to M at the original 20-candidate budget."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.cycle2.longmem import adapt_input, oof
from experiments.cycle2.longmem import benchmark as b
from experiments.cycle2.longmem import full_metrics as metrics

INPUTS = "50b83f2d320e87cfd92a397a4e4c12f4910b205dfda45079f4ba3d6ff0c50c74"
WEIGHTS = b.HERE / "adapt.safetensors"
PRIMARY = metrics.PRIMARY


def numerical(rows, data):
    b.require(adapt_input.digest(data) == INPUTS, "M input or training overlap changed")
    x = data["x"]
    edges = data["edges"]
    b.require(x.shape == (470, 20, 15) and edges.shape == (470, 20, 20, 6), "wrong features")
    b.require(np.isfinite(x).all() and np.isfinite(edges).all(), "non-finite scores")
    y = np.array([[j in r["gold"] for j in r["candidates"]] for r in rows])
    np.testing.assert_array_equal(y, data["gold"])
    b.require(data["valid"].shape == y.shape and data["valid"].all(), "wrong validity")
    return {key: data[key] for key in ("x", "edges", "gold", "valid")}


def evaluate(rows, data, retrain, save=False):
    from safetensors.torch import load_file, save_file

    inputs = numerical(rows, data)
    meta = [{k: r[k] for k in ("index", "candidates", "fold")} for r in rows]
    initial = None if retrain else load_file(WEIGHTS, device="cpu")
    weights = oof.train(inputs, meta, initial)
    if save:
        save_file(weights, WEIGHTS)
    predictions = []
    for r, exposure in zip(meta, data["seen"].tolist(), strict=True):
        del r["candidates"]
        r["seen_history"], r["seen_candidates"] = exposure
        predictions.append(r)
    return {
        "audit": [
            dict(zip(adapt_input.COLUMNS, line, strict=True)) for line in data["audit"].tolist()
        ],
        "predictions": predictions,
    }


def lost_cases(rows):
    """Fixed on the frozen transfer run, independent of all adapted predictions."""
    pairs = json.loads((b.HERE / "full_predictions.json").read_text())
    transfer = metrics.check_pairs(pairs)
    b.require([m for s, m in transfer] == rows, "wrong M order")
    lost = set()
    for s, m in transfer:
        after = metrics.outcome(m)
        if (
            metrics.outcome(s)["recall"][PRIMARY] == 1
            and after["possible"]
            and after["recall"][PRIMARY] != 1
        ):
            lost.add(m["index"])
    b.require(len(lost) == 50, "changed post-hoc cases")
    return lost


def check(rows, archive):
    outputs = archive["predictions"]
    folds = [r["fold"] for r in rows]
    b.require(len(archive["audit"]) == 5, "incomplete audit")
    for i, a in enumerate(archive["audit"]):
        b.require(
            a["fold"] == i and a["held"] == folds.count(i) == len(rows) - a["train"],
            "wrong split",
        )
    for original, r in zip(rows, outputs, strict=True):
        b.require(all(original[k] == r[k] for k in ("fold", "index")), "wrong held row")
        b.require(not r["seen_candidates"] or r["seen_history"], "wrong exposure")
        for model in metrics.GRAPH:
            b.require(
                len(r[model]) == len(set(r[model])) == oof.STEPS
                and set(r[model]) <= set(original["candidates"]),
                "invalid predictions",
            )
    return outputs


def aggregate(group):
    if not group:
        return {"n": 0}
    out = {"n": len(group), "methods": {}}
    scores = [metrics.outcome(r)["recall"] for r, _ in group]
    low = [metrics.outcome({**r, **pred})["recall"] for r, pred in group]
    high = [metrics.outcome({**r, **pred}, True)["recall"] for r, pred in group]
    for m in metrics.GRAPH:
        adapted = [r[m] for r in low]
        result = {
            "transfer_complete5": sum(r[m] == 1 for r in scores),
            "complete5": adapted.count(1.0),
            "all5": round(adapted.count(1.0) / len(group), 7),
            "recall5": round(mean(adapted), 7),
            "upper_complete5": sum(r[m] == 1 for r in high),
            "upper_recall5": round(mean(r[m] for r in high), 7),
        }
        for label, method in (("transfer_same", m), ("transfer_gdn2", PRIMARY), ("us", "US")):
            result["vs_" + label] = metrics.change([r[method] for r in scores], adapted)
        result["adapted_gdn2_vs_method"] = metrics.change(adapted, [r[PRIMARY] for r in low])
        out["methods"][m] = result
    out["us_complete5"] = sum(r["US"] == 1 for r in scores)
    out["zero_changed_set"] = sum(set(p["zero"]) != set(p[PRIMARY]) for _, p in group)
    out["zero_changed_recall"] = sum(r[PRIMARY] != r["zero"] for r in low)
    return out


def summarize(rows, archive):
    outputs = check(rows, archive)
    lost = lost_cases(rows)
    all_rows = list(zip(rows, outputs, strict=True))
    out = {
        "lost_indices": sorted(lost),
        "folds": archive["audit"],
        "seen_history": sum(p["seen_history"] for p in outputs),
        "seen_candidates": sum(p["seen_candidates"] for p in outputs),
        "zero_targets_in_top20": sum(not set(r["gold"]) & set(r["candidates"]) for r in rows),
    }
    out["all"] = aggregate(all_rows)
    out["lost50"] = aggregate([(r, p) for r, p in all_rows if r["index"] in lost])
    clean = [(r, p) for r, p in all_rows if metrics.required(r) == len(r["gold"])]
    out["unambiguous"] = aggregate(clean)
    for k in ("history", "candidates"):
        subset = [(r, p) for r, p in clean if not p["seen_" + k]]
        out["unseen_" + k] = aggregate(subset)
        # When comparing S and M training, also exclude exposures on the S side.
        prior_key = (
            "support_in_train_candidates" if k == "candidates" else "support_in_train_distractors"
        )
        out["unseen_both_" + k] = aggregate([(r, p) for r, p in subset if not r[prior_key]])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, help="Recompute features from S and full M")
    source.add_argument("--cache", type=Path, help="Numeric inputs from adapt_input")
    parser.add_argument("--download", action="store_true", help="Download into --data")
    parser.add_argument("--retrain", action="store_true", help="Refit all folds")
    parser.add_argument("--save", action="store_true", help="Replace fitted artifacts")
    args = parser.parse_args()
    if args.download and not args.data:
        parser.error("--download requires --data")
    if args.retrain and not (args.data or args.cache):
        parser.error("provide raw data or numeric inputs")
    if args.save and not args.retrain:
        parser.error("--save requires --retrain")
    pred = b.HERE / "adapt_predictions.json"
    summary = b.HERE / "adapt_summary.json"
    rows = adapt_input.reference()
    if args.cache or args.data:
        if args.cache:
            with np.load(args.cache, allow_pickle=False) as f:
                inputs = dict(f)
        else:
            inputs = adapt_input.build(args.data, args.download)
        archive = evaluate(rows, inputs, args.retrain, args.save)
    else:
        archive = json.loads(pred.read_text())
    result = summarize(rows, archive)
    if args.save:
        pred.write_text(json.dumps(archive, separators=(",", ":")) + "\n")
        summary.write_text(json.dumps(result, indent=2) + "\n")
    else:
        b.require(json.loads(pred.read_text()) == archive, "adapted predictions changed")
        b.require(json.loads(summary.read_text()) == result, "adapted results changed")
    for name in ("all", "lost50", "unseen_candidates"):
        group = result[name]
        print(name, group["n"], {k: v["complete5"] for k, v in group.get("methods", {}).items()})


if __name__ == "__main__":
    main()
