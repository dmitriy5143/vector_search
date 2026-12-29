"""Recompute evidence selection scores from saved decisions, without the data cache.

All rates and paired deltas are fractions. Every paired contrast is graph_contrast
minus the named method. Only the six comparisons fixed in the protocol receive a
hypothesis test. The tight prefix is a post-hoc metric, never an input to a model.
"""

import argparse
import csv
import hashlib
import io
import json

import numpy as np

from scripts.chain_config import CONTROLS, MODELS, OUT, STEPS
from scripts.pool_bge import correct_pvalues, sign_test
from src.experiment.metrics import paired

MAIN = "graph_contrast"
BENCHMARKS = ("external", "proof")
RIVALS = ("graph_mlp", "graph_attention", "gdn2")


def check_source(task, data):
    """Verify alignment to training inputs and previous runs without the cache."""
    log = json.loads((OUT / f"{task}.training.json").read_text())
    for field in ("rows", "valid", "gold"):
        digest = hashlib.sha256(np.ascontiguousarray(data[field])).hexdigest()
        if digest != log["input_sha256"]["dev"][field]:
            raise ValueError(f"{task} {field} differs from training log")
    if task in ("multiq", "musique"):
        variant = "semantic" if task == "multiq" else "online"
        old = OUT.parent / "associative" / variant / f"{task}.npz"
        with np.load(old, allow_pickle=False) as ref:
            for field in (
                "rows",
                "valid",
                "gold",
                "initial",
                "fold",
                "mlp",
                "attention",
                "gdn",
                "gdn2",
            ):
                np.testing.assert_array_equal(data[field], ref[field])
            if task == "multiq":
                np.testing.assert_array_equal(data["group"], ref["group"])
            else:
                sizes = np.unique(data["group"], return_counts=True)[1]
                if (len(sizes), sizes.max()) != (505, 77):
                    raise ValueError("Unexpected MuSiQue components")
                with np.load(old.parent.parent / "diagnostics.npz", allow_pickle=False) as diag:
                    np.testing.assert_array_equal(data["fresh_support"], diag["fresh_support"])
    elif task == "proof":
        np.testing.assert_array_equal(data["rows"] // 10000, data["group"])
        if (len(data["rows"]), len(np.unique(data["group"]))) != (421, 316):
            raise ValueError("Unexpected ProofWriter split")
    elif (len(data["rows"]), len(np.unique(data["group"]))) != (429, 429):
        raise ValueError("Unexpected CLUTRR split")


def hits(order, valid, gold, steps):
    """Check every run, including the three individual seeds and ablations."""
    if (
        order.shape != (len(gold), steps)
        or order.dtype.kind not in "iu"
        or (order < 0).any()
        or (order >= valid.shape[1]).any()
        or not np.take_along_axis(valid, order, 1).all()
        or (np.diff(np.sort(order, axis=1), axis=1) == 0).any()
    ):
        raise ValueError("Malformed order, repeated document or padding")
    return np.take_along_axis(gold, order, 1).cumsum(axis=1)


def metadata(task, data):
    gold, valid = data["gold"], data["valid"]
    rows, group = data["rows"], data["group"]
    n = len(gold)
    if (
        not n
        or gold.ndim != 2
        or valid.shape != gold.shape
        or gold.dtype != bool
        or valid.dtype != bool
        or (gold & ~valid).any()
        or any(v.shape != (n,) or v.dtype.kind not in "iu" for v in (rows, group))
        or np.unique(rows).size != n
    ):
        raise ValueError("Malformed rows, groups, labels or candidate mask")
    count = gold.sum(1)
    lo, hi = {"multiq": (1, 2), "musique": (2, 4), "external": (5, 10), "proof": (6, 8)}[task]
    if (count < lo).any() or (count > hi).any():
        raise ValueError("Unexpected number of supports")
    # MultiQ includes questions where retrieval missed one of the two documents.
    need = np.full(n, 2) if task == "multiq" else count
    slices = {f"support_{k}": need == k for k in np.unique(need)}
    if task == "musique":
        fresh = data["fresh_support"]
        if fresh.shape != (n,) or fresh.dtype != bool:
            raise ValueError("Invalid freshness mask")
        slices.update(fresh_support=fresh, three_plus=need >= 3)
    if task == "proof":
        depth = data["depth"]
        if depth.shape != (n,) or depth.dtype.kind not in "iu" or not np.isin(depth, [4, 5]).all():
            raise ValueError("Invalid proof depth")
        slices.update({f"depth_{k}": depth == k for k in np.unique(depth)})
    return need, slices


def evaluate(task, data):
    steps = STEPS[task]
    need, masks = metadata(task, data)
    gold, valid, group = data["gold"], data["valid"], data["group"]
    n = len(need)
    orders = {k: data[k] for k in CONTROLS}
    if task != "proof":
        orders["initial"] = data["initial"]
    seeds = {}
    for model in MODELS:
        if data[model].shape != (4, n, steps):
            raise ValueError(f"Expected three seeds and an ensemble for {model}")
        seeds[model] = [
            hits(order, valid, gold, steps)[:, -1] == need for order in data[model][:-1]
        ]
        orders[model] = data[model][-1]

    counts = {k: hits(v, valid, gold, steps) for k, v in orders.items()}
    success = {k: v[:, -1] == need for k, v in counts.items()}
    tight = {k: v[np.arange(n), need - 1] for k, v in counts.items()}
    initial = success.get("initial")
    if task == "external" and not np.array_equal(tight["initial"], need):
        raise ValueError("BFS must find the reference path in its first k steps")
    if task == "multiq":
        masks = {
            "correct": initial,
            "fixable": ~initial & (gold.sum(1) == need),
            "missing": gold.sum(1) < need,
        }

    def summarize(mask):
        scores = {}
        for name, curve in counts.items():
            top = success[name]
            entry = {
                "all": int(top[mask].sum()),
                "rate": float(top[mask].mean()),
                "recall": float((curve[mask, -1] / need[mask]).mean()),
                "tight_all": int((tight[name][mask] == need[mask]).sum()),
                "tight_rate": float((tight[name][mask] == need[mask]).mean()),
                "tight_recall": float((tight[name][mask] / need[mask]).mean()),
            }
            if name in seeds:
                entry["individual"] = [int(s[mask].sum()) for s in seeds[name]]
            if initial is not None:
                entry["recovered"] = int((mask & top & ~initial).sum())
                entry["lost"] = int((mask & ~top & initial).sum())
            scores[name] = entry
        return {"n": int(mask.sum()), "groups": len(np.unique(group[mask])), "scores": scores}

    report = summarize(np.ones(n, dtype=bool))
    report["steps"] = steps
    report["slices"] = {k: summarize(v) for k, v in masks.items() if v.any()}
    report["paired"] = {}
    main = success[MAIN]
    for key, other in success.items():
        if key == MAIN:
            continue
        block = paired(main, other, group, n=2000)
        if task in BENCHMARKS and key in RIVALS:
            block["p"] = sign_test(main.astype(int) - other.astype(int), group)
        block["changed_sets"] = int(
            (np.sort(orders[MAIN], 1) != np.sort(orders[key], 1)).any(1).sum()
        )
        block["changed_orders"] = int((orders[MAIN] != orders[key]).any(1).sum())
        report["paired"][key] = block
    return report, success


def adjust(reports):
    blocks = [reports[t]["paired"][r] for t in BENCHMARKS for r in RIVALS]
    correct_pvalues(blocks)
    for task in BENCHMARKS:
        matched = reports[task]["paired"]
        reports[task]["passes"] = all(
            matched[r]["delta"] >= 0.01 and matched[r]["p_holm"] < 0.05 for r in RIVALS
        )


def ledger(data, success):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    methods = ("initial", *MODELS, *CONTROLS)
    writer.writerow(["rows", "group", "initial_status", *methods])
    for i, row in enumerate(data["rows"]):
        status = "correct" if success["initial"][i] else "fixable"
        if data["gold"][i].sum() < 2:
            status = "missing"
        writer.writerow([row, data["group"][i], status, *(int(success[m][i]) for m in methods)])
    return out.getvalue()


def compact(reports):
    print("Successful questions / n at the fixed budget")
    print(f"{'model':18}" + "".join(f"{task:>13}" for task in reports))
    for model in ("initial", *MODELS, *CONTROLS):
        cells = []
        for report in reports.values():
            entry = report["scores"].get(model)
            cells.append(f"{entry['all']}/{report['n']}" if entry else "-")
        print(f"{model:18}" + "".join(f"{value:>13}" for value in cells))
    for task in BENCHMARKS:
        report = reports[task]
        print(task, "passes", report["passes"])
        for rival in RIVALS:
            v = report["paired"][rival]
            lo, hi = v["ci95"]
            print(
                f"  {MAIN} - {rival:15} {100 * v['delta']:+.2f} pp"
                f" [{100 * lo:+.2f}, {100 * hi:+.2f}] p_Holm={v['p_holm']:.4g}"
            )


def run(verify=False):
    reports = {}
    for task in STEPS:
        with np.load(OUT / f"{task}.npz", allow_pickle=False) as f:
            data = dict(f)
        check_source(task, data)
        report, success = evaluate(task, data)
        reports[task] = report
        if task == "multiq":
            slices = report["slices"]
            if [slices[k]["n"] for k in ("correct", "fixable", "missing")] != [714, 251, 91]:
                raise ValueError("Unexpected MultiQ error groups")
            audit = ledger(data, success)
    adjust(reports)
    summary = json.dumps(reports, indent=2, allow_nan=False) + "\n"
    for name, text in [("scores.json", summary), ("multiq_audit.csv", audit)]:
        path = OUT / name
        if verify:
            if path.read_text(encoding="utf-8") != text:
                raise ValueError(f"{path} differs from recomputed results")
        else:
            path.write_text(text, encoding="utf-8")
    compact(reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
