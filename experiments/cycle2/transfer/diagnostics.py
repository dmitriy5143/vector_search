"""Descriptive error decomposition, using only the already saved rankings."""

import argparse
import json

import numpy as np

from .evaluate import LABELS, check_report, components, judgments, per_query, replay
from .infer import HERE, PRED, STAGE

OUT = HERE / "diagnostics.json"
GROUPS = ("outside_pool", "below_five", "not_routed", "reachable")


def error_group(ref, top, pool, routed):
    if ref.get(top[0], 0):
        return "correct"
    if not any(ref.get(d, 0) for d in pool):
        return "outside_pool"
    if not any(ref.get(d, 0) for d in top[:5]):
        return "below_five"
    return "reachable" if routed else "not_routed"


def best(ref, order, n):
    front = sorted(order[:n], key=lambda d: -ref.get(d, 0))
    return (front + order[n:])[:10]


def diagnostics(a, p, refs, orders):
    docs = a["dids"]
    wide, primary = (docs[orders[k]].tolist() for k in ("wide", "primary"))
    routed = set(p["rows"].tolist())
    raw = p["raw"]
    blocks = {k: {"n": 0, "changes": 0, "repairs": 0, "losses": 0} for k in (*GROUPS, "correct")}
    scenarios = {k: [] for k in ("wide", "routed5", "all5", "all10", "evaluated")}
    for i, (ref, before, after) in enumerate(zip(refs, wide, primary, strict=True)):
        pool = docs[a["ids"][i, np.isfinite(a["logits"][i])]].tolist()
        if (
            set(before[:5]) != set(after[:5])
            or before[5:] != after[5:]
            or (i not in routed and before != after)
        ):
            raise ValueError("Move outside the routed five")
        group = error_group(ref, before, pool, i in routed)
        m = blocks[group]
        m["n"] += 1
        m["changes"] += int(before[0] != after[0])
        delta = ref.get(after[0], 0) - ref.get(before[0], 0)
        m["repairs"] += int(delta > 0)
        m["losses"] += int(delta < 0)
        scenarios["wide"].append(before)
        scenarios["routed5"].append(best(ref, before, 5 if i in routed else 0))
        scenarios["all5"].append(best(ref, before, 5))
        scenarios["all10"].append(best(ref, before, 10))
        scenarios["evaluated"].append(best(ref, pool, len(pool)))
    ceilings = {k: float(per_query(refs, seq)["ndcg10"].mean()) for k, seq in scenarios.items()}
    if np.min(np.diff(list(ceilings.values()))) < -1e-12:
        raise ValueError("Non-monotone ceiling")
    if per_query(refs, primary)["ndcg10"].mean() > ceilings["routed5"] + 1e-12:
        raise ValueError("Impossible score")
    changes = sum(b["changes"] for b in blocks.values())
    if blocks["not_routed"]["changes"] or any(
        blocks[k]["repairs"] for k in GROUPS if k != "reachable"
    ):
        raise ValueError("Unexpected change at first position")
    return {
        "wide_first": blocks,
        "changed_first_same_hit": changes
        - blocks["reachable"]["repairs"]
        - blocks["correct"]["losses"],
        "ndcg10_upper_bound": ceilings,
        "shown_position": {
            key: {
                "first_max": np.bincount(raw[:, i].argmax(1), minlength=5).tolist(),
                "ties": int(((raw[:, i] == raw[:, i].max(1, keepdims=True)).sum(1) > 1).sum()),
            }
            for i, key in enumerate(("forward", "reverse"))
        },
    }


def run(write=False):
    with np.load(STAGE) as a, np.load(PRED) as p:
        orders = replay(a, p)
        refs = judgments(LABELS.read_bytes(), a["qids"].tolist(), a["dids"].tolist())
        ordered = list(refs.values())
        result = diagnostics(a, p, ordered, orders)
        # Post hoc descriptive intervals only. External systems lack per-query data.
        groups = components(ordered, a["text_hash"])
        n = np.bincount(groups)
        draws = np.random.default_rng(2025).integers(len(n), size=(5000, len(n)))

        def mean_bootstrap(method):
            v = per_query(ordered, a["dids"][orders[method]].tolist())["ndcg10"]
            totals = np.bincount(groups, weights=v)
            return totals[draws].sum(1) / n[draws].sum(1)

        primary = mean_bootstrap("primary")
        result["descriptive_ci95"] = {
            "primary": np.quantile(primary, [0.025, 0.975]).tolist(),
            "forward_minus_primary": np.quantile(
                mean_bootstrap("forward") - primary, [0.025, 0.975]
            ).tolist(),
        }
    if write:
        OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    else:
        check_report(result, json.loads(OUT.read_text()))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    run(parser.parse_args().write)
