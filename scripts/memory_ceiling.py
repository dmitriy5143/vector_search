"""Offline Hit@1 bounds for a fixed route, frozen BGE and Qwen, and one gold per query."""

import argparse
import json

import numpy as np

from src.effdl import rescue_sber
from src.effdl.rescue import RUN, choose, order_file, rankings

OUT = RUN / "memory_ceiling.json"


def audit(ids, gold, rows, b, q, z, indices):
    """Sets of allowed actions. Relevance is only used to score set membership."""
    n = len(gold)
    if len(np.unique(rows)) != len(rows) or not np.isin(rows, np.arange(n)).all():
        raise ValueError("Invalid routed rows")
    if ids.shape[0] != n or ids.shape[1] < 5 or len(rows) != len(q):
        raise ValueError("Expected aligned candidate lists")
    control, actual, rival = choose(b, q), choose(b, q, z["gdn"]), q.argmax(1)
    gate = (control == 0) & (rival != 0)
    eq = ids == gold[:, None]
    rank = np.where(eq.any(1), eq.argmax(1), -1)
    truth = rank[rows]
    correct = rank == 0
    correct[rows] = actual == truth
    outside = ~np.isin(np.arange(n), rows)
    fixed = int((outside & correct).sum())

    def total(mask):
        return fixed + int(mask.sum())

    allowed = (control == truth) | (gate & (rival == truth))
    union = (control == truth) | (truth == 0) | (truth == rival)
    present = (truth >= 0) & (truth < 5)
    reasons = {
        "outside_route": np.flatnonzero(outside & ~correct),
        "missing_top5": rows[~present],
        "neither_leader_nor_pool": rows[present & ~union],
        "blocked_by_gate": rows[union & ~allowed],
        "verifier_error": rows[allowed & ~correct[rows]],
    }
    np.testing.assert_array_equal(
        np.sort(np.concatenate(list(reasons.values()))), np.flatnonzero(~correct)
    )
    # Coverage of possible alternative nominations, not performance of a learned selector.
    nominations = {}
    for model in ("gdn", "mha", "la", "mlp", "hybrid"):
        votes = z[model].argmax(2)
        unanimous = (votes == votes[0]).all(0)
        changes = unanimous & (votes[0] != actual)
        nominations[model] = {
            "any_seed_correct_when_wrong": int(((votes == truth).any(0) & ~correct[rows]).sum()),
            "unanimous_repairs": int((changes & (votes[0] == truth)).sum()),
            "unanimous_regressions": int((changes & correct[rows]).sum()),
        }
    return {
        "queries": n,
        "routed": len(rows),
        "gate_open": int(gate.sum()),
        "gate_correct": int((gate & correct[rows]).sum()),
        "gate_missing_top5": int((gate & ~present).sum()),
        "gate_swaps": int((gate & (actual != control)).sum()),
        "actual_hits": int(correct.sum()),
        "control_hits": total(control == truth),
        "oracle_hits": {
            "current_gate": total(allowed),
            "bge_or_qwen_or_pool": total(union),
            "routed_top5": total(present),
            "global_top5": int(eq[:, :5].any(1).sum()),
        },
        "bge_coverage": {str(k): int(eq[:, :k].any(1).sum()) for k in (1, 2, 3, 5)},
        "miss_indices": {k: indices[v].tolist() for k, v in reasons.items()},
        "nominations_vs_actual": nominations,
    }


def xquad(extra):
    ranks, (rows, ids, b, q, z, _) = rankings(extra)
    with np.load(order_file(extra)) as frozen, np.load(RUN.parent / "xquad.npz") as ref:
        np.testing.assert_equal(dict(frozen), ranks)
        np.testing.assert_array_equal(ranks["qid"], ref["qid"])
        gold = ref["gold"]
    return audit(ids, gold, rows, b, q, z, np.arange(len(gold)))


def candidate_coverage(candidates, logits, gold):
    """Match the original stable top-5 from the first six documents."""
    order = np.argsort(-logits[:, :6], kind="stable")[:, :5]
    shortlist = np.take_along_axis(candidates, order, axis=1)
    return {
        "queries": len(gold),
        "bge_top5": int((shortlist == gold[:, None]).any(1).sum()),
        "pre_bge_coverage": {
            str(k): int((candidates[:, :k] == gold[:, None]).any(1).sum()) for k in (6, 10, 20, 50)
        },
    }


def sber():
    idx, ids, b, z = rescue_sber.sample()
    with (
        np.load(rescue_sber.FILE) as frozen,
        np.load(RUN.parent / "retrieval_top10.npz") as ref,
        np.load(RUN.parent / "local_cascade.npz") as pool,
    ):
        np.testing.assert_array_equal(idx, frozen["idx"])
        np.testing.assert_array_equal(ids, frozen["ids"])
        gold = ref["gold"][idx]
        report = audit(ids, gold, np.arange(len(idx)), b, frozen["scores"], z, idx)
        rows = np.flatnonzero(pool["depth"] > 0)
        scores = np.sort(pool["logits"][rows, :6], axis=1)
        hard = rows[scores[:, -1] - scores[:, -2] < 3]
        if not np.isin(idx, hard).all():
            raise ValueError("SberQuAD subsample outside expected route")
        coverage = {}
        for label, selection in (("sample", idx), ("hard", hard), ("routed", rows)):
            coverage[label] = candidate_coverage(
                pool["ids"][selection], pool["logits"][selection], ref["gold"][selection]
            )
        np.testing.assert_equal(
            coverage["sample"]["bge_top5"], report["oracle_hits"]["global_top5"]
        )
    return report, coverage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    sample, coverage = sber()
    report = {
        "xquad93": xquad(False),
        "xquad166": xquad(True),
        "sber64": sample,
        "sber_coverage": coverage,
    }
    if args.verify:
        np.testing.assert_equal(json.loads(OUT.read_text()), report)
    else:
        OUT.write_text(json.dumps(report, indent=2) + "\n")
    for key in ("xquad93", "xquad166", "sber64"):
        block = report[key]
        print(key, block["actual_hits"], block["oracle_hits"])
