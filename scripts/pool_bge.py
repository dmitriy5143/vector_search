"""Fixed-route BGE replay for seven shortlisters, no rescoring of their shared pairs."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.experiment.data import partition
from src.experiment.local_cascade import reusable
from src.experiment.metrics import paired

ROOT = Path("results")
RUN = ROOT / "effdl"
FILE = RUN / "pool_bge.npz"
REPORT = FILE.with_suffix(".json")
METHODS = (
    "hybrid",
    "mlp",
    "full_attn",
    "gated_deltanet",
    "mlp_graph",
    "full_attn_graph",
    "gated_deltanet_graph",
)


def shortlist(orders, rows, shape):
    plans = {"hybrid": np.tile(np.arange(6, dtype=np.uint8), (len(rows), 1))}
    for method in METHODS[1:]:
        perm = orders[method]
        if perm.shape != (4, *shape) or not np.array_equal(
            np.sort(perm[-1], axis=1), np.tile(np.arange(50), (shape[0], 1))
        ):
            raise ValueError(f"Bad ensemble permutation for {method}")
        plans[method] = perm[-1, rows, :6]
    return np.stack(list(plans.values()))


def inputs():
    docs, examples, gold = partition("validation")
    questions = [e["question"] for e in examples]
    qid = np.array([e["id"] for e in examples])
    with (
        np.load(ROOT / "local_cascade.npz") as base,
        np.load(RUN / "pool_rank.npz") as plans,
        np.load(ROOT / "retrieval_top10.npz") as ref,
    ):
        np.testing.assert_array_equal(qid, ref["qid"])
        np.testing.assert_array_equal(gold, ref["gold"])
        rows = np.flatnonzero(base["depth"] > 0)
        if len(rows) != 1295:
            raise ValueError("Unexpected validation route")
        orders = shortlist(plans, rows, base["ids"].shape)
        ids = base["ids"][rows]
        local = base["logits"][rows]
    used = np.zeros_like(ids, dtype=bool)
    used[np.arange(len(rows))[:, None], orders] = True
    rr, cc = np.where(used)
    orig = rows[rr]
    doc = ids[rr, cc]
    scores = local[rr, cc].copy()
    local_mask = np.isfinite(scores)
    archive = reusable(questions)
    extra = np.array(
        [archive.get((i, docs[d]), np.nan) for i, d in zip(orig, doc, strict=True)],
        dtype=np.float32,
    )
    both = local_mask & np.isfinite(extra)
    np.testing.assert_array_equal(scores[both], extra[both])
    scores[~local_mask] = extra[~local_mask]
    if not np.isfinite(local[:, :6]).all() or len(set(zip(orig, doc, strict=True))) != len(orig):
        raise ValueError("Incomplete original scores or duplicate document IDs")
    source = np.where(local_mask, 0, np.where(np.isfinite(extra), 1, 2)).astype(np.uint8)
    arrays = {
        "rows": rows,
        "qid": qid[rows],
        "methods": np.array(METHODS),
        "orders": orders,
        "ids": ids,
        "rr": rr,
        "cc": cc,
        "source": source,
        "overlap": both,
        "logits": scores,
    }
    return arrays, questions, docs, gold[rows]


def infer():
    import torch

    from src.experiment.cascade import score_pairs

    if not torch.backends.mps.is_available():
        raise RuntimeError("The archived BGE run requires MPS FP16")
    data, questions, docs, _ = inputs()
    missing = np.flatnonzero(data["source"] == 2)
    audit = np.random.default_rng(20261230).choice(
        np.flatnonzero(data["source"] == 0), 48, replace=False
    )
    pairs = []
    for k in np.r_[missing, audit]:
        r, c = data["rr"][k], data["cc"][k]
        pairs.append((questions[data["rows"][r]], docs[data["ids"][r, c]]))
    print("New / repeated audit", len(missing), len(audit), flush=True)
    values = score_pairs(pairs)
    data["logits"][missing] = values[: len(missing)]
    data["audit_indices"] = audit
    data["audit_scores"] = values[len(missing) :]
    np.savez_compressed(FILE, **data)
    print("Saved", FILE, flush=True)


def sign_test(difference, groups):
    """Two-sided randomization test by passage, dynamic program over integer changes."""
    _, index = np.unique(groups, return_inverse=True)
    total = np.bincount(index, weights=difference).astype(int)
    support = np.array([1.0])
    for step in np.abs(total[total != 0]):
        support = (np.pad(support, (0, 2 * step)) + np.pad(support, (2 * step, 0))) / 2
    distance = np.abs(np.arange(len(support)) - len(support) // 2)
    return float(support[distance >= abs(total.sum())].sum())


def correct_pvalues(items):
    """Holm over all specified comparisons and both outcomes together."""
    ordered = sorted(items, key=lambda block: block["p"])
    adjusted = 0.0
    for i, block in enumerate(ordered):
        adjusted = max(adjusted, min(1.0, (len(ordered) - i) * block["p"]))
        block["p_holm"] = adjusted


def rerank(scores, ids, order):
    """Prefer original blend ranks in a BGE tie, independent of the shortlister."""
    pool = np.sort(order, axis=1)
    logits = np.take_along_axis(scores, pool, 1)
    if not np.isfinite(logits).all():
        raise ValueError("Incomplete BGE scores")
    idx = np.argsort(-logits, axis=1, kind="stable")
    sorted_pool = np.take_along_axis(pool, idx, 1)
    tied = (logits == logits.max(1, keepdims=True)).sum(1) > 1
    return np.take_along_axis(ids, sorted_pool, 1), tied


def summarize(archive):
    original, _, _, gold = inputs()
    for key, expected in original.items():
        if key == "logits":
            old = original["source"] != 2
            np.testing.assert_array_equal(archive[key][old], expected[old])
        else:
            np.testing.assert_array_equal(archive[key], expected)
    logits = archive["logits"]
    if not np.isfinite(logits).all() or not np.array_equal(logits, logits.astype(np.float16)):
        raise ValueError("Expected finite scores computed at fp16 precision")
    audit = archive["audit_indices"]
    np.testing.assert_array_equal(
        audit,
        np.random.default_rng(20261230).choice(
            np.flatnonzero(original["source"] == 0), 48, replace=False
        ),
    )
    delta = np.abs(archive["audit_scores"] - logits[audit])
    ids = archive["ids"]
    scores = np.full(ids.shape, np.nan, dtype=np.float32)
    scores[archive["rr"], archive["cc"]] = logits
    with np.load(ROOT / "local_cascade.npz") as pool:
        np.testing.assert_array_equal(scores[:, :6], pool["logits"][archive["rows"], :6])
    report = {
        "n": len(gold),
        "groups": len(np.unique(gold)),
        "device": "mps",
        "precision": "float16",
        "pairs_per_method": len(gold) * 6,
        "distinct_pairs": len(logits),
        "sources": dict(
            zip(
                ("local", "rusbeir_extra", "new"),
                np.bincount(archive["source"]).tolist(),
                strict=True,
            )
        ),
        "overlap_exact": int(archive["overlap"].sum()),
        "audit_repeats": len(audit),
        "audit_max_absolute_error": float(delta.max()),
        "audit_mismatches": int((delta != 0).sum()),
        "methods": {},
        "paired": {},
    }
    outcomes = {}
    first = {}
    covered = {}
    for method, order in zip(METHODS, archive["orders"], strict=True):
        rank, tied = rerank(scores, ids, order)
        target = rank == gold[:, None]
        covered[method] = target.any(1)
        first[method] = rank[:, 0]
        hits = {"hit1": target[:, 0], "recall5": target[:, :5].any(1)}
        outcomes[method] = hits
        report["methods"][method] = {
            "hits6": int(target.any(1).sum()),
            "leader_ties": int(tied.sum()),
            "changed_leaders": int((rank[:, 0] != first["hybrid"]).sum()),
            **{
                metric: {"hits": int(v.sum()), "rate": float(v.mean())}
                for metric, v in hits.items()
            },
        }
    comparisons = [(m, "hybrid") for m in METHODS[1:]]
    comparisons.extend((m + "_graph", m) for m in METHODS[1:4])
    for suffix in ("", "_graph"):
        comparisons.extend(("gated_deltanet" + suffix, m + suffix) for m in ("mlp", "full_attn"))
    tests = []
    for a, b in comparisons:
        row = report["paired"][a + " - " + b] = {}
        for metric in ("hit1", "recall5"):
            left, right = outcomes[a][metric], outcomes[b][metric]
            values = paired(left, right, gold)
            changes = left.astype(int) - right
            values.update(
                net=int(changes.sum()),
                p=sign_test(changes, gold),
                wins_from_new_gold=int(((changes > 0) & ~covered[b]).sum()),
                losses_from_dropped_gold=int(((changes < 0) & ~covered[a]).sum()),
            )
            row[metric] = values
            tests.append(values)
    correct_pvalues(tests)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify", action="store_true", help="Recompute all metrics from stored scores"
    )
    mode.add_argument(
        "--live", action="store_true", help="Run MPS on missing pairs and the precision audit"
    )
    args = parser.parse_args()
    if args.live:
        infer()
    with np.load(FILE) as stored:
        report = summarize(dict(stored))
    if args.verify:
        np.testing.assert_equal(json.loads(REPORT.read_text()), report)
    else:
        REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, stats in report["methods"].items():
        print(name, stats["hit1"]["hits"], stats["recall5"]["hits"])
