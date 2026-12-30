"""Replay rus-XQuAD routes at the same Qwen quota using frozen local arrays only."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
REPORT = "effdl/quota_control.json"
N, DOCS, ROUTED, QUOTA = 1190, 240, 93, 61


def probabilities(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite model scores")
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def select(bge, gdn, quota):
    """Local indices among ambiguous queries, in input order. No Qwen scores or labels."""
    if bge.shape != (len(bge), 5) or gdn.shape != (3, len(bge), 5):
        raise ValueError("Expected five BGE candidates and three aligned GDN runs")
    if not 0 <= quota <= len(bge):
        raise ValueError("Quota outside the candidate set")
    p = probabilities(bge)
    support = p + probabilities(gdn).mean(axis=0)
    confidence = {
        "margin_full": bge[:, 0] - bge[:, 1],
        "probability_full": p[:, 0],
        "gdn_full": support[:, 0],
    }
    return {
        name: np.sort(np.argsort(signal, kind="stable")[:quota])
        for name, signal in confidence.items()
    }


def rerank(top, active, raw):
    """Repeat one forward Qwen pass from its archived digit scores, preserving ranks 6–10."""
    if raw.shape != (len(active), 5) or not np.isfinite(raw).all():
        raise ValueError("Expected five finite digit scores per call")
    if len(np.unique(active)) != len(active) or ((active < 0) | (active >= len(top))).any():
        raise ValueError("Repeated or invalid request index")
    clipped = np.maximum(raw - raw.max(axis=1, keepdims=True), -12.0)
    order = np.argsort(-clipped, axis=1, kind="stable")
    out = top.copy()
    out[active, :5] = np.take_along_axis(top[active, :5], order, axis=1)
    return out


def ranks(top, gold):
    """Rank 0 means the single relevant document is missing from the first ten."""
    if top.shape != (len(gold), 10) or gold.shape != (len(top),):
        raise ValueError("Expected one gold ID and ten predictions per query")
    if (np.diff(np.sort(top, axis=1), axis=1) == 0).any():
        raise ValueError("Repeated document in a ranking")
    return (top == gold[:, None]) @ np.arange(1, 11)


def metrics(rank):
    counts = np.bincount(rank, minlength=11).tolist()
    dcg = math.fsum(counts[r] / math.log2(r + 1) for r in range(1, 11))
    return {
        "correct": counts[1],
        "ndcg10": round(dcg / len(rank), 12),
        "rank_counts_0_is_miss": counts,
    }


def replay(prefix, full, compact):
    """Freeze all rankings before loading the relevance file."""
    top, scores, rows = (prefix[k] for k in ("top", "scores", "rows"))
    np.testing.assert_array_equal(prefix["idx"], np.arange(N))
    if top.shape != (N, 10) or top.dtype.kind not in "iu" or ((top < 0) | (top >= DOCS)).any():
        raise ValueError("Invalid BGE result IDs")
    if scores.shape != top.shape or not np.isfinite(scores).all() or (np.diff(scores) > 0).any():
        raise ValueError("Invalid or unsorted BGE scores")
    np.testing.assert_array_equal(rows, np.flatnonzero(scores[:, 0] - scores[:, 1] < 3))
    if len(rows) != ROUTED:
        raise ValueError("Unexpected number of ambiguous questions")
    choices = select(scores[rows, :5], compact["gdn"], QUOTA)
    runs = {"bge": (top, rows[:0], 0)}
    for name, recorded, active in (
        ("all_full", full, rows),
        ("gdn_compact", compact, rows[choices["gdn_full"]]),
    ):
        np.testing.assert_array_equal(recorded["active"], active)
        result = rerank(top, active, recorded["raw"])
        np.testing.assert_array_equal(recorded["top"], result)
        tokens = recorded["tokens"]
        if tokens.shape != active.shape or tokens.dtype.kind not in "iu" or (tokens <= 0).any():
            raise ValueError("Invalid prompt token counts")
        runs[name] = (result, active, int(tokens.sum()))
    for name, local in choices.items():
        active = rows[local]
        result = rerank(top, active, full["raw"][local])
        np.testing.assert_array_equal(result[active], full["top"][active])
        runs[name] = (result, active, int(full["tokens"][local].sum()))
    return runs


def audit(root=RESULTS):
    sources = {}

    def load(name):
        path = root / name
        sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return np.load(path, allow_pickle=False)

    with (
        load("effdl/prefix_1190.npz") as prefix,
        load("effdl/baseline_1190.npz") as full,
        load("effdl/compact_1190.npz") as compact,
    ):
        qids = prefix["qids"]
        runs = replay(prefix, full, compact)
    with load("xquad.npz") as labels:
        np.testing.assert_array_equal(labels["qid"], qids)
        gold = labels["gold"]
    if qids.shape != (N,) or len(np.unique(qids)) != N or np.any(qids == ""):
        raise ValueError("Expected distinct nonempty query IDs")
    if gold.dtype.kind not in "iu" or not np.array_equal(np.unique(gold), np.arange(DOCS)):
        raise ValueError("Unexpected query IDs or gold document coverage")
    methods, rank = {}, {}
    for name, (top, active, tokens) in runs.items():
        rank[name] = ranks(top, gold)
        methods[name] = {
            **metrics(rank[name]),
            "calls": len(active),
            "tokens": tokens,
            "active_rows": active.tolist(),
            "ranking_sha256_i32le": hashlib.sha256(top.astype("<i4").tobytes()).hexdigest(),
        }

    def compare(left, right):
        a, b = rank[left], rank[right]
        changed_ids = runs[left][0] != runs[right][0]
        changed = changed_ids[:, 0]
        return {
            "shared_calls": len(np.intersect1d(runs[left][1], runs[right][1])),
            "changed_top10_lists": int(changed_ids.any(axis=1).sum()),
            "changed_top1": int(changed.sum()),
            "changed_top1_qids": qids[changed].tolist(),
            "gold_rank_left_for_changed_top1": a[changed].tolist(),
            "gold_rank_right_for_changed_top1": b[changed].tolist(),
            "hit1_wins": int(((a == 1) & (b != 1)).sum()),
            "hit1_losses": int(((a != 1) & (b == 1)).sum()),
            "changed_gold_rank": int((a != b).sum()),
            "changed_gold_rank_same_top1": int(((a != b) & ~changed).sum()),
            "delta_ndcg10": round(methods[left]["ndcg10"] - methods[right]["ndcg10"], 12),
        }

    return {
        "dataset": "rus-XQuAD dev",
        "evaluation": "post-hoc replay of archived first-token logits, no timing",
        "n": N,
        "routed": ROUTED,
        "quota": QUOTA,
        "source_sha256": sources,
        "methods": methods,
        "gdn_full_minus": {k: compare("gdn_full", k) for k in ("margin_full", "probability_full")},
        "gdn_compact_minus_gdn_full": compare("gdn_compact", "gdn_full"),
        "probability_full_minus_all_full": compare("probability_full", "all_full"),
    }


def verify(root=RESULTS):
    result = audit(root)
    if result != json.loads((root / REPORT).read_text(encoding="utf-8")):
        raise ValueError("Quota replay differs from the saved report")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--verify", action="store_true", help="recompute and compare without writing"
    )
    group.add_argument("--write", action="store_true", help="rebuild the JSON from local archives")
    args = parser.parse_args(argv)
    if args.write:
        result = audit()
        text = json.dumps(result, indent=2, allow_nan=False)
        (RESULTS / REPORT).write_text(text + "\n", encoding="utf-8")
    else:
        result = verify()
    for name, m in result["methods"].items():
        print(name, m["calls"], m["tokens"], m["correct"], f"{m['ndcg10']:.6f}")


if __name__ == "__main__":
    main()
