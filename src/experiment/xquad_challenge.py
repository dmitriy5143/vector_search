"""Recompute the fixed rus-XQuAD comparison and audit all 1,190 predictions."""

import argparse
import csv
import gzip
import hashlib
import io
import json

import numpy as np

from scripts.xquad_infer import STAGE, trec, validate_stage

from . import xquad_listwise as lw
from . import xquad_lite
from .evaluate import OUT, write
from .metrics import paired, per_question
from .verify import read
from .xquad_uncertainty import assess, ranking

RESULT = "xquad_challenge.json"
DIFFS = OUT / "xquad_positions.csv"
BASES = ("adaptive", "wide", "mini100")


def sign_flip(values, groups):
    """Two-sided exact test under joint exchangeability of systems within each article.

    For up to 36 discordant groups enumerate two independent halves, then
    count exact tail pairs by binary search. Larger tables use Monte Carlo.
    """
    _, idx = np.unique(groups, return_inverse=True)
    total = np.bincount(idx, weights=np.asarray(values, dtype=float))
    a = total[abs(total) > 1e-12]
    threshold = abs(a.sum()) - 1e-12
    if threshold <= 0:
        p = 1.0
        n = 1
        exact = True
    elif len(a) <= 36:

        def choices(part):
            sums = np.zeros(1)
            for x in part:
                sums = np.concatenate([sums + x, sums - x])
            return sums

        half = len(a) // 2
        left = choices(a[:half])
        right = np.sort(choices(a[half:]))
        hits = np.sum(np.searchsorted(right, -threshold - left, side="right"))
        hits += np.sum(len(right) - np.searchsorted(right, threshold - left, side="left"))
        n = len(left) * len(right)
        p = float(hits / n)
        exact = True
    else:
        rng = np.random.default_rng(2025)
        hits = 0
        for _ in range(100):
            signs = 2 * rng.integers(2, size=(2000, len(a)), dtype=np.int8) - 1
            hits += int((np.abs((signs * a).sum(1)) >= threshold).sum())
        n = 200000
        p = (hits + 1) / (n + 1)
        exact = False
    return {"nonzero_groups": len(a), "exact": exact, "assignments": n, "p_value": p}


def holm(pvalues):
    keys = sorted(pvalues, key=pvalues.get)
    running = 0.0
    adjusted = {}
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (len(keys) - i) * pvalues[k]))
        adjusted[k] = running
    return adjusted


def compare(left, right, gold, topics):
    by_doc = paired(left, right, gold)
    by_article = paired(left, right, topics)
    return {
        **by_doc,
        "article_ci95": by_article["ci95"],
        "randomization": sign_flip(left - right, topics),
    }


def stage():
    with np.load(STAGE) as s, np.load(OUT / "xquad.npz") as x:
        np.testing.assert_array_equal(x["qid"], s["qids"])
        for k in ("ids", "scores"):
            np.testing.assert_array_equal(s[k], x[k])
        a = x["logits"].copy()
        a[:, :20] = np.load(OUT / "xquad_budget.npy")
        np.testing.assert_array_equal(s["logits"], a)
        validate_stage(s["scores"], a)
        return lw.prepare(s["ids"], a[:, :20], a), int(np.isfinite(a).sum())


def rankings(include_lite=True, with_text=False):
    with np.load(OUT / "xquad.npz") as old:
        results = {"adaptive": ranking(old, "adaptive")}
        gold = old["gold"]
        qids = old["qid"]
    (initial, scores, rows), n_pairs = stage()
    with np.load(lw.TARGET) as data:
        np.testing.assert_array_equal(rows, data["rows"])
        assert data["tokens"].shape == data["keys"].shape == (2 * len(rows),)
        assert np.all(data["tokens"] > 0)
        assert data["observed"].shape == data["raw"].shape
        assert data["observed"].any(2).all()
        reranked = lw.rerank(initial, scores, rows, data["raw"])
        if with_text:
            from .xquad import corpus

            docs, examples, refs = corpus()
            np.testing.assert_array_equal(gold, refs)
            np.testing.assert_array_equal(qids, [x["id"] for x in examples])
            jobs = lw.prompts(docs, [x["question"] for x in examples], initial, rows)
            np.testing.assert_array_equal(data["keys"], [lw.cache_key(p) for p in jobs])
        for name, ids in reranked.items():
            np.testing.assert_array_equal(ids, data[name])
        results.update(reranked)
        costs = {
            "pairs": n_pairs,
            "routed": len(rows),
            "calls": 2 * len(rows),
            "prompt_tokens": int(data["tokens"].sum()),
            "prompt_median": float(np.median(data["tokens"])),
            "prompt_max": int(data["tokens"].max()),
            "missing_logits": int((~data["observed"]).sum()),
            "digit_logits": int(data["observed"].size),
            "first_disagreements": int(sum(results["forward"][:, 0] != results["reverse"][:, 0])),
            "changed_first": int(sum(results["primary"][:, 0] != initial[:, 0])),
        }
    if include_lite:
        costs["mini100_reused"] = xquad_lite.verify()
        with np.load(xquad_lite.ARCHIVE) as x:
            results["mini100"] = x["top"]
            costs["mini100_pairs"] = int(x["logits"].size)
    return qids, gold, results, rows, costs


def summary(gold, doc_ids, methods, rows, costs):
    assert len(gold) == 1190 and len(doc_ids) == len(set(doc_ids)) == 240
    topics = np.array([doc_ids[d].rsplit("/", 1)[0] for d in gold])
    assert len(set(topics)) == 48
    boards = read("xquad_frontier.json")["boards"]
    best = max(x["NDCG@10"] for b in boards.values() for x in b["rows"])
    recall = max(x["Recall@1"] for b in boards.values() for x in b["rows"])
    stats = {}
    groups = {}
    for k, top in methods.items():
        assert top.shape == (len(gold), 10) and np.all((0 <= top) & (top < len(doc_ids)))
        assert np.all(np.diff(np.sort(top, axis=1), axis=1) > 0)
        groups[k] = v = per_question(top, gold)
        ranks = np.where(v["hit10"] > 0, (top == gold[:, None]).argmax(1) + 1, 0)
        stats[k] = {
            **{name: float(vec.mean()) for name, vec in v.items()},
            "correct": int(v["hit1"].sum()),
            "routed_correct": int(v["hit1"][rows].sum()),
            "rank_counts_0_is_miss": np.bincount(ranks, minlength=11).tolist(),
        }
    a = groups["primary"]["ndcg10"]
    paired_results = {
        k: compare(a, groups[k]["ndcg10"], gold, topics) for k in BASES if k in groups
    }
    if set(paired_results) == set(BASES):
        adjusted = holm({k: v["randomization"]["p_value"] for k, v in paired_results.items()})
        for name, p in adjusted.items():
            paired_results[name]["randomization"]["holm_p"] = p
    sensitivity = assess(methods["primary"], gold, f"{best:.5f}")
    dr = sensitivity["gap_rounding_bounds"][0]
    primary = stats["primary"]
    decision = {
        "board_max_ndcg10": best,
        "board_max_recall1": recall,
        "exceeds_rounded_ndcg10": round(primary["ndcg10"], 5) > best,
        "exceeds_rounded_recall1": round(primary["hit1"], 5) > recall,
        "rank1_to_rank2_losses_to_close_gap": int(
            np.ceil(max(0, dr) / sensitivity["one_rank2_to_rank1_gain"])
        ),
        "rank1_to_miss_losses_to_close_gap": int(np.ceil(max(0, dr) * len(gold))),
    }
    # Smaller gates: costs are compared with the same full BGE lists and same predictions.
    (initial, scores, _), _ = stage()
    curve = []
    for gap in (0, 1, 2, 3):
        select = scores[:, 0] - scores[:, 1] < gap
        first = np.where(select[:, None], methods["primary"], initial)
        m = per_question(first, gold)
        curve.append(
            {
                "gap": gap,
                "prompts": int(2 * select.sum()),
                "ndcg10": float(m["ndcg10"].mean()),
                "hit1": float(m["hit1"].mean()),
            }
        )
    return {
        "task": "rus-xquad",
        "split": "dev",
        "n": len(gold),
        "articles": len(set(topics)),
        "costs": costs,
        "methods": stats,
        "primary_minus": paired_results,
        "sensitivity": sensitivity,
        "decision": decision,
        "gate_sensitivity": curve,
    }


def table(qids, gold, methods, rows):
    values = io.StringIO()
    out = csv.writer(values, lineterminator="\n")
    out.writerow(["query_id", "routed", *methods])
    pos = {
        name: np.where((a == gold[:, None]).any(1), (a == gold[:, None]).argmax(1) + 1, 0)
        for name, a in methods.items()
    }
    active = set(rows)
    for i, q in enumerate(qids):
        out.writerow([str(q), int(i in active), *[int(p[i]) for p in pos.values()]])
    return values.getvalue().encode()


def evaluate(verify=False, with_text=False, official=False, partial=False):
    from scripts.xquad_trec import rusbeir_mapping, verify_scores

    qids, gold, methods, rows, costs = rankings(not partial, with_text or official)
    ids = read("xquad_document_ids.json")
    refs = {q: (ids[d], 1) for q, d in zip(qids, gold, strict=True)}
    if official:
        from .xquad import corpus

        external, judgments = rusbeir_mapping(*corpus())
        assert external == ids and refs == judgments
    stats = summary(gold, ids, methods, rows, costs)
    if partial:
        return stats
    hashes = {}
    for k in ("primary", "mini100", "wide", "forward"):
        payload = trec(qids, ids, methods[k], k)
        verify_scores(payload, refs, stats["methods"][k], trec_eval=official)
        p = OUT / f"xquad_{k}.trec.gz"
        if verify:
            assert gzip.decompress(p.read_bytes()) == payload
        else:
            p.write_bytes(gzip.compress(payload, mtime=0))
        hashes[p.name] = hashlib.sha256(payload).hexdigest()
    stats["uncompressed_sha256"] = hashes
    content = table(qids, gold, methods, rows)
    if verify:
        assert DIFFS.read_bytes() == content
        assert read(RESULT) == stats
    else:
        DIFFS.write_bytes(content)
        write(RESULT, stats)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--with-text", action="store_true")
    p.add_argument(
        "--official",
        action="store_true",
        help="verify official corpus and qrels with pytrec_eval (online)",
    )
    p.add_argument(
        "--without-lite", action="store_true", help="preview only, do not release or adjust tests"
    )
    args = p.parse_args()
    res = evaluate(args.verify, args.with_text, args.official, args.without_lite)
    print(json.dumps(res, ensure_ascii=False, indent=2))
