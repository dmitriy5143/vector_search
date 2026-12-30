"""Exploratory top-ten controls and depth sensitivity, independent of Giga at inference."""

import argparse
import csv
import gzip
import json

import numpy as np

from experiments.cycle2.transfer import evaluate as prev
from scripts.xquad_infer import trec

from . import evaluate, listwise, rank, search
from .search import HERE


def controls(c, raw, old):
    ids, base = rank.initial(c["ids"], c["logits"], c["ranks"])
    new = rank.promote(ids, base, raw)
    runs = {"previous": old, "before": ids, "after": new, **rank.lock_ten(new, old)}
    for k in range(5, 17):
        runs[f"depth_{k}"] = rank.promote(ids, base, raw, k)
    delta = np.maximum(raw - raw.max(1, keepdims=True), -8)
    for w in (0.25, 0.5, 0.75, 1.0):
        runs[f"weight_{w}"] = rank.sorted_rows(ids[:, :16], base[:, :16] + w * delta)[0]
    for key in ("anchor", "agreement"):
        np.testing.assert_array_equal(np.sort(runs[key]), np.sort(new[:, :10]))
    np.testing.assert_array_equal(runs["weight_0.5"], new[:, :16])
    return runs


def count_at(ranking, targets, k):
    return sum(bool(set(row[:k]) & ref) for row, ref in zip(ranking, targets, strict=True))


def compute(write=False, official=False):
    c = evaluate.read_npz(search.CANDIDATES)
    with np.load(listwise.RESULT) as q, np.load(prev.PRED) as p, np.load(prev.STAGE) as s:
        runs = controls(c, q["raw"], p["primary"])
        hashes = s["text_hash"]
    qids, dids = c["qids"].tolist(), c["dids"]
    for key in ("anchor", "agreement"):
        content = trec(qids, dids.tolist(), runs[key], "cycle3-" + key)
        path = HERE / (key + ".trec.gz")
        if write:
            path.write_bytes(gzip.compress(content, mtime=0))
        elif gzip.decompress(path.read_bytes()) != content:
            raise ValueError(f"TREC run {key} changed")
    labels = prev.judgments(prev.LABELS.read_bytes(), qids, dids.tolist())
    refs = list(labels.values())
    groups = prev.components(refs, hashes)
    targets = [{d for d, v in ref.items() if v} for ref in refs]
    metrics = {}
    summary = {}
    comparisons = {}
    with (HERE / "cases" / "ranks.tsv").open() as f:
        group = {r["qid"]: r["group"] for r in csv.DictReader(f, delimiter="\t")}
    for name, ids in runs.items():
        ranked = dids[ids[:, :10]].tolist()
        s = prev.per_query(refs, ranked)
        if official:
            prev.trec_check(labels, ranked, s)
        metrics[name] = s
        summary[name] = {
            "ndcg10": float(s["ndcg10"].mean()),
            "recall10": float(s["recall10"].mean()),
            "top1": int(s["hit1"].sum()),
            "top5": count_at(ranked, targets, 5),
            "top10": count_at(ranked, targets, 10),
        }
        print(
            name,
            round(summary[name]["ndcg10"], 6),
            round(summary[name]["recall10"], 6),
            summary[name]["top1"],
            summary[name]["top5"],
            summary[name]["top10"],
        )
        if name in ("after", "anchor", "agreement"):
            for key in ("previous", "before"):
                for m in ("hit1", "ndcg10", "recall10"):
                    if name != "after" and (m == "recall10" or key == "before"):
                        continue
                    test = prev.compare(s[m], metrics[key][m], groups)
                    test.pop("passed")
                    comparisons[f"{name}-{key}-{m}"] = test
    evaluate.holm(comparisons)
    audit = {}
    for category in (*evaluate.GROUPS, "64", "other", "all"):
        mask = np.array(
            [
                category == "all"
                or group.get(q, "other") == category
                or (category == "64" and q in group)
                for q in qids
            ]
        )
        ts = [r for r, use in zip(targets, mask, strict=True) if use]

        def hits(ids, ts=ts, mask=mask):
            return count_at(dids[ids[mask]], ts, ids.shape[1])

        audit[category] = {
            "n": len(ts),
            "mix50": hits(c["ids"][:, :50]),
            "pool": sum(
                bool({dids[d] for d in row if d >= 0} & t)
                for row, t in zip(c["ids"][mask], ts, strict=True)
            ),
            "in16": hits(runs["before"][:, :16]),
            **{
                name: [hits(runs[name][:, :k]) for k in (1, 5, 10)]
                for name in ("previous", "before", "after", "anchor", "agreement")
            },
        }
    shared = set((HERE / "shared.txt").read_text().splitlines())
    used = np.array([bool(t & shared) for t in targets])
    strata = {}
    for label, mask in (("shared", used), ("unshared", ~used)):
        strata[label] = {
            "n": int(mask.sum()),
            "methods": {
                name: {
                    m: float(metrics[name][m][mask].mean()) for m in ("hit1", "ndcg10", "recall10")
                }
                for name in ("previous", "before", "after", "anchor", "agreement")
            },
        }
    report = {"strata": strata, "controls": summary, "comparisons": comparisons, "cases": audit}
    path = HERE / "diagnostics.json"
    if write:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    else:
        prev.check_report(report, json.loads(path.read_text()))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--official", action="store_true")
    compute(**vars(p.parse_args()))
