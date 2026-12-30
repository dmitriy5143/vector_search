"""Reconstruct scores, traces and paired uncertainty from the archived SciFact runs."""

import argparse
import csv
import gzip
import hashlib
import io
import json

import numpy as np

from experiments.cycle2.transfer import evaluate as prev
from scripts.xquad_infer import trec

from . import listwise, rank, search
from .search import HERE

SCORES = HERE / "summary.json"
GIGA = HERE / "giga.npz"
RUNS = ("A", "B", "after", "giga_local")
METRICS = ("ndcg10", "recall10")
GROUPS = ("in10", "deep", "cut", "absent")


def check_docs(ids, n=5183):
    if ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= n:
        raise ValueError("Invalid document positions")
    if (np.diff(np.sort(ids, axis=-1), axis=-1) == 0).any():
        raise ValueError("Repeated document")


def validate(stage, pool, llm, giga):
    for obj in [pool, giga]:
        for key in ["qids", "dids"]:
            np.testing.assert_array_equal(obj[key], stage[key])
    ids, logits, ranks = (pool[key] for key in ("ids", "logits", "ranks"))
    if ranks.shape != (4, 300, 100) or giga["ids"].shape != (300, 100):
        raise ValueError("Invalid retrieval depth")
    check_docs(ranks)
    check_docs(giga["ids"])
    sim = giga["sims"]
    if (
        sim.shape != (300, 100)
        or not np.isfinite(sim).all()
        or (np.diff(sim) > 0).any()
        or abs(sim).max() > 1.00001
    ):
        raise ValueError("Invalid similarities")
    for i, k in enumerate(("bm25", "e5")):
        np.testing.assert_array_equal(ranks[i, :, :10], stage[k])
    np.testing.assert_array_equal(ids, search.pool_ids(stage["ids"], ranks))
    known = np.isfinite(stage["logits"])
    np.testing.assert_array_equal(logits[:, :50][known], stage["logits"][known])
    np.testing.assert_array_equal(np.isfinite(logits), ids >= 0)
    if pool["snippets"].shape != (300, 16) or pool["snippets"].min() < 0:
        raise ValueError("Invalid snippet positions")
    if (
        llm["raw"].shape != (300, 16)
        or llm["seen"].shape != (300, 16)
        or llm["seen"].dtype.kind != "b"
    ):
        raise ValueError("Invalid Qwen scores")
    if not llm["seen"].any(axis=1).all() or llm["first"].shape != (300,):
        raise ValueError("Missing label")
    if any(not np.isfinite(row).all() or (row > 0).any() for row in llm["raw"]):
        raise ValueError("Invalid log probabilities")
    if llm["tokens"].shape != (300,) or llm["tokens"].min() <= 0 or llm["tokens"].max() >= 16384:
        raise ValueError("Invalid prompt length")
    if llm["key"].shape != (300,) or not all(len(k) == 64 and int(k, 16) > 0 for k in llm["key"]):
        raise ValueError("Invalid prompt hashes")


def holm(tests):
    order = sorted(tests, key=lambda k: tests[k]["permutation"]["p_value"])
    previous = 0.0
    for i, key in enumerate(order):
        t = tests[key]
        previous = min(1.0, max(previous, (len(order) - i) * t["permutation"]["p_value"]))
        t["holm"] = previous


def coverage(hits, weights):
    return {
        "recall": float((hits / weights).mean()),
        "pairs": int(hits.sum()),
        "queries": int((hits > 0).sum()),
    }


def cases(ids, refs, dids, runs):
    output = io.StringIO()
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    keys = (
        "before",
        "after",
        "A",
        "giga_local",
        "B",
        "anchor",
        "agreement",
        "bm25",
        "e5",
        "windows",
        "terms",
    )
    writer.writerow(["qid", "did", "previous", "mix50", "union", *keys, "group"])
    masks = []
    with (HERE / "cases" / "ranks.tsv").open() as f:
        labels = {x["qid"]: x["group"] for x in csv.DictReader(f, delimiter="\t")}
    index = {d: j for j, d in enumerate(dids)}
    for i, (query, docs) in enumerate(refs.items()):
        group = labels.get(query, "other")
        masks.append(group)
        lookups = [
            {d: j for j, d in enumerate(row, 1) if d >= 0}
            for row in (runs["previous"][i], ids[i, :50], ids[i], *(runs[k][i] for k in keys))
        ]
        for d, v in docs.items():
            if v:
                pos = [r.get(index[d]) for r in lookups]
                pos[2] = 1 if pos[2] else None
                writer.writerow([query, d, *pos, group])
    return output.getvalue().encode(), np.asarray(masks)


def slice_stats(masks, per, first, within5, counts):
    out = {}
    for g in (*GROUPS, "64", "other", "all"):
        mask = masks == g
        if g == "64":
            mask = masks != "other"
        if g == "all":
            mask = np.ones(len(masks), bool)
        r = per["recall10"][mask]
        old = first["recall10"][mask]
        out[g] = {
            "n": len(r),
            "top1": int(per["hit1"][mask].sum()),
            "top5": int(within5[mask].sum()),
            "top10": int((r > 0).sum()),
            "recall10": float(r.mean()),
            "pairs10": int(np.rint(r @ counts[mask])),
            "wins": int((r > old).sum()),
            "losses": int((r < old).sum()),
            "new_hits": int(((r > 0) & (old == 0)).sum()),
            "lost_hits": int(((r == 0) & (old > 0)).sum()),
            "gain_units": float((r - old).sum()),
        }
    return out


def evaluate(write=False, official=False, verify_text=False):
    archive = [search.CANDIDATES, listwise.RESULT, GIGA]
    with np.load(prev.STAGE) as s, np.load(prev.PRED) as p:
        prev.replay(s, p)
        stage = dict(s)
        old = p["primary"]
        control = p["wide"]
    pool, llm, giga = [read_npz(path) for path in archive]
    validate(stage, pool, llm, giga)
    if verify_text:
        np.testing.assert_array_equal(llm["key"], [listwise.key_for(p) for p in listwise.prompts()])
    runs = rank.replay(pool, llm["raw"], old, giga["ids"])
    runs["old_bge"] = control
    qids, dids = stage["qids"].tolist(), stage["dids"]
    for k in RUNS:
        content = trec(qids, dids.tolist(), runs[k][:, :10], "cycle3-" + k)
        path = HERE / (k + ".trec.gz")
        if write:
            path.write_bytes(gzip.compress(content, mtime=0))
        elif gzip.decompress(path.read_bytes()) != content:
            raise ValueError(f"TREC run {k} changed")
    labels = prev.judgments(prev.LABELS.read_bytes(), qids, dids.tolist())
    refs = list(labels.values())
    counts = np.array([sum(r.values()) for r in refs])
    groups = prev.components(refs, stage["text_hash"])
    trace, masks = cases(pool["ids"], labels, dids, runs)
    if write:
        (HERE / "outcomes.tsv").write_bytes(trace)
    elif (HERE / "outcomes.tsv").read_bytes() != trace:
        raise ValueError("Changed case analysis")
    external = json.loads((prev.HERE / "boards.json").read_text())["sergeyzh/rusBEIR-lite"]["rows"][
        0
    ]
    pools = {}
    methods = {}
    measures = {}
    slices = {}

    def gains(rows):
        return np.array(
            [
                [ref.get(dids[d], 0) if d >= 0 else 0 for d in row]
                for ref, row in zip(refs, rows, strict=True)
            ]
        )

    for name, run in runs.items():
        check_docs(run[:, :10])
        listed = dids[run[:, :10]].tolist()
        values = prev.per_query(refs, listed)
        if official:
            prev.trec_check(labels, listed, values)
        measures[name] = values
        hits = gains(run)
        slices[name] = slice_stats(masks, values, measures["previous"], hits[:, :5].any(1), counts)
        methods[name] = {k: float(v.mean()) for k, v in values.items()} | {
            "top1": int(values["hit1"].sum()),
            "top5": int(hits[:, :5].any(1).sum()),
            "above_external": all(float(values[k].mean()) > external[k] for k in METRICS),
            **coverage(hits[:, :10].sum(1), counts),
        }
        del methods[name]["recall"]
        if run.shape[1] >= 16:
            for n in (15, 16, 50, 100):
                if n <= run.shape[1]:
                    pools[f"{name}_{n}"] = coverage(hits[:, :n].sum(1), counts)
        print(
            f"{name:14s}",
            *(f"{values[k].mean():.6f}" for k in METRICS),
            methods[name]["top1"],
            methods[name]["pairs"],
        )
    pools["mix50"] = coverage(gains(stage["ids"]).sum(1), counts)
    pools["union"] = coverage(gains(pool["ids"]).sum(1), counts)
    pools["old_pool"] = coverage(
        gains(np.where(np.isfinite(stage["logits"]), stage["ids"], -1)).sum(1), counts
    )
    recovery = {}
    original = gains(old)
    for name in ("after", "anchor", "A", "B", "giga_local"):
        mask = gains(runs[name][:, :10])
        same = (
            ((old[:, :, None] == runs[name][:, None, :10]) & original[:, :, None].astype(bool))
            .any(axis=1)
            .sum()
        )
        recovery[name] = {
            "retained": int(same),
            "lost": int(original.sum() - same),
            "added": int(mask.sum() - same),
        }
    recovery["old_first_inside_new_ten"] = int(
        (old[:, 0, None] == runs["after"][:, :10]).any(1).sum()
    )
    tests = {}
    for new in ("A", "B"):
        for base in ("previous", "giga_local"):
            for metric in METRICS:
                stats = prev.compare(measures[new][metric], measures[base][metric], groups)
                stats.pop("passed")
                tests[f"{new}-{base}-{metric}"] = stats
    holm(tests)
    extra = {}
    for new in ("after", "anchor"):
        for metric in METRICS:
            stats = prev.compare(measures[new][metric], measures["giga_local"][metric], groups)
            stats.pop("passed")
            extra[f"{new}-giga_local-{metric}"] = stats
    holm(extra)
    changes = {}
    for a, b in (
        ("after", "before"),
        ("A", "A_before"),
        ("B", "B_before"),
        ("bge50", "old_bge"),
        ("bge_union", "bge50"),
        ("before", "bge_union"),
        ("after", "previous"),
    ):
        changes[f"{a}-{b}"] = {}
        for metric in METRICS:
            diff = measures[a][metric] - measures[b][metric]
            changes[f"{a}-{b}"][metric] = {
                "wins": int((diff > 1e-12).sum()),
                "losses": int((diff < -1e-12).sum()),
                "delta": float(diff.mean()),
            }
    report = {
        "queries": len(labels),
        "groups": int(groups.max() + 1),
        "positives": int(counts.sum()),
        "external": external,
        "methods": methods,
        "slices": slices,
        "coverage": pools,
        "overlap": recovery,
        "tests": tests,
        "posthoc_local": extra,
        "changes": changes,
        "work": {
            "old_pairs": int(np.isfinite(stage["logits"]).sum()),
            "new_pairs_total": int((pool["ids"] >= 0).sum()),
            "prompts": len(llm["tokens"]),
            "tokens": int(llm["tokens"].sum()),
            "max_length": int(llm["tokens"].max()),
            "top_letter": int(llm["first"].sum()),
            "observed": int(llm["seen"].sum()),
            "labels": int(llm["seen"].size),
            "missing_above_clip": int(
                ((~llm["seen"]) & (llm["raw"] > llm["raw"].max(axis=1, keepdims=True) - 8)).sum()
            ),
            "missing_above_clip_mask5": int(
                (
                    (~llm["seen"][:, :5])
                    & (llm["raw"][:, :5] > llm["raw"][:, :5].max(axis=1, keepdims=True) - 8)
                ).sum()
            ),
        },
        "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in archive},
    }
    if write:
        SCORES.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    else:
        prev.check_report(report, json.loads(SCORES.read_text()))
    return report


def read_npz(path):
    with np.load(path, allow_pickle=False) as contents:
        return dict(contents)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--official", action="store_true")
    p.add_argument("--verify-text", action="store_true")
    evaluate(**vars(p.parse_args()))
