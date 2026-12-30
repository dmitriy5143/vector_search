"""Recompute the rus-SciFact comparison after full inference. No models required."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import re

import numpy as np

from scripts.xquad_infer import trec, validate_stage
from src.experiment.xquad_challenge import sign_flip

from .infer import FILES, HERE, PRED, STAGE, lw, source, texts

LABELS = HERE / "test.tsv"
RUN = HERE / "primary.trec.gz"
RESULT = HERE / "summary.json"


def judgments(raw, qids, docs):
    if hashlib.sha256(raw).hexdigest() != FILES["test.tsv"]:
        raise ValueError("Reference checksum")
    refs = {q: {} for q in qids}
    pool = set(docs)
    for row in csv.DictReader(raw.decode().splitlines(), delimiter="\t"):
        q, d, v = row["query-id"], row["corpus-id"], int(row["score"])
        if q not in refs or d not in pool or v not in (0, 1) or d in refs[q]:
            raise ValueError("Unexpected relevance annotation")
        refs[q][d] = v
    if not all(any(r.values()) for r in refs.values()):
        raise ValueError("Missing positives")
    return refs


def components(refs, hashes):
    """Connect queries with identical text or any shared positive, transitively."""
    parents = list(range(len(refs)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen = {}
    for i, (ref, key) in enumerate(zip(refs, hashes, strict=True)):
        for edge in [("query", key), *(("doc", d) for d, v in ref.items() if v)]:
            j = seen.setdefault(edge, i)
            parents[find(i)] = find(j)
    return np.unique([find(i) for i in range(len(refs))], return_inverse=True)[1].ravel()


def per_query(refs, ranking):
    """Binary judgments, multiple correct documents, cutoff ten."""
    if len(ranking) != len(refs) or any(len(row) != 10 or len(set(row)) != 10 for row in ranking):
        raise ValueError("Expected distinct top tens")
    disc = 1 / np.log2(2 + np.arange(10))
    found = np.array([[r.get(d, 0) for d in row] for r, row in zip(refs, ranking, strict=True)])
    count = np.array([sum(r.values()) for r in refs])
    if not count.size or count.min() < 1:
        raise ValueError("No relevant document")
    idcg = disc.cumsum()[np.minimum(count, 10) - 1]
    return {
        "ndcg10": (found * disc).sum(1) / idcg,
        "hit1": found[:, 0].astype(float),
        "recall1": found[:, 0] / count,
        "recall10": found.sum(1) / count,
    }


def compare(new, old, groups):
    delta = new - old
    n = np.bincount(groups)
    total = np.bincount(groups, weights=delta)
    rng = np.random.default_rng(2025)
    picks = rng.integers(len(n), size=(5000, len(n)))
    draws = total[picks].sum(1) / n[picks].sum(1)
    perm = sign_flip(delta, groups)
    return {
        "delta": float(delta.mean()),
        "wins": int((delta > 1e-12).sum()),
        "losses": int((delta < -1e-12).sum()),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "permutation": perm,
        "passed": bool(delta.mean() > 0 and perm["p_value"] < 0.05),
    }


def trec_check(labels, ranked, metrics):
    import pytrec_eval

    run = {
        q: {d: float(10 - i) for i, d in enumerate(row)}
        for q, row in zip(labels, ranked, strict=True)
    }
    actual = pytrec_eval.RelevanceEvaluator(labels, {"ndcg_cut.10", "recall.1,10"}).evaluate(run)
    if actual.keys() != labels.keys():
        raise ValueError("Evaluator dropped queries")
    for external, local in (
        ("ndcg_cut_10", "ndcg10"),
        ("recall_1", "recall1"),
        ("recall_10", "recall10"),
    ):
        np.testing.assert_allclose(
            [actual[q][external] for q in labels], metrics[local], atol=1e-12, rtol=0
        )


def validate_inputs(a, preds, n):
    ids = a["ids"]
    if (
        ids.shape != (300, 50)
        or a["scores"].shape != ids.shape
        or ids.dtype.kind not in "iu"
        or not ((ids >= 0) & (ids < 5183)).all()
        or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
    ):
        raise ValueError("Invalid candidate set")
    for keys, size in ((a["text_hash"], 300), (preds["keys"], n * 2)):
        if keys.shape != (size,) or not all(re.fullmatch(r"[a-f0-9]{64}", k) for k in keys):
            raise ValueError("Invalid prompt or text hashes")
    tokens = preds["tokens"]
    if tokens.shape != (2 * n,) or tokens.dtype.kind not in "iu" or not (tokens > 0).all():
        raise ValueError("Prompt count")
    obs = preds["observed"]
    if (
        obs.shape != (n, 2, lw.K)
        or preds["raw"].shape != obs.shape
        or obs.dtype.kind != "b"
        or not obs.any(axis=-1).all()
    ):
        raise ValueError("Missing or invalid digit log probabilities")


def check_report(actual, ref):
    """Allow only sub-picounit numerical differences between NumPy platforms."""
    if type(actual) is type(ref):
        if isinstance(actual, dict) and actual.keys() == ref.keys():
            for key, value in actual.items():
                check_report(value, ref[key])
            return
        if isinstance(actual, list) and len(actual) == len(ref):
            for x, y in zip(actual, ref, strict=True):
                check_report(x, y)
            return
        if isinstance(actual, float) and math.isclose(actual, ref, rel_tol=0, abs_tol=1e-12):
            return
        if actual == ref:
            return
    raise ValueError("Changed metrics")


def replay(stage, preds, verify_text=False):
    a = stage
    validate_stage(a["scores"], a["logits"])
    rank, scores, rows = lw.prepare(a["ids"], a["logits"][:, :20], a["logits"])
    np.testing.assert_array_equal(rows, preds["rows"])
    qids, dids = a["qids"].tolist(), a["dids"].tolist()
    if len(qids) != 300 or len(dids) != 5183:
        raise ValueError("Split mismatch")
    validate_inputs(a, preds, len(rows))
    if verify_text:
        corpus, ids, queries, questions = texts()
        if ids != dids or questions != qids:
            raise ValueError("ID mapping")
        np.testing.assert_array_equal(
            stage["text_hash"], [hashlib.sha256(q.encode()).hexdigest() for q in queries]
        )
        payloads = lw.prompts(corpus, queries, rank, rows)
        np.testing.assert_array_equal([lw.cache_key(p) for p in payloads], preds["keys"])
    methods = lw.rerank(rank, scores, rows, preds["raw"])
    for name, p in methods.items():
        np.testing.assert_array_equal(p, preds[name])
    return {"bm25": a["bm25"], "e5": a["e5"], "blend": a["ids"][:, :10], **methods}


def evaluate(write=False, official=False, verify_text=False):
    with np.load(STAGE) as a, np.load(PRED) as p:
        predictions = replay(a, p, verify_text)
        qids, dids = a["qids"].tolist(), a["dids"].tolist()
        encoded = {k: trec(qids, dids, v, f"cycle2-{k}") for k, v in predictions.items()}
        if write:
            source("test.tsv")
            from .infer import CACHE

            raw = (CACHE / "test.tsv").read_bytes()
        else:
            raw = LABELS.read_bytes()
        refs = judgments(raw, qids, dids)
        ordered = list(refs.values())
        groups = components(ordered, a["text_hash"])
        metrics = {}
        for key, order in predictions.items():
            ranked = a["dids"][order].tolist()
            m = per_query(ordered, ranked)
            if official:
                trec_check(refs, ranked, m)
            metrics[key] = m
        report = {
            "test_queries": len(qids),
            "corpus_size": len(dids),
            "groups": int(groups.max() + 1),
            "largest_component": int(np.bincount(groups).max()),
            "positive_qrels": sum(sum(ref.values()) for ref in ordered),
            "multi_positive": sum(sum(ref.values()) > 1 for ref in ordered),
            "pairs": int(np.isfinite(a["logits"]).sum()),
            "expanded": int(np.isfinite(a["logits"][:, -1]).sum()),
            "routed": len(p["rows"]),
            "calls": len(p["tokens"]),
            "tokens": int(p["tokens"].sum()),
            "max_tokens": int(p["tokens"].max()),
            "missing_digits": int((~p["observed"]).sum()),
            "disagreements": int(
                (predictions["forward"][:, 0] != predictions["reverse"][:, 0]).sum()
            ),
            "methods": {
                k: {
                    **{t: float(v.mean()) for t, v in scores.items()},
                    "first_correct": int(scores["hit1"].sum()),
                }
                for k, scores in metrics.items()
            },
            "primary_minus_wide": compare(
                metrics["primary"]["ndcg10"], metrics["wide"]["ndcg10"], groups
            ),
            "trec_sha256": {
                k: hashlib.sha256(payload).hexdigest() for k, payload in encoded.items()
            },
        }
        if write:
            LABELS.write_bytes(raw)
            RUN.write_bytes(gzip.compress(encoded["primary"], mtime=0))
            RESULT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        else:
            check_report(report, json.loads(RESULT.read_text()))
            if gzip.decompress(RUN.read_bytes()) != encoded["primary"]:
                raise ValueError("Changed order")
        print(json.dumps({k: v for k, v in report.items() if k != "trec_sha256"}, indent=2))
        return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument(
        "--official", action="store_true", help="Verify all per-query metrics against pytrec_eval"
    )
    p.add_argument("--with-text", action="store_true")
    args = p.parse_args()
    evaluate(args.write, args.official, args.with_text)
