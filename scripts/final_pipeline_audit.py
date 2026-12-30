"""Audit warm end-to-end runs. QA references are resolved only after inference."""

import argparse
import hashlib
import itertools
import json

import numpy as np

from scripts import final_pipeline as benchmark
from scripts.pipeline_audit import qa_scores, verify_stages
from src.experiment.metrics import paired
from src.experiment.reader import extract_span

OUT = benchmark.OUT
SPLIT = ("blend", "bge", "gdn_stage", "qwen_rank", "qwen_answer")


def ratio(a, b):
    """Time ratio of sums, paired block bootstrap integrating all 4^4 draws."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if (
        a.shape != (benchmark.BLOCKS,)
        or a.shape != b.shape
        or not np.isfinite([a, b]).all()
        or np.minimum(a, b).min() <= 0
    ):
        raise ValueError("Invalid run durations")
    idx = np.array(list(itertools.product(range(len(a)), repeat=len(a))))
    draws = a[idx].sum(1) / b[idx].sum(1)
    return {
        "ratio": float(a.sum() / b.sum()),
        "reduction": float(1 - b.sum() / a.sum()),
        "block_ratios": (a / b).tolist(),
        "paired_bootstrap95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "faster_blocks": int((a > b).sum()),
    }


def check_rerank(d, active):
    """Check all per-call records, including the independent equal-budget control."""
    if any(d[k].shape != (len(active),) for k in ("elapsed", "tokens", "cached")):
        raise ValueError("Incomplete reranking records")
    if d["cached"].any():
        raise ValueError("Prompt cache active or unreported")
    if (
        np.ndim(d["rerank"]) != 0
        or not np.isfinite(d["rerank"])
        or d["rerank"] < 0
        or not np.isfinite(d["elapsed"]).all()
        or (d["elapsed"] <= 0).any()
        or (d["elapsed"] > d["rerank"]).any()
        or not np.isfinite(d["tokens"]).all()
        or (d["tokens"] <= 0).any()
    ):
        raise ValueError("Invalid reranking timers or token counts")


def check_run(mode, d, idx, qids):
    prefix = {k.removeprefix("start_"): v for k, v in d.items() if k.startswith("start_")}
    np.testing.assert_array_equal(prefix["idx"], idx)
    np.testing.assert_array_equal(prefix["qids"], qids[idx])
    if len(idx) != benchmark.SIZE or (mode == "compressed" and len(prefix["rows"]) > 0) != (
        "gdn" in d
    ):
        raise ValueError("Unexpected branch")
    top, scores = prefix["top"], prefix["scores"]
    if (
        top.shape != (len(idx), 10)
        or top.dtype.kind not in "iu"
        or (top < 0).any()
        or (top >= 240).any()
        or (np.diff(np.sort(top, axis=1), axis=1) == 0).any()
        or scores.shape != top.shape
        or not np.isfinite(scores).all()
        or (np.diff(scores, axis=1) > 0).any()
        or prefix["counts"].shape != (len(idx),)
        or not np.isin(prefix["counts"], (20, 50)).all()
        or not 0 <= d["long_pairs"] <= prefix["counts"].sum()
    ):
        raise ValueError("Invalid BGE rankings, scores or candidate counts")
    if "gdn" in d:
        pivots = d["pivots"]
        if (
            pivots.shape != (len(prefix["rows"]), 5)
            or pivots.dtype.kind not in "iu"
            or (pivots < 0).any()
            or (pivots >= 128).any()
        ):
            raise ValueError("Invalid GDN pivots")
    if (
        not np.isfinite([d["features"], d["selector"], d["qa_reading"]]).all()
        or min(d["features"], d["selector"]) < 0
    ):
        raise ValueError("Invalid inner timers")
    if "gdn" not in d and (d["features"] != 0 or d["selector"] != 0):
        raise ValueError("Unexpected selector work")
    check_rerank(d, d["active"])
    verify_stages(d, prefix)
    for k in ("qa_prompt", "qa_completion", "qa_seconds", "qa_answer", "qa_free", "qa_cached"):
        if d[k].shape != (len(idx),):
            raise ValueError(f"{k} missing values")
    for k in ("qa_prompt", "qa_completion", "qa_seconds"):
        if not (np.isfinite(d[k]) & (d[k] > 0)).all():
            raise ValueError(f"Invalid {k}")
    if d["qa_cached"].any():
        raise ValueError("Prompt cache active or unreported")
    np.testing.assert_allclose(sum(d[k] for k in SPLIT), d["wall"], rtol=0, atol=1e-8)
    if not np.isfinite([d[k] for k in SPLIT]).all() or any(d[k] < 0 for k in SPLIT):
        raise ValueError("Missing or negative times")
    if (
        d["features"] + d["selector"] > d["gdn_stage"] + 1e-8
        or d["qa_reading"] > d["qwen_answer"]
        or d["rerank"] > d["qwen_rank"]
        or d["qa_seconds"].max() > d["qa_reading"]
    ):
        raise ValueError("Inconsistent inner timers")
    return prefix


def join(batch, key):
    return np.concatenate([r[key] for r in batch])


def qa(batch, docs, by_id):
    refs = []
    for qid, doc, answer, free in zip(
        join(batch, "start_qids"),
        join(batch, "top")[:, 0],
        join(batch, "qa_answer"),
        join(batch, "qa_free"),
        strict=True,
    ):
        if extract_span(free, docs[doc]) != answer:
            raise ValueError("Answer not traceable to a verbatim span")
        refs.append(by_id[qid]["answers"]["text"])
    return qa_scores(join(batch, "qa_answer"), refs)


def describe(batch, scores, gold):
    times = {k: float(sum(r[k] for r in batch)) for k in (*SPLIT, "features", "selector", "wall")}
    times["search"] = sum(times[k] for k in SPLIT[:-1])
    top = join(batch, "top")[:, 0]
    return {
        "time_s": times,
        "questions_per_s": len(top) / times["wall"],
        "wall_blocks_s": [float(r["wall"]) for r in batch],
        "bge_pairs": int(join(batch, "start_counts").sum()),
        "long_rescores": int(sum(r["long_pairs"] for r in batch)),
        "uncertain": len(join(batch, "start_rows")),
        "rank_calls": len(join(batch, "active")),
        "answer_calls": len(top),
        "rank_tokens_in": int(join(batch, "tokens").sum()),
        "answer_tokens_in": int(join(batch, "qa_prompt").sum()),
        "answer_tokens_out": int(join(batch, "qa_completion").sum()),
        "cached": int(join(batch, "qa_cached").sum() + join(batch, "cached").sum()),
        "hit1": int((top == gold).sum()),
        "em": float(scores[:, 0].mean()),
        "f1": float(scores[:, 1].mean()),
        "abstained": int(np.count_nonzero(join(batch, "qa_answer") == "")),
    }


def audit(verify, with_text):
    raw = {m: [] for m in benchmark.MODES}
    order = []
    digests = {}
    with np.load("results/xquad.npz") as x:
        qids, labels = x["qid"], x["gold"]
    for block, mode, idx in benchmark.schedule():
        path = OUT / f"{block}_{mode}.npz"
        digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        order.append(path.stem)
        with np.load(path) as a:
            d = dict(a)
        check_run(mode, d, idx, qids)
        raw[mode].append(d)
    a, b = (raw[k] for k in benchmark.MODES)
    for left, right in zip(a, b, strict=True):
        for k in (
            "start_idx",
            "start_qids",
            "start_top",
            "start_scores",
            "start_rows",
            "start_counts",
            "long_pairs",
        ):
            np.testing.assert_array_equal(left[k], right[k])
        same = left["top"][:, 0] == right["top"][:, 0]
        np.testing.assert_array_equal(left["qa_prompt"][same], right["qa_prompt"][same])
    idx = join(a, "start_idx")
    gold = labels[idx]
    qa_file = OUT / "metrics.npz"
    if with_text or not verify:
        from src.experiment.xquad import corpus

        docs, examples, _ = corpus()
        by_id = {x["id"]: x for x in examples}
        np.testing.assert_array_equal(
            [docs[i] for i in gold], [by_id[i]["context"] for i in qids[idx]]
        )
        metrics = {k: qa(batch, docs, by_id) for k, batch in raw.items()}
        if verify:
            with np.load(qa_file) as saved:
                np.testing.assert_equal(metrics, dict(saved))
        else:
            np.savez_compressed(qa_file, **metrics)
    else:
        with np.load(qa_file) as saved:
            metrics = dict(saved)
    digests[qa_file.name] = hashlib.sha256(qa_file.read_bytes()).hexdigest()
    for scores in metrics.values():
        if scores.shape != (len(idx), 2) or not np.all((scores >= 0) & (scores <= 1)):
            raise ValueError("Incomplete QA metrics")
    variants = {k: describe(batch, metrics[k], gold) for k, batch in raw.items()}
    stages = {
        "full": lambda x: x["wall"],
        "search": lambda x: x["wall"] - x["qwen_answer"],
        "reranking": lambda x: x["qwen_rank"],
        "reading": lambda x: x["qwen_answer"],
    }
    compressed = variants["compressed"]["time_s"]
    fraction = compressed["selector"] / compressed["wall"]
    payload = {
        "n": len(idx),
        "groups": len(np.unique(gold)),
        "model": benchmark.lw.MODEL,
        "parallel": 3,
        "batch": benchmark.SIZE,
        "seed": benchmark.live.SEED,
        "order": order,
        "variants": variants,
        "speedups": {k: ratio([f(x) for x in a], [f(x) for x in b]) for k, f in stages.items()},
        "selector_fraction": fraction,
        "infinite_selector_speedup_bound": 1 / (1 - fraction),
        "change": {
            k: paired(metrics["compressed"][:, i], metrics["standard"][:, i], gold)
            for i, k in enumerate(("em", "f1"))
        },
        "changed_top1": int((join(a, "top")[:, 0] != join(b, "top")[:, 0]).sum()),
        "changed_answers": int((join(a, "qa_answer") != join(b, "qa_answer")).sum()),
        "sha256": digests,
    }
    path = OUT / "summary.json"
    if verify:
        np.testing.assert_equal(payload, json.loads(path.read_text()))
    else:
        path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--with-text", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args.verify, args.with_text), indent=2))
