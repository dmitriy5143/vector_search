"""Generate rus-XQuAD top ten from queries and passages only, without qrels.

Live mode starts with the official unlabelled files. Replay mode recomputes
retrieval, routing, prompts and ranks using the saved cross-encoder and LLM
scores. Neither mode looks at training data or relevance labels.
"""

import argparse
import gzip
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts.xquad_blind import DIRECTORY, build
from src.experiment import xquad_listwise as lw
from src.experiment.cascade import GAP, score_pairs
from src.experiment.evaluate import OUT

STAGE = OUT / "xquad_stage.npz"


def expansion(scores, first):
    """Expand to 50 when the old router would have done so."""
    return (scores[:, 0] - scores[:, 1] < GAP) & (first[:, :6].max(1) < 0)


def validate_stage(scores, logits):
    if (
        scores.ndim != 2
        or logits.shape != scores.shape
        or scores.shape[1] != 50
        or not np.isfinite(scores).all()
        or np.isinf(logits).any()
    ):
        raise ValueError("Invalid BGE matrix")
    lengths = np.where(expansion(scores, logits), 50, 20)
    np.testing.assert_array_equal(np.isfinite(logits), np.arange(50)[None, :] < lengths[:, None])


def compute(b):
    def pairs(i, j):
        return [(b.questions[row], b.docs[b.ids[row, pos]]) for row, pos in zip(i, j, strict=True)]

    logits = np.full(b.ids.shape, np.nan, dtype=np.float32)
    i, j = np.where(np.broadcast_to(np.arange(50) < 20, b.ids.shape))
    logits[i, j] = score_pairs(pairs(i, j))
    i, j = np.where(expansion(b.scores, logits)[:, None] & (np.arange(50) >= 20))
    if len(i):
        logits[i, j] = score_pairs(pairs(i, j))
    validate_stage(b.scores, logits)
    return logits


def pack_stage():
    """Export only retrieval scores and identifiers from the original experiment."""
    with np.load(OUT / "xquad.npz") as x:
        logits = x["logits"].copy()
        logits[:, :20] = np.load(OUT / "xquad_budget.npy")
        validate_stage(x["scores"], logits)
        np.savez_compressed(STAGE, ids=x["ids"], scores=x["scores"], qids=x["qid"], logits=logits)


def replay_stage(b):
    with np.load(STAGE) as stage:
        np.testing.assert_array_equal(stage["qids"], b.qids)
        np.testing.assert_array_equal(stage["ids"], b.ids)
        np.testing.assert_allclose(stage["scores"], b.scores, rtol=0, atol=1e-6)
        scores = stage["logits"]
    validate_stage(b.scores, scores)
    return scores


def rescore_long(b, logits):
    """Preserve routing at 512, then rescore only the candidates that were truncated."""
    from src.experiment.xquad_length import lengths, select

    limit = lengths(b.docs, b.questions)
    if limit.max() > 1024:
        raise ValueError("Unexpected document length")
    i, j = select(limit, {"wide": (b.ids, logits)})
    pairs = [(b.questions[q], b.docs[d]) for q, d in zip(i, j, strict=True)]
    long = logits.copy()
    if pairs:
        pos = (b.ids[i] == j[:, None]).argmax(1)
        long[i, pos] = score_pairs(pairs, batch=12, max_length=1024)
    return long


def full_forward(b, replay=False, workers=3):
    """Additional single-prompt, full-context control. No mini-FRIDA in live mode."""
    from src.experiment import xquad_length as full

    if replay:
        replay_stage(b)
        data, _ = full.extended_pools()
        logits = data["wide"][1]
    else:
        logits = rescore_long(b, compute(b))
    ranking, _, rows = lw.prepare(b.ids, logits[:, :20], logits)
    jobs = [lw.body(b.questions[i], [b.docs[j] for j in ranking[i, : lw.K]]) for i in rows]
    if replay:
        with np.load(full.CALLS) as c:
            np.testing.assert_array_equal(rows, c["rows"])
            np.testing.assert_array_equal([lw.cache_key(p) for p in jobs], c["keys"][::2])
            raw = c["raw"][:, 0]
    else:
        from src.experiment.select_reader import check_model

        server = lw.QwenReader()
        if server.model != lw.MODEL:
            raise ValueError("Use the configured Qwen3.6 alias")
        check_model(server)
        with ThreadPoolExecutor(workers) as executor:
            records = list(executor.map(lambda p: lw.request(p, server.base), jobs))
        raw = np.array([r["scores"] for r in records]).reshape(-1, lw.K)
    if not np.isfinite(raw).all():
        raise ValueError("Invalid Qwen scores")
    idx = np.argsort(-np.maximum(raw - raw.max(1, keepdims=True), -lw.CLIP), axis=1, kind="stable")
    ranking[rows, : lw.K] = np.take_along_axis(ranking[rows, : lw.K], idx, axis=1)
    print("BGE candidates", int(np.isfinite(logits).sum()), "direct Qwen prompts", len(rows))
    return ranking


def infer(b, replay=False, workers=3, trace=None):
    if replay and trace is not None:
        raise ValueError("A fresh trace cannot use replay scores")
    logits = replay_stage(b) if replay else compute(b)
    ranking, scores, rows = lw.prepare(b.ids, logits[:, :20], logits)
    jobs = list(lw.prompts(b.docs, b.questions, ranking, rows))
    if replay:
        with np.load(lw.TARGET) as data:
            np.testing.assert_array_equal(rows, data["rows"])
            np.testing.assert_array_equal([lw.cache_key(job) for job in jobs], data["keys"])
            raw = data["raw"]
    else:
        from src.experiment.select_reader import check_model

        server = lw.QwenReader()
        if server.model != lw.MODEL:
            raise ValueError("Use the configured Qwen3.6 alias")
        check_model(server)
        with ThreadPoolExecutor(workers) as executor:
            records = list(executor.map(lambda p: lw.request(p, server.base), jobs))
        raw = np.array([r["scores"] for r in records]).reshape(-1, 2, lw.K)
    result = lw.rerank(ranking, scores, rows, raw)
    if replay:
        with np.load(lw.TARGET) as data:
            for k, top in result.items():
                np.testing.assert_array_equal(top, data[k])
    if trace is not None:
        trace.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            trace,
            ids=b.ids,
            qids=b.qids,
            scores=b.scores,
            logits=logits,
            rows=rows,
            raw=raw,
            keys=np.array([lw.cache_key(p) for p in jobs]),
            observed=np.array([r["observed"] for r in records]).reshape(-1, 2, lw.K),
            tokens=np.array([r["tokens"] for r in records]),
            **result,
        )
    print("BGE pairs", int(np.isfinite(logits).sum()), "Qwen prompts", len(jobs))
    return result["primary"]


def trec(qids, doc_ids, order, name):
    if len(set(qids)) != len(qids) or len(set(doc_ids)) != len(doc_ids):
        raise ValueError("Duplicated external ID")
    if order.shape != (len(qids), 10) or (order < 0).any() or (order >= len(doc_ids)).any():
        raise ValueError("Invalid top ten")
    if (np.diff(np.sort(order, axis=1), axis=1) == 0).any():
        raise ValueError("Repeated document within a ranking")
    return "".join(
        f"{q} Q0 {doc_ids[j]} {r} {11 - r} {name}\n"
        for q, items in zip(qids, order, strict=True)
        for r, j in enumerate(items, 1)
    ).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--prepare-replay",
        action="store_true",
        help="pack first stage after recomputing the original BGE controls",
    )
    modes.add_argument(
        "--replay", action="store_true", help="verify saved score inputs and regenerate TREC"
    )
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    parser.add_argument("--output", type=Path, default=Path(".cache/rus-xquad/predicted.trec.gz"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--trace", type=Path, help="Also save a label-free archive of fresh scores")
    parser.add_argument(
        "--full-forward",
        action="store_true",
        help="Run the exploratory single-order variant at BGE length 1024",
    )
    args = parser.parse_args()
    if args.full_forward and args.prepare_replay:
        parser.error("--prepare-replay is a separate step")
    if args.trace and (args.replay or args.prepare_replay or args.full_forward):
        parser.error("--trace requires live inference")
    if args.prepare_replay:
        pack_stage()
        print("Wrote", STAGE)
        return
    b = build(args.directory)
    if args.full_forward:
        hits = full_forward(b, args.replay, args.workers)
    else:
        hits = infer(b, args.replay, args.workers, args.trace)
    payload = trec(b.qids, b.doc_ids, hits, "forward_full" if args.full_forward else "primary")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_bytes(gzip.compress(payload, mtime=0))
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
