"""Re-use frozen scores to isolate cost and effects of selective reranking."""

import json

import numpy as np
import torch

from src.reranker.linear import LinearReranker

from . import rusbeir
from .benchmark import Copies, write_report
from .cascade import GAP, apply
from .data import CACHE
from .encoder import Encoder
from .evaluate import OUT, write
from .metrics import paired, per_question
from .retrieval import BM25


def candidate_features(docs, queries, copies, ids):
    encoder = Encoder()
    docs_vec = encoder.encode(copies.docs, "passage")
    q_vec = encoder.encode(queries, "query")
    bm25 = BM25(docs)
    lex = []
    for start in range(0, len(queries), 128):
        scores = bm25.score(queries[start : start + 128])
        lex.append(np.take_along_axis(scores, copies.first[ids[start : start + 128]], axis=1))
    dense = np.einsum("nd,nkd->nk", q_vec, docs_vec[ids])
    return np.vstack(lex), dense


def analyze():
    docs, queries, gold = rusbeir.load()
    copies = Copies(docs)
    info = json.loads((OUT / "rusbeir.json").read_text())
    inputs = np.load(OUT / "cascade_inputs.npz")
    data = dict(np.load(CACHE / "benchmark.npz"))
    ids, score, rows, logits = (inputs[k] for k in ("ids", "scores", "rows", "logits"))
    np.testing.assert_array_equal(ids, data["blend"])
    np.testing.assert_array_equal(rows, np.flatnonzero(score[:, 0] - score[:, 1] < GAP))
    reranker = LinearReranker(copies.docs)
    data["linear"] = reranker.rank(queries, data["rrf"], data["lex_r"], data["sem_r"])
    data["cascade"] = apply(ids, score, rows, logits)
    data["bge_only"] = apply(ids, score, rows, logits, weight=0.0)
    # Compare learned and untrained fusion on the same initial pool.
    bm, dense = candidate_features(docs, queries, copies, ids)
    with torch.inference_mode():
        x = reranker.features(queries, ids, bm, dense)
        learned = torch.stack([model(x) for model in reranker.models]).mean(0).numpy()
    order = np.argsort(-learned, axis=1, kind="stable")
    data["blend_linear"] = np.take_along_axis(ids, order, axis=1)
    # Share the fixed top-six budget. Merge logits inside that set, leaving the tail intact.
    data["joint"] = data["blend_linear"].copy()
    data["joint"][rows] = apply(ids, learned, rows, logits, weight=1.0)[rows]
    np.save(OUT / "blend_linear_logits.npy", learned)
    write_report(docs, queries, gold, copies, data, {"cascade": info["cascade"]})
    arrays = np.load(OUT / "rusbeir_top10.npz")
    gold = np.array(gold)
    values = {
        k: per_question(arrays[k], gold)["ndcg10"]
        for k in ("stem", "blend", "linear", "cascade", "bge_only", "blend_linear", "joint")
    }
    report = {}
    for method, ref in [
        ("cascade", "stem"),
        ("cascade", "blend"),
        ("cascade", "bge_only"),
        ("joint", "blend_linear"),
        ("joint", "linear"),
        ("joint", "cascade"),
    ]:
        report[f"{method}_minus_{ref}"] = paired(values[method], values[ref], gold)
    report["gate"] = {}
    for key, select in (("routed", True), ("bypass", False)):
        mask = np.isin(np.arange(len(gold)), rows) == select
        report["gate"][key] = {
            "n": int(mask.sum()),
            **{k: float(v[mask].mean()) for k, v in values.items()},
        }
    write("rusbeir_analysis.json", report)


if __name__ == "__main__":
    analyze()
