"""RusBEIR validation with exact ID scoring plus a separate text equivalence audit."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import rusbeir
from .data import CACHE
from .retrieval import HybridIndex, rrf, scale, top


class Copies:
    """Aggregate only *after* full-corpus IDF. Never choose by positive ID."""

    def __init__(self, docs):
        groups = {}
        for i in rusbeir.trec_order(len(docs)):
            groups.setdefault(docs[i], []).append(int(i))
        self.docs = list(groups)
        self.groups = list(groups.values())
        self.first = np.array([group[0] for group in self.groups])
        self.inverse = np.empty(len(docs), dtype=int)
        for j, group in enumerate(self.groups):
            self.inverse[group] = j

    def expand(self, ids, k=10):
        return np.array([[x for j in row for x in self.groups[j]][:k] for row in ids])


def run_index(docs, queries, copies):
    from .encoder import Encoder

    index = HybridIndex(docs, Encoder(), raw=True)
    vectors = index.encoder.encode(queries, "query")
    # Keep one representative for each identical text in the fusion and reranking stages.
    unique = index.vectors[copies.first]
    batches = []
    for start in range(0, len(queries), 96):
        q = queries[start : start + 96]
        bm = index.bm25.score(q)[:, copies.first]
        de = vectors[start : start + 96] @ unique.T
        lex, sem = top(bm, 100), top(de, 100)
        blend = 0.6 * scale(bm, lex) + 0.4 * scale(de, sem)
        ids = top(blend, 10)
        fusion = top(rrf(bm.shape, lex, sem), 10)
        batches.append(
            {
                "raw": top(index.raw.score(q)[:, copies.first], 10),
                "stem": lex[:, :10],
                "e5": sem[:, :10],
                "rrf": fusion,
                "blend": ids,
                "score": np.take_along_axis(blend, ids, 1),
                "lex_r": np.take_along_axis(bm, fusion, 1),
                "sem_r": np.take_along_axis(de, fusion, 1),
            }
        )
    data = {k: np.vstack([b[k] for b in batches]) for k in batches[0]}
    np.savez(CACHE / "benchmark.npz", **data)
    return data


def write_report(docs, queries, gold, copies, data, extra):
    methods = {
        k: data[k]
        for k in (
            "raw",
            "stem",
            "e5",
            "rrf",
            "blend",
            "linear",
            "cascade",
            "bge_only",
            "blend_linear",
            "joint",
        )
        if k in data
    }
    output = {"corpus": rusbeir.audit(docs, gold), "methods": {}, **extra}
    artifact = {"qid": np.array(rusbeir.QUERY_IDS), "gold": np.array(gold)}
    for name, ids in methods.items():
        expanded = copies.expand(ids)
        ranks = rusbeir.ranks_from_top(expanded, gold)
        text = rusbeir.ranks_from_top(ids, copies.inverse[gold])
        output["methods"][name] = {
            "ndcg10": rusbeir.ndcg10(ranks),
            "hit10": float((ranks > 0).mean()),
            "text_hit1": float((text == 1).mean()),
            "text_ndcg10": rusbeir.ndcg10(text),
        }
        artifact[name] = expanded.astype(np.int32)
        artifact[name + "_text"] = copies.first[ids].astype(np.int32)
        print(name, output["methods"][name], flush=True)
    folder = Path("results")
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / "rusbeir_top10.npz", **artifact)
    (folder / "rusbeir.json").write_text(json.dumps(output, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reuse", action="store_true", help="reuse exact cached first-stage results"
    )
    parser.add_argument("--linear", action="store_true")
    parser.add_argument("--cascade", action="store_true")
    args = parser.parse_args()
    docs, queries, gold = rusbeir.load()
    copies = Copies(docs)
    data = (
        dict(np.load(CACHE / "benchmark.npz")) if args.reuse else run_index(docs, queries, copies)
    )
    extra = {}
    if args.linear:
        from src.reranker.linear import LinearReranker

        reranker = LinearReranker(copies.docs)
        data["linear"] = reranker.rank(queries, data["rrf"], data["lex_r"], data["sem_r"])
    if args.cascade:
        from .cascade import rerank

        start = perf_counter()
        data["cascade"], config = rerank(queries, copies.docs, data["blend"], data["score"])
        extra["cascade"] = dict(**config, seconds=perf_counter() - start)
    write_report(docs, queries, gold, copies, data, extra)


if __name__ == "__main__":
    main()
