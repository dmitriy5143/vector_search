"""RusBEIR SberQuad-retrieval, official validation split and single-positive nDCG.

The official qrels label one *ID*, even for identical copies of the gold text.
Preserve those IDs and break score ties as in trec_eval's comp_sim_docno.
"""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import requests

CACHE = Path(".cache/rusbeir")
N_DOCS = 17_474
QUERY_IDS = range(45_428, 50_464)
DATA = "kaengreg/sberquad-retrieval/resolve/16f9539da18c86f2a5f91e369c8ca6c2add2075f"
QRELS = "kaengreg/sberquad-retrieval-qrels/resolve/ceac8190a0bddd2aee07d44cc65a01223b558d72"
ASSETS = {
    "corpus.jsonl": (DATA, "d3b2a2a9d10767f850650d5a8cfa9f8e702e0c2dde3239b02860b3ee21a0675b"),
    "queries.jsonl": (DATA, "d2dd4ae52d995e1096f934c48431d3a505ce21eabbcbb379412348f52c6685b5"),
    "validation.tsv": (QRELS, "cfa3082aeb7f21df12f3ad42d81abbd12d4c4f643d7c1fdeed2296ac83fa9248"),
}


def download(cache=CACHE):
    """Fetch missing inputs and verify pinned hashes, including cache hits."""
    cache.mkdir(parents=True, exist_ok=True)
    for name, (repo, checksum) in ASSETS.items():
        path = cache / name
        tmp = None
        try:
            if not path.exists():
                url = f"https://huggingface.co/datasets/{repo}/{name}"
                with requests.get(url, stream=True, timeout=120) as response:
                    response.raise_for_status()
                    with NamedTemporaryFile(dir=cache, delete=False) as out:
                        tmp = Path(out.name)
                        for block in response.iter_content(2**20):
                            out.write(block)
            with (tmp or path).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != checksum:
                    raise ValueError(f"Checksum mismatch: {path}")
            if tmp:
                tmp.replace(path)
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)


def load(cache=CACHE):
    """Return texts by integer doc ID, questions and gold IDs in QUERY_IDS order."""
    download(cache)
    with (cache / "corpus.jsonl").open(encoding="utf-8") as f:
        corpus = {row["_id"]: row["text"] for row in map(json.loads, f)}
    with (cache / "queries.jsonl").open(encoding="utf-8") as f:
        queries = {row["_id"]: row["text"] for row in map(json.loads, f) if row["_id"] in QUERY_IDS}
    gold = {}
    with (cache / "validation.tsv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qid, docid = int(row["query-id"]), int(row["corpus-id"])
            if qid in gold or docid not in corpus or int(row["score"]) != 1:
                raise ValueError(f"Expected one positive per query: {row}")
            gold[qid] = docid
    if (
        set(corpus) != set(range(N_DOCS))
        or set(gold) != set(QUERY_IDS)
        or set(queries) != set(gold)
    ):
        raise ValueError("Unexpected corpus or validation IDs")
    return (
        [corpus[i] for i in range(N_DOCS)],
        [queries[i] for i in QUERY_IDS],
        [gold[i] for i in QUERY_IDS],
    )


def trec_order(n_docs=N_DOCS):
    """Secondary key order, e.g. '9' before '10'. Stable-sort by decreasing score next."""
    return np.array(sorted(range(n_docs), key=str, reverse=True), dtype=np.int64)


def ranks_from_top(top, gold):
    """Find one-based ranks of labelled IDs in a ranked matrix. Zero means absent."""
    top, gold = np.asarray(top), np.asarray(gold)
    if top.ndim != 2 or not top.shape[1] or gold.shape != (len(top),):
        raise ValueError("Expected top[n_queries, k] and gold[n_queries], k > 0")
    for ids in (top, gold):
        if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= N_DOCS):
            raise ValueError("Invalid document IDs")
    if np.any(np.diff(np.sort(top, axis=1), axis=1) == 0):
        raise ValueError("Duplicate document ID within ranking")
    hit = top == gold[:, None]
    return np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 0)


def ndcg10(ranks):
    """Mean nDCG@10 in [0, 1] for one binary relevant ID per query, IDCG = 1."""
    ranks = np.asarray(ranks)
    if ranks.ndim != 1 or not ranks.size or ranks.dtype.kind not in "iu" or np.any(ranks < 0):
        raise ValueError("Expected nonnegative integer ranks, zero for missing")
    hits = ranks[(ranks > 0) & (ranks <= 10)]
    return float((1 / np.log2(1.0 + hits)).sum() / len(ranks))


def audit(docs, gold):
    """Best possible score if identical copies always tie, given trec_eval ordering."""
    copies = defaultdict(list)
    for i in trec_order(len(docs)):
        copies[docs[i]].append(int(i))
    ranks = [copies[docs[i]].index(i) + 1 for i in gold]
    return {
        "documents": len(docs),
        "distinct_texts": len(copies),
        "queries": len(gold),
        "distinct_gold_texts": len({docs[i] for i in gold}),
        "copies_per_query": dict(Counter(len(copies[docs[i]]) for i in gold)),
        "ideal_text_ranks": dict(Counter(ranks)),
        "ideal_text_ndcg10": ndcg10(ranks),
    }


if __name__ == "__main__":
    documents, _, labels = load()
    print(json.dumps(audit(documents, labels), indent=2))
