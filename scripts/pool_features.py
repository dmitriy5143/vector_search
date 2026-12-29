"""Rebuild SberQuAD 50-document pools and query-masked TF-IDF graphs without training."""

import argparse
import hashlib
import sqlite3
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import TfidfTransformer

from src.experiment.benchmark import Copies
from src.experiment.data import CACHE, partition
from src.experiment.retrieval import BM25, scale, tokens, top

NAMES = (
    "blend",
    "bm25_norm",
    "e5_norm",
    "log_bm25",
    "e5_cos",
    "coverage",
    "idf_coverage",
    "number_coverage",
    "log_doc_words",
    "log_query_words",
    "query_tfidf",
    "matching_density",
)


def embeddings(texts, role, device):
    """Reuse Encoder's exact cache keys, without loading model weights."""
    path = CACHE / "e5-614241f-v1.db"
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        vectors = np.empty((len(texts), 384), dtype=np.float32)
        for i, text in enumerate(texts):
            key = hashlib.sha256(f"{device}{role}: {text}".encode()).digest()
            row = db.execute("SELECT vec FROM embeddings WHERE key=?", (key,)).fetchone()
            if row is None:
                raise ValueError(
                    f"Missing E5 {device} cache for {role} {i}. Run src.experiment.encoder first."
                )
            vectors[i] = np.frombuffer(row[0], dtype=np.float32)
        return vectors
    finally:
        db.close()


def masked_cosine(gram, removed):
    """Remove shared query coordinates, then renormalize every residual document."""
    result = gram - removed @ removed.transpose(0, 2, 1)
    norm2 = np.diagonal(result, axis1=1, axis2=2).copy()
    norm = np.sqrt(np.where(norm2 > 1e-12, norm2, 0))
    denom = norm[:, :, None] * norm[:, None, :]
    np.divide(result, denom, out=result, where=denom > 0)
    result[denom == 0] = 0
    pos = np.arange(result.shape[-1])
    result[:, pos, pos] = 0
    return np.clip(result, 0, 1).astype(np.float16)


def query_features(q, ids, cv, tf, idf, lengths, gram):
    """Compute intersections on query terms only, retaining OOVs in coverage denominators."""
    words = [tokens(text) for text in q]
    unique = [dict.fromkeys(seq) for seq in words]
    width = max(1, max(map(len, unique)))
    columns = np.zeros((len(q), width), dtype=np.int32)
    known = np.zeros_like(columns, dtype=bool)
    numbers = np.zeros_like(known)
    for i, seq in enumerate(unique):
        for j, term in enumerate(seq):
            numbers[i, j] = term.isdecimal()
            if term in cv.vocabulary_:
                known[i, j] = True
                columns[i, j] = cv.vocabulary_[term]
    # Sparse gather only the dimensions removed from each candidate graph.
    values = (
        tf[ids.reshape(-1, 1), columns.repeat(ids.shape[1], axis=0)]
        .toarray()
        .reshape(*ids.shape, width)
    )
    values *= known[:, None, :]
    weights = idf[columns] * known
    matches = values > 0
    count = matches.sum(-1)
    density = count / np.maximum(lengths[ids], 1)
    coverage = count / np.maximum(np.array(list(map(len, unique)))[:, None], 1)
    idf_coverage = (matches * weights[:, None, :]).sum(-1) / np.maximum(
        weights.sum(-1, keepdims=True), 1
    )
    numeric = (matches & numbers[:, None, :]).sum(-1) / np.maximum(
        numbers.sum(-1, keepdims=True), 1
    )
    query_length = np.broadcast_to(np.log1p(list(map(len, words)))[:, None], ids.shape)
    cosine = (values * weights[:, None, :]).sum(-1) / np.maximum(
        np.linalg.norm(weights, axis=-1, keepdims=True), 1
    )
    edges = masked_cosine(gram[ids[:, :, None], ids[:, None, :]], values)
    return [
        coverage,
        idf_coverage,
        numeric,
        np.log1p(lengths[ids]),
        query_length,
        cosine,
        density,
    ], edges


def prepare(split, device="mps"):
    start = perf_counter()
    docs, examples, gold = partition(split)
    questions = [e["question"] for e in examples]
    qid = np.array([e["id"] for e in examples])
    groups = Copies(docs)
    vectors = embeddings(groups.docs, "passage", device)
    queries = embeddings(questions, "query", device)
    bm25 = BM25(docs)
    counts = bm25.cv.transform(docs).astype(np.float64)
    lengths = np.asarray(counts.sum(1)).ravel()
    transformer = TfidfTransformer()
    tf = transformer.fit_transform(counts).tocsr()
    tf.sort_indices()
    gram = (tf @ tf.T).toarray()
    print(split, "index seconds", round(perf_counter() - start, 1), flush=True)
    n = len(questions)
    x = np.empty((n, 50, len(NAMES)), dtype=np.float32)
    graph = np.empty((n, 50, 50), dtype=np.float16)
    ids = np.empty((n, 50), dtype=np.int32)
    if split == "validation":
        with np.load("results/local_cascade.npz") as archive:
            saved_ids, saved_mix = archive["ids"], archive["blend"]
        with np.load("results/retrieval_top10.npz") as ref:
            np.testing.assert_array_equal(qid, ref["qid"])
            np.testing.assert_array_equal(gold, ref["gold"])
    for start_idx in range(0, n, 96):
        s = slice(start_idx, start_idx + 96)
        batch = questions[s]
        bm = bm25.score(batch)[:, groups.first]
        de = queries[s] @ vectors.T
        lex = scale(bm, top(bm, 100))
        sem = scale(de, top(de, 100))
        mix = 0.6 * lex + 0.4 * sem
        if split == "validation":
            pool = groups.inverse[saved_ids[s]]
            blend = saved_mix[s]
            np.testing.assert_allclose(np.take_along_axis(mix, pool, 1), blend, atol=2e-5)
        else:
            pool = top(mix, 50)
            blend = np.take_along_axis(mix, pool, 1)
        ids[s] = groups.first[pool]
        numeric = [np.take_along_axis(a, pool, 1) for a in (lex, sem, bm, de)]
        numeric[2] = np.log1p(numeric[2])
        extra, graph[s] = query_features(
            batch, ids[s], bm25.cv, tf, transformer.idf_, lengths, gram
        )
        x[s] = np.stack([blend, *numeric, *extra], axis=-1)
    if not np.isfinite(x).all() or not np.isfinite(graph).all():
        raise ValueError("Non-finite graph features")
    path = CACHE / f"pool_{split}.npz"
    np.savez(path, x=x, graph=graph, gold=gold, ids=ids, qid=qid, names=NAMES)
    print(path, x.shape, graph.shape, "seconds", round(perf_counter() - start, 1), flush=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    args = parser.parse_args()
    for split in ("validation", "train"):
        prepare(split, args.device)
