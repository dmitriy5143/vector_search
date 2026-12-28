"""Reproducible, exhaustive retrieval on a frozen corpus. No vector DB required."""

import re
from functools import lru_cache, partial
from time import perf_counter

import numpy as np
import snowballstemmer
from sklearn.feature_extraction.text import CountVectorizer

from .data import CACHE, partition

_stemmer = snowballstemmer.stemmer("russian")


@lru_cache(maxsize=300_000)
def stem(word):
    return _stemmer.stemWord(word)


def tokens(text: str, stemming=True):
    words = re.findall(r"[^\W_]+", text.casefold().replace("ё", "е"))
    return [stem(w) for w in words] if stemming else words


class BM25:
    """Robertson TF saturation with positive IDF; no IDF on query side."""

    def __init__(self, docs, stemming=True, k1=1.2, b=0.75):
        self.cv = CountVectorizer(analyzer=partial(tokens, stemming=stemming), dtype=np.float32)
        mat = self.cv.fit_transform(docs).tocsr()
        df = np.bincount(mat.indices, minlength=mat.shape[1])
        idf = np.log1p((len(docs) - df + 0.5) / (df + 0.5))
        lengths = np.asarray(mat.sum(1)).ravel()
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        mat.data *= (k1 + 1) / (mat.data + np.repeat(norm, np.diff(mat.indptr)))
        mat.data *= idf[mat.indices]
        self.index = mat.T.tocsr()

    def score(self, queries):
        return (self.cv.transform(queries) @ self.index).toarray()


def top(scores, k, order=None):
    if order is None:
        return np.argsort(-scores, axis=1, kind="stable")[:, :k].copy()
    return order[np.argsort(-scores[:, order], axis=1, kind="stable")[:, :k]]


def rrf(shape, *rankings, c=10):
    result = np.zeros(shape, np.float32)
    for ids in rankings:
        result[np.arange(len(ids))[:, None], ids] += 1 / (c + np.arange(1, ids.shape[1] + 1))
    return result


def scale(scores, ranking):
    # Clip below the 100th result. Missing signal contributes zero, including all-OOV.
    ceiling = np.take_along_axis(scores, ranking[:, :1], 1)
    floor = np.take_along_axis(scores, ranking[:, -1:], 1)
    return np.maximum(scores - floor, 0) / np.maximum(ceiling - floor, 1e-7)


class HybridIndex:
    def __init__(self, docs, encoder, raw=False):
        self.docs = docs
        self.encoder = encoder
        self.bm25 = BM25(docs)
        self.raw = BM25(docs, stemming=False) if raw else None
        unique, inverse = np.unique(docs, return_inverse=True)
        self.unique = encoder.encode(unique.tolist(), "passage")
        self.inverse = inverse.ravel()
        self.vectors = self.unique[self.inverse]

    def batches(self, queries, order=None, batch=128, cache=True):
        """One score per distinct text in E5, even if the collection repeats IDs."""
        vecs = self.encoder.encode(queries, "query", cache=cache)
        for start in range(0, len(queries), batch):
            part = queries[start : start + batch]
            bm = self.bm25.score(part)
            de = (vecs[start : start + batch] @ self.unique.T)[:, self.inverse]
            lex, sem = top(bm, 100, order), top(de, 100, order)
            blend = 0.6 * scale(bm, lex) + 0.4 * scale(de, sem)
            ranks = {
                "stem": lex[:, :10],
                "e5": sem[:, :10],
                "rrf": top(rrf(bm.shape, lex, sem), 10, order),
                "blend": top(blend, 10, order),
            }
            if self.raw:
                ranks["raw"] = top(self.raw.score(part), 10, order)
            ids = ranks["rrf"]
            yield ranks, np.take_along_axis(bm, ids, 1), np.take_along_axis(de, ids, 1)


def prepare(split, encoder):
    start = perf_counter()
    docs, examples, gold = partition(split)
    print(split, len(docs), len(examples), flush=True)
    questions = [x["question"] for x in examples]
    index = HybridIndex(docs, encoder, raw=split == "validation")
    batches = list(index.batches(questions))
    methods = {name: np.vstack([r[name] for r, _, _ in batches]) for name in batches[0][0]}
    np.savez(
        CACHE / f"{split}.npz",
        docs=docs,
        questions=questions,
        gold=gold,
        ids=methods["rrf"],
        qids=[x["id"] for x in examples],
        bm25=np.vstack([b for _, b, _ in batches]),
        dense=np.vstack([d for _, _, d in batches]),
    )
    for name, ids in methods.items():
        if split == "validation":
            np.save(CACHE / f"{name}.npy", ids)
        print(name, np.mean(ids[:, 0] == gold), flush=True)
    print("seconds", perf_counter() - start, flush=True)


if __name__ == "__main__":
    from .data import download
    from .encoder import Encoder

    download()
    encoder = Encoder()
    for name in ["validation", "train"]:
        prepare(name, encoder)
