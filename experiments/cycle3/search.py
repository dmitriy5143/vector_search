"""Generate retrieval channels and cross-encoder logits, without reading relevance labels."""

import argparse
import json
import re
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.cycle2.transfer import infer as prev

HERE = Path(__file__).parent
CACHE = Path(".cache/cycle3")
CHANNELS = CACHE / "channels.npz"
CANDIDATES = HERE / "candidates.npz"


def articles(dids):
    corpus = {str(r["_id"]): r for r in map(json.loads, prev.source("corpus.jsonl"))}
    return [[corpus[k][key] for k in dids] for key in ("title", "text")]


def windows(body):
    sentences = re.split(r"(?<=[.!?])\s+(?=[А-ЯA-ZЁ0-9])", body.strip())
    return [" ".join(sentences[i : i + 2]) for i in range(0, len(sentences), 2)]


def retrieve():
    from src.experiment.encoder import Encoder
    from src.experiment.retrieval import BM25, top
    from src.experiment.rusbeir import trec_order

    from .lexical import score

    docs, dids, qs, qids = prev.texts()
    titles, bodies = articles(dids)
    order = trec_order(len(docs))
    enc = Encoder()
    q = enc.encode(qs, "query")
    v = enc.encode([docs[i] for i in order], "passage")
    print("Full texts", enc.device, flush=True)
    offsets, passages = [], []
    for title, body in zip(titles, bodies, strict=True):
        offsets.append(len(passages))
        passages.extend((title + " " + w).strip() for w in windows(body))
    sim = q @ enc.encode(passages, "passage", cache=False).T
    best = np.maximum.reduceat(sim, offsets, axis=1)
    ends = offsets[1:] + [len(passages)]
    pick = np.stack([sim[:, i:j].argmax(1) for i, j in zip(offsets, ends, strict=True)], axis=1)
    ranks = np.stack(
        [
            top(BM25(docs).score(qs), 100, order),
            order[top(q @ v.T, 100)],
            top(best, 100, order),
            top(score(titles, bodies, qs), 100, order),
        ]
    )
    with np.load(prev.STAGE) as s:
        for i, k in enumerate(("bm25", "e5")):
            np.testing.assert_array_equal(s[k], ranks[i, :, :10])
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        CHANNELS, ranks=ranks.astype(np.int16), pick=pick.astype(np.int16), dids=dids, qids=qids
    )
    print("Channels saved", ranks.shape, len(passages), flush=True)


def pool_ids(mix, ranks):
    rows = [list(dict.fromkeys([*row, *ranks[:, i, :15].ravel()])) for i, row in enumerate(mix)]
    ids = np.full((len(mix), max(map(len, rows))), -1, dtype=np.int16)
    for i, row in enumerate(rows):
        ids[i, : len(row)] = row
    return ids


def rerank():
    from src.experiment.cascade import score_pairs

    from .rank import initial

    docs, dids, qs, qids = prev.texts()
    with np.load(CHANNELS) as data, np.load(prev.STAGE) as s:
        for a in (s, data):
            np.testing.assert_array_equal(a["dids"], dids)
            np.testing.assert_array_equal(a["qids"], qids)
        ranks, pick = data["ranks"], data["pick"]
        ids = pool_ids(s["ids"], ranks)
        logits = np.full(ids.shape, np.nan, dtype=np.float32)
        logits[:, :50] = s["logits"]
    need = (ids >= 0) & np.isnan(logits)
    pairs = [(qs[i], docs[ids[i, j]]) for i, j in zip(*np.where(need), strict=True)]
    print("New pairs", len(pairs), flush=True)
    logits[need] = score_pairs(pairs)
    prefix = initial(ids, logits, ranks)[0][:, :16]
    snippets = np.take_along_axis(pick, prefix, 1)
    np.savez_compressed(
        CANDIDATES, ids=ids, logits=logits, ranks=ranks, snippets=snippets, dids=dids, qids=qids
    )
    print("Complete", ids.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("retrieve", "rerank"))
    start = perf_counter()
    {"retrieve": retrieve, "rerank": rerank}[parser.parse_args().step]()
    print("Time", round(perf_counter() - start, 2))
