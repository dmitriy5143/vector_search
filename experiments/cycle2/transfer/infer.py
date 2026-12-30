"""Frozen XQuAD cascade on all 300 test queries from rus-SciFact."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import requests

from src.experiment import xquad_listwise as lw

HERE = Path(__file__).parent
CACHE = Path(".cache/cycle2/scifact")
FILES = {
    "corpus.jsonl": "3f8e4a7bd5196ce0d067e109378786fd5c56f16ddba0c2d242c72885c989b473",
    "queries.jsonl": "f3e2f55f638c393e8f44ddf38e1e697e5273c3dea1c048a3b3a067ab4180c462",
    "test.tsv": "0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c",
}
DATA = "rus-scifact/resolve/75b33d32f2f13f058d0598d6d78f0c3d3afc03d9/"
REL = "rus-scifact-qrels/resolve/5e0c312c9fb7304a2dc91ec7fd648b3ace5c329f/"
STAGE = HERE / "shortlist.npz"
PRED = HERE / "predictions.npz"


def source(name):
    target = CACHE / name
    if not target.is_file():
        CACHE.mkdir(parents=True, exist_ok=True)
        data = requests.get(
            "https://huggingface.co/datasets/kaengreg/"
            + (REL if name == "test.tsv" else DATA)
            + name,
            timeout=120,
        )
        data.raise_for_status()
        raw = data.content
    else:
        raw = target.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FILES[name]:
        raise ValueError(f"Bad checksum for {name}")
    if not target.is_file():
        target.write_bytes(raw)
    return raw.decode("utf8").splitlines()


def texts():
    # Only the query IDs define the test subset. No document judgments pass this boundary.
    selected = {row.split("\t", 1)[0] for row in source("test.tsv")[1:]}
    queries = [
        (str(r["_id"]), r["text"])
        for r in map(json.loads, source("queries.jsonl"))
        if str(r["_id"]) in selected
    ]
    docs = sorted(
        ((r["title"] + " " + r["text"]).strip(), str(r["_id"]))
        for r in map(json.loads, source("corpus.jsonl"))
    )
    qids, q = zip(*queries, strict=True)
    corpus, dids = zip(*docs, strict=True)
    if (
        len(set(dids)) != len(docs)
        or len(docs) != 5183
        or len(q) != 300
        or set(qids) != selected
        or len(selected) != 300
    ):
        raise ValueError("Unexpected split")
    return list(corpus), list(dids), list(q), list(qids)


def stage():
    from scripts.xquad_blind import Candidates
    from scripts.xquad_infer import compute
    from src.experiment.data import download
    from src.experiment.encoder import Encoder
    from src.experiment.retrieval import BM25, scale, top
    from src.experiment.rusbeir import trec_order

    download(("e5",))
    docs, dids, qs, qids = texts()
    print(len(docs), len(qids), flush=True)
    order = trec_order(len(docs))
    enc = Encoder()
    vectors = enc.encode([docs[i] for i in order], "passage")
    qvecs = enc.encode(qs, "query")
    print("embed", enc.device, flush=True)
    del enc
    bm = BM25(docs).score(qs)[:, order]
    dense = qvecs @ vectors.T
    lex, sem = top(bm, 100), top(dense, 100)
    mix = 0.6 * scale(bm, lex) + 0.4 * scale(dense, sem)
    pool = top(mix, 50)
    scores = np.take_along_axis(mix, pool, 1)
    ids = order[pool]
    logits = compute(Candidates(docs, dids, qs, qids, ids, scores))
    _, _, rows = lw.prepare(ids, logits[:, :20], logits)
    print("routed", len(rows), "pairs", np.isfinite(logits).sum(), flush=True)
    np.savez_compressed(
        STAGE,
        ids=ids,
        dids=dids,
        qids=qids,
        scores=scores,
        bm25=order[lex[:, :10]],
        e5=order[sem[:, :10]],
        logits=logits,
        text_hash=[hashlib.sha256(q.encode()).hexdigest() for q in qs],
    )


def listwise(workers):
    from src.experiment.reader import QwenReader
    from src.experiment.select_reader import check_model

    server = QwenReader()
    if server.model != lw.MODEL:
        raise ValueError("Unexpected alias")
    check_model(server)
    docs, dids, qs, qids = texts()
    with np.load(STAGE) as s:
        np.testing.assert_array_equal(s["qids"], qids)
        np.testing.assert_array_equal(s["dids"], dids)
        ranking, bge, rows = lw.prepare(s["ids"], s["logits"][:, :20], s["logits"])
    jobs = list(lw.prompts(docs, qs, ranking, rows))
    start = perf_counter()
    print(
        "jobs",
        len(jobs),
        "max chars",
        max(len(x["messages"][1]["content"]) for x in jobs),
        flush=True,
    )
    history = []
    with ThreadPoolExecutor(workers) as pool:
        for i, r in enumerate(pool.map(lambda p: lw.request(p, server.base), jobs), 1):
            history.append(r)
            if i % 10 == 0 or i in (1, len(jobs)):
                print(
                    i,
                    len(jobs),
                    "tokens",
                    sum(t["tokens"] for t in history),
                    "elapsed",
                    round(perf_counter() - start, 1),
                    flush=True,
                )
    raw = np.array([r["scores"] for r in history]).reshape(-1, 2, 5)
    np.savez_compressed(
        PRED,
        rows=rows,
        raw=raw,
        tokens=[r["tokens"] for r in history],
        keys=[r["key"] for r in history],
        observed=np.array([r["observed"] for r in history]).reshape(-1, 2, 5),
        **lw.rerank(ranking, bge, rows, raw),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["stage", "qwen"])
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    if args.step == "stage":
        stage()
    else:
        listwise(args.workers)
