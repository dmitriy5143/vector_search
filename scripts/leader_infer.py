"""Blind dispatch of a GDN verifier on two candidates only where it can change top-1.

By default, reuse the observed BGE and first-token logits. --live rebuilds
BM25/E5/BGE, sends all ambiguous five-way prompts to Qwen, and never reads
previous model outputs. Neither path opens a judgment or answer file.
"""

import argparse
import gzip
from pathlib import Path

import numpy as np

from scripts.xquad_blind import sources
from scripts.xquad_infer import trec
from src.effdl.leader import promote
from src.effdl.leader_infer import RUN
from src.effdl.rescue import choose

DEST = RUN / "rescue_sparse.npz"


def pending(scores, q):
    winner = choose(scores, q)
    proposal = q.argmax(1)
    request = np.flatnonzero((winner == 0) & (proposal != 0))
    return winner, request, proposal[request]


def finalize(scores, q, z):
    winner, request, opponent = pending(scores, q)
    if z.shape != (3, len(request), 2) or not np.isfinite(z).all():
        raise ValueError("Invalid pair logits")
    agree = (z[:, :, 1] > z[:, :, 0]).all(0)
    winner[request[agree]] = opponent[agree]
    return winner


def read_inputs(live):
    if live:
        from scripts.pipeline_time import N, prefix, rerank

        first = prefix(N)
        raw = rerank(first, first["rows"])
    else:
        with np.load(RUN / "prefix_1190.npz") as x, np.load(RUN / "baseline_1190.npz") as y:
            first, raw = dict(x), dict(y)
    rows = first["rows"]
    np.testing.assert_array_equal(rows, raw["active"])
    np.testing.assert_array_equal(
        rows, np.flatnonzero(first["scores"][:, 0] - first["scores"][:, 1] < 3)
    )
    return first["top"], first["scores"][rows, :5], rows, raw["raw"], first["qids"], raw["tokens"]


def pairs(data):
    wide, b, rows, q, _qids, _ = data
    _, req, j = pending(b, q)
    doc = wide[rows[req, None], np.column_stack([np.zeros_like(j), j])]
    return rows[req], doc


def score_pairs(data):
    import torch

    from src.effdl.documents import relevance
    from src.effdl.train import SEEDS
    from src.effdl.transfer import encode
    from src.effdl.xquad_route import document_model
    from src.experiment.encoder import Encoder

    torch.set_num_threads(3)
    docs, _, questions, qids = sources()
    np.testing.assert_array_equal(data[4], qids)
    used, doc = pairs(data)
    if not len(used):
        return np.empty((len(SEEDS), 0, 2))
    x, bounds = encode(
        Encoder(device="cpu"),
        [questions[i] for i in np.repeat(used, 2)],
        [docs[j] for j in doc.ravel()],
    )
    with torch.inference_mode():
        x = torch.from_numpy(x).float()
        mask = torch.from_numpy(bounds[:, :, 1] > 0)
        z = np.stack(
            [
                relevance(document_model("gated_deltanet", seed)(x), mask).numpy().reshape(-1, 2)
                for seed in SEEDS
            ]
        )
    return z


def run(live=False, verify=False, recompute=False):
    if live and verify:
        raise ValueError("Do not mix a fresh run and offline verification")
    data = read_inputs(live)
    wide, b, rows, q, qids, tokens = data
    sub, ids = pairs(data)
    path = Path(".cache/leader_live.npz") if live else DEST
    if verify:
        with np.load(path) as old:
            z = old["z"]
            if recompute:
                np.testing.assert_allclose(z, score_pairs(data), atol=0.005, rtol=0)
    else:
        z = score_pairs(data)
    rank = promote(wide, rows, finalize(b, q, z))
    payload = {
        "qid": qids,
        "rows": rows,
        "tokens": tokens,
        "used": sub,
        "pairs": ids,
        "z": z,
        "top": rank,
    }
    if live:
        payload.update({"bge": b, "qwen": q, "wide": wide})
    if verify:
        with np.load(path) as old:
            np.testing.assert_equal(payload, dict(old))
    else:
        np.savez_compressed(path, **payload)
        _, names, _, check_ids = sources()
        np.testing.assert_array_equal(qids, check_ids)
        packed = trec(qids, names, rank, "rescue93_gdn")
        if live:
            path.with_suffix(".trec.gz").write_bytes(gzip.compress(packed, mtime=0))
        else:
            assert packed == gzip.decompress((RUN / "rescue93_gdn.trec.gz").read_bytes())
    if not live:
        with np.load(RUN / "rescue_orders.npz") as ref:
            np.testing.assert_array_equal(rank, ref["gdn"])
    print("GDN queries", len(sub), "pairs", ids.size, "of", len(rows) * 5, "Qwen calls", len(rows))
    return rank


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("live", "verify", "recompute"):
        p.add_argument("--" + flag, action="store_true")
    run(**vars(p.parse_args()))
