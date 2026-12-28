"""Blind XQuAD inference for the additional unanimous Linear Attention control.

Runs only the necessary first-order Qwen prompts. There is no on-disk
response cache in this entry point. --reuse-bge loads raw first-stage scores
instead of running all of the BGE pairs. The decision never reads qrels.
"""

import argparse
import gzip
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import requests
import torch

from scripts.xquad_blind import build
from scripts.xquad_infer import compute, replay_stage, rescore_long, trec
from src.effdl.train import SEEDS, device_name
from src.effdl.transfer import encode
from src.effdl.xquad_route import doc_scores, document_model
from src.experiment import xquad_length as full
from src.experiment import xquad_listwise as lw
from src.experiment.encoder import Encoder
from src.experiment.select_reader import check_model


def unanimous(z):
    if z.ndim != 3 or z.shape[0] != 3 or z.shape[2] != 5 or not np.isfinite(z).all():
        raise ValueError("Expected three classifiers on the same five candidates")
    return (z.argmax(2) != 0).any(0)


def sort_selected(wide, active, raw):
    if raw.shape != (len(active), 5) or not np.isfinite(raw).all():
        raise ValueError("Expected five digit scores per call")
    result = wide.copy()
    order = np.argsort(
        -np.maximum(raw - raw.max(1, keepdims=True), -lw.CLIP), axis=1, kind="stable"
    )
    result[active, :5] = np.take_along_axis(wide[active, :5], order, axis=1)
    return result


@torch.inference_mode()
def run(path, reuse_bge, device, workers):
    b = build()
    if reuse_bge:
        replay_stage(b)
        pools, _ = full.extended_pools()
        logits = pools["wide"][1]
    else:
        logits = rescore_long(b, compute(b))
    wide, _, rows = lw.prepare(b.ids, logits[:, :20], logits)
    start = perf_counter()
    x, bounds = encode(
        Encoder(device=device),
        [b.questions[i] for i in np.repeat(rows, 5)],
        [b.docs[i] for i in wide[rows, :5].ravel()],
    )
    z = np.stack(
        [
            doc_scores(document_model("linear_attn", seed), x, bounds[:, :, 1] > 0, device)
            for seed in SEEDS
        ]
    )
    active = rows[unanimous(z)]
    elapsed = perf_counter() - start
    jobs = [lw.body(b.questions[row], [b.docs[i] for i in wide[row, :5]]) for row in active]
    print("Selected", len(jobs), "of", len(rows), "in", elapsed, "s", flush=True)
    server = lw.QwenReader()
    if server.model != lw.MODEL:
        raise ValueError("Unexpected reader")
    check_model(server)

    def fresh(body):
        reply = requests.post(
            server.base + "/chat/completions", json=body, timeout=(4, 240), allow_redirects=False
        )
        reply.raise_for_status()
        return lw.extract(reply.json())

    start = perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        result = []
        for i, item in enumerate(pool.map(fresh, jobs), 1):
            result.append(item)
            if i % 10 == 0:
                print("Qwen", i, len(jobs), round(perf_counter() - start, 1), flush=True)
    total = perf_counter() - start
    raw = np.array([v["scores"] for v in result]).reshape(-1, 5)
    top = sort_selected(wide, active, raw)
    payload = trec(b.qids, b.doc_ids, top, "effdl_linear")
    path.parent.mkdir(exist_ok=True, parents=True)
    Path(str(path) + ".trec.gz").write_bytes(gzip.compress(payload, mtime=0))
    np.savez_compressed(
        str(path) + ".npz",
        qids=b.qids,
        wide=wide,
        rows=rows,
        z=z,
        active=active,
        raw=raw,
        top=top,
        observed=[v["observed"] for v in result],
        tokens=[v["tokens"] for v in result],
        keys=[lw.cache_key(p) for p in jobs],
        selection_seconds=elapsed,
        qwen_seconds=total,
        reused_bge=reuse_bge,
        device=device,
    )
    print("Wrote", path, "Qwen wall time", total)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reuse-bge", action="store_true")
    p.add_argument("--device", default=device_name())
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--output", type=Path, default=Path(".cache/effdl_linear"))
    a = p.parse_args()
    torch.set_num_threads(3)
    run(a.output, a.reuse_bge, a.device, a.workers)
