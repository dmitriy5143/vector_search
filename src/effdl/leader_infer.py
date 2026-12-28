"""Fresh first-token Qwen and document logits where BGE has a low absolute score.
Only question and corpus files are read, no relevance judgments.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts.xquad_blind import sources
from src.experiment import xquad_listwise as lw

RUN = Path("results/effdl")
FILE = RUN / "leader_extra.npz"
CACHE = Path(".cache/leader_extra")


def low(scores):
    return np.flatnonzero((scores[:, 0] < 0) & (scores[:, 0] - scores[:, 1] >= 3))


def text_inputs():
    docs, _, questions, qids = sources()
    with np.load(RUN / "prefix_1190.npz") as x:
        np.testing.assert_array_equal(qids, x["qids"])
        rows = low(x["scores"])
        ids = x["top"][rows, :5]
    return rows, ids, [questions[i] for i in rows], [[docs[i] for i in row] for row in ids]


def jobs(qs, docs):
    return [lw.body(q, d) | {"cache_prompt": False} for q, d in zip(qs, docs, strict=True)]


def invoke(payload, server):
    import requests

    key = lw.cache_key(payload)
    dest = CACHE / f"{key}.json"
    if not dest.exists():
        r = requests.post(
            server + "/chat/completions", json=payload, timeout=(4, 240), allow_redirects=False
        )
        r.raise_for_status()
        result = r.json()
        parsed = lw.extract(result)
        if not parsed["observed"][0] or not parsed["observed"][int(np.argmax(parsed["scores"]))]:
            raise RuntimeError("Missing BGE or Qwen leader token")
        dest.write_text(
            json.dumps(
                parsed | {"key": key, "cached": result.get("timings", {}).get("cache_n", -1)}
            )
        )
    res = json.loads(dest.read_text())
    assert key == res["key"]
    return res


def models(qs, docs):
    import torch

    from src.experiment.encoder import Encoder

    from .train import ARCHS, SEEDS
    from .transfer import encode
    from .xquad_route import doc_scores, document_model

    torch.set_num_threads(3)
    x, bounds = encode(
        Encoder(device="cpu"), [q for q in qs for _ in range(5)], [p for d in docs for p in d]
    )
    results = {}
    for arch in ARCHS:
        results["document_" + arch] = np.stack(
            [doc_scores(document_model(arch, s), x, bounds[:, :, 1] > 0, "cpu") for s in SEEDS]
        )
        print(arch, results["document_" + arch].shape, flush=True)
    return results


def run(live=False, recompute=False):
    from src.experiment.select_reader import check_model

    rows, ids, qs, docs = text_inputs()
    inputs = jobs(qs, docs)
    if live:
        srv = lw.QwenReader()
        check_model(srv)
        CACHE.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(3) as pool:
            futures = [pool.submit(invoke, job, srv.base) for job in inputs]
            z = models(qs, docs)
            out = []
            for n, f in enumerate(futures):
                out.append(f.result())
                if (n + 1) % 5 == 0:
                    print(n + 1, "/", len(rows), flush=True)
        np.savez_compressed(
            FILE,
            rows=rows,
            ids=ids,
            **z,
            **{
                k: np.asarray([r[k] for r in out])
                for k in ("scores", "observed", "cached", "tokens", "key")
            },
        )
    with np.load(FILE) as pred:
        np.testing.assert_array_equal(pred["rows"], rows)
        np.testing.assert_array_equal(pred["ids"], ids)
        np.testing.assert_array_equal(pred["key"], [lw.cache_key(job) for job in inputs])
        if recompute:
            for k, v in models(qs, docs).items():
                np.testing.assert_allclose(pred[k], v, rtol=0, atol=0.005)
        print(
            len(rows), int(pred["tokens"].sum()), "tokens", int(pred["observed"].sum()), "observed"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true")
    p.add_argument("--recompute", action="store_true")
    run(**vars(p.parse_args()))
