"""Measure the shared, uncached retrieval stages and live suffixes from raw inputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import requests
import torch

from scripts.effdl_infer import sort_selected
from scripts.xquad_blind import Candidates, blend, sources
from scripts.xquad_infer import compute, rescore_long
from src.experiment import xquad_listwise as lw
from src.experiment.encoder import Encoder
from src.experiment.select_reader import check_model

OUT = Path("results/effdl")
WORK = Path(".cache/full-times")
WORK.mkdir(exist_ok=True, parents=True)
N = 1190
SEED = 78044


class FreshEncoder(Encoder):
    def encode(self, texts, role, batch_size=48, cache=False):
        return super().encode(texts, role, batch_size, cache=False)


def prefix(n):
    docs, ids, questions, qids = sources()
    idx = (
        np.arange(len(questions))
        if n == N
        else np.sort(np.random.default_rng(SEED).choice(len(qids), n, replace=False))
    )
    questions = [questions[i] for i in idx]
    qids = [qids[i] for i in idx]
    start = clock()
    enc = FreshEncoder()
    pool, values = blend(docs, questions, enc)
    built = Candidates(docs, ids, questions, qids, pool, values)
    del enc
    t1 = clock()
    initial = compute(built)
    t2 = clock()
    logits = rescore_long(built, initial)
    top, scores, rows = lw.prepare(pool, logits[:, :20], logits)
    t3 = clock()
    elapsed = {"blend": t1 - start, "bge": t2 - t1, "full_window": t3 - t2}
    print("Prefix", elapsed, len(rows), flush=True)
    return dict(
        idx=idx,
        top=top,
        scores=scores,
        rows=rows,
        qids=qids,
        counts=np.isfinite(logits).sum(1),
        **elapsed,
    )


def rerank(data, active, short=None):
    docs, _, questions, _ = sources()
    top = data["top"]
    llm = lw.QwenReader()
    check_model(llm)
    start = clock()

    def worker(i):
        body = lw.body(
            questions[data["idx"][i]],
            short[i] if short is not None else [docs[j] for j in top[i, :5]],
        )
        body["cache_prompt"] = False
        t = clock()
        r = requests.post(
            llm.base + "/chat/completions", json=body, timeout=(5, 300), allow_redirects=False
        )
        r.raise_for_status()
        reply = r.json()
        return lw.extract(reply) | {
            "elapsed": clock() - t,
            "cached": reply.get("timings", {}).get("cache_n", -1),
        }

    records = []
    with ThreadPoolExecutor(3) as pool:
        for i, r in enumerate(pool.map(worker, active)):
            records.append(r)
            if (i + 1) % 10 == 0:
                print("Qwen", i + 1, "/", len(active), round(clock() - start, 1), flush=True)
    raw = np.array([r["scores"] for r in records]).reshape(-1, 5)
    order = sort_selected(top, active, raw)
    return dict(
        top=order,
        active=active,
        raw=raw,
        rerank=clock() - start,
        **{k: np.array([r[k] for r in records]) for k in ["tokens", "elapsed", "cached"]},
    )


def baseline(n):
    data = prefix(n)
    np.savez_compressed(WORK / f"prefix_{n}.npz", **data)
    result = rerank(data, data["rows"])
    np.savez_compressed(WORK / f"baseline_{n}.npz", **result)
    print("baseline", n, result["rerank"], flush=True)


def crop(text, words, pivot, limit=40):
    """Keep verbatim characters around the strongest valid word. Ellipses indicate truncation."""
    if len(text.split()) <= limit:
        return text
    start = max(0, min(pivot - limit // 2, len(words) - limit))
    end = min(start + limit, len(words))
    left = words[start - 1][2] if start else 0
    right = words[end - 1][2]
    return ("… " if left else "") + text[left:right].strip() + (" …" if right < len(text) else "")


def budget(rows, scores, z):
    from src.effdl.gdn_xquad import _blend, _check

    _check(z, rows)
    support = _blend(scores, rows, z)
    count = round(len(rows) * 61 / 93)
    used = np.sort(np.argsort(support[:, 0], kind="stable")[:count])
    keep = np.argsort(-support, axis=-1, kind="stable")[:, :2]
    return used, keep


@torch.inference_mode()
def prepare_gdn(data):
    from src.effdl.documents import relevance
    from src.effdl.features import boundaries
    from src.effdl.native_scan import accelerate
    from src.effdl.train import BATCH, SEEDS
    from src.effdl.transfer import encode
    from src.effdl.xquad_route import document_model

    docs, _, questions, _ = sources()
    rows = data["rows"]
    if not len(rows):
        extra = {
            "gdn": np.empty((len(SEEDS), 0, 5)),
            "pivots": np.empty((0, 5), dtype=int),
            "kept": np.empty((0, 2), dtype=int),
            "features": 0.0,
            "selector": 0.0,
        }
        return extra, rows, {}
    t = clock()
    texts = [docs[i] for i in data["top"][rows, :5].ravel()]
    qs = [questions[data["idx"][i]] for i in np.repeat(rows, 5)]
    x, bounds = encode(FreshEncoder(), qs, texts)
    t1 = clock()
    x = torch.from_numpy(x).float()
    mask = torch.from_numpy(bounds[:, :, 1] > 0)
    predictions = []
    for seed in SEEDS:
        model = accelerate(document_model("gated_deltanet", seed))
        predictions.append(torch.cat([model(x[i : i + BATCH]) for i in range(0, len(x), BATCH)]))
    z = np.stack([relevance(logits, mask).numpy().reshape(-1, 5) for logits in predictions])
    logits = torch.stack(predictions).mean(0)
    pivots = (
        (logits[..., 0] - logits[..., 1])
        .masked_fill(~mask, -torch.inf)
        .argmax(1)
        .numpy()
        .reshape(-1, 5)
    )
    used, keep = budget(rows, data["scores"], z)
    short = {}
    for i in used:
        parts = []
        for j in range(5):
            text = texts[5 * i + j]
            parts.append(text if j in keep[i] else crop(text, boundaries(text, 128), pivots[i, j]))
        short[rows[i]] = parts
    return (
        {"gdn": z, "pivots": pivots, "kept": keep, "features": t1 - t, "selector": clock() - t1},
        rows[used],
        short,
    )


def compressed(data, n):
    extra, active, short = prepare_gdn(data)
    print("GDN", n, len(active), extra["features"], extra["selector"], flush=True)
    result = rerank(data, active, short)
    np.savez_compressed(WORK / f"compact_{n}.npz", **result, **extra)
    print("compact", n, result["rerank"], flush=True)
    return result | extra


def answer(data, result, closed=False):
    from src.experiment.reader import SYSTEM, extract_span

    docs, _, questions, _ = sources()
    server = lw.QwenReader()
    check_model(server)
    start = clock()

    def worker(i):
        question = questions[data["idx"][i]]
        context = "" if closed else docs[result["top"][i, 0]]
        system = (
            "Ответь на вопрос по памяти. Дай только краткий ответ на русском языке без объяснений, вводных слов и точки в конце. Если не знаешь ответ, выведи НЕТ."
            if closed
            else SYSTEM
        )
        user = f"Вопрос: {question}" if closed else f"Текст:\n{context}\n\nВопрос: {question}"
        job = {
            "model": server.model,
            "temperature": 0,
            "seed": 2025,
            "max_tokens": 64,
            "cache_prompt": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t = clock()
        r = requests.post(
            server.base + "/chat/completions", json=job, timeout=(4, 240), allow_redirects=False
        )
        r.raise_for_status()
        d = r.json()
        out = d["choices"][0]
        text = out["message"]["content"].strip() if out["finish_reason"] == "stop" else ""
        pred = text if text.upper().strip('«»". ') != "НЕТ" else ""
        return {
            "answer": pred if closed else extract_span(pred, context),
            "free": pred,
            "prompt": d["usage"]["prompt_tokens"],
            "completion": d["usage"]["completion_tokens"],
            "cached": d.get("timings", {}).get("cache_n", -1),
            "seconds": clock() - t,
        }

    with ThreadPoolExecutor(3) as executor:
        outputs = []
        for i, v in enumerate(executor.map(worker, range(len(data["idx"])))):
            outputs.append(v)
            if (i + 1) % 16 == 0:
                print("Answers", i + 1, round(clock() - start, 1), flush=True)
    return dict(
        reading=clock() - start, **{k: np.asarray([v[k] for v in outputs]) for k in outputs[0]}
    )


def sample(mode):
    n = 64
    start = clock()
    if mode == "memory":
        data = {"idx": np.sort(np.random.default_rng(SEED).choice(N, n, replace=False))}
        result = {}
    else:
        data = prefix(n)
        result = rerank(data, data["rows"]) if mode == "standard" else compressed(data, n)
    outputs = answer(data, result, mode == "memory")
    elapsed = clock() - start
    payload = {
        **{"start_" + k: v for k, v in data.items()},
        **result,
        **{"qa_" + k: v for k, v in outputs.items()},
        "wall": elapsed,
    }
    np.savez_compressed(OUT / f"qa_{mode}.npz", **payload)
    print(mode, elapsed, flush=True)


def read_npz(p):
    with np.load(p, allow_pickle=False) as d:
        return dict(d)


if __name__ == "__main__":
    torch.set_num_threads(3)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["baseline", "compact", "standard", "compressed", "memory"])
    stage = p.parse_args().stage
    if stage == "baseline":
        baseline(N)
    elif stage == "compact":
        compressed(read_npz(WORK / f"prefix_{N}.npz"), N)
    else:
        sample(stage)
