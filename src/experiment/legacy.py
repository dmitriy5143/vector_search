"""Historical SberQuAD baseline reconstructed from f00892f and the 2026 report."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from time import perf_counter

import numpy as np
import requests
import torch
from sklearn.feature_extraction.text import CountVectorizer

from .data import CACHE, partition
from .data import download as data_download
from .metrics import per_question
from .qa_cache import SAMPLE, sample
from .retrieval import top

MODELS = {
    "dense": (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
    ),
    "ce": ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
}
HASHES = {
    "dense": {
        "config.json": "6300193cb75e01cf80c96decef7187dfb33094d97cc1490b7ead6ff134476e4e",
        "model.safetensors": "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b",
        "special_tokens_map.json": "378eb3bf733eb16e65792d7e3fda5b8a4631387ca04d2015199c4d4f22ae554d",
        "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
        "tokenizer_config.json": "5036ea374ffedd706e3bef33e2e0d6953cb868ef8a490e76e32ba0faa37a6b9b",
    },
    "ce": {
        "config.json": "380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc",
        "model.safetensors": "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae",
        "special_tokens_map.json": "3c3507f36dff57bce437223db3b3081d1e2b52ec3e56ee55438193ecb2c94dd6",
        "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "tokenizer_config.json": "a5c2e5a7b1a29a0702cd28c08a399b5ecc110c263009d17f7e3b415f25905fd8",
    },
}
PREFETCH = 50
CANDIDATES = 20


def download(name):
    model, rev = MODELS[name]
    folder = CACHE / f"legacy_{name}"
    folder.mkdir(exist_ok=True, parents=True)
    for filename, expected in HASHES[name].items():
        target = folder / filename
        if not target.is_file():
            url = f"https://huggingface.co/{model}/resolve/{rev}/{filename}"
            temp = target.with_suffix(".part")
            with requests.get(url, stream=True, timeout=120) as resp, temp.open("wb") as file:
                resp.raise_for_status()
                for block in resp.iter_content(2**20):
                    file.write(block)
            temp.replace(target)
        with target.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected checksum for {target}, remove this file and retry")
    return folder


def old_tokens(text):
    return [word for word in re.findall(r"[^\W_]+", text.lower()) if len(word) > 2]


def old_sparse(docs, queries):
    # rank-bm25 0.2.2 BM25Okapi.idf with the default epsilon. f00892f uses
    # raw frequency times IDF *on each side*, not BM25Okapi.get_scores().
    cv = CountVectorizer(analyzer=old_tokens, dtype=np.float32)
    d = cv.fit_transform(docs).tocsr()
    q = cv.transform(queries).tocsr()
    df = np.bincount(d.indices, minlength=d.shape[1])
    idf = np.log(len(docs) - df + 0.5) - np.log(df + 0.5)
    idf[idf < 0] = 0.25 * idf.mean()
    d.data *= idf[d.indices]
    q.data *= idf[q.indices]
    return (q @ d.T).toarray()


def fuse(dense, sparse, prefetch=PREFETCH, k=CANDIDATES):
    # Qdrant v1.16 default k=2, with *zero-based* ranks. Documents with no
    # token match are absent, even when fewer than prefetch hits were found.
    if dense.shape != sparse.shape or not 1 <= k <= prefetch:
        raise ValueError("Both channels must have equal shape and 1 <= k <= prefetch")
    score = np.zeros_like(dense, dtype=np.float32)
    rows = np.arange(len(dense))[:, None]
    for matrix, lexical in ((dense, False), (sparse, True)):
        ids = top(matrix, prefetch)
        gain = 1.0 / (np.arange(ids.shape[1], dtype=np.float32) + 2.0)
        if lexical:
            gain = gain * (matrix[rows, ids] > 0)
        score[rows, ids] += gain
    return top(score, k)


@torch.inference_mode()
def infer(texts, name, device):
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    dense = name == "dense"
    folder = download(name)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    architecture = AutoModel if dense else AutoModelForSequenceClassification
    model = architecture.from_pretrained(folder, local_files_only=True).eval()
    model.to(device, dtype=torch.float32 if device == "cpu" else torch.float16)
    out = np.empty((len(texts), 384) if dense else len(texts), dtype=np.float32)
    order = sorted(
        range(len(texts)), key=lambda i: len(texts[i]) if dense else sum(map(len, texts[i]))
    )
    start = perf_counter()
    for pos in range(0, len(order), 64):
        indices = order[pos : pos + 64]
        batch = tokenizer(
            [texts[i] for i in indices],
            padding=True,
            truncation=True,
            max_length=128 if dense else 512,
            pad_to_multiple_of=32,
            return_tensors="pt",
        ).to(device)
        prediction = model(**batch)
        if dense:
            hidden = prediction.last_hidden_state.float()
            mask = batch["attention_mask"].unsqueeze(-1)
            mean = (hidden * mask).sum(1) / mask.sum(1)
            scores = torch.nn.functional.normalize(mean, dim=1)
        else:
            scores = prediction.logits.flatten().float()
        out[indices] = scores.cpu().numpy()
        if pos % 5120 == 0:
            print(name, pos, len(texts), round(perf_counter() - start, 1), flush=True)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite model outputs")
    return out


def metrics(ids, gold):
    values = per_question(ids[:, :10], gold)
    return dict(
        n=len(ids), **{key: float(values[key].mean()) for key in ("hit1", "hit5", "hit10", "mrr10")}
    )


def visible_answers(tokenizer, rows, limit):
    """Diagnose truncation on the subset whose annotated offsets match exactly."""
    counts = {"fully_visible": 0, "partially_visible": 0, "beyond_window": 0, "invalid_offset": 0}
    pairs = [(r["question"], r["context"]) for r in rows]
    for pos in range(0, len(rows), 128):
        encoded = tokenizer(
            pairs[pos : pos + 128],
            truncation=True,
            max_length=limit,
            padding=False,
            return_offsets_mapping=True,
        )
        for i, offsets in enumerate(encoded["offset_mapping"]):
            row = rows[pos + i]
            label = row["answers"]
            start, text = label["answer_start"][0], label["text"][0]
            if not text or start < 0 or not row["context"].startswith(text, start):
                counts["invalid_offset"] += 1
                continue
            end = max(
                (
                    b
                    for (_, b), side in zip(offsets, encoded.sequence_ids(i), strict=False)
                    if side == 1
                ),
                default=0,
            )
            if start >= end:
                counts["beyond_window"] += 1
            elif start + len(text.rstrip()) > end:
                counts["partially_visible"] += 1
            else:
                counts["fully_visible"] += 1
    return counts


def length_audit(docs, rows, gold, legacy, reranked):
    """Descriptive slices only. No gold-conditioned feature enters either model."""
    from transformers import AutoTokenizer

    questions = [r["question"] for r in rows]
    result = {}
    for name, limit in (("dense", 128), ("ce", 512)):
        tokenizer = AutoTokenizer.from_pretrained(download(name), local_files_only=True)
        texts = (
            docs
            if name == "dense"
            else [(q, docs[i]) for q, i in zip(questions, gold, strict=False)]
        )
        lengths = np.asarray(
            tokenizer(
                texts,
                truncation=False,
                padding=False,
                return_length=True,
                verbose=False,
            )["length"]
        )
        result[name] = {
            "n": len(texts),
            "median": int(np.median(lengths)),
            "limit": limit,
            "truncated": int((lengths > limit).sum()),
        }
        if name == "ce":
            result[name]["answer_offsets"] = visible_answers(tokenizer, rows, limit)
            for key, mask in (("within_limit", lengths <= limit), ("over_limit", lengths > limit)):
                keep = mask & (reranked[:, 0] >= 0)
                if keep.any():
                    result[name][key] = {
                        "n_queries": int(keep.sum()),
                        "legacy_hit1": float((legacy[keep, 0] == gold[keep]).mean()),
                        "legacy_ce_hit1": float((reranked[keep, 0] == gold[keep]).mean()),
                    }
    return result


def evaluate(device, only_sample=False):
    data_download(("sberquad",))
    docs, rows, gold = partition("validation")
    questions = [row["question"] for row in rows]
    start = perf_counter()
    vectors = infer(docs + questions, "dense", device)
    dense = vectors[len(docs) :] @ vectors[: len(docs)].T
    sparse = old_sparse(docs, questions)
    ids = fuse(dense, sparse)
    lexical, semantic = top(sparse, 10), top(dense, 10)
    lexical[np.take_along_axis(sparse, lexical, axis=1) <= 0] = -1
    np.save(CACHE / "legacy.npy", ids[:, :10])
    report = {
        "device": device,
        "models": MODELS,
        "prefetch": PREFETCH,
        "candidates": CANDIDATES,
        "dense": metrics(semantic, gold),
        "sparse": metrics(lexical, gold),
        "legacy": metrics(ids, gold),
        "hit20": float((ids == gold[:, None]).any(axis=1).mean()),
        "first_stage_seconds": perf_counter() - start,
    }
    print(report, flush=True)
    del sparse, dense
    target = np.full((len(ids), 10), -1, dtype=int)
    indices = sample(len(ids), len(ids))
    sample_ids = indices[:SAMPLE]
    report["legacy_sample"] = metrics(ids[sample_ids], gold[sample_ids])
    start = perf_counter()
    for group in (sample_ids, indices[SAMPLE:]):
        if not len(group):
            continue
        pairs = [(questions[i], docs[d]) for i in group for d in ids[i]]
        logits = infer(pairs, "ce", device).reshape(len(group), CANDIDATES)
        target[group] = np.take_along_axis(ids[group], top(logits, 10), 1)
        if group is sample_ids:
            report["legacy_ce_sample"] = metrics(target[sample_ids], gold[sample_ids])
            print(report["legacy_ce_sample"], flush=True)
        if only_sample:
            break
    np.save(CACHE / "legacy_ce.npy", target)
    report["rerank_seconds"] = perf_counter() - start
    if not only_sample:
        report["legacy_ce"] = metrics(target, gold)
    report["truncation"] = length_audit(docs, rows, gold, ids, target)
    folder = Path("results")
    folder.mkdir(exist_ok=True)
    np.savez_compressed(
        folder / "legacy_top10.npz",
        qid=[r["id"] for r in rows],
        gold=gold,
        dense=semantic.astype(np.int32),
        sparse=lexical.astype(np.int32),
        legacy=ids[:, :10].astype(np.int32),
        legacy_ce=target.astype(np.int32),
    )
    (folder / "legacy.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        default="mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu",
    )
    parser.add_argument(
        "--only-sample", action="store_true", help="Run the English reranker on 512 queries"
    )
    args = parser.parse_args()
    evaluate(args.device, args.only_sample)
