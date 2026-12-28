"""Pay the cross-encoder cost only on uncertain, deduplicated shortlists."""

from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import CACHE, download

GAP = 0.35
DEPTH = 6


def score_pairs(pairs, batch=24, max_length=512):
    download(("bge",))
    folder = CACHE / "bge"
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True).eval()
    model.to(device, dtype=torch.float32 if device == "cpu" else torch.float16)
    lengths = [len(q) + len(p) for q, p in pairs]
    order = np.argsort(lengths)
    logits = np.empty(len(pairs), dtype=np.float32)
    start = perf_counter()
    with torch.inference_mode():
        for i in range(0, len(order), batch):
            ids = order[i : i + batch]
            inputs = tokenizer(
                [pairs[j] for j in ids],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            logits[ids] = model(**inputs).logits.flatten().float().cpu().numpy()
            if i % (batch * 20) == 0:
                print(f"{i}/{len(pairs)} pairs, {perf_counter() - start:.1f}s", flush=True)
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite cross-encoder scores")
    return logits


def apply(ids, scores, subset, logits, weight=4.0):
    """Stable order within top six. Tail and bypassed rows remain unchanged."""
    depth = logits.shape[1]
    result = ids.copy()
    order = np.argsort(-(logits + weight * scores[subset, :depth]), axis=1, kind="stable")
    result[subset, :depth] = np.take_along_axis(ids[subset, :depth], order, 1)
    return result


def rerank(queries, docs, ids, scores):
    rows = np.flatnonzero(scores[:, 0] - scores[:, 1] < GAP)
    pairs = [(queries[i], docs[d]) for i in rows for d in ids[i, :DEPTH]]
    logits = score_pairs(pairs).reshape(len(rows), DEPTH)
    np.savez_compressed(
        "results/cascade_inputs.npz",
        rows=rows,
        logits=logits,
        scores=scores,
        ids=ids.astype(np.int32),
    )
    meta = {
        "depth": DEPTH,
        "gap": GAP,
        "queries": len(rows),
        "pairs": len(pairs),
        "blend_weight": 4.0,
    }
    return apply(ids, scores, rows, logits), meta
