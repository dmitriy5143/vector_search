"""Metrics use proportions. A missing result always counts as a miss."""

import unicodedata
from collections import Counter

import numpy as np


def normalize(text):
    return " ".join(
        "".join(ch for ch in text.lower() if not unicodedata.category(ch).startswith("P")).split()
    )


def qa_metrics(predicted, references):
    pred = normalize(predicted).split()
    if not pred:
        return 0.0, 0.0
    exact = f1 = 0.0
    for reference in references:
        gold = normalize(reference).split()
        overlap = sum((Counter(pred) & Counter(gold)).values())
        exact = max(exact, float(pred == gold))
        f1 = max(f1, 2 * overlap / (len(pred) + len(gold)))
    return exact, f1


def per_question(top, gold):
    matches = top == np.asarray(gold)[:, None]
    rank = np.arange(1, matches.shape[1] + 1)
    return {
        "hit1": matches[:, 0].astype(float),
        "hit5": matches[:, :5].any(1).astype(float),
        "hit10": matches[:, :10].any(1).astype(float),
        "mrr10": (matches[:, :10] / rank[:10]).sum(1),
        "ndcg10": (matches[:, :10] / np.log2(1 + rank[:10])).sum(1),
    }


def paired(a, b, groups, n=2000):
    """Percentile bootstrap. Resample entire passages with replacement."""
    d = np.asarray(a, float) - np.asarray(b, float)
    _, group = np.unique(groups, return_inverse=True)
    count = np.bincount(group)
    totals = np.bincount(group, weights=d)
    indices = np.random.default_rng(2025).integers(len(count), size=(n, len(count)), dtype=np.int32)
    draws = totals[indices].sum(1) / count[indices].sum(1)
    return {
        "delta": float(d.mean()),
        "ci95": np.quantile(draws, (0.025, 0.975)).tolist(),
        "wins": int(sum(d > 0)),
        "losses": int(sum(d < 0)),
    }
