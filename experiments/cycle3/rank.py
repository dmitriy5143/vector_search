"""Pure NumPy replay of the fixed rankings in protocol.md. Inputs are positional indices."""

from fractions import Fraction

import numpy as np


def sorted_rows(ids, scores):
    idx = np.argsort(-scores, axis=1, kind="stable")
    return np.take_along_axis(ids, idx, 1), np.take_along_axis(scores, idx, 1)


def initial(ids, logits, ranks):
    if not np.array_equal(ids >= 0, np.isfinite(logits)):
        raise ValueError("Missing or unexpected cross-encoder score")
    scores = np.where(ids < 0, -np.inf, logits.astype(float))
    for channel in ranks:
        bonus = 5.0 / (10 + np.arange(channel.shape[1]))
        match = ids[:, :, None] == channel[:, None, :]
        scores += (match * bonus).sum(2)
    return sorted_rows(ids, scores)


def promote(ids, scores, raw, k=16):
    if raw.shape != (len(ids), 16) or not np.isfinite(raw).all() or not 1 <= k <= 16:
        raise ValueError("Expected 16 finite log-probabilities per claim")
    logp = raw[:, :k].astype(float)
    joint = scores[:, :k] + 0.5 * np.maximum(logp - logp.max(1, keepdims=True), -8)
    out = ids.copy()
    out[:, :k] = sorted_rows(ids[:, :k], joint)[0]
    return out


def fuse(first, second, weight=1, k=10):
    """Treat -1 as padding. Break equal sums by first appearance in the two lists."""
    out = []
    for a, b in zip(first, second, strict=True):
        votes = {}
        for row, w in ((a, weight), (b, 1)):
            for r, d in enumerate(row[:100], 1):
                if d >= 0:
                    votes[d] = votes.get(d, 0) + Fraction(w, 10 + r)
        out.append(sorted(votes, key=votes.get, reverse=True)[:k])
    return np.asarray(out)


def lock_ten(new, old):
    ids = new[:, :10]
    previous = old[:, :10]
    anchor = ids == previous[:, 0, None]
    positions = np.arange(1, 11)
    lookup = np.where(ids[:, :, None] == previous[:, None, :], positions, 11).min(2)
    scores = 1 / (10 + positions) + 1 / (10 + lookup)
    return {
        "anchor": sorted_rows(ids, anchor.astype(int))[0],
        "agreement": sorted_rows(ids, scores)[0],
    }


def replay(candidates, raw, old, giga):
    ids, logits, ranks = (candidates[key] for key in ("ids", "logits", "ranks"))
    base = np.where(ids < 0, -np.inf, logits)
    before, score = initial(ids, logits, ranks)
    after = promote(before, score, raw)
    return {
        "previous": old[:, :10],
        "giga_local": giga,
        "bm25": ranks[0],
        "e5": ranks[1],
        "windows": ranks[2],
        "terms": ranks[3],
        "bge50": sorted_rows(ids[:, :50], base[:, :50])[0],
        "bge_union": sorted_rows(ids, base)[0],
        "before": before,
        "mask5": promote(before, score, raw, 5),
        "after": after,
        **lock_ten(after, old),
        "A_before": fuse(before[:, :16], old[:, :10], 2),
        "A": fuse(after[:, :16], old[:, :10], 2),
        "B_before": fuse(before, giga),
        "B": fuse(after, giga),
    }
