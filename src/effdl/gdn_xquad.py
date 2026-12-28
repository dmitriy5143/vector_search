"""Frozen post-BGE decisions. No file I/O, relevance labels or Qwen calls.

Use active() before generating Qwen requests, then pass just those rows'
scores to rank(). See docs/gdn_xquad_protocol.md for the fixed hypotheses.
"""

import numpy as np

RULES = ("challenge", "confidence", "tail", "risk", "margin")


def probabilities(z):
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _check(logits, rows):
    if logits is None or logits.shape != (3, len(rows), 5) or not np.isfinite(logits).all():
        raise ValueError("Expected three classifiers on the same five candidates")


def _blend(scores, rows, gdn):
    if scores is None:
        raise ValueError("BGE scores required")
    base = scores[rows, :5]
    if base.shape != (len(rows), 5) or not np.isfinite(base).all():
        raise ValueError("Expected five finite BGE logits per routed query")
    return probabilities(base) + probabilities(gdn).mean(0)


def active(rows, linear, gdn, rule="challenge", *, scores=None):
    """Global indices of queries sent to Qwen, in the order of the input rows.

    rows: integer indices of BGE-ambiguous queries. linear/gdn: document logits
    [3, len(rows), 5]. risk and margin accept linear=None. risk needs the full
    BGE score matrix and has a fixed budget of 61 requests on the whole set.
    """
    if rule not in RULES:
        raise ValueError(f"Unknown GDN rule: {rule}")
    rows = np.asarray(rows)
    if (
        rows.ndim != 1
        or rows.dtype.kind not in "iu"
        or (rows < 0).any()
        or len(set(rows)) != len(rows)
    ):
        raise ValueError("Expected distinct nonnegative routed row indices")
    _check(gdn, rows)
    if rule == "risk":
        support = _blend(scores, rows, gdn)[:, 0]
        selected = np.argsort(support, kind="stable")[:61]
        return rows[np.sort(selected)]
    if rule == "margin":
        gap = gdn[:, :, 0] - gdn[:, :, 1:].max(-1)
        return rows[(gap < np.log(2)).any(0)]
    _check(linear, rows)
    call = (linear.argmax(-1) != 0).any(0)
    if rule == "challenge":
        votes = gdn.argmax(-1)
        majority = ((votes[:, :, None] == np.arange(1, 5)).sum(0) >= 2).any(-1)
        call |= majority
    return rows[call]


def _forward(top, used, raw, adjustment=None):
    raw = np.asarray(raw)
    if raw.shape != (len(used), 5) or not np.isfinite(raw).all():
        raise ValueError("Expected five finite forward scores per selected query")
    z = np.maximum(raw - raw.max(1, keepdims=True), -12.0)
    if adjustment is not None:
        z = z + adjustment
    answer = top.copy()
    order = np.argsort(-z, axis=1, kind="stable")
    answer[used, :5] = np.take_along_axis(top[used, :5], order, axis=1)
    return answer


def _tail(wide, answer, rows, support):
    """Preserve the selected leader, then stably sort the other four in BGE order."""
    rest = np.where(wide[rows, :5] == answer[rows, :1], np.inf, support)
    order = np.argsort(-rest, axis=1, kind="stable")
    out = answer.copy()
    out[rows, :5] = np.take_along_axis(wide[rows, :5], order, axis=1)
    return out


def bge_tail(wide, rows, linear, raw):
    """Keep the Linear/Qwen winner. Leave all other candidates in original BGE order."""
    _check(linear, rows)
    used = rows[(linear.argmax(-1) != 0).any(0)]
    winner = _forward(wide, used, raw)
    # All secondary scores tie. The stable sort restores the BGE sequence.
    return _tail(wide, winner, used, np.zeros((len(used), 5)))


def rank(wide, scores, rows, linear, gdn, raw, rule="challenge"):
    """Return full top-10 IDs given only raw[active, :5] Qwen forward log-probabilities."""
    used = active(rows, linear, gdn, rule, scores=scores)
    adjustment = None
    if rule == "confidence":
        adjustment = np.log1p(probabilities(gdn[:, np.isin(rows, used)]).mean(0))
    answer = _forward(wide, used, raw, adjustment)
    if rule == "tail":
        return _tail(wide, answer, rows, _blend(scores, rows, gdn))
    return answer
