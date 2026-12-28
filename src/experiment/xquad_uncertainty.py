"""Offline nDCG@10 sensitivity for one relevant passage per question.

Run `python -m src.experiment.xquad_uncertainty` for the released adaptive run.
For another ranker use `--archive run.npz --method top --external 0.99093`.
The NPZ must contain gold [questions] and ordered IDs [questions, rank].
Write the external value as printed, including trailing zeros, on the 0–1 scale.
The percentile interval describes the local mean only. A published rounded
aggregate has no per-question information for a paired comparison.
"""

import argparse
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np

from .metrics import per_question

DRAWS = 2000
SEED = 2025


def _reference(external):
    """Closed envelope for rounding to nearest at the last displayed decimal."""
    try:
        shown = Decimal(str(external))
    except InvalidOperation as exc:
        raise ValueError("Invalid external score") from exc
    if not shown.is_finite() or not 0 <= shown <= 1:
        raise ValueError("Expected an external nDCG@10 between 0 and 1")
    half_unit = Decimal("0.5").scaleb(min(0, shown.as_tuple().exponent))
    return float(shown), [float(max(0, shown - half_unit)), float(min(1, shown + half_unit))]


def _interval(totals, counts):
    """Sample passages uniformly. Every question inherits its passage multiplicity."""
    rng = np.random.default_rng(SEED)
    groups = len(counts)
    means = np.empty(DRAWS)
    for start in range(0, DRAWS, 100):
        size = min(100, DRAWS - start)
        sample = rng.integers(groups, size=(size, groups), dtype=np.int32)
        means[start : start + size] = totals[sample].sum(1) / counts[sample].sum(1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def assess(top, gold, external=0.99093):
    """Use question-weighted nDCG and omit one gold passage group at a time.

    The search index and rankings remain fixed during both sensitivity checks.
    Pass an external score as a decimal string to preserve display precision.
    """
    top, gold = np.asarray(top), np.asarray(gold)
    if gold.ndim != 1 or top.ndim != 2 or not top.shape[1] or len(top) != len(gold):
        raise ValueError("Expected a ranked list for each single gold passage")
    if not (
        (top.dtype.kind in "iu" and gold.dtype.kind in "iu")
        or top.dtype.kind == gold.dtype.kind == "U"
    ):
        raise ValueError("Use integer IDs or strings for both rankings and gold")
    top = top[:, :10]
    ordered = np.sort(top, axis=1)
    if (ordered[:, 1:] == ordered[:, :-1]).any():
        raise ValueError("Duplicate passage within a ranking")
    ids, group, counts = np.unique(gold, return_inverse=True, return_counts=True)
    if len(ids) < 2:
        raise ValueError("Need at least two distinct gold passages")
    reference, envelope = _reference(external)
    values = per_question(top, gold)["ndcg10"]
    mean = float(values.mean())
    totals = np.bincount(group, weights=values)
    remaining = (totals.sum() - totals) / (len(gold) - counts)
    matches = top == gold[:, None]
    ranks = np.where(matches.any(1), matches.argmax(1) + 1, 0)
    # Row numbers are zero-based. A missing result has no rank.
    worst = np.argsort(values, kind="stable")[:5]
    examples = [
        {
            "row": int(i),
            "doc": gold[i].item(),
            "rank": int(ranks[i]) or None,
            "ndcg10": float(values[i]),
        }
        for i in worst
        if values[i] < 1
    ]
    return {
        "n": len(gold),
        "documents": len(ids),
        "ndcg10": mean,
        "ci95": _interval(totals, counts),
        "bootstrap": {
            "unit": "gold passage",
            "samples": DRAWS,
            "seed": SEED,
            "method": "percentile",
        },
        "external": reference,
        "gap": mean - reference,
        "external_rounding_bounds": envelope,
        "gap_rounding_bounds": [mean - envelope[1], mean - envelope[0]],
        "interpretation": (
            "The interval estimates the local mean only. The gap uses a fixed published "
            "aggregate. Paired inference requires the other run's per-question results."
        ),
        "leave_one_out": {
            "min": float(remaining.min()),
            "max": float(remaining.max()),
            "min_excluded_doc": ids[remaining.argmin()].item(),
            "max_excluded_doc": ids[remaining.argmax()].item(),
            "max_abs_change": float(abs(remaining - mean).max()),
            "above_external": int((remaining > reference).sum()),
            "below_external": int((remaining < reference).sum()),
        },
        "rank_counts": {str(r): int((ranks == r).sum()) for r in range(1, 11)},
        "misses": int((ranks == 0).sum()),
        "one_rank2_to_rank1_gain": float((1 - 1 / np.log2(3)) / len(gold)),
        "examples": examples,
    }


def ranking(data, method):
    """Read any ranking matrix, or restore the released cascade from cached scores."""
    if method in data:
        return data[method]
    if method != "adaptive":
        raise ValueError(f"No ranking named {method!r} in the archive")
    from .local_cascade import rank

    logits = data["logits"]
    finite = np.isfinite(logits)
    depth = finite.sum(axis=1)
    if not np.isin(depth, [0, 6, 20, 50]).all() or not np.array_equal(
        finite, np.arange(logits.shape[1]) < depth[:, None]
    ):
        raise ValueError("Unexpected adaptive scoring depths")
    return rank(data["ids"], data["scores"], data["learned"], logits, depth)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("results/xquad.npz"))
    parser.add_argument("--method", default="adaptive", help="ranking key or adaptive")
    parser.add_argument("--external", default="0.99093", help="rounded nDCG@10, e.g. 0.99026")
    args = parser.parse_args(argv)
    try:
        with np.load(args.archive) as data:
            result = assess(ranking(data, args.method), data["gold"], args.external)
            if "qid" in data:
                qids = data["qid"]
                if qids.shape != (result["n"],):
                    raise ValueError("Expected one question ID per ranking")
                for example in result["examples"]:
                    example["qid"] = str(qids[example["row"]])
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"method": args.method, **result}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
