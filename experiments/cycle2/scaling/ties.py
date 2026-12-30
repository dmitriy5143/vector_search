"""Worst and best attainable accuracy inside the per-query FP32 tie set."""

import json

import torch

from . import run
from .portable import TIE_ATOL


def bounds(scores, labels):
    gap = scores.amax(-1, True) - scores
    near = gap <= TIE_ATOL
    ambiguous = near.sum(-1) > 1
    reachable = near.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return {
        "queries": labels.numel(),
        "exact_ties": int(((gap == 0).sum(-1) > 1).sum()),
        "within_atol": int(ambiguous.sum()),
        "minimum": int((reachable & ~ambiguous).sum()),
        "argmax": int((scores.argmax(-1) == labels).sum()),
        "maximum": int(reachable.sum()),
    }


def audit():
    rows = []
    for n in run.LENGTHS:
        d = run.evaluation_batch(n, "overwrite")
        s = run.write(d.pairs, "attention", None, run.initial(d.pairs, "attention"))
        z = run.read(s, d.queries, "attention", n)
        rows.append({"length": n, **bounds(z, d.labels)})
    return {"atol": TIE_ATOL, "rows": rows}


if __name__ == "__main__":
    torch.set_num_threads(2)
    print(json.dumps(audit(), indent=2))
