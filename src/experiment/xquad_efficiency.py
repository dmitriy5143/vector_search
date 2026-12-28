"""Simulate two early exits with frozen, identical passage scores and prompts.

These variants are secondary controls. The main method never changes.
"""

import argparse

import numpy as np

from scripts.xquad_infer import STAGE, validate_stage

from . import xquad_listwise as lw
from .cascade import GAP
from .evaluate import OUT, write
from .local_cascade import rank
from .metrics import per_question
from .verify import read

FILENAME = "xquad_efficiency.json"


def routes(blend, first):
    """Decide on 0, 6, 20 or 50 pairs using only Blend and the first six BGE scores."""
    if first.shape != (len(blend), 6) or not np.isfinite(first).all():
        raise ValueError("Expected first six scores")
    use = blend[:, 0] - blend[:, 1] < GAP
    six = np.sort(first, axis=1)[:, ::-1]
    stop = (six[:, 0] >= 2) & (six[:, 0] - six[:, 1] >= lw.MARGIN)
    return np.where(use, np.where(stop, 6, np.where(six[:, 0] < 0, 50, 20)), 0)


def simulate(ids, blend, logits, learned, calls, early_pairs, early_model):
    validate_stage(blend, logits)
    base, scores, rows = lw.prepare(ids, logits[:, :20], logits)
    np.testing.assert_array_equal(rows, calls["rows"])
    depth = routes(blend, logits[:, :6]) if early_pairs else np.isfinite(logits).sum(1)
    active = depth >= 20
    output = base.copy()
    if not active.all():
        rest = ~active
        output[rest] = rank(ids[rest], blend[rest], learned[rest], logits[rest, :6], depth[rest])
    # Never consult the second token distribution for the decision to stop.
    first = np.flatnonzero(active[rows])
    forward = calls["raw"][first, 0, :]
    both = first[np.argmax(forward, axis=1) != 0] if early_model else first
    chosen = rows[both]
    selected = lw.rerank(base, scores, chosen, calls["raw"][both])["primary"]
    output[chosen] = selected[chosen]
    tokens = calls["tokens"].reshape(-1, 2)
    costs = {
        "pairs": int(depth.sum()),
        "expanded": int(active.sum()),
        "forward_calls": len(first),
        "reverse_calls": len(both),
        "prompts": len(first) + len(both),
        "input_tokens": int(tokens[first, 0].sum() + tokens[both, 1].sum()),
    }
    return output, costs


def evaluate():
    with np.load(STAGE) as s, np.load(lw.TARGET) as calls, np.load(OUT / "xquad.npz") as x:
        table = {}
        for name, ep, em in [
            ("primary", False, False),
            ("early_bge", True, False),
            ("early_qwen", False, True),
            ("both", True, True),
        ]:
            top, costs = simulate(s["ids"], s["scores"], s["logits"], x["learned"], calls, ep, em)
            if name == "primary":
                np.testing.assert_array_equal(top, calls["primary"])
            m = per_question(top, x["gold"])
            table[name] = {
                **costs,
                **{k: float(v.mean()) for k, v in m.items()},
                "correct": int(m["hit1"].sum()),
                "top1_changes_vs_primary": int((top[:, 0] != calls["primary"][:, 0]).sum()),
            }
        return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    table = evaluate()
    if p.parse_args().verify:
        assert read(FILENAME) == table
    else:
        write(FILENAME, table)
    for k, v in table.items():
        print(k, v)
