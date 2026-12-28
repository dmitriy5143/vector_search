"""When Qwen and three short-context GDN models agree against the BGE leader.
No example text, gold label, ID or query group enters the choice.
"""

import numpy as np

from .gdn_xquad import probabilities
from .leader import promote
from .leader_eval import inputs
from .leader_infer import RUN

ORDERS = RUN / "rescue_orders.npz"


def choose(b, q, z=None, majority=False):
    b, q = np.asarray(b, dtype=float), np.asarray(q, dtype=float)
    if (
        b.ndim != 2
        or b.shape[1] != 5
        or q.shape != b.shape
        or not np.isfinite([b, q]).all()
        or (np.diff(b, axis=1) > 0).any()
    ):
        raise ValueError("Invalid aligned scores")
    pooled = (probabilities(b) + probabilities(q)).argmax(1)
    if z is None:
        return pooled
    z = np.asarray(z)
    if z.shape not in ((1, len(q), 5), (3, len(q), 5)) or not np.isfinite(z).all():
        raise ValueError("Invalid verifier scores")
    rival = q.argmax(1)
    votes = z[:, np.arange(len(q)), rival] > z[:, :, 0]
    agree = (votes.mean(0) > 0.5) if majority else votes.all(0)
    return np.where((pooled == 0) & agree, rival, pooled)


def all_choices(b, q, z):
    variants = {("linear" if k == "la" else k): choose(b, q, d) for k, d in z.items()}
    for i, d in enumerate(z["gdn"], 42):
        variants["seed" + str(i)] = choose(b, q, d[None])
    return {"control": choose(b, q), "majority": choose(b, q, z["gdn"], True), **variants}


def rankings(extra=False, mode="fresh"):
    wide, s, qids, rows, q, z, tokens, _ = inputs(extra)
    if mode != "fresh":
        if extra:
            raise ValueError("No second order for the 73 additional questions")
        if mode == "cpu":
            with np.load(RUN / "gdn_reading.npz") as cpu:
                np.testing.assert_array_equal(cpu["ids"], wide[rows, :5])
                np.testing.assert_array_equal(cpu["rows"], rows)
                z["gdn"] = cpu["document"]
        else:
            with np.load(RUN.parent / "xquad_length_llm.npz") as old:
                np.testing.assert_array_equal(old["rows"], rows)
                old_q = old["raw"].copy()
                old_q[:, 1] = old_q[:, 1, ::-1]
            clipped = np.maximum(old_q - old_q.max(2, keepdims=True), -12)
            q = {"earlier": old_q[:, 0], "reverse": old_q[:, 1], "balanced": clipped.mean(1)}[mode]
    b = s[rows, :5]
    picks = all_choices(b, q, z)
    ranks = {k: promote(wide, rows, c) for k, c in picks.items()}
    return {"qid": qids, **ranks}, (rows, wide, b, q, z, tokens)


def order_file(extra=False):
    return RUN / "rescue_extra_orders.npz" if extra else ORDERS


def write(extra=False, verify=False):
    data, _ = rankings(extra)
    if verify:
        with np.load(order_file(extra)) as old:
            np.testing.assert_equal(dict(old), data)
    else:
        np.savez_compressed(order_file(extra), **data)
    return data


if __name__ == "__main__":
    write()
