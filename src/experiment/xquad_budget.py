"""Sensitivity to fixed reranking depth. No parameter tuning on XQuAD."""

import argparse

import numpy as np

from .cascade import GAP, score_pairs
from .evaluate import OUT, write
from .expand import depths
from .local_cascade import rank
from .metrics import paired, per_question
from .verify import read
from .xquad import corpus


def orders(data, full):
    ids, blend, learned, logits = [data[k] for k in ("ids", "scores", "learned", "logits")]
    depth = np.where(blend[:, 0] - blend[:, 1] < GAP, depths(logits[:, :6]), 0)
    mask = np.isfinite(logits[:, :20])
    assert full.shape == (len(ids), 20) and np.isfinite(full).all()
    np.testing.assert_array_equal(full[mask], logits[:, :20][mask])
    runs = {"adaptive": rank(ids, blend, learned, logits, depth)}
    for k in (5, 6, 20):
        for mode, extra in [
            ("plain", 0),
            ("fusion", 4 * blend[:, :k] if k == 20 else learned[:, :k]),
        ]:
            result = ids[:, :10].copy()
            indices = np.argsort(-(full[:, :k] + extra), axis=1, kind="stable")[:, :10]
            result[:, : min(10, k)] = np.take_along_axis(ids, indices, 1)
            runs[f"{mode}_{k}"] = result
    return runs


def summarize(full):
    data = dict(np.load(OUT / "xquad.npz"))
    gold = data["gold"]
    runs = orders(data, full)
    base = per_question(runs["adaptive"], gold)
    report = {}
    for key, order in runs.items():
        stats = per_question(order, gold)
        report[key] = {k: float(v.mean()) for k, v in stats.items()}
        report[key]["pairs"] = (
            len(order) * int(key.split("_")[1])
            if key != "adaptive"
            else int(np.isfinite(data["logits"]).sum())
        )
        report[key]["adaptive_minus_ndcg10"] = paired(base["ndcg10"], stats["ndcg10"], gold)
    return report


def run():
    data = np.load(OUT / "xquad.npz")
    docs, examples, gold = corpus()
    np.testing.assert_array_equal(data["gold"], gold)
    np.testing.assert_array_equal(data["qid"], [q["id"] for q in examples])
    logits = data["logits"][:, :20].copy()
    i, j = np.where(~np.isfinite(logits))
    logits[i, j] = score_pairs(
        [(examples[a]["question"], docs[data["ids"][a, b]]) for a, b in zip(i, j, strict=True)]
    )
    result = summarize(logits)
    np.save(OUT / "xquad_budget.npy", logits)
    write("xquad_budget.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    if parser.parse_args().verify:
        assert summarize(np.load(OUT / "xquad_budget.npy")) == read("xquad_budget.json")
    else:
        run()
