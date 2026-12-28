"""Frozen external retriever and reranker controls on the Russian XQuAD passages."""

import argparse

import numpy as np

from . import frontier_rank, harrier, xquad
from .cascade import GAP
from .evaluate import OUT, write
from .expand import depths
from .local_cascade import rank
from .metrics import paired, per_question
from .retrieval import top
from .verify import read


def summarize(controls):
    d = dict(np.load(OUT / "xquad.npz"))
    gold = d["gold"]
    rows = controls["rows"]
    depth = np.where(d["scores"][:, 0] - d["scores"][:, 1] < GAP, depths(d["logits"][:, :6]), 0)
    np.testing.assert_array_equal(rows, np.flatnonzero(depth))
    methods = {
        "harrier": controls["harrier"],
        "adaptive": rank(d["ids"], d["scores"], d["learned"], d["logits"], depth),
    }
    for k, logits in (("BGE", d["logits"][rows, :6]), ("Yuanbao", controls["logits"])):
        assert logits.shape == (len(rows), 6) and np.isfinite(logits).all()
        methods[k] = frontier_rank.rankings(d, rows, logits)
        methods[k + "+linear"] = frontier_rank.rankings(d, rows, logits, True)
    result = {"pairs_6": len(rows) * 6, "methods": {}}
    for key, order in methods.items():
        assert order.shape == (1190, 10) and np.all((0 <= order) & (order < 240))
        assert np.all(np.diff(np.sort(order, axis=1), axis=1) > 0)
        values = per_question(order, gold)
        result["methods"][key] = {k: float(v.mean()) for k, v in values.items()}
        result["methods"][key]["adaptive_minus_hit1"] = paired(
            methods["adaptive"][:, 0] == gold, values["hit1"], gold
        )
    return result


def embed(docs, questions):
    model, tokenizer, prompt = harrier.load_model()
    q = harrier.encode([prompt + x for x in questions], model, tokenizer)
    d = harrier.encode(docs, model, tokenizer)
    return top(q @ d.T, 10)


def run():
    docs, examples, gold = xquad.corpus()
    qs = [x["question"] for x in examples]
    chosen = embed(docs, qs)
    data = np.load(OUT / "xquad.npz")
    np.testing.assert_array_equal(gold, data["gold"])
    rows = np.flatnonzero(np.isfinite(data["logits"][:, 0]))
    pairs = [(qs[i], docs[d]) for i in rows for d in data["ids"][i, :6]]
    frontier_rank.download()
    logits, sizes = frontier_rank.score(pairs)
    inputs = {"harrier": chosen, "rows": rows, "logits": logits.reshape(-1, 6), "sizes": sizes}
    summary = summarize(inputs)
    np.savez_compressed(OUT / "xquad_controls.npz", **inputs)
    write("xquad_controls.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    if parser.parse_args().verify:
        assert summarize(np.load(OUT / "xquad_controls.npz")) == read("xquad_controls.json")
    else:
        run()
