"""Exploratory experiment: widen retrieval only when all six BGE scores are low."""

import json

import numpy as np

from . import rusbeir
from .benchmark import Copies
from .cascade import score_pairs
from .encoder import Encoder
from .evaluate import OUT, write
from .metrics import paired, per_question
from .retrieval import BM25, scale, top


def depths(logits):
    confidence = logits.max(1)
    return np.where(confidence < 0, 50, np.where(confidence < 2, 20, 6))


def extend(docs, queries, copies, initial):
    extra = depths(initial["logits"])
    selected = np.flatnonzero(extra > 6)
    rows = initial["rows"][selected]
    q = [queries[i] for i in rows]
    encoder = Encoder()
    lex = BM25(docs).score(q)[:, copies.first]
    sem = encoder.encode(q, "query") @ encoder.encode(copies.docs, "passage").T
    fused = 0.6 * scale(lex, top(lex, 100)) + 0.4 * scale(sem, top(sem, 100))
    ids = top(fused, 50)
    # Anchor the short list even if floating-point roundoff changes borderline ties.
    for i, row in enumerate(rows):
        prefix = initial["ids"][row, :6].tolist()
        ids[i] = list(dict.fromkeys(prefix + ids[i].tolist()))[:50]
    scores = np.take_along_axis(fused, ids, 1)
    scores[:, :6] = initial["scores"][rows, :6]
    limits = extra[selected]
    candidates = [(i, j) for i, k in enumerate(limits) for j in range(6, k)]
    texts = [(q[i], copies.docs[ids[i, j]]) for i, j in candidates]
    logits = np.full((len(ids), 50), -np.inf, dtype=np.float32)
    logits[:, :6] = initial["logits"][selected]
    if texts:
        logits[tuple(zip(*candidates, strict=False))] = score_pairs(texts)
    return {
        "rows": rows,
        "ids": ids.astype(np.int32),
        "logits": logits,
        "scores": scores,
        "limits": limits,
    }


def expanded_top(base, copies, inputs):
    order = top(inputs["logits"] + 4 * inputs["scores"], 10)
    result = base.copy()
    result[inputs["rows"]] = copies.first[np.take_along_axis(inputs["ids"], order, axis=1)]
    return result


def main():
    docs, queries, gold = rusbeir.load()
    gold = np.array(gold)
    copies = Copies(docs)
    with np.load(OUT / "cascade_inputs.npz") as initial:
        inputs = extend(docs, queries, copies, initial)
    np.savez_compressed(OUT / "expansion.npz", **inputs)
    arrays = dict(np.load(OUT / "rusbeir_top10.npz"))
    summary = json.loads((OUT / "rusbeir.json").read_text())
    aux = json.loads((OUT / "rusbeir_analysis.json").read_text())
    for name in ("cascade", "joint"):
        method = "expanded" if name == "cascade" else "joint_expanded"
        ranking = expanded_top(arrays[name + "_text"], copies, inputs)
        ids = copies.inverse[ranking]
        arrays[method + "_text"] = ranking
        arrays[method] = copies.expand(ids).astype(np.int32)
        score = per_question(arrays[method], gold)
        text = per_question(ids, copies.inverse[gold])
        summary["methods"][method] = {
            "ndcg10": float(score["ndcg10"].mean()),
            "hit10": float(score["hit10"].mean()),
            "text_hit1": float(text["hit1"].mean()),
            "text_ndcg10": float(text["ndcg10"].mean()),
        }
        ref = per_question(arrays[name], gold)["ndcg10"]
        aux[method + "_minus_" + name] = paired(score["ndcg10"], ref, gold)
        print(method, summary["methods"][method], aux[method + "_minus_" + name])
    summary["expansion"] = {
        "counts": {str(limit): int((inputs["limits"] == limit).sum()) for limit in [20, 50]},
        "extra_pairs": int((inputs["limits"] - 6).sum()),
    }
    write("rusbeir.json", summary)
    write("rusbeir_analysis.json", aux)
    np.savez_compressed(OUT / "rusbeir_top10.npz", **arrays)


if __name__ == "__main__":
    main()
