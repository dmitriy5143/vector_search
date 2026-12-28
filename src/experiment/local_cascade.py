"""Exploratory transfer of the frozen RusBEIR cascade to the smaller corpus."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .data import partition
from .evaluate import OUT, write
from .metrics import paired, per_question, qa_metrics
from .qa_cache import predict, sample


def reusable(queries):
    # A cross-encoder logit depends only on the exact question, passage and weights.
    from . import rusbeir
    from .benchmark import Copies

    docs, other, _ = rusbeir.load()
    assert queries == other
    docs = Copies(docs).docs
    cache = {}
    for filename in ("cascade_inputs.npz", "expansion.npz"):
        x = dict(np.load(OUT / filename))
        for j, i in enumerate(x["rows"]):
            ids = x["ids"][i if filename == "cascade_inputs.npz" else j]
            for d, score in zip(ids, x["logits"][j], strict=False):
                if np.isfinite(score):
                    cache[i, docs[d]] = score
    return cache


def rank(ids, blend, learned, logits, depth):
    result = np.empty_like(ids[:, :10])
    for i, k in enumerate(depth):
        if k == 0:
            order = np.argsort(-learned[i], kind="stable")
        else:
            adjustment = learned[i, :k] if k == 6 else 4 * blend[i, :k]
            first = np.argsort(-(logits[i, :k] + adjustment), kind="stable")
            order = np.r_[first, np.arange(k, 10)][:10]
        result[i] = ids[i, order]
    return result


def summarize(ordered, depth):
    reference = np.load(OUT / "retrieval_top10.npz")
    gold = reference["gold"]
    stats = per_question(ordered, gold)
    return {
        "n": len(gold),
        "metrics": {k: float(v.mean()) for k, v in stats.items()},
        "hit1_minus": {
            m: paired(stats["hit1"], reference[m][:, 0] == gold, gold)
            for m in ("legacy", "linear", "stem")
        },
        "pairs": int(depth.sum()),
        "depth": {str(k): int(sum(depth == k)) for k in (0, 6, 20, 50)},
    }


def predictions(docs, questions, reuse):
    import torch

    from .ask import AdaptiveSearch
    from .cascade import GAP, score_pairs
    from .expand import depths
    from .retrieval import scale, top

    search = AdaptiveSearch(docs, supervised=True)
    vectors = search.encoder.encode(questions, "query")
    parts = []
    for start in range(0, len(questions), 96):
        q = questions[start : start + 96]
        bm = search.lexical.score(q)[:, search.groups.first]
        de = vectors[start : start + 96] @ search.vectors.T
        mix = 0.6 * scale(bm, top(bm, 100)) + 0.4 * scale(de, top(de, 100))
        pool = top(mix, 50)
        shortlist = pool[:, :10]
        x = search.ranker.features(
            q, shortlist, np.take_along_axis(bm, shortlist, 1), np.take_along_axis(de, shortlist, 1)
        )
        with torch.inference_mode():
            learned = torch.stack([model(x) for model in search.ranker.models]).mean(0).numpy()
        parts.append((search.groups.first[pool], np.take_along_axis(mix, pool, 1), learned))
    ids, blend, learned = (np.vstack(a) for a in zip(*parts, strict=True))
    logits = np.full(ids.shape, np.nan, dtype=np.float32)
    depth = np.where(blend[:, 0] - blend[:, 1] < GAP, 6, 0)
    for lower in (0, 6):
        coords = []
        for i, k in enumerate(depth):
            for j in range(lower, k):
                hit = reuse.get((i, docs[ids[i, j]]))
                if hit is None:
                    coords.append((i, j))
                else:
                    logits[i, j] = hit
        print("Additional BGE pairs", len(coords), flush=True)
        if coords:
            logits[tuple(zip(*coords, strict=True))] = score_pairs(
                [(questions[i], docs[ids[i, j]]) for i, j in coords]
            )
        if lower == 0:
            depth[depth > 0] = depths(logits[depth > 0, :6])
    return ids, blend, learned, logits, depth


def run():
    docs, examples, _ = partition("validation")
    questions = [row["question"] for row in examples]
    ids, blend, learned, logits, depth = predictions(docs, questions, reusable(questions))
    ordered = rank(ids, blend, learned, logits, depth)
    stats = summarize(ordered, depth)
    print(stats)
    write("local_cascade.json", stats)
    np.savez_compressed(
        OUT / "local_cascade.npz",
        ordered=ordered.astype(np.int16),
        ids=ids.astype(np.int16),
        blend=blend,
        learned=learned,
        logits=logits,
        depth=depth,
    )


def answer(archive=False):
    from .choice import check_selected
    from .reader import QwenReader
    from .select_reader import check_model

    reader = QwenReader()
    check_model(reader)
    if archive:
        if reader.model != "qwen3.6-27b":
            raise ValueError("The archived comparison requires the Qwen3.6 server")
    else:
        check_selected(reader.model)
    docs, questions, gold = partition("validation")
    ids = sample(len(gold))
    selected = np.load(OUT / "local_cascade.npz")["ordered"][:, 0]

    def single(i):
        d = int(selected[i])
        q = questions[i]
        text = predict(q["question"], docs[d])["answer"]
        em, f1 = qa_metrics(text, q["answers"]["text"])
        return {
            "id": q["id"],
            "doc": d,
            "start": docs[d].index(text) if text else -1,
            "length": len(text),
            "em": em,
            "f1": f1,
        }

    with ThreadPoolExecutor(4) as pool:
        records = list(pool.map(single, ids))
    stats = {key: float(np.mean([x[key] for x in records])) for key in ("em", "f1")}
    stats.update(
        hit1=float(np.mean(selected[ids] == gold[ids])),
        abstain=sum(x["start"] == -1 for x in records),
    )
    print(stats)
    write(
        "qwen36/local_cascade_qa.json" if archive else "local_cascade_qa.json",
        {"model": reader.model, "n": len(records), "metrics": stats, "records": records},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa", action="store_true", help="read the saved top passages only")
    parser.add_argument(
        "--archive36", action="store_true", help="save adaptive QA for the previous reader"
    )
    args = parser.parse_args()
    if args.qa or args.archive36:
        answer(args.archive36)
    else:
        run()
