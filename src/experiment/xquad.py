"""One external transfer test with frozen SberQuAD models and thresholds."""

import argparse
import hashlib
import json

import numpy as np
import requests

from .data import CACHE, canonical, rows
from .evaluate import OUT, write
from .metrics import paired, per_question

REV = "7d30520c717524000f0d9d2f9c10a069acd9d285"
URL = f"https://raw.githubusercontent.com/google-deepmind/xquad/{REV}/xquad.ru.json"
SHA = "208d5b1aa154c52b1b5c5eda16281e455e8fd198cdb9af3f469f0d6037d973bf"


def corpus():
    path = CACHE / "xquad.ru.json"
    if not path.exists():
        r = requests.get(URL, timeout=90)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != SHA:
            raise ValueError("Unexpected XQuAD revision")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("XQuAD checksum mismatch")
    examples = []
    for article in json.loads(raw)["data"]:
        for p in article["paragraphs"]:
            for q in p["qas"]:
                answers = {k: [a[k] for a in q["answers"]] for k in ("text", "answer_start")}
                examples.append(
                    {
                        "context": p["context"],
                        "question": q["question"],
                        "answers": answers,
                        "id": q["id"],
                    }
                )
    docs = sorted({x["context"] for x in examples})
    lookup = {d: i for i, d in enumerate(docs)}
    return docs, examples, np.array([lookup[x["context"]] for x in examples])


def overlap(examples):
    source = rows("train") + rows("validation")
    return {
        k: len({canonical(x[k]) for x in examples} & {canonical(x[k]) for x in source})
        for k in ("context", "question")
    }


def summarize(data):
    from .cascade import GAP
    from .expand import depths
    from .local_cascade import rank

    gold = data["gold"]
    ids, blend, learned, logits = (data[k] for k in ("ids", "scores", "learned", "logits"))
    depth = np.where(blend[:, 0] - blend[:, 1] < GAP, depths(logits[:, :6]), 0)
    np.testing.assert_array_equal(np.isfinite(logits), np.arange(50)[None, :] < depth[:, None])
    orders = {k: data[k] for k in ("legacy", "stem", "e5", "rrf", "linear", "blend")}
    orders["adaptive"] = rank(ids, blend, learned, logits, depth)
    metrics = {}
    for key, order in orders.items():
        assert order.shape == (1190, 10) and np.all((0 <= order) & (order < 240))
        assert np.all(np.diff(np.sort(order, axis=1), axis=1) > 0)
        metrics[key] = {k: float(v.mean()) for k, v in per_question(order, gold).items()}
    return {
        "source": URL,
        "sha256": SHA,
        "questions": len(gold),
        "docs": len(np.unique(gold)),
        "pairs": int(depth.sum()),
        "methods": metrics,
        "adaptive_minus": {
            k: paired(orders["adaptive"][:, 0] == gold, orders[k][:, 0] == gold, gold)
            for k in ("legacy", "linear", "blend", "stem")
        },
    }


def verify(with_text=False):
    from .verify import read

    with np.load(OUT / "xquad.npz") as data:
        if with_text:
            _, examples, gold = corpus()
            np.testing.assert_array_equal(gold, data["gold"])
            np.testing.assert_array_equal([x["id"] for x in examples], data["qid"])
            assert overlap(examples) == read("xquad.json")["sberquad_overlap"]
        saved = read("xquad.json")
        saved.pop("sberquad_overlap")
        assert summarize(data) == saved


def run():
    import torch

    from src.reranker.linear import LinearReranker

    from .encoder import Encoder
    from .legacy import fuse, infer, old_sparse
    from .local_cascade import predictions
    from .retrieval import HybridIndex

    docs, examples, gold = corpus()
    torch.set_num_threads(3)
    questions = [row["question"] for row in examples]
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    vec = infer(docs + questions, "dense", device)
    legacy = fuse(vec[len(docs) :] @ vec[: len(docs)].T, old_sparse(docs, questions))[:, :10]
    index = HybridIndex(docs, Encoder(), raw=False)
    parts = list(index.batches(questions))
    methods = {k: np.vstack([b[0][k] for b in parts]) for k in parts[0][0]}
    linear = LinearReranker(docs).rank(
        questions, methods["rrf"], *[np.vstack([b[j] for b in parts]) for j in (1, 2)]
    )
    ids, scores, learned, logits, _ = predictions(docs, questions, {})
    result = dict(
        qid=[x["id"] for x in examples],
        gold=gold,
        legacy=legacy,
        linear=linear,
        ids=ids,
        scores=scores,
        learned=learned,
        logits=logits,
        **methods,
    )
    summary = summarize(result)
    summary["sberquad_overlap"] = overlap(examples)
    np.savez_compressed(OUT / "xquad.npz", **result)
    write("xquad.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--with-text", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.with_text)
    else:
        run()
