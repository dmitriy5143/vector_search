"""Offline comparison with a public SberQuAD project. See docs/frontier.md for scope."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import partition
from .evaluate import OUT, write
from .metrics import per_question

PROJECT = "DanilaLobanovv/rag-qa-ru"
REVISION = "d328e69cee91b9a1a186d5176e458c823f06e552"
SHA256 = {
    "reports/generation_samples.csv": "484e1b7a38b241e8598826837050c83c439a3b73a60b51493007d89be1003948",
    "reports/retrieval_metrics.json": "012fc72412511a0df1b3962235ee09d44b41948927cbf17d5c79c7964ac753d4",
    "src/rag.py": "33a603544746303c079e9cc47c7ae7a04328e4962ecfa95fdd004235f7762b4d",
    "src/eval_retrieval.py": "a819b015d8a5957fb877a3981659940ff5f846e996dda3d8d26bfcf5107de4ba",
    "src/eval_generation.py": "b5de3e8032c9aa2fdcba2f2a8fa092aad13881cdf05018cf0f751a191fd95ea6",
}
# First 30 questions in reports/generation_samples.csv, in their original order.
PREFIX = "ea31fde44aa09ec811ee9221e8bc9db1efc85c05482d4078028f4d0356584a77"
METRICS = ("Recall@1", "Recall@3", "Recall@5", "Recall@10", "MRR@10")
HYBRID = "Hybrid RRF (BM25 + Dense)"
PUBLISHED = {
    2000: {
        "BM25": (0.899, 0.9535, 0.9655, 0.9775, 0.9279),
        "Dense (multilingual-e5-small)": (0.806, 0.9175, 0.9415, 0.962, 0.8659),
        HYBRID: (0.9025, 0.9595, 0.9765, 0.988, 0.9333),
    },
    500: {
        HYBRID + " [subset 500]": (0.916, 0.964, 0.98, 0.99, 0.9429),
        HYBRID + " + rerank (bge-reranker-v2-m3) [subset 500]": (
            0.972,
            0.994,
            0.994,
            0.996,
            0.9823,
        ),
    },
}


def digest(values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()


def check_reference(root):
    """Optionally verify a separate checkout. Never execute third-party code."""
    for path, expected in SHA256.items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected reference file: {path}")
    with (root / "reports/generation_samples.csv").open(encoding="utf-8", newline="") as stream:
        assert digest([r["question"] for r in csv.DictReader(stream)]) == PREFIX
    results = json.loads((root / "reports/retrieval_metrics.json").read_text())
    for subset in PUBLISHED.values():
        for key, scores in subset.items():
            assert tuple(results[key][m] for m in METRICS) == scores


def scores(top, gold):
    per_query = per_question(top, gold)
    recall3 = (top[:, :3] == gold[:, None]).any(axis=1)
    columns = [
        per_query["hit1"],
        recall3,
        per_query["hit5"],
        per_query["hit10"],
        per_query["mrr10"],
    ]
    return {name: float(values.mean()) for name, values in zip(METRICS, columns, strict=True)}


def compare():
    docs, rows, gold = partition("validation")
    assert (len(docs), len(rows)) == (3971, 5036)
    # pandas.DataFrame.sample(random_state=42) uses the legacy RandomState.choice.
    selected = np.random.RandomState(42).choice(len(rows), 2000, replace=False)
    questions = [rows[i]["question"] for i in selected]
    assert digest(questions[:30]) == PREFIX
    with np.load(OUT / "retrieval_top10.npz") as top, np.load(OUT / "local_cascade.npz") as model:
        np.testing.assert_array_equal(top["qid"], [r["id"] for r in rows])
        np.testing.assert_array_equal(top["gold"], gold)
        ranks = {k: top[k] for k in ("stem", "e5", "rrf", "linear")}
        ranks["cascade"] = model["ordered"]
        depth = model["depth"]
    subsets = {}
    for size, published in PUBLISHED.items():
        ids = selected[:size]
        subsets[str(size)] = {
            "question_ids_sha256": digest([rows[i]["id"] for i in ids]),
            "published": {k: dict(zip(METRICS, v, strict=True)) for k, v in published.items()},
            "local": {k: scores(v[ids], gold[ids]) for k, v in ranks.items()},
            "local_bge_pairs": int(depth[ids].sum()),
            "local_bge_queries": int(np.count_nonzero(depth[ids])),
        }
    subsets["500"]["reference_bge_pairs_from_code"] = 20 * 500
    return {
        "source": f"https://github.com/{PROJECT}/tree/{REVISION}",
        "source_sha256": SHA256,
        "documents": len(docs),
        "split": "validation",
        "random_state": 42,
        "public_question_prefix_sha256": PREFIX,
        "subsets": subsets,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the saved comparison")
    parser.add_argument("--reference", type=Path, help="optional checkout of the pinned project")
    args = parser.parse_args()
    if args.reference:
        check_reference(args.reference)
    result = compare()
    if args.check:
        assert result == json.loads((OUT / "ods.json").read_text())
        print("Verified both retrieval subsets.")
    else:
        write("ods.json", result)
