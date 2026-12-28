"""Re-score the released rankings independently of the experiment code."""

import csv
import json
from collections import defaultdict
from math import fsum, log2
from pathlib import Path

import numpy as np
import pytest

from src.experiment.rusbeir import ndcg10, ranks_from_top, trec_order

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "rusbeir"


def test_id_order_and_cutoff():
    assert trec_order(12).tolist() == [9, 8, 7, 6, 5, 4, 3, 2, 11, 10, 1, 0]
    ranks = ranks_from_top([[9, 10], [10, 9], [9, 10]], [10, 10, 5])
    assert ranks.tolist() == [2, 1, 0]
    assert ndcg10([*ranks, 10, 11]) == pytest.approx((1 / log2(3) + 1 + 1 / log2(11)) / 5)
    with pytest.raises(ValueError, match="Duplicate"):
        ranks_from_top([[4, 4]], [4])


@pytest.fixture(scope="module")
def released():
    folder = ROOT / "results"
    summary = json.loads((folder / "rusbeir.json").read_text(encoding="utf-8"))
    with np.load(folder / "rusbeir_top10.npz", allow_pickle=False) as archive:
        arrays = dict(archive)
    return arrays, summary


def reference_scores(top, gold):
    """Single binary positive. The list is truncated at rank ten in the archive."""
    ranks = [
        row.index(target) + 1 if target in row else 0 for row, target in zip(top, gold, strict=True)
    ]
    return (
        fsum(1 / log2(r + 1) for r in ranks if r) / len(ranks),
        (len(ranks) - ranks.count(0)) / len(ranks),
        ranks.count(1) / len(ranks),
    )


def test_released_id_scores(released):
    arrays, summary = released
    methods = summary["methods"]
    assert {"stem", "e5", "rrf", "blend"} <= methods.keys()
    assert arrays.keys() == {"qid", "gold", *methods, *(name + "_text" for name in methods)}
    np.testing.assert_array_equal(arrays["qid"], np.arange(45428, 50464))
    gold = arrays["gold"]
    assert gold.shape == (5036,) and len(set(gold)) == 3971
    for name, a in arrays.items():
        assert a.dtype.kind in "iu"
        if name != "qid":
            assert a.min() >= 0 and a.max() < 17474
        if name not in ("qid", "gold"):
            assert a.shape == (5036, 10)
            assert all(len(set(row)) == 10 for row in a.tolist())
    for name, scores in methods.items():
        ndcg, hit, _ = reference_scores(arrays[name].tolist(), gold.tolist())
        assert ndcg == pytest.approx(scores["ndcg10"], abs=1e-12), name
        assert hit == pytest.approx(scores["hit10"], abs=1e-12), name


def test_released_against_original_qrels_and_texts(released):
    """Cache-only verification. Never silently download the corpus in pytest."""
    if not all((CACHE / f).is_file() for f in ("corpus.jsonl", "validation.tsv")):
        pytest.skip("Run python -m src.experiment.rusbeir to verify qrels and exact texts")
    arrays, summary = released
    with (CACHE / "validation.tsv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert len(rows) == 5036 and all(int(row["score"]) == 1 for row in rows)
    np.testing.assert_array_equal(arrays["qid"], [int(row["query-id"]) for row in rows])
    np.testing.assert_array_equal(arrays["gold"], [int(row["corpus-id"]) for row in rows])

    with (CACHE / "corpus.jsonl").open(encoding="utf-8") as f:
        docs = {row["_id"]: row["text"] for row in map(json.loads, f)}
    copies = defaultdict(list)
    for i in sorted(docs, key=str, reverse=True):
        copies[docs[i]].append(i)
    assert len(docs) == summary["corpus"]["documents"] == 17474
    assert len(copies) == summary["corpus"]["distinct_texts"] == 13489
    gold = [docs[i] for i in arrays["gold"]]
    assert len(set(gold)) == 3971
    assert sum(len(copies[text]) == 2 for text in gold) == 5028
    assert sum(len(copies[text]) == 3 for text in gold) == 8

    for name, scores in summary["methods"].items():
        representatives = arrays[name + "_text"].tolist()
        unique = [[docs[i] for i in row] for row in representatives]
        for texts, reps, top in zip(unique, representatives, arrays[name].tolist(), strict=True):
            assert len(set(texts)) == 10
            assert reps == [copies[t][0] for t in texts]
            assert top == [i for t in texts for i in copies[t]][:10], name
        ndcg, _, hit1 = reference_scores(unique, gold)
        assert ndcg == pytest.approx(scores["text_ndcg10"], abs=1e-12), name
        assert hit1 == pytest.approx(scores["text_hit1"], abs=1e-12), name
