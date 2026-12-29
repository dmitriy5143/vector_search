"""Small counterexamples and exact offline replay for MultiQ."""

import json

import numpy as np
import pytest

from scripts import multiq


def test_corpus_order_and_duplicates():
    def row(a, b):
        return {"inputs": {"text": a, "support_text": b, "question": "Q"}}

    rows = [row("Ёж", "Лес"), row(" еж ", "Озеро")]
    docs, _, gold = multiq.corpus(rows)
    reverse, _, flipped = multiq.corpus(rows[::-1])
    assert len(docs) == 3 and docs == reverse
    assert gold[0, 0] == gold[1, 0]
    np.testing.assert_array_equal(gold, flipped[::-1])
    with pytest.raises(ValueError):
        multiq.corpus([row("Ёж", "еж")])


def test_graph_permutation_exclusions_and_no_self_loops():
    docs = ["Тверь город", "Тверь река", "Пермь край"]
    index = multiq.named_index(docs)
    base = np.array([[1.0, 0.0, 0.0]])
    seeds = [[0]]
    direct = multiq.transfer(base, seeds, index, [set()], np.arange(3))
    assert direct[0, 1] > 0 and direct[0, 2] == 0 and direct[0, 0] == 1
    shifted = multiq.transfer(base, seeds, index, [set()], np.array([0, 2, 1]))
    np.testing.assert_allclose(shifted, direct[:, [0, 2, 1]])
    excluded = [{index[0][0][0]}]
    np.testing.assert_array_equal(multiq.transfer(base, seeds, index, excluded, np.arange(3)), base)
    assert not any(multiq.named_index(["Тверь"] * 13))


def test_feedback_removes_query_and_anchor():
    docs = ["Город Волга", "Город", "Волга"]
    feedback = multiq.feedback_scores(docs, ["Город", "Город Волга"], np.array([0, 0]))
    np.testing.assert_allclose(feedback, [[0, 0, 1], [0, 0, 0]])


def test_detection_and_grouped_bootstrap():
    assert multiq.near_duplicates(
        ["Один два три четыре пять шесть", "один два три четыре пять шесть семь"]
    ) == [(0, 1)]
    delta = np.array([1.0, 1.0, -1.0, -1.0])[:, None, None]
    ci = multiq.confidence(delta, [0, 0, 0, 0], samples=25)
    np.testing.assert_array_equal(ci, np.zeros_like(ci))


def test_metrics_distinguish_partial_hits():
    gold = np.array([[1, 2], [4, 9], [7, 10]])
    top = np.tile(np.arange(10), (3, 1))
    np.testing.assert_array_equal(
        multiq.indicators(top, gold),
        [[True, True, True], [False, True, True], [False, False, False]],
    )


def test_replay_metrics_and_candidate_bounds():
    with np.load(multiq.REPLAY, allow_pickle=False) as data:
        summary = multiq.summary(**data)
        assert summary == json.loads(multiq.REPORT.read_text())
        assert (summary["n"], summary["n_docs"]) == (1056, 1825)
        for method in ["hybrid", "graph"]:
            ids = data["top"][0, multiq.METHODS.index(method), :, :5]
            assert (ids[..., None] == data["pools"][1, :, None, :]).any(-1).all()
        assert summary["candidate_coverage"]["both_expanded"] >= 252
        top = data["top"].copy()
        top[..., 0] = top[..., 1]
        with pytest.raises(ValueError):
            multiq.summary(**{**data, "top": top})
