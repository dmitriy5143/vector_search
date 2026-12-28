"""Pair selection, reversal and replay. Network access is forbidden in every test."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import requests

from src.effdl import gdn_pairs as pairs


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("A pairwise test attempted a network request")

    monkeypatch.setattr(requests.Session, "request", deny)


def test_tied_support_keeps_row_and_candidate_order_and_excludes_the_current_winner():
    wide = np.arange(60).reshape(6, 10)
    scores = np.full((6, 10), 1e5)
    first = wide[:, 0].copy()
    first[4] = wide[4, 3]
    rows = np.array([4, 1, 3])
    found = pairs.choose(wide, scores, first, rows, n=2)
    np.testing.assert_array_equal(found, [[4, 43, 40], [1, 10, 11]])
    assert pairs.choose(wide, scores, first, rows, n=0).shape == (0, 3)
    assert pairs.choose(wide, scores, first, rows[:0]).shape == (0, 3)


def test_choose_uses_mean_probabilities_and_global_query_indices():
    wide = np.arange(60).reshape(6, 10)
    scores = np.zeros((6, 10))
    scores[4, 0] = 10.0
    rows = np.array([4, 1])
    first = wide[:, 0].copy()
    # One overconfident seed votes for slot 4, two seeds vote for slot 2.
    gdn = np.zeros((3, 2, 5))
    gdn[0, 1, 4] = 10000
    gdn[1:, 1, 2] = 100
    chosen = pairs.choose(wide, scores, first, rows, gdn, n=1)
    np.testing.assert_array_equal(chosen, [[1, 10, 12]])
    np.testing.assert_array_equal(pairs.choose(wide, scores, first, rows, n=1), [[1, 10, 11]])
    with pytest.raises(ValueError):
        pairs.choose(wide, scores, first, rows, gdn[:2])
    first[1] = wide[1, 5]
    with pytest.raises(ValueError):
        pairs.choose(wide, scores, first, rows)


def test_only_strict_agreement_in_both_display_orders_can_replace():
    wide = np.arange(60).reshape(6, 10)
    initial = wide.copy()
    initial[0, :5] = [3, 0, 1, 2, 4]
    # Row 4 was routed but not challenged. Row 5 was never routed.
    initial[4, :5] = [42, 40, 41, 43, 44]
    group = np.array([[0, 3, 2], [1, 10, 11], [2, 20, 22], [3, 30, 31]])
    raw = np.array(
        [
            [[-2, -1], [-1, -2]],  # wins both orders
            [[-2, -1], [-2, -1]],  # always chooses the second displayed item
            [[0, 0], [0, -1]],  # tie on the first prompt
            [[-1, 0], [0, 0]],  # tie after reversing
        ],
        dtype=float,
    )
    order, wins = pairs.decision(wide, initial, np.arange(5), group, raw)
    np.testing.assert_array_equal(wins, [True, False, False, False])
    np.testing.assert_array_equal(order[0], [2, 0, 1, 3, 4, 5, 6, 7, 8, 9])
    np.testing.assert_array_equal(order[1:], initial[1:])
    np.testing.assert_array_equal(order[:, 5:], wide[:, 5:])
    np.testing.assert_array_equal(wide, np.arange(60).reshape(6, 10))
    assert initial[0, 0] == 3
    unchanged, no_wins = pairs.decision(wide, initial, np.arange(5), group[:0], raw[:0])
    np.testing.assert_array_equal(unchanged, initial)
    assert no_wins.shape == (0,)
    with pytest.raises(ValueError):
        pairs.decision(wide, initial, np.arange(5), group, raw[:, :1])
    raw[1, 0, 1] = np.nan
    with pytest.raises(ValueError):
        pairs.decision(wide, initial, np.arange(5), group, raw)


@pytest.mark.parametrize("valid", [True, False])
def test_pair_request_cache_keys_and_score_alignment(monkeypatch, tmp_path, valid):
    docs = ["первый абзац", "второй абзац"]
    queries = ["вопрос?"]
    qids = ["id1"]
    both = np.array([[0, 0, 1]])
    monkeypatch.setattr(pairs, "FILE", tmp_path / "pairs.npz")
    monkeypatch.setattr(pairs, "sources", lambda: (docs, [], queries, qids))
    monkeypatch.setattr(pairs, "plan", lambda: (None, None, None, None, both, None, qids))
    monkeypatch.setattr(pairs.lw, "QwenReader", lambda: SimpleNamespace(base="mock://local"))
    monkeypatch.setattr(pairs, "check_model", lambda srv: None)

    def fake_post(url, *, json, timeout, allow_redirects):
        assert url == "mock://local/chat/completions" and not allow_redirects
        assert json["max_tokens"] == 1 and json["cache_prompt"] is False
        assert json["chat_template_kwargs"]["enable_thinking"] is False
        normal = "[1] первый абзац" in json["messages"][1]["content"]
        digit = ("2" if normal else "1") if valid else "3"
        tokens = [{"token": digit, "logprob": -0.1}, {"token": "?", "logprob": -8.0}]
        data = {
            "choices": [{"logprobs": {"content": [{"top_logprobs": tokens}]}}],
            "usage": {"prompt_tokens": 35 if normal else 30},
        }
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: data)

    monkeypatch.setattr(pairs.requests, "post", fake_post)
    if not valid:
        with pytest.raises(ValueError, match="digit"):
            pairs.run()
        assert not pairs.FILE.exists()
        return
    pairs.run()
    expected = [
        pairs.lw.cache_key(pairs.body(queries[0], docs[u], docs[v])) for u, v in ((0, 1), (1, 0))
    ]
    assert expected[0] != expected[1]
    with np.load(pairs.FILE, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["pairs"], both)
        np.testing.assert_array_equal(data["keys"], expected)
        np.testing.assert_array_equal(data["observed"], [[[False, True], [True, False]]])
        np.testing.assert_allclose(data["raw"], [[[-8.0, -0.1], [-0.1, -8.0]]])
        np.testing.assert_array_equal(data["tokens"], [[35, 30]])


@pytest.mark.skipif(not (pairs.RUN / "compact_1190.npz").is_file(), reason="fresh runs absent")
def test_saved_pair_plan_reuses_shared_ordered_triples():
    wide, initial, rows, choices, both, cost, qids = pairs.plan()
    assert wide.shape == initial.shape == (len(qids), 10)
    assert len(rows) == 93 and cost > 0
    assert set(choices) == {"bge", "gdn"}
    for group in choices.values():
        idx, leader, rival = group.T
        assert len(np.unique(idx)) == len(group) == 16
        assert np.isin(idx, rows).all() and (leader != rival).all()
        np.testing.assert_array_equal(initial[idx, 0], leader)
        assert (wide[idx, :5] == rival[:, None]).any(axis=1).all()
    union = set(map(tuple, choices["bge"])) | set(map(tuple, choices["gdn"]))
    assert len(union) == len(both) == 20 and set(map(tuple, both)) == union


@pytest.mark.skipif(not pairs.REPORT.is_file(), reason="pairwise report not yet published")
def test_saved_pair_decisions_metrics_and_trec():
    local = all(
        Path(".cache/rus-xquad", f"{name}.jsonl").is_file() for name in ("queries", "corpus")
    )
    report = pairs.evaluate(verify=True, with_text=local)
    with np.load(pairs.FILE, allow_pickle=False) as data:
        assert data["tokens"].shape == (len(data["pairs"]), 2)
        assert np.all(data["tokens"] > 0)
        assert data["observed"].any(axis=-1).all()
        assert report["unique_calls"] == 2 * len(data["pairs"]) == 40
    methods = report["methods"]
    assert methods["start"]["calls"] == 61
    for name in ("gdn", "bge"):
        assert methods[name]["calls"] == 93
        assert methods[name]["tokens"] > report["start_tokens"]
        assert 0 <= methods[name]["changes"] <= 16
