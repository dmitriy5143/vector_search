"""Small adversarial fixtures plus a fully offline replay if pinned inputs are present."""

import numpy as np
import pytest

from scripts import review_gdn as review


def test_qrels_must_have_one_positive_per_query_and_follow_query_order():
    head = "query-id\tcorpus-id\tscore"
    good = [head, "b\tfoo\t1", "a\tbar\t1"]
    labels = review.qrels(good, ["a", "b"], ["foo", "bar"])
    np.testing.assert_array_equal(labels, [1, 0])
    for rows in [
        good[0:2],
        good + good[1:],
        good + ["c\tfoo\t1"],
        [head, "a\tfoo\t0"],
        [head, "a\tbogus\t1"],
    ]:
        with pytest.raises(ValueError):
            review.qrels(rows, ["a", "b"], ["foo", "bar"])


@pytest.mark.parametrize("error", ["truncated", "score", "duplicate", "extra", "rank", "swapped"])
def test_verify_full_trec_not_just_top1(error):
    rows = [f"q Q0 d{i} {i + 1} {10 - i} tag" for i in range(10)]
    args = (["q"], [f"d{i}" for i in range(10)], np.arange(10)[None, :], "tag")
    review.trec(rows, *args)
    if error == "truncated":
        rows.pop()
    elif error == "score":
        rows[-1] = "q Q0 d9 10 2 tag"
    elif error == "duplicate":
        rows[-1] = "q Q0 d8 10 1 tag"
    elif error == "extra":
        rows.append(rows[0])
    elif error == "rank":
        rows[-1] = "q Q0 d9 3 1 tag"
    elif error == "swapped":
        rows[7], rows[8] = rows[8], rows[7]
    with pytest.raises(ValueError):
        review.trec(rows, *args)


def test_late_sort_keeps_winner_and_reaches_uncalled_routed_questions():
    base = np.arange(30).reshape(3, 10)
    rows = np.array([0, 2])
    raw = np.array([[0, 1, 1, 0, 0], [np.nan] * 5])
    tail = np.array([[4, -100.0, 6, 6, 0], [-100, 1, 2, 3, 4]])
    got = review.reassemble(base, rows, np.array([0]), raw, tail)
    # First argmax in the tie survives even the lowest tail logit.
    np.testing.assert_array_equal(got[0, :5], [1, 2, 3, 0, 4])
    np.testing.assert_array_equal(got[2, :5], [20, 24, 23, 22, 21])
    np.testing.assert_array_equal(got[1], base[1])
    np.testing.assert_array_equal(got[:, 5:], base[:, 5:])
    np.testing.assert_array_equal(base, np.arange(30).reshape(3, 10))
    with pytest.raises(ValueError, match="Missing Qwen"):
        review.reassemble(base, rows, np.array([1]), raw)


def test_top1_ceiling_restricts_eligible_rows_and_counts_missing_as_zero():
    top = np.tile(np.arange(10), (6, 1))
    gold = np.array([0, 1, 2, 4, 5, 11])
    r = review.ranks(top, gold)
    np.testing.assert_array_equal(r, [1, 2, 3, 5, 6, 0])
    s = review.stats(r)
    assert s["hit5"] == 4 / 6
    assert s["hit10"] == 5 / 6
    assert s["ndcg10"] == pytest.approx(sum(1 / np.log2(1 + k) for k in [1, 2, 3, 5, 6]) / 6)
    bounds = review.ceiling(r, np.array([0, 1, 2, 4, 5]), list("abcdef"))
    assert bounds["eligible"] == ["c"]
    assert bounds["fixed_winner"] == pytest.approx((1 + 5 / np.log2(3)) / 6)
    assert bounds["tail_delta"] == pytest.approx((1 / np.log2(3) - 0.5) / 6)
    assert bounds["tail_only"] < bounds["fixed_winner"]


def test_logistic_feature_signs_scaling_and_risk_ties():
    x = np.array([[4, 2, 1, 0, -1], [4, 3, 2, 1, 0], [4, 3, 2, 1, 0]], float)
    z = np.tile(
        np.array([[2, 1, 0, 0, 0], [1, 1, 2, 1, 0], [4, 1, 1, 1, 1]])[:, None, :], (1, 3, 1)
    )
    features = review.risk_matrix(x, z)
    np.testing.assert_allclose(features[0, :3], [4, 2, 1])
    np.testing.assert_allclose(features[0, 4:], [1, np.std([1, -1, 3]), 2 / 3, 4 / 3])
    params = {"center": [2, 0, 0, 0], "scale": [2, 1, 1, 1], "weights": [1, 0, 0, 0], "bias": 0.0}
    chosen, p = review.risk(x, None, params, n=1)
    np.testing.assert_allclose(p, 1 / (1 + np.exp(-1)))
    np.testing.assert_array_equal(chosen, [1])


def test_pair_requires_challenger_both_orders_and_tie_always_keeps_original():
    scores = np.array(
        [[[0, 1], [2, 1]], [[1, 0], [0, 1]], [[0, 2], [0, 2]], [[1, 1], [2, 1]]], float
    )
    switch, keep, ties = review.pair_votes(scores)
    np.testing.assert_array_equal(switch, [True, False, False, False])
    np.testing.assert_array_equal(keep, [False, True, False, False])
    np.testing.assert_array_equal(ties, [False, False, False, True])
    scores[0, 0, 0] = np.inf
    with pytest.raises(ValueError):
        review.pair_votes(scores)


def test_gdn_can_change_pair_selection_without_changing_leader():
    base = np.arange(20).reshape(2, 10)
    z = np.zeros((3, 2, 5))
    z[:, 1, 4] = 20.0
    args = (base, np.zeros_like(base), np.array([0, 1]), base)
    assert review.propose(*args, None, n=1) == [(0, 0, 1)]
    assert review.propose(*args, z, n=1) == [(1, 10, 14)]


@pytest.mark.skipif(
    not all((review.DATA / f).is_file() for f in review.PIN),
    reason="Local pinned RusBEIR text and judgments required",
)
def test_independent_offline_release_replay():
    out = review.audit()
    assert out == review.read(review.TARGET)
    assert len(out["checks"]["trec"]) == 6
    assert out["denominators"]["queries"] == 1190
    assert out["checks"]["pairs"]["distinct_pair_calls"] == 40
    delta = out["comparisons"]["document_tail_vs_none_tail"]
    assert delta["changed_lists"] == 27
    assert delta["changed_first"] == 0
    assert not delta["changed_gold_rank"]
    assert out["ceiling"]["tail_delta"] == pytest.approx((1 / np.log2(3) - 0.5) / 1190)
