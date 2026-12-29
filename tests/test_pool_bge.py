from itertools import product

import numpy as np
import pytest

from scripts.pool_bge import METHODS, correct_pvalues, rerank, shortlist, sign_test


def test_ensemble_rows_preserve_original_hybrid():
    perm = np.tile(np.arange(50), (4, 3, 1))
    perm[-1, 1] = perm[-1, 1, ::-1]
    methods = dict.fromkeys(METHODS[1:], perm)
    orders = shortlist(methods, np.array([1, 0]), (3, 50))
    np.testing.assert_array_equal(orders[0, 0], np.arange(6))
    np.testing.assert_array_equal(orders[1, 0], np.arange(49, 43, -1))
    np.testing.assert_array_equal(orders[1, 1], np.arange(6))
    perm[-1, 0, 49] = 48
    with pytest.raises(ValueError, match="permutation"):
        shortlist(methods, np.array([1, 0]), (3, 50))


def test_bge_only_original_tie_break_and_missing_score():
    scores = np.array([[2.0, 2.0, np.nan, 1.0]])
    ids = np.array([[15, 1, 17, 3]])
    for proposal in ([[3, 1, 0]], [[1, 0, 3]]):
        rank, tied = rerank(scores, ids, np.array(proposal))
        np.testing.assert_array_equal(rank, [[15, 1, 3]])
        assert tied.item()
    with pytest.raises(ValueError, match="Incomplete"):
        rerank(scores, ids, np.array([[0, 1, 2]]))


def test_passage_signs_match_enumeration():
    changes = np.array([1, 1, 1, 1, -1, 1, -1, 0])
    groups = np.array([0, 0, 1, 2, 2, 3, 4, 5])
    totals = np.bincount(groups, weights=changes)
    exact = np.mean([abs(v @ totals) >= abs(changes.sum()) for v in product([-1, 1], repeat=6)])
    assert sign_test(changes, groups) == exact
    assert sign_test(np.zeros_like(changes), groups) == 1


def test_holm_joint_monotonicity():
    values = [{"p": v} for v in (0.04, 0.01, 0.01, 1.0)]
    correct_pvalues(values)
    assert [row["p_holm"] for row in values] == [0.08, 0.04, 0.04, 1.0]
