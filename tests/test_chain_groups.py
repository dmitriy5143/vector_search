"""Offline tests for resampling components used in the chain experiments."""

import numpy as np
import pytest

from scripts import chain_groups


def test_transitive_exact_support_and_normalized_question():
    a, b, c = ("City", "river"), ("River", "sea"), ("Sea", "bay")
    prompts = ["Who?", "When?", " ＷHEN? ", "Why?", "Where?", "Which?"]
    pools = [[a, b], [a, b], [c, b], [c, b], [("City", "sea"), b], [("Bay", "river"), b]]
    # The second slot is a common distractor. Neither a shared title nor
    # shared body alone establishes an evidence match.
    gold = np.tile([True, False, False], (len(prompts), 1))
    ids = chain_groups.groups(prompts, pools, gold)
    assert ids.dtype == np.int64
    np.testing.assert_array_equal(ids, [0, 0, 0, 0, 1, 2])
    with pytest.raises(ValueError, match="mask"):
        chain_groups.groups(prompts, pools, ~gold)


def test_no_edges_and_cache_alignment(tmp_path, monkeypatch):
    prompts = ["Who?", "What?"]
    pools = [[("a", "one")], [("b", "two")]]
    gold = np.array([[True, False], [True, False]])
    rows = [3, 5]
    monkeypatch.setattr(chain_groups, "sample", lambda confirm: (rows, prompts, pools, gold))
    path = tmp_path / "dev.npz"
    monkeypatch.setattr(chain_groups, "DEV_OUT", path)
    np.savez(path, rows=rows, gold=gold, valid=gold)
    np.testing.assert_array_equal(chain_groups.build(), [0, 1])
    np.savez(path, rows=rows[::-1], gold=gold, valid=gold)
    with pytest.raises(AssertionError):
        chain_groups.build()
