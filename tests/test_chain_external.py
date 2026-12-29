"""Small, offline checks for the CLUTRR path retrieval adaptation."""

import numpy as np
import pytest

from scripts import chain_external as chain


def example(*relations, uid="a"):
    n = len(relations)
    return {
        "id": uid,
        "query_edge": str((0, n)),
        "edge_types": str(list(relations)),
        "story_edges": str([(i, i + 1) for i in range(n)]),
    }


def test_paths_ignore_answer_and_skip_cycles():
    row = example("mother", "father")
    assert chain.simple_path(row | {"target": "anything", "proof_state": "bad"}) == (
        "mother",
        "father",
    )
    assert (
        chain.simple_path(row | {"story_edges": "[(0, 1), (1, 0)]", "query_edge": "(0,0)"}) is None
    )
    with pytest.raises(ValueError, match="Shared story ID"):
        chain.split_paths([row], [example(*(["a"] * 7))])


def test_reject_modified_cache(tmp_path, monkeypatch):
    (tmp_path / "test.csv").write_bytes(b"bad")
    monkeypatch.setattr(chain, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="unexpected bytes"):
        chain.rows("test")


def test_local_features_are_invariant_to_entity_ids_and_equivariant_to_fact_order():
    facts = [(0, 1, "r"), (1, 2, "s"), (3, 2, "s"), (3, 4, "r")]
    vocab = {"r": 0, "s": 1}
    x, e = chain.features(facts, (0, 2), vocab)
    assert e[0, 1].tolist() == [1, 0, 0, 0, 0]
    assert e[1, 0].tolist() == [0, 1, 0, 0, 0]
    assert e[1, 2].tolist() == [0, 0, 0, 1, 1]
    assert not e[1, 1].any()
    assert not e[0, 3].any()
    perm = [1, 3, 2, 0]
    rename = [3, 0, 4, 1, 2]
    renamed = [(rename[a], rename[b], r) for a, b, r in facts]
    xx, ee = chain.features([renamed[i] for i in perm], (rename[0], rename[2]), vocab)
    np.testing.assert_array_equal(xx, x[perm])
    np.testing.assert_array_equal(ee, e[perm][:, perm])


def test_distractor_trees_have_one_gold_path_and_shuffled_candidates():
    donors = [("a", "b", "a")]
    for n in range(2, chain.BUDGET + 1):
        path = ("a",) * n
        facts, query, gold = chain.tree(path, donors, np.random.default_rng(n))
        assert len(facts) == chain.CANDIDATES
        assert len({node for a, b, _ in facts for node in (a, b)}) == len(facts) + 1
        assert not np.array_equal(gold, np.arange(len(facts)) < n)
        pred = chain.bfs(facts, query)
        assert len(set(pred)) == chain.BUDGET
        assert gold[pred[:n]].all()
        assert not gold[pred[n:]].any()
        assert [facts[i][:2] for i in pred[:n]] == [(i, i + 1) for i in range(n)]
        data = chain.build([(1, path)], donors, {"a": 0, "b": 1}, {path: 3}, 1)
        assert data["group"].tolist() == [3]
        assert data["valid"].all() and data["gold"].sum() == n
        np.testing.assert_array_equal(data["x"].shape, (1, len(facts), len(data["names"])))
        assert np.isfinite(data["x"]).all()
        assert data["edges"].min() >= 0
        assert data["gold"][0, data["initial"][0]].sum() == n
