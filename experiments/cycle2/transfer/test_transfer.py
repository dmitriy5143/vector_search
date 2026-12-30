import numpy as np
import pytest

from .evaluate import compare, components, per_query, trec_check


def test_ndcg_and_recall_many_positives():
    ranks = [list("abcdefghij"), list("klmnopqrst")]
    refs = [{"b": 1, "d": 1, "t": 1}, {"k": 1, "q": 1}]
    m = per_query(refs, ranks)
    expected = (1 / np.log2(3) + 1 / np.log2(5)) / (1 + 1 / np.log2(3) + 0.5)
    assert m["ndcg10"][0] == pytest.approx(expected)
    assert m["hit1"].tolist() == [0, 1]
    assert m["recall1"].tolist() == [0, 0.5]
    assert m["recall10"].tolist() == [2 / 3, 1]
    with pytest.raises(ValueError):
        per_query(refs, [["a"] * 10, ranks[1]])


def test_grouping_is_transitive():
    labels = [{"a": 1}, {"a": 1, "b": 1}, {"b": 1}, {"c": 1}, {"a": 0, "d": 1}]
    groups = components(labels, ["1", "2", "3", "3", "4"])
    assert len(set(groups[:4])) == 1 and groups[4] != groups[0]
    m = compare(np.ones(5), np.zeros(5), groups)
    assert m["permutation"]["p_value"] == 0.5 and not m["passed"]


def test_optional_trec():
    pytest.importorskip("pytrec_eval")
    refs = {"1": {"a": 1, "j": 1}, "2": {"x": 1}}
    ranks = [list("abcdefghij"), list("abcdeghijk")]
    trec_check(refs, ranks, per_query(list(refs.values()), ranks))


def test_integrity():
    from .evaluate import check_report, validate_inputs
    from .infer import STAGE

    check_report({"ci": [0.1]}, {"ci": [0.1 + 1e-14]})
    with pytest.raises(ValueError):
        check_report({"ci": [0.1]}, {"ci": [0.101]})
    with np.load(STAGE) as s:
        stage = dict(s)
    sample = {
        "keys": np.array(["a" * 64] * 2),
        "tokens": np.ones(2, dtype=int),
        "observed": np.ones((1, 2, 5), dtype=bool),
        "raw": np.zeros((1, 2, 5)),
    }
    validate_inputs(stage, sample, 1)
    for k in sample:
        with pytest.raises(ValueError):
            validate_inputs(stage, sample | {k: sample[k][:0]}, 1)
    with pytest.raises(ValueError):
        validate_inputs(stage, sample | {"observed": ~sample["observed"]}, 1)
    stage["ids"][3, 0] = stage["ids"][3, 1]
    with pytest.raises(ValueError):
        validate_inputs(stage, sample, 1)
