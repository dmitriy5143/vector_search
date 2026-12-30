"""Synthetic leakage controls and repeatable checks on frozen retrieval results."""

import itertools
import json
import math
from collections import Counter

import pytest

from experiments.cycle2.longmem import benchmark as b


def item():
    return {
        "question": "Where did I park the car?",
        "haystack_sessions": [
            [
                {"role": "user", "content": f"Question {i}", "has_answer": i == 7},
                {"role": "assistant", "content": ("car parked" if i == 4 else "Nothing")},
            ]
            for i in range(13)
        ],
        "answer": "No answer",
        "haystack_dates": [],
        "haystack_session_ids": ["answer_12345678"] * 13,
    }


def test_rank_does_not_depend_on_labels_or_input_order():
    row = item()

    def as_hashes():
        pred, keys = b.predict(row)
        return {k: [keys[i] for i in v] for k, v in pred.items()}

    original = as_hashes()
    row["haystack_sessions"].reverse()
    for session in row["haystack_sessions"]:
        session[0]["has_answer"] = not session[0]["has_answer"]
    for field in ("answer", "haystack_dates", "haystack_session_ids"):
        row.pop(field)
    assert as_hashes() == original


@pytest.mark.parametrize("needle", ["has_answer", "answer_5aad1c0b", "answer_session_ids"])
def test_inline_annotation_is_rejected(needle):
    row = item()
    row["haystack_sessions"][0][0]["content"] = needle
    with pytest.raises(ValueError, match="inline labels"):
        b.predict(row)


def test_scoring_and_exchange_boundaries():
    a, b0 = (2, Counter({"word": 1})), (2, Counter())
    assert b.bm25([a, b0]) == pytest.approx([math.log(2), 0])
    assert b.reciprocal([1, 1, 0]) == pytest.approx([1 / 11.5, 1 / 11.5, 1 / 13])
    groups = list(b.exchanges([("assistant", a), ("user", b0), ("assistant", a), ("user", a)]))
    assert groups == [a, (4, Counter({"word": 1})), a]
    assert b.max_pool([[], [a, b0]]) == pytest.approx([0, math.log(2)])


def test_prefix_reader_drops_partial_record(tmp_path):
    path = tmp_path / "prefix"
    path.write_text(json.dumps([{"i": 1}, {"i": 2}], indent=4)[:-5])
    assert list(b.rows(path)) == [{"i": 1}]


def test_ambiguous_evidence_is_bounded():
    row = {"gold": [2], "copies": [1, 2], "pred": {"S": [3, 1, 2]}}
    assert [b.hit(row, "S", k) for k in (1, 2, 3)] == [0, 0, 1]
    assert [b.hit(row, "S", k, "upper") for k in (1, 2, 3)] == [0, 1, 1]


def test_dependence_holm_and_exact_two_sided_p():
    assert b.components([{"a"}, {"b"}, {"a", "b"}, {"z"}]) == [0, 0, 0, 3]
    assert b.holm({"x": 0.04, "y": 0.02, "z": 0.07}) == {"x": 0.08, "y": 0.06, "z": 0.08}
    for values in ([1, -2, 3, 1, 0], [0], [1, 1, 1]):
        observed = abs(sum(values))
        null = [
            sum(x * y for x, y in zip(values, seq, strict=True))
            for seq in itertools.product([-1, 1], repeat=len(values))
        ]
        assert b.signs(values) == sum(abs(x) >= observed for x in null) / len(null)


def test_saved_ranks_reproduce_primary_table():
    raw = json.loads((b.HERE / "predictions.json").read_text())
    summary = json.loads((b.HERE / "summary.json").read_text())
    assert b.summarize(raw) == summary
    for name in b.METHODS:
        complete = sum(set(q["gold"]) <= set(q["pred"][name][:5]) for q in raw["s"])
        assert complete == summary["s"]["methods"][name]["complete5"]


def test_graph_inputs_are_invariant_to_order_and_labels():
    import numpy as np

    from experiments.cycle2.longmem import oof

    row = item()
    row["haystack_sessions"].extend(
        [[{"role": "user", "content": f"Other {j}"}] for j in range(10)]
    )
    first = b.texts(row)
    x, e, ids = oof.features(row["question"], first)
    row["haystack_sessions"].reverse()
    for doc in row["haystack_sessions"]:
        doc[0]["has_answer"] = True
    second = b.texts(row)
    y, f, js = oof.features(row["question"], second)
    np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(e, f)
    assert [first[i] for i in ids] == [second[j] for j in js]


def test_oof_and_diagnostic_archive():
    from experiments.cycle2.longmem import diagnostics, oof

    data = json.loads((b.HERE / "oof.json").read_text())
    labels = json.loads((b.HERE / "predictions.json").read_text())["s"]
    expected = json.loads((b.HERE / "oof_summary.json").read_text())
    diag = json.loads((b.HERE / "diagnostics.json").read_text())
    assert oof.summarize(data) == expected
    assert diagnostics.diagnostics(labels, data["predictions"], diag["fresh_indices"]) == diag
    assert len({q["fold"] for q in data["predictions"]}) == 5
    assert sum(q["held"] for q in expected["folds"]) == len(labels)
    for m, stats in expected["all"]["methods"].items():
        assert stats["complete5"] == diag["all"]["complete5"][m]
        assert stats["complete5"] == diag["fresh"]["complete5"][m] + diag["seen"]["complete5"][m]


def test_fold_overlap_is_rejected():
    from experiments.cycle2.longmem import oof

    rows = [
        {"query": {str(i)}, "gold_text": {str(i)}, "gold_ids": {str(i)}, "other_text": {"foo"}}
        for i in range(5)
    ]
    assert [q["shared_distractor_texts"] for q in oof.audit(rows, list(range(5)))] == [1] * 5
    rows[-1]["gold_text"] = {"0"}
    with pytest.raises(ValueError, match="group overlap"):
        oof.audit(rows, list(range(5)))
