"""Small independent checks on the full M pairing, bounds and archived counts."""

import itertools
import json
from collections import Counter, defaultdict

import pytest

from experiments.cycle2.longmem import benchmark as b
from experiments.cycle2.longmem import full, full_input, full_metrics, oof


def test_streaming_reader_and_truncation(tmp_path):
    p = tmp_path / "source.json"
    values = [{"n": 1, "nested": [{"q": "line\n    }"}]}, {"n": 2}]
    p.write_text(json.dumps(values, indent=4))
    assert list(full_input.rows(p)) == values
    p.write_text(p.read_text()[:-5])
    with pytest.raises(ValueError, match="truncated"):
        list(full_input.rows(p))


def test_support_identity_requires_id_and_text_with_roles():
    session = (("user", "bicycle"),)
    key = b.session_key(session)
    row = {
        "question": "Which bike?",
        "question_type": "sample",
        "haystack_session_ids": ["support", "other"],
        "answer_session_ids": ["support"],
    }
    ref = {
        "index": 4,
        "fold": 2,
        "gold": {"support": key},
        "sessions": Counter([key]),
        "question": row["question"],
        "kind": "sample",
    }
    train = defaultdict(set)
    pair = full.compare(row, ref, [session, session], 21, train)
    assert pair["duplicates"] == [[0, 1]] and pair["fold"] == 2 and pair["pair"] == 4
    swapped = [(("assistant", "bicycle"),), session]
    assert full.compare(row, ref, swapped, 21, train) == "target_text"
    row["haystack_session_ids"][1] = "support"
    assert full.compare(row, ref, [session, session], 21, train) == "invalid_target_id"
    row["haystack_session_ids"][1] = "other"
    train["gold"].add(oof.doc_hash(session))
    with pytest.raises(ValueError, match="training positives"):
        full.compare(row, ref, [session, session], 21, train)


def test_tie_bounds_match_all_consistent_labelings():
    # Two equivalence classes contain 2/3 and 1/2 positives. ID 5 is unambiguous.
    row = {"gold": [0, 1, 3, 5], "duplicates": [[0, 1, 2], [3, 4]]}
    labels = [set(a) | {c, 5} for a in itertools.combinations(range(3), 2) for c in (3, 4)]
    assert full_metrics.required(row) == 6 and full_metrics.required(row, True) == 4
    for k in range(7):
        for chosen in itertools.combinations(range(6), k):
            hits = [len(g.intersection(chosen)) for g in labels]
            assert full_metrics.bounds(row, chosen) == (min(hits), max(hits))


def test_full_inputs_and_offline_replay():
    assert b.sha(b.HERE / "full_protocol.md") == full.PROTOCOL
    assert b.sha(full.FROZEN) == full.WEIGHTS
    data = json.loads((b.HERE / "full_predictions.json").read_text())
    report = json.loads((b.HERE / "full_summary.json").read_text())
    assert full_metrics.summarize(data) == report
    assert sum(report[k]["n"] for k in ("below_9_5", "9_5_to_10_5", "above_10_5")) == len(
        data["pairs"]
    )
    for name, sample in report.items():
        if name == "audit" or not sample["n"]:
            continue
        for result in sample["methods"].values():
            delta = result["s_to_m"]
            lower = result["m_lower"]["complete5"]
            assert lower - result["s"]["complete5"] == delta["wins"] - delta["losses"]
            assert lower <= result["m_upper"]["complete5"]
