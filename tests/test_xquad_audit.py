"""Cross-check TREC-only audit and its article-level robustness tests."""

import json
from pathlib import Path

import pytest

from scripts import audit_xquad as audit


def test_audit_identifies_misses_and_damaged_runs():
    docs = {str(i) for i in range(11)}
    text = "".join(f"q Q0 {i} {i + 1} {10 - i} run\n" for i in range(10))
    assert audit.rank_file(text, {"q": "0"}, docs) == {"q": 1}
    assert audit.rank_file(text, {"q": "10"}, docs) == {"q": 0}
    assert audit.ndcg(1) == 1 and audit.ndcg(0) == 0
    for damaged in (
        text.replace("Q0 0", "Q0 1"),
        text.replace("10 run", "8 run"),
        text.splitlines()[0],
    ):
        with pytest.raises(ValueError):
            audit.rank_file(damaged, {"q": "0"}, docs)


def test_removing_duplicates_and_articles_is_paired():
    qs = {"a": "x", "b": "x", "c": "z", "d": "w"}
    refs = {"a": "A/0", "b": "A/1", "c": "A/2", "d": "B/0"}
    x = audit.summary({"a": 1, "b": 1, "c": 1, "d": 0}, qs, refs)
    y = audit.summary({"a": 0, "b": 0, "c": 1, "d": 1}, qs, refs)
    assert x["unique_only_n"] == 2 and x["macro_article"] == 0.5
    delta = audit.compare(x, y)
    assert delta["delta"] == 0.25
    assert delta["without_repeated_questions"] == -0.5
    assert delta["leave_one_article_out_delta_min"] == -1
    assert delta["leave_one_article_out_positive"] == 1


def test_official_trec_audit_matches_numpy():
    def read(name):
        return json.loads(Path("results", f"xquad_{name}.json").read_text())

    reference = read("challenge")
    reference["methods"].update({k + "_full": v for k, v in read("length")["methods"].items()})
    info = json.loads(Path("results/effdl/route_controls.json").read_text())
    reference["methods"].update(
        gdn_mean=info["controls"]["gated_deltanet_mean"]["metrics"],
        linear_mean=info["controls"]["linear_attn_mean"]["metrics"],
        linear_live=info["live"],
    )
    stored = read("audit")
    assert stored["queries"] == reference["n"] == 1190
    assert stored["articles"] == reference["articles"] == 48
    assert stored["distinct_questions"] == 1186
    for method, v in stored["runs"].items():
        local = reference["methods"][method]
        for k, r in (("ndcg10", "ndcg10"), ("recall1", "hit1"), ("recall10", "hit10")):
            assert v[k] == pytest.approx(local[r], abs=1e-12)
        assert len(v["leave_article_out"]) == 48
        if method != "primary":
            assert stored["primary_minus"][method] == audit.compare(stored["runs"]["primary"], v)


def test_all_public_cutoffs_include_misses():
    m = audit.metrics({"q": 1, "r": 3, "s": 10, "t": 0})
    assert m["NDCG@3"] == 0.375 and m["Recall@5"] == 0.5
    assert m["MRR@10"] == 0.35833 and m["P@5"] == 0.1
    assert len(m) == 16
