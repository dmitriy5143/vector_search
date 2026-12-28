"""Cross-check TREC-only audit and its article-level robustness tests."""

import hashlib
import json
from pathlib import Path

import pytest

from scripts import audit_xquad as audit
from scripts import xquad_bundle as bundle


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
    methods = bundle.reference_methods()
    stored = read("audit")
    assert stored["run_count"] == len(audit.RUNS) == len(set(audit.RUNS.values())) == 23
    assert stored["runs"].keys() == audit.RUNS.keys() == methods.keys() == bundle.LABELS.keys()
    assert stored["queries"] == reference["n"] == 1190
    assert stored["articles"] == reference["articles"] == 48
    assert stored["distinct_questions"] == 1186
    for method, v in stored["runs"].items():
        local = methods[method]
        for k, r in (("ndcg10", "ndcg10"), ("recall1", "hit1"), ("recall10", "hit10")):
            assert v[k] == pytest.approx(local[r], abs=1e-12)
        assert len(v["leave_article_out"]) == 48
        if method != "primary":
            assert stored["primary_minus"][method] == audit.compare(stored["runs"]["primary"], v)


def test_gdn_bundle_contains_all_rankings_and_verifiable_checksums():
    files = bundle.contents()
    assert "23 полные выдачи" in files["README.md"].decode()
    assert "docs/gdn_pair_protocol.md" in files
    methods = json.loads(files["results/effdl/gdn_pairs.json"])["methods"]
    assert methods["start"]["calls"] == 61
    assert methods["gdn"]["calls"] == methods["bge"]["calls"] == 93
    reading = json.loads(files["results/effdl/gdn_reading.json"])
    comparison = reading["comparisons"]["document_tail"]["none_tail"]
    assert comparison["changed_lists"] == 27 and not comparison["changed_gold_rank"]
    assert {k for k in files if k.endswith(".trec.gz")} == {
        f"results/{stem}.trec.gz" for stem in audit.RUNS.values()
    }
    manifest = files.pop("SHA256SUMS").decode().splitlines()
    assert manifest == [
        f"{hashlib.sha256(data).hexdigest()}  {name}" for name, data in sorted(files.items())
    ]


def test_pair_plans_start_from_the_same_risk_ranking():
    import numpy as np

    from src.effdl.gdn_pairs import plan

    _, initial, _, pairs, both, _, qids = plan()
    with np.load("results/effdl/gdn_risk_orders.npz") as saved:
        np.testing.assert_array_equal(qids, saved["qid"])
        np.testing.assert_array_equal(initial, saved["bge_only"])
    assert set(pairs) == {"gdn", "bge"}
    for selected in pairs.values():
        assert selected.shape == (16, 3) and len(set(selected[:, 0])) == 16
        np.testing.assert_array_equal(initial[selected[:, 0], 0], selected[:, 1])
        assert np.all(selected[:, 1] != selected[:, 2])
    assert 16 <= len(both) <= 32


def test_local_pinned_inputs_reproduce_all_audit_fields():
    directory = Path(".cache/rus-xquad")
    if not all((directory / f).exists() for f in audit.FILES):
        pytest.skip("Optional pinned rus-XQuAD files are absent")
    assert audit.audit(directory) == json.loads(Path("results/xquad_audit.json").read_text())


def test_all_public_cutoffs_include_misses():
    m = audit.metrics({"q": 1, "r": 3, "s": 10, "t": 0})
    assert m["NDCG@3"] == 0.375 and m["Recall@5"] == 0.5
    assert m["MRR@10"] == 0.35833 and m["P@5"] == 0.1
    assert len(m) == 16
