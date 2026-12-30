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


def test_position_and_ideal_ranking_controls():
    from .diagnostics import best, diagnostics

    stage = {
        "dids": np.array(list("abcdefghijklmn")),
        "ids": np.tile(np.arange(13), (5, 1)),
        "logits": np.ones((5, 13)),
    }
    refs = [{d: 1} for d in "nmecb"]
    refs[-1] = {"a": 1, "d": 1}
    wide = stage["ids"][:, :10]
    final = wide.copy()
    final[[1, 4], :2] = final[[1, 4], :2][:, ::-1]
    final[3, [0, 2]] = final[3, [2, 0]]
    saved = {"rows": np.array([1, 3, 4]), "raw": np.zeros((3, 2, 5))}
    out = diagnostics(stage, saved, refs, {"wide": wide, "primary": final})
    table = out["wide_first"]
    assert {m["n"] for m in table.values()} == {1}
    assert table["reachable"]["repairs"] == table["correct"]["losses"] == 1
    assert out["changed_first_same_hit"] == 1
    assert out["shown_position"]["reverse"]["ties"] == 3
    assert out["ndcg10_upper_bound"]["evaluated"] == pytest.approx(0.8)
    assert best(refs[-1], list("abcd"), 3) == list("abcd")
    assert best(refs[-1], list("abcd"), 4) == list("adbc")
    final[1, 0] = 6
    with pytest.raises(ValueError):
        diagnostics(stage, saved, refs, {"wide": wide, "primary": final})


def test_complete_ranking_and_trec():
    from .diagnostics import run
    from .evaluate import evaluate

    report = evaluate()
    errors = run()
    primary, wide = (report["methods"][k] for k in ("primary", "wide"))
    assert report["calls"] == 370 and report["routed"] == 185
    assert report["groups"] == 247 and report["multi_positive"] == 23
    assert report["positive_qrels"] == 339
    assert report["primary_minus_wide"]["passed"]
    assert primary["recall10"] == wide["recall10"]
    assert primary["ndcg10"] == pytest.approx(0.7648109623439329, abs=1e-12)
    assert primary["first_correct"] == 213 and wide["first_correct"] == 190
    assert errors["wide_first"]["reachable"]["n"] == 44
    assert errors["wide_first"]["reachable"]["repairs"] == 30
    assert errors["wide_first"]["correct"]["losses"] == 7
    assert (
        errors["descriptive_ci95"]["primary"][0]
        < primary["ndcg10"]
        < errors["descriptive_ci95"]["primary"][1]
    )


def test_frozen_inputs_and_snapshot_maxima():
    import hashlib
    import json

    from scripts.qwen_weights import MODELS

    from .boards import SNAPSHOTS
    from .infer import HERE, PRED, STAGE

    metadata = json.loads((HERE / "runtime.json").read_text())
    assert metadata["gguf_sha256"] == MODELS["qwen3.6-27b"][-1]
    for artifact in (STAGE, PRED):
        assert (
            hashlib.sha256(artifact.read_bytes()).hexdigest()
            == metadata["before_evaluation_sha256"][artifact.name]
        )
    with np.load(PRED) as p, np.load(STAGE) as a:
        assert (
            len(p["tokens"])
            == metadata["requests_server"]
            == metadata["finished_without_truncation"]
        )
        assert metadata["finished_with_truncation"] == 0 and p["observed"].all()
        assert p["tokens"].sum() == metadata["prefill_tokens_reported"]
        assert p["tokens"].max() < metadata["ctx_size"] // metadata["slots"]
        assert not set(a["dids"]) & set(a["qids"])
    snapshots = json.loads((HERE / "boards.json").read_text())
    for name, n, best in (
        ("kaengreg/rusBEIR", 24, 0.73965),
        ("sergeyzh/rusBEIR-lite", 49, 0.75683),
    ):
        table = snapshots[name]
        assert SNAPSHOTS[name][0] in table["source"]
        assert table["task"]["split"] == "test"
        assert len(table["rows"]) == n
        assert max(row["ndcg10"] for row in table["rows"]) == table["rows"][0]["ndcg10"] == best
