"""Small, deterministic tests independent of the model servers."""

import numpy as np
import pytest

from . import evaluate, listwise, rank, search


def test_union_is_stable_and_has_no_duplicates():
    mix = np.array([[7, 4], [7, 4]])
    extra = np.array([[[4, 7, 2], [7, 4, 2]], [[7, 4, 9], [7, 4, 2]]])
    ids = search.pool_ids(mix, extra)
    assert ids.tolist() == [[7, 4, 2, 9], [7, 4, 2, -1]]
    logits = np.array([[0, 0, 0, 0], [1, 1, 0, np.nan]])
    reordered, values = rank.initial(ids, logits, extra)
    assert reordered.tolist() == [[7, 4, 2, 9], [7, 4, 2, -1]]
    assert values[0, 0] == values[0, 1] == 0.5 + 5 / 11
    assert np.isneginf(values[1, 3:]).all()
    logits[1, 3] = 0
    with pytest.raises(ValueError):
        rank.initial(ids, logits, extra)


def test_logp_changes_ten_only_when_prefix_extends_beyond_ten():
    ids = np.arange(20)[None, :]
    raw = np.full((1, 16), -30.0)
    raw[0, -1] = 0
    logits = -ids / 10
    assert rank.promote(ids, logits, raw, 5).tolist() == ids.tolist()
    result = rank.promote(ids, logits, raw)
    assert result[0, 0] == 15 and result[0, 16:].tolist() == [16, 17, 18, 19]
    np.testing.assert_array_equal(np.sort(result), ids)
    np.testing.assert_array_equal(rank.promote(ids, logits, np.maximum(raw, -8)), result)
    with pytest.raises(ValueError):
        rank.promote(ids, logits, raw[:, :5])


def test_rrf_absent_zero_depth_and_order():
    first = np.array([[2, 1, -1]])
    other = np.array([[3, 1, 7]])
    assert rank.fuse(first, other, k=4).tolist() == [[1, 2, 3, 7]]
    assert rank.fuse(first, other, weight=20, k=2).tolist() == [[2, 1]]
    a = np.arange(101)[None, :]
    assert rank.fuse(a, np.array([[100]]), k=2).tolist() == [[0, 100]]


def test_short_paper_and_prompt():
    assert search.windows("Один. Два! Три?") == ["Один. Два!", "Три?"]
    assert search.windows("") == [""]
    prompt = listwise.prompt("Запрос", list(map(str, range(16))))
    assert "[P] 15" in prompt["messages"][-1]["content"]
    assert prompt["max_tokens"] == 1 and prompt["top_logprobs"] == 100
    with pytest.raises(ValueError):
        listwise.prompt("Запрос", ["1"])


def test_logprob_extraction_uses_exact_tokens_and_floor():
    def extract(entries):
        top = [{"token": t, "logprob": lp} for t, lp in entries]
        return listwise.extract(
            {
                "choices": [{"logprobs": {"content": [{"top_logprobs": top}]}}],
                "usage": {"prompt_tokens": 32},
            }
        )

    item = extract([("A", -0.1), ("P", -3), (" C", -4)])
    assert item["raw"] == [-0.1] + [-4] * 14 + [-3]
    assert sum(item["seen"]) == 2 and item["tokens"] == 32
    with pytest.raises(ValueError):
        extract([("1", 0)])


def test_holm_in_input_order():
    tests = {k: {"permutation": {"p_value": x}} for k, x in enumerate([0.03, 0.01, 0.011, 0.8])}
    evaluate.holm(tests)
    assert [t["holm"] for t in tests.values()] == pytest.approx([0.06, 0.04, 0.04, 0.8])


def test_offline():
    report = evaluate.evaluate()
    assert report["groups"] == 247 and report["positives"] == 339
    assert report["queries"] == 300 and len(report["tests"]) == 8
    for name in ("before", "after", "A", "B"):
        data = report["slices"][name]
        assert sum(data[g]["n"] for g in evaluate.GROUPS) == data["64"]["n"] == 64
        assert data["64"]["n"] + data["other"]["n"] == 300
        assert data["all"]["pairs10"] == report["methods"][name]["pairs"]
    assert report["methods"]["previous"]["recall10"] == pytest.approx(0.843222222)
    assert report["methods"]["previous"]["ndcg10"] == pytest.approx(0.764810962)
    assert report["methods"]["mask5"]["recall10"] == report["methods"]["before"]["recall10"]
    assert report["coverage"]["union"]["recall"] >= report["coverage"]["mix50"]["recall"]


def test_diagnostics_and_locked_ten():
    from . import diagnostics

    new = np.arange(20)[None, :]
    old = np.arange(9, -1, -1)[None, :]
    runs = rank.lock_ten(new, old)
    assert runs["anchor"].tolist() == [[9, 0, 1, 2, 3, 4, 5, 6, 7, 8]]
    assert rank.lock_ten(new, old + 1)["anchor"].tolist() == new[:, :10].tolist()
    report = diagnostics.compute()
    assert report["controls"]["anchor"]["recall10"] == report["controls"]["after"]["recall10"]
    assert report["cases"]["64"]["in16"] <= report["cases"]["64"]["pool"]


def test_dashboard(tmp_path):
    from .cases.dashboard import build

    page = tmp_path / "test.html"
    build(evaluate.HERE / "outcomes.tsv", page)
    assert page.read_bytes() == (evaluate.HERE / "cases" / "index.html").read_bytes()


def test_rrf_exact_tie_keeps_first_appearance():
    # 2/18 + 1/18 = 2/20 + 1/15. Floating-point addition breaks this tie.
    a = np.arange(10)[None, :]
    b = np.array([[21, 22, 23, 24, 9, 25, 26, 7]])
    order = rank.fuse(a, b, weight=2, k=10)[0].tolist()
    assert order.index(7) < order.index(9)
