"""Private offline review. Synthetic text fixtures are safe to publish."""

import json

import numpy as np
import pytest

from scripts import leader_dashboard as page


def test_literal_overlaps_and_utf16():
    assert page.matches("🌟 Москва Москва", ["Москва", "Моск", ""]) == [[3, 9], [10, 16]]
    assert page.matches("ГААГА", ["гаага"]) == []
    assert page.matches("aaab", ["aa", "ab"]) == [[0, 4]]


def test_script_data_cannot_inject_html():
    data = {"question": "</script><img src=x> & ещё"}
    html = page.render(data)
    raw = html.split('<script id="data" type="application/json">')[1].split("</script>")[0]
    assert json.loads(raw) == data
    assert "<img" not in html and "innerHTML" not in html
    assert "default-src 'none'" in html and "fetch(" not in html
    assert "__REVIEW_DATA__" not in html


def test_refuse_to_write_raw_text_into_repo():
    with pytest.raises(SystemExit):
        page.main(["--output", str(page.ROOT / "private.html")])


def test_control_unanimity_and_relative_positions():
    bge = np.array([[3, 0, 0, 0, 0]] * 3)
    qwen = np.array([[0, 1, 0, 0, 0], [0, 1, 0, 0, 0], [0, 12, 0, 0, 0]])
    heads = np.array([qwen] * 3)
    heads[2, 1, 1] = 0
    _, methods, votes = page.decisions(bge, qwen, {"gdn": heads})
    np.testing.assert_array_equal(methods["control"], [0, 0, 1])
    np.testing.assert_array_equal(votes["gdn"], [3, 2, 3])
    np.testing.assert_array_equal(methods["gdn"], [1, 0, 1])
    b = np.arange(10, 20).reshape(1, 10)
    r = b.copy()
    r[:, :2] = r[:, 1::-1]
    assert page.relative(b, r).tolist()[0][:2] == [1, 0]
    r[0, 0] = r[0, 1]
    with pytest.raises(ValueError, match="permute"):
        page.relative(b, r)


def test_all_questions_old_and_new_errors_are_visible():
    local = page.ROOT / ".cache"
    if not ((local / "xquad.ru.json").exists() and (local / "rus-xquad/corpus.jsonl").exists()):
        pytest.skip("Optional local XQuAD inputs missing")
    data = page.collect()
    rows = data["questions"]
    assert len(rows) == 1190 and len(data["docs"]) == 240
    errors = {
        key: {i for i, row in enumerate(rows) if row["order"][key][0] != row["gold"]}
        for key in data["total"]
    }
    assert len(errors["base"]) == 15
    assert len(errors["base"] - errors["gdn"]) == 5
    assert len(errors["gdn"] - errors["base"]) == 1
    assert len(errors["control"] - errors["base"]) == 2
    assert errors["gdn"] == errors["mha"] == errors["linear"]
    assert sum(bool(row["signal"]) for row in rows) == 93
    assert sum(bool(row["signal"] and row["signal"]["oldQ"]) for row in rows) == 61
    assert all(row["marks"][row["gold"]] for row in rows)
