import json
import math
import shutil

import numpy as np
import pytest

from scripts import quota_control as qc


def test_routes_compare_all_five_and_average_gdn_probabilities():
    # Smaller first gap on row 0. Four plausible rivals make row 1 less certain.
    bge = np.array([[1.0, 0, -20, -20, -20], [1.1, 0, 0, 0, 0]])
    gdn = np.zeros((3, 2, 5))
    # Averaging probabilities gives row 0 support ~1.06, versus ~1.43 for row 1.
    # Averaging logits before softmax would wrongly give row 0 support ~1.73.
    gdn[:, 0, 0] = [1000, -100, -100]
    gdn[:, 1, 0] = 100
    chosen = qc.select(bge, gdn, 1)
    np.testing.assert_array_equal(chosen["margin_full"], [0])
    np.testing.assert_array_equal(chosen["probability_full"], [1])
    np.testing.assert_array_equal(chosen["gdn_full"], [0])


def test_ties_keep_input_order_and_bad_confidence_fails():
    bge, gdn = np.zeros((3, 5)), np.zeros((3, 3, 5))
    for selected in qc.select(bge, gdn, 2).values():
        np.testing.assert_array_equal(selected, [0, 1])
    with pytest.raises(ValueError, match="Quota"):
        qc.select(bge, gdn, 4)
    gdn[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        qc.select(bge, gdn, 1)


def test_clipped_scores_change_only_the_first_five_of_the_active_row():
    top = np.arange(30).reshape(3, 10)
    active = np.array([2])
    result = qc.rerank(top, active, np.array([[-50, 0, -13, -2, -18.0]]))
    np.testing.assert_array_equal(result[:2], top[:2])
    np.testing.assert_array_equal(result[2], [21, 23, 20, 22, 24, 25, 26, 27, 28, 29])
    np.testing.assert_array_equal(top, np.arange(30).reshape(3, 10))
    with pytest.raises(ValueError, match="Repeated"):
        qc.rerank(top, np.array([1, 1]), np.zeros((2, 5)))


def test_ndcg_includes_misses_and_uses_one_based_rank():
    top = np.arange(40).reshape(4, 10)
    gold = np.array([0, 11, 29, 99])
    ranks = qc.ranks(top, gold)
    np.testing.assert_array_equal(ranks, [1, 2, 10, 0])
    result = qc.metrics(ranks)
    assert result["correct"] == 1
    assert result["ndcg10"] == pytest.approx((1 + 1 / math.log2(3) + 1 / math.log2(11)) / 4)
    top[0, 1] = top[0, 0]
    with pytest.raises(ValueError, match="Repeated document"):
        qc.ranks(top, gold)


def test_offline_quota_replay():
    report = qc.verify()
    methods = report["methods"]
    expected = {
        "bge": (0, 0, 1163, 0.991296),
        "all_full": (93, 137800, 1174, 0.994539),
        "margin_full": (61, 89762, 1173, 0.994339),
        "probability_full": (61, 89322, 1174, 0.994649),
        "gdn_full": (61, 91012, 1172, 0.993919),
        "gdn_compact": (61, 58271, 1170, 0.993519),
    }
    assert methods.keys() == expected.keys()
    for name, info in methods.items():
        assert sum(info["rank_counts_0_is_miss"]) == 1190
        assert (
            info["calls"],
            info["tokens"],
            info["correct"],
            round(info["ndcg10"], 6),
        ) == expected[name]
    assert methods["gdn_compact"]["active_rows"] == methods["gdn_full"]["active_rows"]
    equal_totals = report["probability_full_minus_all_full"]
    assert equal_totals["changed_top10_lists"] == 9
    assert equal_totals["changed_top1"] == 4
    assert equal_totals["hit1_wins"] == equal_totals["hit1_losses"] == 2
    assert equal_totals["delta_ndcg10"] == pytest.approx((1 / math.log2(3) - 0.5) / 1190)
    paired = report["gdn_full_minus"]["probability_full"]
    assert paired["shared_calls"] == 49
    assert (paired["changed_top1"], paired["hit1_wins"], paired["hit1_losses"]) == (8, 3, 5)
    compressed = report["gdn_compact_minus_gdn_full"]
    assert compressed["changed_top1"] == 5
    assert (compressed["hit1_wins"], compressed["hit1_losses"]) == (1, 3)


def test_verification_rejects_mismatched_results_and_ids_without_writing(tmp_path):
    dest = tmp_path / qc.REPORT
    dest.parent.mkdir()
    original = json.loads((qc.RESULTS / qc.REPORT).read_text())
    for path in original["source_sha256"]:
        shutil.copyfile(qc.RESULTS / path, tmp_path / path)
    dest.write_text("{}")
    with pytest.raises(ValueError, match="differs"):
        qc.verify(tmp_path)
    assert dest.read_text() == "{}"
    labels = tmp_path / "xquad.npz"
    with np.load(labels) as data:
        wrong_ids = data["qid"][::-1]
        gold = data["gold"]
    np.savez(labels, qid=wrong_ids, gold=gold)
    with pytest.raises(AssertionError):
        qc.audit(tmp_path)


@pytest.mark.parametrize("argv", [[], ["--verify", "--write"]])
def test_explicit_and_exclusive_cli_modes(argv):
    with pytest.raises(SystemExit) as exc:
        qc.main(argv)
    assert exc.value.code == 2
