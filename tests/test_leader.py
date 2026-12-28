"""Protect rank, budget, GDN ablation and the diagnostic cases from regressions."""

import numpy as np
import pytest

from scripts.leader_infer import finalize, pending, run
from src.effdl.leader import decisions, promote
from src.effdl.leader_eval import compute, holm, paired_test
from src.effdl.leader_infer import RUN, low
from src.effdl.rescue import choose, rankings
from src.effdl.rescue_eval import run as score_rescue
from src.effdl.rescue_sber import sample


def test_move_to_front_all_positions():
    x = np.arange(80).reshape(8, 10)
    r = np.array([5, 1, 7, 2, 4])
    result = promote(x, r, np.arange(5))
    for j, i in enumerate(r):
        row = x[i].tolist()
        row.insert(0, row.pop(j))
        np.testing.assert_array_equal(result[i], row)
    np.testing.assert_array_equal(result[[0, 3, 6]], x[[0, 3, 6]])
    np.testing.assert_array_equal(x.ravel(), np.arange(80))


@pytest.mark.parametrize(
    "rows,choice",
    [([0, 0], [1, 2]), ([1], [-1]), ([-1], [0]), ([0], [5]), ([9], [1]), ([0], [2.5])],
)
def test_bad_row_and_unavailable_document(rows, choice):
    with pytest.raises(ValueError):
        promote(np.arange(20).reshape(2, 10), np.asarray(rows), np.asarray(choice))


def test_scores_single_and_batch():
    b = np.tile([0.0, -2.0, -3.0, -4.0, -5.0], (4, 1))
    q = np.array([[0, 1, -1, -1, -1], [0, 2.1, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0]])
    z = np.zeros((3, 4, 5))
    z[:, 0, 1] = 3
    z[:, 1, 0] = 1
    z[:2, 2, 1] = 0.5
    np.testing.assert_equal(decisions(b, q)["bge_gap"], [0, 1, 0, 0])
    out = decisions(b, q, z)
    np.testing.assert_equal(out["check"], [0, 0, 0, 0])
    np.testing.assert_equal(out["signed"], [1, 0, 0, 0])
    np.testing.assert_equal(out["vote"], [1, 0, 1, 0])
    np.testing.assert_equal(out["unanimous"], [1, 0, 1, 0])
    np.testing.assert_equal(choose(b, q, z), [1, 0, 0, 0])
    np.testing.assert_equal(choose(b, q, z, True), [1, 0, 1, 0])
    for i in range(len(b)):
        mini = decisions(b[i : i + 1], q[i : i + 1], z[:, i : i + 1])
        for k, v in out.items():
            assert v[i] == mini[k][0]


def test_sparse_fully_equivalent_on_random_and_empty_disputes():
    rng = np.random.default_rng(42)
    for n in (1, 137):
        b = -np.sort(rng.normal(size=(n, 5)), axis=1)
        z = rng.normal(size=(3, n, 5))
        for q in (b, rng.normal(size=(n, 5))):
            _, used, j = pending(b, q)
            sub = np.stack((z[:, used, 0], z[:, used, j]), axis=-1)
            np.testing.assert_array_equal(finalize(b, q, sub), choose(b, q, z))


@pytest.mark.parametrize("index", range(3))
def test_nonfinite(index):
    arrays = [np.zeros((2, 5)), np.zeros((2, 5)), np.zeros((3, 2, 5))]
    arrays[index].flat[0] = np.nan
    for func in (choose, decisions):
        with pytest.raises(ValueError):
            func(*arrays)


def test_extra_scope_exact_boundaries():
    x = np.array([[-1, -4], [0, -3], [-1, -3], [3, -5], [-5, -10]])
    np.testing.assert_array_equal(low(x), [0, 4])


def test_group_dependence_and_holm():
    d = np.array([1.0, 1.0, 1.0, 1.0])
    assert paired_test(d, np.arange(4)) == 0.125
    assert paired_test(d, np.zeros(4)) == 1.0
    assert holm({"x": 0.3, "y": 0.02, "z": 0.025}) == {"x": 0.3, "y": 0.06, "z": 0.06}


def test_blind_replay_without_labels(monkeypatch):
    original = np.load

    def guard(path, *args, **kwargs):
        if str(path).endswith(("/xquad.npz", "/retrieval_top10.npz")):
            raise ValueError("Should not access gold")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", guard)
    for extra in (False, True):
        data = compute(extra)
        order, _ = rankings(extra)
        key = "all166_pool2" if extra else "all93_pool2"
        np.testing.assert_array_equal(order["control"], data[key])
        np.testing.assert_array_equal(order["gdn"], order["linear"])
    idx, ids, b, _ = sample()
    assert len(set(idx)) == 64 and ids.shape == b.shape == (64, 5)


def test_sparse_evidence_and_rank_stability():
    result = run(verify=True)
    with np.load(RUN / "rescue_sparse.npz") as d:
        assert d["pairs"].shape == (6, 2)
        assert np.all(d["pairs"][:, 0] != d["pairs"][:, 1])
    with np.load(RUN / "rescue_orders.npz") as r, np.load("results/xquad.npz") as x:
        np.testing.assert_array_equal(result, r["gdn"])
        diff = np.flatnonzero(result[:, 0] != r["control"][:, 0])
        assert len(diff) == 1 and x["qid"][diff[0]] == "5726449f1125e71900ae1928"
        assert int((result[:, 0] == x["gold"]).sum()) == 1179


@pytest.mark.parametrize("scope", ["93", "166", "sber"])
def test_prediction_audit(scope):
    score_rescue(scope, verify=True)
