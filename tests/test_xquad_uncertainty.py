"""Small independent checks of clustered inference and rounding sensitivity."""

import json

import numpy as np
import pytest

from src.experiment.xquad_uncertainty import DRAWS, SEED, assess, main


def test_question_weighting_and_whole_passage_resampling():
    # The first passage has three questions and the second only one.
    gold = np.array(["a", "a", "a", "b", "c", "c"])
    top = np.array([["a", "b"], ["b", "a"], ["c", "b"], ["a", "b"], ["c", "a"], ["c", "b"]])
    values = np.array([1, 1 / np.log2(3), 0, 1 / np.log2(3), 1, 1])
    result = assess(top, gold)
    assert result["ndcg10"] == pytest.approx(values.mean())
    assert result["rank_counts"]["1"] == 3 and result["rank_counts"]["2"] == 2
    assert result["misses"] == 1
    assert result["examples"][0] == {"row": 2, "doc": "a", "rank": None, "ndcg10": 0.0}

    ids = np.unique(gold)
    blocks = [values[gold == doc] for doc in ids]
    draw = np.random.default_rng(SEED).integers(len(ids), size=(DRAWS, len(ids)), dtype=np.int32)
    means = [np.concatenate([blocks[i] for i in row]).mean() for row in draw]
    np.testing.assert_allclose(result["ci95"], np.quantile(means, [0.025, 0.975]))
    omitted = [values[gold != doc].mean() for doc in ids]
    loo = result["leave_one_out"]
    assert loo["min"] == pytest.approx(min(omitted))
    assert loo["max"] == pytest.approx(max(omitted))
    assert loo["max_excluded_doc"] == ids[np.argmax(omitted)]
    assert loo["max_abs_change"] == pytest.approx(np.max(abs(np.array(omitted) - values.mean())))
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_only_first_ten_positions_count():
    top = [list(range(11)), list(range(11))]
    result = assess(top, [9, 10])
    assert result["ndcg10"] == pytest.approx(0.5 / np.log2(11))
    assert result["rank_counts"]["10"] == result["misses"] == 1


def test_display_precision_changes_rounding_bounds_only(tmp_path, capsys):
    path = tmp_path / "run.npz"
    np.savez(path, gold=[1, 2], run=[[1], [2]])
    main(["--archive", str(path), "--method", "run", "--external", "0.99000"])
    report = json.loads(capsys.readouterr().out)
    assert report["external_rounding_bounds"] == [0.989995, 0.990005]
    np.testing.assert_allclose(report["gap_rounding_bounds"], [0.009995, 0.010005])
    coarse = assess([[1], [2]], [1, 2], 0.99)
    assert coarse["external_rounding_bounds"] == [0.985, 0.995]
    assert coarse["gap"] == report["gap"] == pytest.approx(0.01)
    assert coarse["ci95"] == report["ci95"] == [1, 1]
    assert "paired" not in report and "gap_ci95" not in report


@pytest.mark.parametrize(
    ("top", "gold", "external"),
    [
        ([[0], [1]], [1, 1], 0.9),
        ([[0, 0], [1, 2]], [0, 1], 0.9),
        ([[1]], [1, 2], 0.9),
        ([[1], [2]], [1, 2], float("nan")),
        ([[1], [2]], [1, 2], 99.093),
        ([[1], [2]], ["a", "b"], 0.5),
    ],
)
def test_invalid_inputs(top, gold, external):
    with pytest.raises(ValueError):
        assess(top, gold, external)


def test_released_adaptive_run_without_network(capsys):
    main([])
    report = json.loads(capsys.readouterr().out)
    assert report["n"] == 1190 and report["documents"] == 240
    assert report["ndcg10"] == pytest.approx(0.9907325122339067, abs=1e-12)
    assert report["gap"] == pytest.approx(report["ndcg10"] - 0.99093)
    assert report["gap_rounding_bounds"][1] < 0
    assert report["one_rank2_to_rank1_gain"] > abs(report["gap"])
    assert report["leave_one_out"]["above_external"] == 22
    np.testing.assert_allclose(report["ci95"], [0.9864245830104905, 0.9943533273224661])
