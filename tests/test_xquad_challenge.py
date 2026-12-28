"""Small independent checks for the fixed listwise and transfer experiments."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.xquad_infer import compute, expansion, trec, validate_stage
from src.experiment import xquad_challenge as compare
from src.experiment import xquad_listwise as lw
from src.experiment import xquad_lite as mini


def test_reversal_and_clipping():
    first = np.arange(20).reshape(2, 10)
    scores = np.tile(np.arange(10, 0, -1), (2, 1))
    # Doc at position 2 in forward order is now fourth. Each order on its
    # own prefers another doc. Mean log probability resolves the disagreement.
    raw = np.array([[[0, -2, -7, -15, -18], [-18, -14, 0, -1, -10]]], float)
    before = raw.copy()
    result = lw.rerank(first, scores, np.array([0]), raw)
    assert result["forward"][0, 0] == 0
    assert result["reverse"][0, 0] == 2
    assert result["balanced"][0, 0] == result["primary"][0, 0] == 1
    for arr in result.values():
        np.testing.assert_array_equal(arr[1], first[1])
        np.testing.assert_array_equal(arr[:, 5:], first[:, 5:])
        np.testing.assert_array_equal(np.sort(arr[:, :5], axis=1), first[:, :5])
    np.testing.assert_array_equal(before, raw)
    with pytest.raises(ValueError):
        lw.rerank(first, scores, np.array([0]), raw * np.nan)


def test_primary_combines_margins_and_uses_same_five():
    ids = np.arange(50)[None, :]
    bge = -np.arange(20)[None, :].astype(float)
    more = np.full((1, 50), np.nan)
    top, scores, selected = lw.prepare(ids, bge, more)
    x = np.array([-0.8, -0.7, -9, -8, -10])
    modes = lw.rerank(top, scores, selected, np.array([[x, x[::-1]]]))
    assert modes["primary"][0, 0] == 0
    assert modes["balanced"][0, 0] == 1
    # Margin is strictly less than 3, not less than or equal.
    bge[0, 0] = 2
    assert len(lw.prepare(ids, bge, more)[2]) == 0
    more[0, 20:] = np.arange(30)
    assert lw.prepare(ids, bge, more)[0][0, 0] == 49


def test_top_probabilities_are_reindexed_by_digit():
    sample = {
        "choices": [
            {
                "logprobs": {
                    "content": [
                        {
                            "top_logprobs": [
                                {"token": "4", "logprob": -0.1},
                                {"token": "1", "logprob": -3},
                                {"token": "a", "logprob": -4},
                            ]
                        }
                    ]
                }
            }
        ],
        "usage": {"prompt_tokens": 80},
    }
    stats = lw.extract(sample)
    assert stats["scores"] == [-3, -4, -4, -0.1, -4]
    assert stats["observed"] == [True, False, False, True, False]
    with pytest.raises(ValueError):
        sample["choices"][0]["logprobs"]["content"][0]["top_logprobs"] = [
            {"token": "7", "logprob": -2}
        ]
        lw.extract(sample)


def test_expansion_uses_only_six_initial_scores(monkeypatch):
    docs = [f"p{i}" for i in range(50)]
    ids = np.tile(np.arange(50), (3, 1))
    scores = np.zeros((3, 50))
    scores[2, 0] = 0.35
    b = SimpleNamespace(questions=["a", "b", "c"], docs=docs, ids=ids, scores=scores)

    def score(pairs):
        return [1 if (q == "b" or p == "p9") else -1 for q, p in pairs]

    monkeypatch.setattr("scripts.xquad_infer.score_pairs", score)
    result = compute(b)
    assert expansion(scores, result).tolist() == [True, False, False]
    assert np.isfinite(result).sum(1).tolist() == [50, 20, 20]
    validate_stage(scores, result)
    result[0, -1] = np.nan
    with pytest.raises(AssertionError):
        validate_stage(scores, result)


def test_trec_rejects_malformed_ranks():
    line = trec(["X"], list("ABCDEFGHIJ"), np.arange(10)[None, :], "wide")
    assert line.splitlines()[0] == b"X Q0 A 1 10 wide"
    assert line.splitlines()[-1] == b"X Q0 J 10 1 wide"
    with pytest.raises(ValueError):
        trec(["X"], list("ABCDEFGHIJ"), np.zeros((1, 10), dtype=int), "wide")


def test_lite_cache_never_shifts_doc_ids():
    old = {"ids": np.tile(np.arange(50), (2, 1)), "logits": np.full((2, 50), np.nan)}
    old["logits"][0, 20:] = 2
    ids = np.array([[80, 19, 30], [2, 11, 45]])
    got = mini.reuse(ids, old, np.arange(40).reshape(2, 20))
    np.testing.assert_allclose(got, [[np.nan, 19, 2], [22, 31, np.nan]], equal_nan=True)
    with pytest.raises(ValueError):
        mini.sort(ids, got)


def test_exact_p_by_enumeration():
    a = np.array([0.12, -0.16, 0.22, 0.1, -0.02, 0.22, 0.1])
    g = [3, 3, 7, 9, 13, 17, 17]
    s = compare.sign_flip(a, g)
    d = np.array([-0.04, 0.22, 0.1, -0.02, 0.32])
    exhaustive = [
        abs(d @ np.array(e)) >= abs(a.sum()) - 1e-12 for e in itertools.product([-1, 1], repeat=5)
    ]
    assert s["exact"] and s["p_value"] == np.mean(exhaustive)
    assert compare.sign_flip(np.zeros(4), list(range(4)))["p_value"] == 1
    assert compare.sign_flip(np.ones(6), list(range(6)))["p_value"] == pytest.approx(2 / 64)
    assert compare.holm({"x": 0.01, "z": 0.011, "w": 0.9}) == {"x": 0.03, "z": 0.03, "w": 0.9}


def test_published_reproduction():
    compare.evaluate(verify=True)


def test_replay_rejects_malformed_stage():
    for shape in ((50,), (1, 49), (1, 50, 1)):
        with pytest.raises(ValueError):
            validate_stage(np.zeros(shape), np.zeros(shape))
    data = np.full((1, 50), np.nan)
    data[:, :20] = 2.0
    data[:, 49] = -np.inf
    with pytest.raises(ValueError):
        validate_stage(np.zeros_like(data), data)


def test_packed_stage_is_label_free(tmp_path, monkeypatch):
    from scripts import xquad_infer as infer

    monkeypatch.setattr(infer, "STAGE", tmp_path / "stage.npz")
    infer.pack_stage()
    with np.load(infer.STAGE) as s, np.load(compare.STAGE) as original:
        assert set(s.files) == {"ids", "scores", "qids", "logits"}
        for key in s.files:
            np.testing.assert_array_equal(s[key], original[key])
