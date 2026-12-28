import numpy as np
import pytest
import torch
from torch.nn import functional as F

from src.reranker.linear import MODES, Features, ListRanker, _coverage, mix
from src.reranker.linear_train import check_split, metrics, rank, targets


def test_linear_matches_explicit_positive_kernel_and_gradients():
    torch.manual_seed(7)
    q, k, v = [torch.randn(2, 4, 9, 8, dtype=torch.float64, requires_grad=True) for _ in range(3)]
    kernel = (1 + F.elu(q)) @ (1 + F.elu(k)).transpose(-2, -1)
    reference = (kernel / kernel.sum(-1, keepdim=True)) @ v
    result = mix(q, k, v, "linear")
    torch.testing.assert_close(result, reference)
    expected = torch.autograd.grad(reference.square().sum(), (q, k, v))
    actual = torch.autograd.grad(result.square().sum(), (q, k, v))
    for left, right in zip(expected, actual, strict=False):
        torch.testing.assert_close(left, right)


@pytest.mark.parametrize("mode", MODES)
def test_candidate_permutations(mode):
    torch.manual_seed(4)
    scorer = ListRanker(mode)
    feat = Features(["Гора Кавказа", "Песня", "Высокая гора"])(
        ["Какая гора?"], [[0, 1, 2]], [[3, 0, 5]], [[0.8, 0.6, 0.9]]
    )
    order = [1, 2, 0]
    torch.testing.assert_close(scorer(feat[:, order]), scorer(feat)[:, order])


def test_window_counts_each_term_once():
    assert _coverage(["a", "a"] + ["c"] * 11 + ["b"], {"a": 2, "b": 1}) == (3, 2, 2)
    assert _coverage(["a", "a"] + ["c"] * 10 + ["b"], {"a": 2, "b": 1}) == (3, 3, 2)


def test_conflicting_training_inputs():
    train = {"docs": np.array(["Ответ."]), "questions": ["А?"], "gold": np.array([0])}
    validation = {"docs": np.array(["ответ"]), "questions": ["Б?"], "gold": np.array([0])}
    with pytest.raises(ValueError, match="duplicate docs"):
        check_split(train, validation)
    with pytest.raises(ValueError, match="Duplicate documents"):
        targets(np.array([[0, 0]]), np.array([0]))


def test_missing_positive_is_a_miss_and_ties_preserve_order():
    ids = np.array([[0, 1], [1, 2]])
    gold = np.array([1, 0])
    keep, labels = targets(ids, gold)
    assert keep.tolist() == [True, False]
    assert labels[keep].tolist() == [1]
    result = rank(ids, np.ones_like(ids))
    np.testing.assert_array_equal(result, ids)
    assert metrics(result, gold) == {"hit1": 0.0, "hit5": 0.5, "mrr": 0.25}


def test_saved_ensemble_replays_with_scores_and_empty_query():
    from pathlib import Path

    from src.reranker.linear import LinearReranker

    root = Path(__file__).resolve().parents[1]
    reranker = LinearReranker(["Снег в лесу", "Когда снег?", "Город"], weights_dir=root / "results")
    ids = np.array([[0, 1, 2], [2, 1, 0]])
    bm = np.array([[0, 0, 0], [3, 0, 0]])
    dense = np.array([[0.7, 0.7, 0.7], [0.9, 0.8, 0.7]])
    ranking = reranker.rank(["", "Какой город?"], ids, bm, dense)
    np.testing.assert_array_equal(np.sort(ranking), np.sort(ids))
    assert ranking[1, 0] == 2


def test_paired_bootstrap_for_identical_predictions():
    from src.reranker.linear_train import paired_intervals

    ids = np.array([[0, 1], [1, 2], [2, 3]])
    intervals = paired_intervals({"linear": ids, "no_attention": ids}, np.array([0, 0, 2]))
    assert intervals["no_attention"] == {"delta": 0.0, "ci95": [0.0, 0.0]}
