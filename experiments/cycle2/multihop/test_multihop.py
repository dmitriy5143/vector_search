"""Small sample controls, ablations and offline prediction verification."""

import json

import numpy as np
import pytest
import torch

from src.effdl.chain import select

from .features import D, E, candidates, features, groups, split
from .fit import BASE, HERE, PRIMARY, STEPS, init
from .score import strict_and_full, summarize


def test_support_group_transitivity():
    labels = groups([["A", "B"], ["E", "F"], ["C", "D"], ["B", "C"]])
    assert labels[0] == labels[2] == labels[3] != labels[1]


def test_question_and_full_support_leakage():
    dev = [(0, "dev", "who", frozenset("AB"))]
    train = [
        (0, "train1", "who", frozenset("BD")),
        (1, "train2", "when", frozenset("AB")),
        (2, "train3", "when", frozenset("AC")),
    ]
    assert split(train, dev, 1) == (train[2:], 2)


def test_input_ignores_order_repeated_titles_and_answers():
    ctx = {
        "title": ["Mars", "Sun", "Sun", "Moon", "Sea"],
        "sentences": [["Planet"], ["Star"], ["Star"], ["Night"], ["Water"]],
    }
    item = {
        "id": "Q",
        "context": ctx,
        "answer": "Mars",
        "supporting_facts": {"title": ["Moon", "Sea"]},
    }
    docs = candidates(item)
    assert len(docs) == 4
    flipped = {k: v[::-1] for k, v in ctx.items()}
    assert docs == candidates({"id": "Q", "context": flipped})
    x, edges = features("Which planet?", docs)
    assert not x[4:].any() and not edges[4:].any() and not edges[:, 4:].any()


def test_strict_prefix_and_padding():
    valid = np.array([[True, True, True, True, False]])
    gold = np.array([[True, False, True, False, False]])
    strict, full = strict_and_full(np.array([[0, 1, 2, 3]]), valid, gold)
    assert not strict[0] and full[0]
    for order in [[0, 2, 3, 4], [0, 2, 2, 3]]:
        with pytest.raises(ValueError):
            strict_and_full(np.array([order]), valid, gold)


def test_strength_initially_equivalent_to_original_but_trainable():
    new, base = init(PRIMARY, 42), init(BASE, 42)
    inputs = (torch.randn(3, 6, D), torch.randn(3, 6, 6, E), torch.ones(3, 6, dtype=torch.bool))
    _, old = select([base], *inputs, STEPS)
    _, new_logits = select([new], *inputs, STEPS)
    torch.testing.assert_close(new_logits, old, atol=0, rtol=0)
    new_logits[:, 1:].sum().backward()
    assert new.strength.grad.abs().min() > 0
    with torch.no_grad():
        new.strength[0].fill_(1)
        _, changed = select([new], *inputs, STEPS)
        torch.testing.assert_close(changed[:, 0], old[:, 0], atol=0, rtol=0)
        assert not torch.equal(changed[:, 1], old[:, 1])
        new.enabled = False
        _, disabled = select([new], *inputs, STEPS)
        torch.testing.assert_close(disabled, old, atol=0, rtol=0)


def test_saved_results():
    assert summarize() == json.loads((HERE / "scores.json").read_text())


def test_training_without_matrix_matches_off_mode_and_preserves_graph():
    from .state_fit import NoMatrix

    model = init(BASE, 42)
    cold = NoMatrix()
    cold.load_state_dict(model.state_dict())
    x, e = torch.randn(4, 8, D), torch.randn(4, 8, 8, E)
    data = x, e, torch.ones(4, 8, dtype=torch.bool)
    _, reference = select([model], *data, STEPS, "zero")
    _, actual = select([cold], *data, STEPS)
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    actual.sum().backward()
    assert cold.gates.weight.grad is None
    assert cold.qkv.weight.grad is None
    assert cold.graph.message.weight.grad.abs().max() > 0


def test_short_pools_retain_original_progress():
    from .state_fit import prefix

    net = init(BASE, 44)
    data = torch.randn(5, 7, D), torch.randn(5, 7, 7, E), torch.ones(5, 7, dtype=torch.bool)
    for mode in ["full", "zero"]:
        expected, _ = select([net], *data, 4, mode)
        np.testing.assert_array_equal(prefix([net], data, mode)[-1], expected[:, :2].numpy())


def test_held_out_state_ablation():
    from .state_score import report

    result = report()
    assert result == json.loads((HERE / "state.json").read_text())
    for task in ("hotpot", "wiki"):
        block = result[task]
        contrast = block["paired"]["off"]
        assert (
            contrast["wins"] - contrast["losses"] == block["strict"][BASE] - block["strict"]["off"]
        )
        assert (
            sum(contrast[k] for k in ("both_correct", "wins", "losses", "both_wrong")) == block["n"]
        )
    assert result["all_hotpot"]["n"] == 7405
    assert set(result["extra"]["sizes"]["2"]["strict"].values()) == {21}
