import numpy as np
import pytest
import torch

from scripts import chain_holdout as holdout
from scripts import chain_prefix as prefix
from scripts.chain_config import CONTROLS, MODELS
from src.effdl.chain import ChainSelector, select


def test_tight_vs_fixed():
    gold = np.arange(12)[None, :] < np.array([6, 7, 8])[:, None]
    data = {
        "gold": gold,
        "valid": np.ones_like(gold),
        "depth": np.array([4, 4, 5]),
        "group": np.arange(3),
        "rows": np.arange(3) * 10000 + 5,
        "excluded": 0,
    }
    order = np.tile(np.arange(8), (3, 1))
    data.update({m: np.tile(order, (4, 1, 1)) for m in MODELS})
    data.update({c: order.copy() for c in CONTROLS})
    data["zero"][0, [0, 6]] = [6, 0]
    data["graph_mlp"][-1, 1, 0] = 9
    report = holdout.evaluate_test(data)
    assert report["scores"]["zero"]["all"] == 3
    assert report["scores"]["zero"]["tight_all"] == 2
    assert report["strict_comparisons"]["zero"]["wins"] == 1
    assert not report["passes"]
    assert all(0 <= v["p"] <= v["p_holm"] <= 1 for v in report["strict_comparisons"].values())


def test_prior_evidence_or_theory_blocks_test_example():
    def theory(suffix, target=0):
        ids = [f"triple{i + 1}" for i in range(target, target + 6)]
        return {
            "triples": {
                f"triple{i + 1}": {"text": str(i) if i < 9 else suffix + str(i)} for i in range(12)
            },
            "rules": {},
            "questions": {
                "Q5": {
                    "QDep": 5,
                    "strategy": "proof",
                    "proofsWithIntermediates": [{"representation": " ".join(ids)}],
                }
            },
        }

    test = [theory("a", 1), theory("b"), theory("b", 1)]
    assert holdout.unseen(test, [[theory("a")]]) == 2
    assert [len(t["questions"]) for t in test] == [0, 0, 1]


def test_common_history_replays_full_model_and_ignores_future():
    torch.manual_seed(1)
    nets = [ChainSelector("graph_contrast", 5, 3)]
    inputs = (torch.randn(3, 10, 5), torch.rand(3, 10, 10, 3), torch.ones(3, 10, dtype=torch.bool))
    ref, _ = select(nets, *inputs, 8)
    torch.testing.assert_close(prefix.fixed_prefix(nets, *inputs, ref, "full"), ref)
    for mode in CONTROLS:
        alt = prefix.fixed_prefix(nets, *inputs, ref, mode)
        edited = ref.clone()
        edited[:, 3:] = edited[:, 3:].flip(1)
        new = prefix.fixed_prefix(nets, *inputs, edited, mode)
        torch.testing.assert_close(alt[:, :4], new[:, :4])


def test_local_hits_only_at_the_step_in_question():
    data = {
        "gold": np.array([[True, True, False, True]]),
        "valid": np.ones((1, 4), bool),
        prefix.MAIN: np.array([[[0, 1, 2]]]),
        **{k: np.array([[0, 1, 3]]) for k in CONTROLS},
    }
    alt = {k: data[k].copy() for k in CONTROLS}
    for block in prefix.summarize(data, alt).values():
        assert block["hurts"] == [0, 0, 1]
        assert block["helps"] == [0, 0, 0]
    alt["zero"][0, 2] = 1
    with pytest.raises(ValueError, match="repeats"):
        prefix.summarize(data, alt)
