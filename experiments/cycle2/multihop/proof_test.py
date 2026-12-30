"""Offline agreement with the original strict and eight-place ProofWriter archive."""

import json

import torch

from src.effdl.chain import ChainSelector, select

from .fit import BASE, HERE
from .proof_fit import NoMatrix
from .proof_score import report


def test_no_matrix_forward_is_the_same_intervention_as_zero():
    torch.manual_seed(42)
    model = ChainSelector(BASE, 20, 8)
    cold = NoMatrix(BASE, 20, 8)
    cold.load_state_dict(model.state_dict())
    data = torch.randn(3, 14, 20), torch.randn(3, 14, 14, 8), torch.ones(3, 14, dtype=torch.bool)
    _, ref = select([model], *data, 8, "zero")
    _, pred = select([cold], *data, 8)
    torch.testing.assert_close(pred, ref, rtol=0, atol=0)


def test_archived_proof_contrasts():
    result = report()
    assert result == json.loads((HERE / "proof_scores.json").read_text())
    assert result["theories"] == 643
    scores = result["counts"]
    assert scores["frozen"]["strict"] == 489 and scores["off"]["strict"] == 469
    assert scores["frozen"]["all"] == 641 and scores["off"]["all"] == 610
    assert scores["plain_gates"]["strict"] == 486 and scores["score_only"]["strict"] == 487
    for field in ("strict", "all"):
        for key in ("frozen", "full_cpu"):
            contrast = result["contrasts"][field][key + "_minus_cold"]
            assert (
                contrast["wins"] - contrast["losses"] == scores[key][field] - scores["cold"][field]
            )
            assert ("p_holm" in contrast) == (field == "strict")
