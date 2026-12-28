"""Frozen risk transfer. Tests never fit to the XQuAD data or rerun training."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.effdl import gdn_risk as risk


def test_aligned_features_have_no_query_or_passage_ids():
    scores = np.array([[5, 3, 2, 1, 0]], dtype=float)
    compact = np.array(
        [
            [[7, 3, 5, 1, 0]],
            [[6, 6, 5, 4, 3]],
            [[4, 6, 7, 2, 0]],
        ]
    )
    table = risk.features(scores, compact)
    base = risk.features(scores)
    np.testing.assert_allclose(base[0], [5, 2, 1, np.exp(5) / np.exp(scores).sum()])
    np.testing.assert_allclose(table[:, :4], base)
    gaps = np.array([2, 0, -3])
    np.testing.assert_allclose(table[0, 4:], [gaps.mean(), gaps.std(), 2 / 3, 2 / 3])
    with pytest.raises(ValueError):
        risk.features(scores[:, ::-1], compact)
    with pytest.raises(ValueError):
        risk.features(scores, compact[:2])


def test_risk_selection_ties_use_bge_then_original_order():
    rows = np.arange(63)
    scores = np.zeros((63, 5))
    scores[0, 0] = 2
    scores[1, 0] = 3
    probabilities = np.zeros(63)
    probabilities[1] = 1.0
    used = risk._select(rows, scores, probabilities)
    np.testing.assert_array_equal(used, np.arange(1, 62))


def test_source_and_inference_stages_do_not_read_target_labels(monkeypatch):
    load = np.load
    permitted = {
        "local_cascade.npz",
        "retrieval_top10.npz",
        "routed_gated_deltanet.npy",
        "routed_full_attn.npy",
    }

    def guarded(path, *args, **kwargs):
        assert Path(path).name in permitted
        return load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", guarded)
    model = json.loads(risk.FIT.read_text())
    risk.check_fit(model)
    permitted.clear()
    permitted.update(
        {
            "xquad_stage.npz",
            "xquad_lite.npz",
            "xquad_length.npz",
            "xquad_length_llm.npz",
            "xquad_route.npz",
        }
    )
    orders = risk.rankings(model)
    for name in ("bge_only", "mha", "gdn", "linear", "gap"):
        assert len(orders[name + "_active"]) == 61


def test_scorer_and_released_transfer_without_refit(monkeypatch):
    def no_fit():
        pytest.fail("Verification must not refit")

    monkeypatch.setattr(risk, "fit", no_fit)
    wide, scores, rows, _, raw, _, _, gdn, mha = risk.frozen()
    with np.load(risk.ORDERS) as data:
        for model, z in (("bge_only", None), ("gdn", gdn), ("mha", mha)):
            used = risk.active(rows, scores, z, method=model)
            np.testing.assert_array_equal(used, data[model + "_active"])
            order = risk.finish(wide, used, raw[np.isin(rows, used)])
            np.testing.assert_array_equal(order, data[model])
            for new, old in zip(order, wide, strict=True):
                np.testing.assert_array_equal(new[1:], old[old != new[0]])
    risk.run(verify=True)
