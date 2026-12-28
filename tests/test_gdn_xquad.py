"""Label-free selection, bounded evidence, and exact replay of both GDN protocols."""

import numpy as np
import pytest
import torch

from src.effdl import gdn_eval, gdn_reading
from src.effdl.gdn_xquad import active, bge_tail, rank
from src.effdl.train import SPAN


def test_challenge_needs_two_votes_for_the_same_rival():
    rows = np.array([3, 5, 6, 8])
    z = np.zeros((3, 4, 5))
    linear = np.zeros_like(z)
    linear[1, 0, 3] = 1
    z[:2, 1, 1] = 1
    z[0, 2, 2] = z[2, 2, 3] = 1
    np.testing.assert_array_equal(active(rows, linear, z), [3, 5])
    wide = np.tile(np.arange(10), (10, 1))
    raw = np.array([[0, -2, -3, 0, -1], [0, 5, 0, 0, 0]])
    result = rank(wide, None, rows, linear, z, raw)
    np.testing.assert_array_equal(result[3, :5], [0, 3, 4, 1, 2])
    np.testing.assert_array_equal(result[5, :5], [1, 0, 2, 3, 4])
    np.testing.assert_array_equal(result[[6, 8]], wide[[6, 8]])
    with pytest.raises(ValueError):
        rank(wide, None, rows, linear, z, raw[:1])


def test_margin_requires_every_seed_and_risk_uses_no_linear_logits():
    rows = np.arange(64)
    z = np.zeros((3, 64, 5))
    scores = np.zeros((64, 10))
    z[:, :, 0] = np.log(2)
    z[2, 11, 0] = 0.1
    np.testing.assert_array_equal(active(rows, None, z, "margin"), [11])
    # Three rows with stronger support than all the others are not selected.
    scores[[0, 12, 32], 0] = 12.0
    chosen = active(rows, None, z, "risk", scores=scores)
    np.testing.assert_array_equal(chosen, np.delete(rows, [0, 12, 32]))
    with pytest.raises(ValueError):
        active(rows, None, z, "risk")
    with pytest.raises(ValueError):
        active(rows, None, z, "challenge")


def test_support_is_bounded_and_tail_never_changes_a_winner():
    wide = np.tile(np.arange(10), (2, 1))
    rows = np.array([0, 1])
    linear = np.zeros((3, 2, 5))
    linear[:, :, 2] = 10
    gdn = np.zeros_like(linear)
    gdn[:, :, 4] = 100
    raw = np.array([[0, -12, -0.5, -12, -0.1], [0, 2, 1, 0, 1]])
    alt = rank(wide, None, rows, linear, gdn, raw, "confidence")
    np.testing.assert_array_equal(alt[:, 0], [4, 1])
    tail = rank(wide, np.zeros_like(wide), rows, linear, gdn, raw, "tail")
    np.testing.assert_array_equal(tail[:, 0], [0, 1])
    np.testing.assert_array_equal(tail[:, 1], [4, 4])
    np.testing.assert_array_equal(tail[:, 5:], wide[:, 5:])
    plain = bge_tail(wide, rows, linear, raw)
    np.testing.assert_array_equal(plain[1, :5], [1, 0, 2, 3, 4])


def test_confidence_equals_brute_force_over_legal_spans():
    rng = torch.Generator().manual_seed(7)
    logits = torch.randn((3, 49, 2), generator=rng)
    mask = torch.rand((3, 49), generator=rng) > 0.2
    mask[:, 0] = mask[:, -1] = True
    logits[:, 0, 0] = logits[:, -1, 1] = 9
    logits[~mask] = 999
    expected = []
    for row, valid in zip(logits, mask, strict=True):
        p = row.masked_fill(~valid[:, None], -torch.inf).softmax(0)
        expected.append(
            max(
                p[i, 0] * p[j, 1]
                for i in range(len(row))
                for j in range(i, min(i + SPAN, len(row)))
            ).log()
        )
    torch.testing.assert_close(gdn_reading.confidence(logits, mask), torch.stack(expected))
    with pytest.raises(ValueError, match="empty"):
        gdn_reading.confidence(logits, torch.zeros_like(mask))


def test_prediction_paths_exclude_labels_and_metrics(monkeypatch):
    original = np.load

    def checked(path, *args, **kwargs):
        if str(path).endswith("/xquad.npz"):
            pytest.fail("Opened the relevance file during inference")
        return original(path, *args, **kwargs)

    with original(gdn_reading.FEATURES) as saved:
        archive = type(saved)
    read = archive.__getitem__

    def guarded(self, key):
        if key == "gold" or key.endswith("_metrics"):
            pytest.fail(f"Read {key} during inference")
        return read(self, key)

    monkeypatch.setattr(archive, "__getitem__", guarded)
    monkeypatch.setattr(np, "load", checked)
    a = gdn_eval.predictions()
    b = gdn_reading.reading_orders()
    np.testing.assert_array_equal(a["bge_tail"], b["none_tail"])
    np.testing.assert_array_equal(a["linear"][:, 0], b["gated_deltanet_tail"][:, 0])


def test_released_orders_scores_and_trec():
    gdn_eval.run(verify=True)
    gdn_reading.run(verify=True)
