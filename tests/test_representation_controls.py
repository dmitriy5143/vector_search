"""Numerical controls, official baselines and resource accounting on rus-XQuAD."""

import json

import numpy as np
import pytest

from src.experiment import representation_controls as controls


def test_pagerank_has_no_self_edges_and_converges():
    docs = controls.normal(np.array([[1.0, 0], [0.9, 0.2], [0.2, 0.8], [0, 1.0]]))
    p = controls.transition(docs, k=2).toarray()
    np.testing.assert_array_equal(np.diag(p), 0)
    np.testing.assert_allclose(p.sum(axis=0), 1)
    assert (p > 0).sum() == 8
    seed = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    expected = np.linalg.solve(np.eye(4) - 0.5 * p, 0.5 * seed.T).T
    actual = controls.diffuse(p, seed)
    np.testing.assert_allclose(actual, expected, atol=2e-7)
    np.testing.assert_allclose(actual.sum(axis=1), 1)
    with pytest.raises(ValueError):
        controls.transition(docs, 4)


def test_sparse_thresholding_preserves_sign_norm_and_tie_order():
    docs = np.array([[3.0, -4.0, 3.0, 1.0], [0, 0, 0, 0]], dtype=np.float32)
    sparse = controls.sparse_rows(docs, 2)
    np.testing.assert_allclose(sparse.toarray(), [[0.6, -0.8, 0, 0], [0, 0, 0, 0]])
    assert controls.nbytes(sparse) == 4 * 4 + 4 * 4 + 3 * 4
    with pytest.raises(ValueError):
        controls.sparse_rows(docs, 5)


def test_signed_quantization_and_packed_hamming():
    d = np.array([[1, -0.5, 0, 0.25], [-1, 0, 0.75, -1]], dtype=np.float32)
    codes, factors = controls.build("int8", d)
    assert codes.dtype == np.int8 and factors.dtype == np.float32
    np.testing.assert_allclose(codes * factors[:, None], d, atol=1 / 254)
    scores = controls.score("binary", controls.build("binary", d), d)
    np.testing.assert_array_equal(scores, [[0, -3], [-3, 0]])


def test_saved_resources_rankings_and_ndcg_from_gold_positions():
    controls.verify()
    saved = json.loads(controls.REPORT.read_text())["methods"]
    assert len(saved) == 17
    with np.load(controls.RAW, allow_pickle=False) as raw:
        for i, k in enumerate(controls.METHODS):
            _, cols = np.nonzero(raw[k] == raw["gold"][:, None])
            expected = np.sum(1 / np.log2(2 + cols)) / len(raw["gold"])
            assert saved[k]["ndcg10"] == pytest.approx(expected)
            assert saved[k]["p50_us"] == np.median(raw["ns"][i]) / 1000
            assert saved[k]["index_bytes"] == raw["sizes"][i]
            assert saved[k]["single_vs_batch_changed_top1"] == 0
    assert saved["pca64"]["index_bytes"] == 4 * (384 + 384 * 64 + 240 * 64)
    assert saved["ppr"]["index_bytes"] == 240 * 384 * 4 + 240 * 8 * 8 + 241 * 4
    assert saved["int8"]["index_bytes"] == 240 * (384 + 4)
    assert saved["binary"]["index_bytes"] == 240 * 48
    for name in controls.MODES:
        assert (
            saved["blend_" + name]["index_bytes"]
            == saved["bm25"]["index_bytes"] + saved[name]["index_bytes"]
        )


def test_archived_inputs_have_no_qrels_and_amount_of_hamming_ties():
    with np.load(controls.INPUT, allow_pickle=False) as src:
        assert "gold" not in src and "qrels" not in src
    docs, q, _, _, _, _ = controls.load_inputs()
    index = controls.build("binary", docs)
    assert index[0].shape == (240, 48)
    count = 0
    with np.load(controls.RAW, allow_pickle=False) as raw:
        for start in range(0, len(q), 128):
            s = controls.score("binary", index, q[start : start + 128])
            count += int(((s == s.max(axis=1, keepdims=True)).sum(axis=1) > 1).sum())
            order = np.argsort(-s, axis=1, kind="stable")[:, :10]
            np.testing.assert_array_equal(order, raw["binary"][start : start + 128])
    assert count == 160
