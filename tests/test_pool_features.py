"""Small synthetic checks independent of model, GPU, and SberQuAD files."""

import numpy as np
from sklearn.feature_extraction.text import TfidfTransformer

from scripts import pool_features as pool
from src.experiment.retrieval import BM25


def test_query_mask_removes_stems_and_renormalizes():
    docs = ["река 42 лес", "реки лес", "река 42 море", "реки"]
    bm = BM25(docs)
    counts = bm.cv.transform(docs).astype(float)
    transformer = TfidfTransformer()
    tf = transformer.fit_transform(counts).tocsr()
    ids = np.tile(np.arange(len(docs)), (2, 1))
    fields, graph = pool.query_features(
        ["реки река 42", "вне_словаря"],
        ids,
        bm.cv,
        tf,
        transformer.idf_,
        np.array(counts.sum(1)).ravel(),
        (tf @ tf.T).toarray(),
    )
    assert graph.dtype == np.float16
    expected = np.zeros((4, 4))
    expected[0, 1] = expected[1, 0] = 1
    np.testing.assert_array_equal(graph[0], expected)
    np.testing.assert_array_equal(fields[0][0], [1, 0.5, 1, 0.5])
    np.testing.assert_array_equal(fields[2][0], [1, 0, 1, 0])
    np.testing.assert_array_equal(fields[0][1], np.zeros(4))
    pure = (tf @ tf.T).toarray()
    np.fill_diagonal(pure, 0)
    np.testing.assert_array_equal(graph[1], pure.astype(np.float16))


def test_prepare_ignores_labels_and_ids_in_features(monkeypatch, tmp_path):
    docs = [f"область {i} берег" for i in range(110)]
    question = {"question": "область 42", "id": 101}
    gold = np.array([42])
    monkeypatch.setattr(pool, "partition", lambda split: (docs, [question], gold))
    monkeypatch.setattr(pool, "CACHE", tmp_path)
    monkeypatch.setattr(
        pool, "embeddings", lambda texts, role, device: np.ones((len(texts), 2), dtype=np.float32)
    )
    with np.load(pool.prepare("train")) as first:
        saved = dict(first)
    assert saved["ids"].shape == (1, 50)
    assert saved["ids"][0, 0] == 42
    assert saved["x"].shape == (1, 50, len(pool.NAMES))
    assert saved["graph"].shape == (1, 50, 50)
    assert saved["names"].tolist() == list(pool.NAMES)
    question["id"] = 77
    gold[0] = 5
    with np.load(pool.prepare("train")) as second:
        for key in ("x", "graph", "ids"):
            np.testing.assert_array_equal(second[key], saved[key])
        assert second["gold"].item() == 5
        assert second["qid"].item() == 77
