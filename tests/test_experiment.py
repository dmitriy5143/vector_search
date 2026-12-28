import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.experiment.agent import TopicAgent
from src.experiment.data import canonical
from src.experiment.metrics import paired, per_question, qa_metrics
from src.experiment.reader import QwenReader, extract_span
from src.experiment.retrieval import BM25, rrf, scale, top


def test_evaluate_answer_not_context():
    assert qa_metrics("1905 году", ["В 1905 году.", "1905 году!"]) == (1, 1)
    assert qa_metrics("Лев Лев Толстой", ["Лев Толстой"]) == (0, 0.8)
    assert qa_metrics("Он жил в Москве", ["Москве"]) == (0, 0.4)
    assert qa_metrics("", [""]) == (0, 0)
    assert canonical(" ЁЖ —  это  ёж") == "еж это еж"


def test_retrieval_cutoff_and_cluster_bootstrap():
    data = per_question(np.array([[0, 1], [1, 2], [4, 5]]), [0, 2, 3])
    assert data["mrr10"].tolist() == [1, 0.5, 0]
    stats = paired([1, 0, 1], [0, 0, 1], [3, 3, 4], n=100)
    assert stats["wins"] == 1 and stats["delta"] == pytest.approx(1 / 3)


def test_bm25_saturation_length_and_idf_once():
    docs = ["кот кот", "кот", "море дождь ветер"]
    score = BM25(docs).score(["кошки", "кот", "коты", "нетслов"])
    assert score[1, 0] == pytest.approx(np.log(4 / 2.5) * 2 * 2.2 / 3.2)
    assert score[1, 1] == pytest.approx(np.log(4 / 2.5) * 2.2 / (1 + 1.2 * (0.25 + 0.75 / 2)))
    np.testing.assert_array_equal(score[1], score[2])
    assert not score[3].any()


def test_stable_ranking_and_empty_channel():
    scores = np.array([[0, 0, 0], [1, 3, 3]], dtype=float)
    a = top(scores, 2)
    assert a.tolist() == [[0, 1], [1, 2]]
    assert not scale(scores, a)[0].any()
    assert rrf(scores.shape, a, a, c=10)[1, 1] == pytest.approx(2 / 11)


def test_reader_rejects_non_verbatim_and_remote(monkeypatch):
    context = "В 1990   году возникла группа."
    assert extract_span("в 1990 году", context) == "В 1990   году"
    assert extract_span("Раньше 1991 года", context) == ""
    assert extract_span("НЕТ", context) == ""
    monkeypatch.setenv("QWEN_BASE_URL", "https://example.org")
    with pytest.raises(ValueError):
        QwenReader()


def test_agent_stops_after_one_search():
    docs = ["Город на Неве", "Казань стоит на Казанке", "Море и река", "Города России"]
    encoder = SimpleNamespace(encode=lambda *a, **k: np.array([[1.0, 0.0]]))
    index = SimpleNamespace(
        docs=docs,
        vectors=np.array([[1, 0], [0.9, 0.1], [0.2, 0.8], [0.1, 0.9]]),
        bm25=BM25(docs),
        encoder=encoder,
        batches=lambda *a, **k: iter([({"blend": np.arange(4)[None]}, 0, 0)]),
    )
    plan = json.dumps({"action": "search", "choice": 1, "query": "Неве"})
    reader = SimpleNamespace(
        complete=lambda *a, **k: (plan, "stop", {}),
        extract=lambda q, d: "Неве" if "Неве" in d else "",
    )
    result = TopicAgent(index, reader, n_clusters=2).ask("На какой реке стоит город?")
    assert len(result["steps"]) == 3 and result["answer"] == "Неве"
