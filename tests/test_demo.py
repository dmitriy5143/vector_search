"""Loopback demo contract. No downloaded weights or running Qwen required."""

from types import SimpleNamespace

import numpy as np
import pytest
import requests

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
from src.experiment.demo import Demo, create_app

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


class Index:
    docs = ("Отрывок о художнике.", "Режиссёр снял фильм в 1993 году.")

    def batches(self, queries, cache):
        assert queries == ["Когда снят фильм?"] and cache is False
        rankings = {name: np.array([[0, 1]]) for name in ("raw", "stem", "e5", "rrf", "blend")}
        yield rankings, np.ones((1, 2)), np.zeros((1, 2))


@pytest.fixture
async def client():
    reader = SimpleNamespace(model="test", extract=lambda q, text: "1993 году")
    reranker = SimpleNamespace(rank=lambda q, ids, lexical, dense: ids[:, ::-1])
    examples = [{"id": 1196, "question": "Когда снят фильм?", "answers": {"text": ["в 1993 году"]}}]
    demo = Demo(Index(), reranker, reader, examples, [1])
    demo.agent = SimpleNamespace(ask=lambda q: {"doc_id": 1, "answer": "1993", "steps": ["Чтение"]})
    app = create_app(lambda: demo)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:18090"
        ) as session,
    ):
        yield session, demo


async def test_comparison_and_labels(client):
    client, _ = client
    assert "Найти ответ" in (await client.get("/")).text
    info = (await client.get("/api/info")).json()
    assert info["size"] == 2 and info["model"] == "test"
    question = info["samples"][0]["question"]
    result = (await client.post("/api/search", json={"question": " " + question})).json()
    assert result["methods"]["linear"] == {"doc_id": 1, "position": 1}
    assert result["methods"]["rrf"] == {"doc_id": 0, "position": 2}
    assert result["reference"]["answers"] == ["в 1993 году"]
    assert result["milliseconds"] >= 0
    assert result["sources"]["1"] == Index.docs[1]


async def test_no_unsupported_answer_and_offline_fallback(client):
    client, demo = client
    payload = {"question": "Когда?", "doc_id": 0}
    assert (await client.post("/api/read", json=payload)).json()["answer"] == ""
    payload["doc_id"] = 1
    result = (await client.post("/api/read", json=payload)).json()
    assert result["answer"] == "1993 году" and result["answer"] in result["text"]

    def offline(*args):
        raise requests.ConnectionError()

    demo.reader.extract = offline
    result = (await client.post("/api/read", json=payload)).json()
    assert result["offline"] and result["text"] == Index.docs[1] and not result["answer"]


async def test_agent_and_validation(client):
    client, _ = client
    result = (await client.post("/api/agent", json={"question": "Когда?"})).json()
    assert result["steps"] == ["Чтение"] and result["answer"] == "1993"
    for question in ("   ", "а" * 701):
        assert (await client.post("/api/search", json={"question": question})).status_code == 422
    for doc_id, code in ((-1, 422), (2, 404)):
        response = await client.post("/api/read", json={"question": "Когда?", "doc_id": doc_id})
        assert response.status_code == code
    assert (await client.get("/", headers={"host": "other.invalid"})).status_code == 400
