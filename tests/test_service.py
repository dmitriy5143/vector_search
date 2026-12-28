"""Integration with real in-memory Qdrant. No network, weights or model downloads."""

import math

import pytest

pytest.importorskip("qdrant_client", reason="Optional service dependencies: requirements.txt")
import httpx
from qdrant_client import models

from src.api.main import app
from src.core.config import settings
from src.embeddings.dense import DenseEmbedder
from src.embeddings.sparse import encode_document, encode_query
from src.reranker.cross_encoder import CrossEncoderReranker

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client(monkeypatch):
    # Never use the developer's running service, .env, keys or collection.
    monkeypatch.setattr(settings.qdrant, "path", "")
    monkeypatch.setattr(settings.qdrant, "url", ":memory:")
    monkeypatch.setattr(settings.qdrant, "recreate_on_start", False)
    monkeypatch.setattr(settings, "warmup_local_models", False)
    monkeypatch.setattr(settings, "ingest_id_mode", "deterministic")
    monkeypatch.setattr(settings.query_expansion, "provider", "none")
    monkeypatch.setattr(settings.embedding, "dense_dimension", 2)

    async def fixed_vectors(self, texts, role="passage"):
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(DenseEmbedder, "embed_texts", fixed_vectors)
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://test") as api,
    ):
        yield api


def chunk(text, filename="guide", **payload):
    return {"text": text, "filename": filename, "payload": payload}


async def ingest(client, *chunks):
    response = await client.post("/ingest", json={"chunks": list(chunks)})
    assert response.status_code == 200, response.text
    return response.json()


async def sparse_score(query):
    storage = app.state.retriever.storage
    indices, values = encode_query(query)
    matches = await storage.client.query_points(
        collection_name=storage.collection,
        using="sparse",
        query=models.SparseVector(indices=indices, values=values),
    )
    return matches.points[0].score


async def test_bm25_live_idf_no_double_counting(client):
    first = chunk("Кот кот")
    batch = await ingest(client, first, first, chunk("Собака"))
    assert batch["inserted"] == 2
    expected = 2 * 2.2 / 3.2 * math.log(1 + 1.5 / 1.5)
    assert await sparse_score("кот") == pytest.approx(expected)
    again = await ingest(client, first, chunk("Собака"))
    assert again == {"inserted": 0, "updated": 0, "ids": batch["ids"]}
    assert await sparse_score("кот") == pytest.approx(expected)
    changed = await ingest(client, chunk("Кот кот", tags=["animals"]))
    assert changed["updated"] == 1 and changed["inserted"] == 0
    assert await sparse_score("кот") == pytest.approx(expected)
    await ingest(client, chunk("Птица"))
    assert await sparse_score("кот") == pytest.approx(2 * 2.2 / 3.2 * math.log(1 + 2.5 / 1.5))
    assert await sparse_score("кот кот") == pytest.approx(2 * await sparse_score("кот"))
    assert encode_document("Ёж") == encode_document("еж")
    assert encode_query("?!") == ([], [])


async def test_filter_both_branches_and_dedup_without_chunk_ids(client, monkeypatch):
    monkeypatch.setattr(settings, "ingest_id_mode", "uuid")
    repeated = chunk("Кот", tags=["кот"], active=True, grade=2.5)
    await ingest(
        client,
        repeated,
        repeated,
        chunk("Кот рыжий", tags=["кот"], active=True, grade=2.5),
        chunk("Кот", "private", tags=["кот"], active=True, grade=2.5),
        chunk("Кот чёрный", tags=["кот"], active=False, grade=2.5),
        chunk("Кот серый", tags=["кот"], active=True, grade=3.0),
    )
    for query in ("кот", "?!"):
        response = await client.post(
            "/search",
            json={
                "query": query,
                "filename_filter": "guide",
                "payload_filter": {"tags": "кот", "active": True, "grade": 2.5},
            },
        )
        results = response.json()["results"]
        assert len(results) == 2
        assert {item["text"] for item in results} == {"Кот", "Кот рыжий"}
        assert all(item["filename"] == "guide" for item in results)


async def test_rerank_preserves_original_score_and_metadata(client, monkeypatch):
    await ingest(client, chunk("Москва", tags=["ru"]), chunk("Париж", tags=["fr"]))
    initial = (await client.post("/search", json={"query": "Москва"})).json()["results"]
    ranker = object.__new__(CrossEncoderReranker)
    monkeypatch.setattr(ranker, "_scores", lambda query, texts: [-0.5, 0.75])
    monkeypatch.setattr(app.state.rerankers, "get_reranker", lambda model: ranker)
    response = await client.post(
        "/search", json={"query": "Москва", "use_reranker": True, "top_k": 1}
    )
    item = response.json()["results"][0]
    assert item["text"] == initial[1]["text"]
    assert item["score"] == item["metadata"]["rerank_score"] == 0.75
    assert item["combined_score"] == item["metadata"]["original_score"] == initial[1]["score"]
    assert item["metadata"]["original_rank"] == 2
    assert item["metadata"]["tags"] == initial[1]["metadata"]["tags"]
    monkeypatch.setattr(ranker, "_scores", lambda query, texts: [float("nan"), 1.0])
    failed = await client.post("/search", json={"query": "Москва", "use_reranker": True})
    assert failed.status_code == 503


async def test_grounded_answer_and_abstention(client, monkeypatch):
    await ingest(client, chunk("Столица Франции — Париж.", source_url="https://example.org"))
    monkeypatch.setattr("src.api.main._extract", lambda question, context: "Париж")
    result = (await client.post("/answer", json={"question": "Столица Франции?"})).json()
    assert result["source"]["text"][result["start"] : result["end"]] == result["answer"] == "Париж"
    assert result["source"]["source_url"] == "https://example.org"
    monkeypatch.setattr("src.api.main._extract", lambda question, context: "Мадрид")
    empty = (await client.post("/answer", json={"query": "Столица Испании?"})).json()
    assert empty == {
        "answer": "",
        "source": None,
        "start": None,
        "end": None,
        "contexts_checked": 1,
    }
    none = (
        await client.post("/answer", json={"query": "Где?", "filename_filter": "missing"})
    ).json()
    assert none["source"] is None and none["contexts_checked"] == 0


async def test_validation_and_no_load_on_listing(client, monkeypatch):
    monkeypatch.setattr(
        app.state.rerankers, "get_reranker", lambda model: pytest.fail("unexpected load")
    )
    response = await client.get("/reranker/models")
    assert response.json()["default_model"] in [item["name"] for item in response.json()["models"]]
    for fields in (
        {"query": " "},
        {"use_reranker": True, "top_k": 3, "reranker_top_k": 1},
        {"payload_filter": {"tags": ["unsupported"]}},
        {"reranker_model": "unlisted/model"},
    ):
        result = await client.post("/search", json={"query": "test", **fields})
        assert result.status_code == 422


async def test_reopen_persistent_index_without_sidecar(client, tmp_path, monkeypatch):
    from src.storage.qdrant import QdrantStorage

    monkeypatch.setattr(settings.qdrant, "path", str(tmp_path / "db"))
    storage = QdrantStorage()
    await storage.initialize_collection()
    await storage.upsert_points(
        {"11111111-1234-5678-9876-123456789abc": {"text": "Яблоко", "filename": "guide"}},
        [[1.0, 0.0]],
    )
    await storage.client.close()
    reopened = QdrantStorage()
    try:
        await reopened.initialize_collection()
        results = await reopened.hybrid_search([1.0, 0.0], encode_query("Яблоко"), 1)
        assert results[0].text == "Яблоко"
        monkeypatch.setattr(settings.embedding, "dense_dimension", 3)
        with pytest.raises(ValueError, match="Incompatible collection"):
            await reopened.initialize_collection()
    finally:
        await reopened.client.close()


async def test_batch_is_idempotent_under_concurrent_requests(client, monkeypatch):
    import asyncio

    calls = []

    async def delayed(self, texts, role="passage"):
        calls.append(texts)
        await asyncio.sleep(0)
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(DenseEmbedder, "embed_texts", delayed)
    responses = await asyncio.gather(*(ingest(client, chunk("Москва")) for _ in range(3)))
    assert sum(result["inserted"] for result in responses) == 1
    assert calls == [["Москва"]]
    assert (await client.get("/health")).json()["qdrant_info"]["points_count"] == 1


async def test_dense_request_order_and_e5_prefix(monkeypatch):
    from types import SimpleNamespace

    dense = DenseEmbedder()
    monkeypatch.setattr(dense.cfg, "dense_dimension", 2)
    monkeypatch.setattr(dense.cfg, "provider", "local")
    monkeypatch.setattr(dense.cfg, "e5_prefix", True)
    calls = []

    def encode(texts, **kwargs):
        calls.append(texts)
        return SimpleNamespace(tolist=lambda: [[1.0, 0.0] for _ in texts])

    monkeypatch.setattr(dense, "_model", SimpleNamespace(encode=encode))
    await dense.embed_texts(["пример"])
    await dense.embed_query("вопрос")
    assert calls == [["passage: пример"], ["query: вопрос"]]

    monkeypatch.setattr(dense.cfg, "dense_base_url", "https://example.invalid/v1")
    monkeypatch.setattr(dense.cfg, "dense_api_key", None)

    def fake_embeddings(request):
        assert request.url.path == "/v1/embeddings"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(fake_embeddings)) as provider:
        assert await dense._batch(provider, ["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]


async def test_expansion_only_affects_sparse_branch(client, monkeypatch):
    from src.llm.expander import _extract_terms_from_text

    retriever = app.state.retriever
    calls = {}

    async def embed(query):
        calls["dense"] = query
        return [1.0, 0.0]

    async def expand(query):
        return _extract_terms_from_text('{"terms":["кот", "КОТ", "", "зверь"]}', 1)

    async def search(**kwargs):
        calls["sparse"] = kwargs["sparse"]
        return []

    monkeypatch.setattr(settings.query_expansion, "original_weight", 2)
    monkeypatch.setattr(retriever.dense_embedder, "embed_query", embed)
    monkeypatch.setattr(retriever.expander, "expand", expand)
    monkeypatch.setattr(retriever.storage, "hybrid_search", search)
    await retriever.retrieve("кошка", 1)
    assert calls == {"dense": "кошка", "sparse": encode_query("кошка кошка кот")}


async def test_reader_failure_and_empty_result_are_different(client, monkeypatch):
    def offline(*args):
        raise ConnectionError("reader offline")

    monkeypatch.setattr("src.api.main._extract", offline)
    question = {"question": "Столица России?"}
    assert (await client.post("/answer", json=question)).status_code == 200
    await ingest(client, chunk("Москва"))
    assert (await client.post("/answer", json=question)).status_code == 503
