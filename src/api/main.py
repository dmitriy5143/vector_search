"""Optional hybrid search and grounded QA service."""

import asyncio
import hashlib
import json
import logging
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Request
from qdrant_client.http.exceptions import ApiException

from src.api.schemas import (
    AnswerRequest,
    AnswerResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    SearchItem,
    SearchRequest,
    SearchResponse,
)
from src.core.config import settings
from src.reranker.cross_encoder import DEFAULT_MODEL, MODELS
from src.reranker.factory import RerankerFactory
from src.retrieval.retriever import HybridRetriever
from src.storage.qdrant import QdrantStorage

_log = logging.getLogger(__name__)


def _make_point_id(filename: str, page_number: int, chunk_id: int, text: str) -> str:
    key = f"{filename}\n{page_number}\n{chunk_id}\n{text}"
    digest = hashlib.sha256(key.encode()).hexdigest()
    return str(uuid.uuid5(uuid.NAMESPACE_URL, digest))


@asynccontextmanager
async def lifespan(app: FastAPI):
    storage = QdrantStorage()
    app.state.retriever = None
    app.state.ingest_lock = asyncio.Lock()
    app.state.rerankers = RerankerFactory()
    try:
        try:
            await storage.initialize_collection(recreate=settings.qdrant.recreate_on_start)
            retriever = HybridRetriever(storage)
            if settings.warmup_local_models:
                await retriever.dense_embedder.warmup()
            app.state.retriever = retriever
        except (ApiException, OSError, RuntimeError, ValueError, ImportError):
            _log.exception("Initialization failed. Fix configuration and restart the service.")
        yield
    finally:
        await storage.client.close()


app = FastAPI(title="Hybrid Vector Search", version="2.0.0", lifespan=lifespan)


def _retriever(request: Request) -> HybridRetriever:
    if request.app.state.retriever is None:
        raise HTTPException(503, "Search service not initialized. Check the server logs.")
    return request.app.state.retriever


@app.get("/", include_in_schema=False)
async def root():
    return {"message": "Hybrid Vector Search", "docs": "/docs"}


@app.get("/health")
async def health_check(request: Request) -> HealthResponse:
    try:
        stats = await _retriever(request).storage.get_collection_stats()
        return HealthResponse(status="healthy", qdrant="healthy", qdrant_info=stats)
    except (ApiException, HTTPException, RuntimeError, ValueError, OSError):
        return HealthResponse(status="degraded", qdrant="unavailable")


@app.post("/ingest")
async def ingest(req: IngestRequest, request: Request) -> IngestResponse:
    retriever = _retriever(request)
    storage = retriever.storage
    deterministic = settings.ingest_id_mode == "deterministic"
    payloads = {}
    for chunk in req.chunks:
        fields = {
            "filename": chunk.filename,
            "page_number": chunk.page_number or 0,
            "chunk_id": chunk.chunk_id or 0,
            "text": chunk.text,
        }
        pid = _make_point_id(**fields) if deterministic else str(uuid.uuid4())
        payloads[pid] = {**(chunk.payload or {}), **fields}

    try:
        async with request.app.state.ingest_lock:
            existing = await storage.existing_payloads(list(payloads)) if deterministic else {}
            new = {pid: data for pid, data in payloads.items() if pid not in existing}
            if new:
                vectors = await retriever.dense_embedder.embed_texts(
                    [p["text"] for p in new.values()]
                )
                await storage.upsert_points(new, vectors)
            updated = 0
            for pid, old in existing.items():
                if old != payloads[pid]:
                    await storage.client.overwrite_payload(
                        collection_name=storage.collection,
                        points=[pid],
                        payload=payloads[pid],
                        wait=True,
                    )
                    updated += 1
        return IngestResponse(inserted=len(new), updated=updated, ids=list(payloads))
    except Exception as exc:
        _log.exception("Ingestion failed")
        raise HTTPException(503, "Cannot embed or store chunks. Check the server logs.") from exc


def _rerank(factory: RerankerFactory, model: str, query: str, documents: list[dict], top_k: int):
    # Both weight loading and inference run outside the API event loop.
    return factory.get_reranker(model).rerank(query, documents, top_k)


@app.post("/search")
async def search(req: SearchRequest, request: Request) -> SearchResponse:
    retriever = _retriever(request)
    cutoff = (req.reranker_top_k or req.top_k * 3) if req.use_reranker else req.top_k
    try:
        candidates = await retriever.retrieve(
            req.query,
            cutoff,
            filename_filter=req.filename_filter,
            payload_filter=req.payload_filter,
        )
    except Exception as exc:
        _log.exception("Retrieval failed")
        raise HTTPException(503, "Retrieval unavailable. Check the server logs.") from exc

    docs = [asdict(candidate) for candidate in candidates]
    if req.use_reranker and docs:
        try:
            docs = await asyncio.to_thread(
                _rerank,
                request.app.state.rerankers,
                req.reranker_model,
                req.query,
                docs,
                req.top_k,
            )
        except Exception as exc:
            _log.exception("Reranking failed")
            raise HTTPException(503, "Requested reranker unavailable.") from exc

    results = []
    for doc in docs[: req.top_k]:
        score = doc["score"]
        metadata = {
            k: v
            for k, v in doc["metadata"].items()
            if k not in {"original_rank", "original_score", "rerank_score"}
        }
        url = metadata.get("source_url")
        if req.use_reranker:
            metadata.update(
                original_rank=doc["original_rank"],
                original_score=score,
                rerank_score=doc["rerank_score"],
            )
        results.append(
            SearchItem(
                **{k: doc[k] for k in ("text", "filename", "page_number", "chunk_id")},
                metadata=metadata,
                source_url=url if isinstance(url, str) else None,
                combined_score=score,
                score=doc.get("rerank_score", score),
            )
        )
    return SearchResponse(results=results)


def _extract(question: str, text: str) -> str:
    from src.experiment.reader import QwenReader

    return QwenReader().extract(question, text)


@app.post("/answer")
async def answer(req: AnswerRequest, request: Request) -> AnswerResponse:
    results = (await search(req, request)).results
    for rank, item in enumerate(results, start=1):
        try:
            quote = await asyncio.to_thread(_extract, req.query, item.text)
        except Exception as exc:
            _log.exception("Reader unavailable")
            raise HTTPException(503, "Qwen reader unavailable.") from exc
        if quote and quote.strip() and quote in item.text:
            start = item.text.index(quote)
            return AnswerResponse(
                answer=quote,
                source=item,
                start=start,
                end=start + len(quote),
                contexts_checked=rank,
            )
    return AnswerResponse(answer="", contexts_checked=len(results))


@app.get("/reranker/models")
async def get_reranker_models():
    return {"default_model": DEFAULT_MODEL, "models": [{"name": name} for name in MODELS]}


@app.post("/reranker/test")
async def test_reranker(
    request: Request, query: str = "Поиск по документам", documents: str | None = None
):
    try:
        docs = (
            json.loads(documents)
            if documents
            else [
                {"text": "Переранжирование учитывает одновременно вопрос и документ."},
                {"text": "Векторный поиск помогает найти подходящий документ."},
            ]
        )
        if (
            not isinstance(docs, list)
            or not 1 <= len(docs) <= 100
            or not all(isinstance(d, dict) and isinstance(d.get("text"), str) for d in docs)
        ):
            raise ValueError
    except ValueError as exc:
        raise HTTPException(400, "Expected a JSON array of 1–100 objects with text.") from exc
    try:
        ranked = await asyncio.to_thread(
            _rerank, request.app.state.rerankers, DEFAULT_MODEL, query, docs, 3
        )
    except Exception as exc:
        raise HTTPException(503, "Requested reranker unavailable.") from exc
    return {
        "query": query,
        "original_documents": docs,
        "reranked_documents": ranked,
        "model": DEFAULT_MODEL,
    }
