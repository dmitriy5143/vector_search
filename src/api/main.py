# import logging
# import uuid
# from contextlib import asynccontextmanager
# import asyncio
# import hashlib

# from fastapi import FastAPI, HTTPException
# from fastapi.middleware.cors import CORSMiddleware
# from qdrant_client.http.models import SparseVector

# from src.api.schemas import (
#     HealthResponse,
#     SearchRequest,
#     SearchResponse,
#     SearchItem,
#     IngestRequest,
#     IngestResponse,
# )
# from src.storage.qdrant import get_qdrant_storage
# from src.retrieval.retriever import HybridRetriever
# from src.embeddings.dense import DenseEmbedder
# from src.embeddings.sparse import get_bm25_manager
# from src.llm.expander import QueryExpander
# from src.core.config import settings

# from typing import Optional, Dict, Any

# logging.basicConfig(level=logging.INFO)
# _log = logging.getLogger(__name__)

# def _make_point_id(filename: str, page_number: int, chunk_id: int, text: str) -> str:
#     """
#     Deterministic ID to make ingestion idempotent.
#     Prevents duplicates when the same chunks are ingested multiple times.
#     """
#     # Keep it stable + reasonably collision-resistant
#     key = f"{filename}\n{page_number}\n{chunk_id}\n{text}"
#     digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
#     # Use UUIDv5-ish string shape for Qdrant (string IDs are ok)
#     return str(uuid.uuid5(uuid.NAMESPACE_URL, digest))

# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     _log.info("Starting Hybrid Vector Search API...")
#     try:
#         storage = await get_qdrant_storage()
#         await storage.initialize_collection(recreate=settings.qdrant.recreate_on_start)
#         _log.info("Qdrant collection initialized")

#         # Optional warmup: download/load local models during startup.
#         if settings.warmup_local_models:
#             _log.info("Warmup enabled (LOCAL=%s). Loading local models (this may take time on first run)...", settings.local_mode)
#             dense = DenseEmbedder()
#             expander = QueryExpander()
#             await asyncio.gather(
#                 dense.warmup(),
#                 expander.warmup(),
#             )
#             _log.info("Warmup completed")
#     except Exception as e:
#         _log.error(f"Failed to initialize Qdrant: {e}")
#     yield
#     _log.info("Shutting down Hybrid Vector Search API...")

# app = FastAPI(
#     title="Hybrid Vector Search API",
#     description="Hybrid ingestion + search (dense + BM25 + optional LLM expansion) with local/API embeddings via ENV",
#     version="1.3.0",
#     lifespan=lifespan,
# )

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# @app.get("/", include_in_schema=False)
# async def root():
#     return {"message": "Hybrid Vector Search API", "docs": "/docs"}

# @app.get("/health", response_model=HealthResponse, tags=["Health"])
# async def health_check():
#     qdrant_status = "unknown"
#     try:
#         storage = await get_qdrant_storage()
#         stats = await storage.get_collection_stats()
#         qdrant_status = "healthy"
#         qdrant_info = {"status": stats.get("status"), "points_count": stats.get("points_count", 0)}
#     except Exception as e:
#         qdrant_status = "unhealthy"
#         qdrant_info = {"error": str(e)}
#     return HealthResponse(status="healthy" if qdrant_status == "healthy" else "degraded", qdrant=qdrant_status, qdrant_info=qdrant_info)

# @app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
# async def ingest(req: IngestRequest):
#     try:
#         storage = await get_qdrant_storage()
#         dense = DenseEmbedder()
#         bm25 = get_bm25_manager()

#         texts = [c.text for c in req.chunks]
#         filenames = [c.filename for c in req.chunks]
#         pages = [c.page_number or 0 for c in req.chunks]
#         chunk_ids = [c.chunk_id or 0 for c in req.chunks]
#         payloads = []
#         for i, c in enumerate(req.chunks):
#             base_payload = c.payload.copy() if c.payload else {}
#             base_payload.update({
#                 "text": texts[i],
#                 "filename": filenames[i],
#                 "page_number": pages[i],
#                 "chunk_id": chunk_ids[i],
#             })
#             payloads.append(base_payload)

#         dense_vectors = await dense.embed_texts(texts)

#         bm25.start_batch()
#         bm25.add_documents(texts, auto_save=False)
#         bm25.end_batch(auto_save=True)
#         sparse_pairs = bm25.get_sparse_vectors(texts)
#         sparse_vectors = [SparseVector(indices=idxs, values=vals) for idxs, vals in sparse_pairs]

#         # ID strategy:
#         # - deterministic (default): overwrite same chunk on re-ingest (no duplicates)
#         # - uuid: always create new points (can create duplicates if you ingest same data repeatedly)
#         mode = (settings.ingest_id_mode or "deterministic").strip().lower()
#         if mode == "uuid":
#             ids = [str(uuid.uuid4()) for _ in texts]
#         else:
#             ids = [
#                 _make_point_id(filenames[i], pages[i], chunk_ids[i], texts[i])
#                 for i in range(len(texts))
#             ]
#         storage.upsert_points(ids=ids, dense_vectors=dense_vectors, sparse_vectors=sparse_vectors, payloads=payloads)

#         return IngestResponse(inserted=len(ids), ids=ids)
#     except Exception as e:
#         _log.exception("Ingestion failed")
#         raise HTTPException(status_code=500, detail=str(e))

# @app.post("/search", response_model=SearchResponse, tags=["Search"])
# async def search(req: SearchRequest):
#     try:
#         retriever = HybridRetriever()
#         results = await retriever.retrieve(
#             query=req.query,
#             top_k=req.top_k,
#             filename_filter=req.filename_filter,
#             payload_filter=req.payload_filter,
#         )
#         return SearchResponse(
#             results=[
#                 SearchItem(
#                     text=r.text,
#                     filename=r.filename,
#                     page_number=r.page_number,
#                     chunk_id=r.chunk_id,
#                     score=r.score,
#                     combined_score=r.combined_score,
#                     source_url=r.source_url,
#                 )
#                 for r in results
#             ]
#         )
#     except Exception as e:
#         _log.exception("Search failed")
#         raise HTTPException(status_code=500, detail=str(e))





import logging
import uuid
from contextlib import asynccontextmanager
import asyncio
import hashlib

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from qdrant_client.http.models import SparseVector

from src.api.schemas import (
    HealthResponse,
    SearchRequest,
    SearchResponse,
    SearchItem,
    IngestRequest,
    IngestResponse,
)
from src.storage.qdrant import get_qdrant_storage
from src.retrieval.retriever import HybridRetriever
from src.embeddings.dense import DenseEmbedder
from src.embeddings.sparse import get_bm25_manager
from src.llm.expander import QueryExpander
from src.core.config import settings

from src.reranker.factory import RerankerFactory
from typing import Optional, Dict, Any

logging.basicConfig(level=logging.INFO)
_log = logging.getLogger(__name__)

def _make_point_id(filename: str, page_number: int, chunk_id: int, text: str) -> str:
    """
    Deterministic ID to make ingestion idempotent.
    Prevents duplicates when the same chunks are ingested multiple times.
    """
    # Keep it stable + reasonably collision-resistant
    key = f"{filename}\n{page_number}\n{chunk_id}\n{text}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    # Use UUIDv5-ish string shape for Qdrant (string IDs are ok)
    return str(uuid.uuid5(uuid.NAMESPACE_URL, digest))

@asynccontextmanager
async def lifespan(app: FastAPI):
    _log.info("Starting Hybrid Vector Search API...")
    try:
        storage = await get_qdrant_storage()
        await storage.initialize_collection(recreate=settings.qdrant.recreate_on_start)
        _log.info("Qdrant collection initialized")

        # Optional warmup: download/load local models during startup.
        if settings.warmup_local_models:
            _log.info("Warmup enabled (LOCAL=%s). Loading local models (this may take time on first run)...", settings.local_mode)
            dense = DenseEmbedder()
            expander = QueryExpander()
            await asyncio.gather(
                dense.warmup(),
                expander.warmup(),
            )
            _log.info("Warmup completed")
    except Exception as e:
        _log.error(f"Failed to initialize Qdrant: {e}")
    yield
    _log.info("Shutting down Hybrid Vector Search API...")

app = FastAPI(
    title="Hybrid Vector Search API",
    description="Hybrid ingestion + search (dense + BM25 + optional LLM expansion + reranker) with local/API embeddings via ENV",
    version="1.4.0",  # Увеличиваем версию
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", include_in_schema=False)
async def root():
    return {"message": "Hybrid Vector Search API with Reranker", "docs": "/docs"}

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    qdrant_status = "unknown"
    try:
        storage = await get_qdrant_storage()
        stats = await storage.get_collection_stats()
        qdrant_status = "healthy"
        qdrant_info = {"status": stats.get("status"), "points_count": stats.get("points_count", 0)}
    except Exception as e:
        qdrant_status = "unhealthy"
        qdrant_info = {"error": str(e)}
    return HealthResponse(status="healthy" if qdrant_status == "healthy" else "degraded", qdrant=qdrant_status, qdrant_info=qdrant_info)

@app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest(req: IngestRequest):
    try:
        storage = await get_qdrant_storage()
        dense = DenseEmbedder()
        bm25 = get_bm25_manager()

        texts = [c.text for c in req.chunks]
        filenames = [c.filename for c in req.chunks]
        pages = [c.page_number or 0 for c in req.chunks]
        chunk_ids = [c.chunk_id or 0 for c in req.chunks]
        payloads = []
        for i, c in enumerate(req.chunks):
            base_payload = c.payload.copy() if c.payload else {}
            base_payload.update({
                "text": texts[i],
                "filename": filenames[i],
                "page_number": pages[i],
                "chunk_id": chunk_ids[i],
            })
            payloads.append(base_payload)

        dense_vectors = await dense.embed_texts(texts)

        bm25.start_batch()
        bm25.add_documents(texts, auto_save=False)
        bm25.end_batch(auto_save=True)
        sparse_pairs = bm25.get_sparse_vectors(texts)
        sparse_vectors = [SparseVector(indices=idxs, values=vals) for idxs, vals in sparse_pairs]

        # ID strategy:
        # - deterministic (default): overwrite same chunk on re-ingest (no duplicates)
        # - uuid: always create new points (can create duplicates if you ingest same data repeatedly)
        mode = (settings.ingest_id_mode or "deterministic").strip().lower()
        if mode == "uuid":
            ids = [str(uuid.uuid4()) for _ in texts]
        else:
            ids = [
                _make_point_id(filenames[i], pages[i], chunk_ids[i], texts[i])
                for i in range(len(texts))
            ]
        storage.upsert_points(ids=ids, dense_vectors=dense_vectors, sparse_vectors=sparse_vectors, payloads=payloads)

        return IngestResponse(inserted=len(ids), ids=ids)
    except Exception as e:
        _log.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=str(e))

# Обновляем схему SearchRequest для поддержки реранкинга
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

class RerankerSearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=100)
    use_reranker: bool = False
    reranker_model: Optional[str] = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_top_k: Optional[int] = Field(default=None, ge=1, le=50)  # Сколько документов реранжировать
    filename_filter: Optional[str] = None
    payload_filter: Optional[Dict[str, Any]] = None

@app.post("/search", response_model=SearchResponse, tags=["Search"])
async def search(req: RerankerSearchRequest):
    try:
        retriever = HybridRetriever()
        
        # Определяем сколько документов искать изначально
        initial_top_k = req.reranker_top_k or (req.top_k * 3 if req.use_reranker else req.top_k)
        
        # Получаем результаты поиска
        results = await retriever.retrieve(
            query=req.query,
            top_k=initial_top_k,
            filename_filter=req.filename_filter,
            payload_filter=req.payload_filter,
        )
        
        # Преобразуем результаты в словари для реранкера
        results_dicts = []
        for r in results:
            result_dict = {
                "text": r.text,
                "filename": r.filename,
                "page_number": r.page_number,
                "chunk_id": r.chunk_id,
                "score": r.score,
                "combined_score": r.combined_score,
                "source_url": r.source_url,
                "metadata": {}  # базовый словарь для дополнительных полей
            }
            # Добавляем дополнительные поля из payload если есть
            if hasattr(r, 'metadata'):
                result_dict["metadata"].update(r.metadata)
            results_dicts.append(result_dict)
        
        # Применяем реранкер если нужно
        if req.use_reranker and results_dicts:
            try:
                _log.info(f"Applying reranker {req.reranker_model} to {len(results_dicts)} documents")
                reranker_factory = RerankerFactory.get_instance()
                reranker = reranker_factory.get_reranker(req.reranker_model)
                
                # Реранжируем
                reranked_results = reranker.rerank(
                    query=req.query,
                    documents=results_dicts,
                    top_k=req.top_k
                )
                
                # Преобразуем обратно в SearchItem
                final_results = []
                for idx, doc in enumerate(reranked_results):
                    item = SearchItem(
                        text=doc["text"],
                        filename=doc["filename"],
                        page_number=doc["page_number"],
                        chunk_id=doc["chunk_id"],
                        score=doc.get("rerank_score", doc["score"]),  # Используем rerank_score если есть
                        combined_score=doc["combined_score"],
                        source_url=doc["source_url"],
                    )
                    # Сохраняем оригинальный score и rerank_score в metadata
                    item.metadata = {
                        "original_score": doc["score"],
                        "rerank_score": doc.get("rerank_score"),
                        "original_rank": doc.get("original_rank", idx)
                    }
                    final_results.append(item)
                
                results = final_results
                _log.info(f"Reranking completed, returned {len(results)} documents")
                
            except Exception as e:
                _log.error(f"Reranker failed: {e}")
                # Возвращаем топ-K оригинальных результатов если реранкер упал
                results = results[:req.top_k]
                for i, r in enumerate(results):
                    r.metadata = {"reranker_error": str(e)}
        
        # Если реранкер не используется, берем топ-K результатов
        elif not req.use_reranker:
            results = results[:req.top_k]
        
        return SearchResponse(
            results=[
                SearchItem(
                    text=r.text,
                    filename=r.filename,
                    page_number=r.page_number,
                    chunk_id=r.chunk_id,
                    score=r.score,
                    combined_score=r.combined_score,
                    source_url=r.source_url,
                    metadata=getattr(r, 'metadata', {})  # Сохраняем metadata если есть
                )
                for r in results
            ]
        )
    except Exception as e:
        _log.exception("Search failed")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/reranker/models", tags=["Reranker"])
async def get_reranker_models():
    """Получить список доступных моделей для реранкинга"""
    try:
        from src.reranker.cross_encoder import CrossEncoderReranker
        models = CrossEncoderReranker.available_models()
        
        # Проверяем доступность каждой модели
        available_models = []
        for model in models:
            try:
                reranker_factory = RerankerFactory.get_instance()
                # Пробуем создать реранкер (без загрузки полной модели)
                reranker = reranker_factory.get_reranker(model)
                available_models.append({
                    "name": model,
                    "status": "available",
                    "description": "Cross-encoder model for reranking"
                })
            except Exception as e:
                available_models.append({
                    "name": model,
                    "status": "unavailable",
                    "error": str(e)[:100]  # Обрезаем длинное сообщение об ошибке
                })
        
        return {
            "models": available_models,
            "default_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "recommendation": "Для начала используйте cross-encoder/ms-marco-MiniLM-L-6-v2 (баланс скорости и качества)"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get reranker models: {str(e)}")

@app.post("/reranker/test", tags=["Reranker"])
async def test_reranker(
    query: str = "пример запроса",
    documents: Optional[str] = None  # Принимаем как строку, потом парсим JSON
):
    """Тестовый эндпоинт для проверки работы реранкера"""
    try:
        import json
        
        if documents:
            docs = json.loads(documents)
        else:
            # Тестовые документы по умолчанию
            docs = [
                {"text": "Это документ о машинном обучении и искусственном интеллекте", "id": 1},
                {"text": "Реранкер улучшает качество поиска переупорядочиванием результатов", "id": 2},
                {"text": "Qdrant - это векторная база данных для семантического поиска", "id": 3},
                {"text": "Кросс-энкодеры оценивают релевантность запроса и документа", "id": 4},
                {"text": "Гибридный поиск сочетает dense и sparse векторы", "id": 5},
            ]
        
        reranker_factory = RerankerFactory.get_instance()
        reranker = reranker_factory.get_reranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
        
        reranked = reranker.rerank(
            query=query,
            documents=docs,
            top_k=3
        )
        
        return {
            "query": query,
            "original_documents": docs,
            "reranked_documents": reranked,
            "model": "cross-encoder/ms-marco-MiniLM-L-6-v2"
        }
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON in documents: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reranker test failed: {str(e)}")