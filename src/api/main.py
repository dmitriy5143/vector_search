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
    description="Hybrid ingestion + search (dense + BM25 + optional LLM expansion) with local/API embeddings via ENV",
    version="1.3.0",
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
    return {"message": "Hybrid Vector Search API", "docs": "/docs"}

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

@app.post("/search", response_model=SearchResponse, tags=["Search"])
async def search(req: SearchRequest):
    try:
        retriever = HybridRetriever()
        results = await retriever.retrieve(
            query=req.query,
            top_k=req.top_k,
            filename_filter=req.filename_filter,
            payload_filter=req.payload_filter,
        )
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
                )
                for r in results
            ]
        )
    except Exception as e:
        _log.exception("Search failed")
        raise HTTPException(status_code=500, detail=str(e))