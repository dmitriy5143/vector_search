import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from src.core.config import settings
from src.storage.qdrant import QdrantStorage, SearchResult as QdrantPoint
from src.embeddings.dense import DenseEmbedder
from src.embeddings.sparse import get_bm25_manager, BM25Manager
from src.llm.expander import QueryExpander

_log = logging.getLogger(__name__)

@dataclass
class RetrievalResult:
    text: str
    filename: str
    page_number: int
    chunk_id: int
    score: float
    combined_score: Optional[float] = None
    source_url: Optional[str] = None

class HybridRetriever:
    def __init__(self, storage: QdrantStorage | None = None, dense_embedder: DenseEmbedder | None = None, bm25_manager: BM25Manager | None = None):
        self.storage = storage or QdrantStorage()
        self.dense_embedder = dense_embedder or DenseEmbedder()
        self.bm25_manager = bm25_manager or get_bm25_manager()
        self.config = settings.retrieval
        self.expander = QueryExpander()

    async def _ensure_bm25_ready_lazy(self) -> None:
        if self.bm25_manager.embedder.is_fitted:
            return
        try:
            texts = self.storage.scroll_all_texts(batch_size=1000)
            if not texts:
                _log.warning("No texts found in Qdrant to build BM25")
                return
            self.bm25_manager.start_batch()
            self.bm25_manager.add_documents(texts, auto_save=False)
            self.bm25_manager.end_batch(auto_save=True)
            _log.info("BM25 built from %d texts loaded from Qdrant", len(texts))
        except Exception as e:
            _log.error("Failed to build BM25 from Qdrant: %s", e)

    async def retrieve(
        self,
        query: str,
        top_k: int,
        filename_filter: Optional[str],
        payload_filter: Optional[Dict[str, Any]],
    ) -> List[RetrievalResult]:
        await self._ensure_bm25_ready_lazy()

        # Dense vector on original query (stable semantics)
        dense_vector = await self.dense_embedder.embed_query(query)

        # LLM-based expansion for BM25 only
        expansion_terms: List[str] = []
        try:
            expansion_terms = await self.expander.expand(query)
        except Exception as e:
            _log.warning("Query expansion failed: %s", e)

        expanded_query = query
        ow = max(1, settings.query_expansion.original_weight)
        if expansion_terms:
            expanded_query = ((" " + query) * ow).strip() + " " + " ".join(expansion_terms)

        sparse_indices, sparse_values = self.bm25_manager.encode_query(expanded_query)

        points = await self.storage.hybrid_search(
            dense_vector=dense_vector,
            sparse_indices=sparse_indices,
            sparse_values=sparse_values,
            top_k=max(self.config.fusion_top_k, top_k),
            filename_filter=filename_filter,
            payload_filter=payload_filter,
        )
        # Dedupe by chunk identity: duplicates can appear if collection already contains
        # multiple points with same payload (e.g., repeated ingestion with random UUID ids),
        # or if fusion returns overlaps. We keep the highest-scoring occurrence.
        results: List[RetrievalResult] = []
        seen: set[tuple[str, int, int]] = set()
        for p in points:
            key = (p.filename, p.page_number, p.chunk_id)
            if key in seen:
                continue
            seen.add(key)
            results.append(self._to_result(p))
            if len(results) >= top_k:
                break
        return results

    def _to_result(self, p: QdrantPoint) -> RetrievalResult:
        return RetrievalResult(
            text=p.text,
            filename=p.filename,
            page_number=p.page_number,
            chunk_id=p.chunk_id,
            score=p.score,
            source_url=p.metadata.get("source_url"),
        )