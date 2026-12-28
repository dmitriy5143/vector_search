import logging

import httpx

from src.core.config import settings
from src.embeddings.dense import DenseEmbedder
from src.embeddings.sparse import encode_query
from src.llm.expander import QueryExpander
from src.storage.qdrant import QdrantStorage, SearchResult

_log = logging.getLogger(__name__)


class HybridRetriever:
    def __init__(self, storage: QdrantStorage, dense_embedder: DenseEmbedder | None = None):
        self.storage = storage
        self.dense_embedder = dense_embedder or DenseEmbedder()
        self.expander = QueryExpander()

    async def retrieve(
        self,
        query: str,
        top_k: int,
        filename_filter: str | None = None,
        payload_filter: dict | None = None,
    ) -> list[SearchResult]:
        dense_vector = await self.dense_embedder.embed_query(query)
        try:
            terms = await self.expander.expand(query)
        except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError):
            _log.warning("Query expansion unavailable, using the original query", exc_info=True)
            terms = []
        sparse_query = query
        if terms:
            weight = max(1, settings.query_expansion.original_weight)
            sparse_query = " ".join([query] * weight + terms)

        points = await self.storage.hybrid_search(
            dense_vector=dense_vector,
            sparse=encode_query(sparse_query),
            top_k=top_k,
            filename_filter=filename_filter,
            payload_filter=payload_filter,
        )
        # Omitted page/chunk numbers default to zero, so text is part of identity.
        results = []
        seen = set()
        for point in points:
            key = (point.filename, point.page_number, point.chunk_id, point.text)
            if key not in seen:
                seen.add(key)
                results.append(point)
                if len(results) == top_k:
                    break
        return results
