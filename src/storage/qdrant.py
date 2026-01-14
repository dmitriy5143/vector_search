import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    VectorParams,
    SparseVectorParams,
    Filter,
    FieldCondition,
    MatchValue,
    SparseVector,
    Prefetch,
    FusionQuery,
    Fusion,
    PointStruct,
)

from src.core.config import settings

_log = logging.getLogger(__name__)

@dataclass
class SearchResult:
    text: str
    filename: str
    page_number: int
    chunk_id: int
    score: float
    metadata: Dict[str, Any]

class QdrantStorage:
    def __init__(self):
        self.client = QdrantClient(url=settings.qdrant.url, api_key=settings.qdrant.api_key)
        self.collection = settings.qdrant.collection
        self.dense_name = "dense"
        self.sparse_name = "sparse"

    async def initialize_collection(self, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False
        if not exists:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={self.dense_name: VectorParams(size=settings.embedding.dense_dimension, distance=Distance.COSINE)},
                sparse_vectors_config={self.sparse_name: SparseVectorParams()},
            )
            _log.info("Created Qdrant collection '%s'", self.collection)
        else:
            _log.info("Using existing Qdrant collection '%s'", self.collection)

    def _build_filter(self, filename_filter: Optional[str], payload_filter: Optional[Dict[str, Any]]) -> Optional[Filter]:
        conditions: List[FieldCondition] = []
        if filename_filter:
            conditions.append(FieldCondition(key="filename", match=MatchValue(value=filename_filter)))
        if payload_filter:
            for k, v in payload_filter.items():
                conditions.append(FieldCondition(key=k, match=MatchValue(value=v)))
        if not conditions:
            return None
        return Filter(must=conditions)

    async def hybrid_search(
        self,
        dense_vector: List[float],
        sparse_indices: List[int],
        sparse_values: List[float],
        top_k: int,
        filename_filter: Optional[str] = None,
        payload_filter: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        flt = self._build_filter(filename_filter, payload_filter)

        # Hybrid search in Qdrant is done via "prefetch" for each modality + fusion query.
        # This is compatible with modern qdrant-client where QueryVectors is not present.
        prefetch: List[Prefetch] = [
            Prefetch(
                query=dense_vector,
                using=self.dense_name,
                limit=top_k,
                filter=flt,
            ),
            Prefetch(
                query=SparseVector(indices=sparse_indices, values=sparse_values),
                using=self.sparse_name,
                limit=top_k,
                filter=flt,
            ),
        ]

        res = self.client.query_points(
            collection_name=self.collection,
            query=FusionQuery(fusion=Fusion.RRF),
            prefetch=prefetch,
            with_payload=True,
            limit=top_k,
            query_filter=flt,
        )
        return [
            SearchResult(
                text=r.payload.get("text", ""),
                filename=r.payload.get("filename", ""),
                page_number=r.payload.get("page_number", 0),
                chunk_id=r.payload.get("chunk_id", 0),
                score=r.score,
                metadata=dict(r.payload or {}),
            )
            for r in res.points
        ]

    def upsert_points(
        self,
        ids: List[str],
        dense_vectors: List[List[float]],
        sparse_vectors: List[SparseVector],
        payloads: List[Dict[str, Any]],
    ) -> None:
        points: List[PointStruct] = []
        for i, pid in enumerate(ids):
            points.append(
                PointStruct(
                    id=pid,
                    vector={
                        self.dense_name: dense_vectors[i],
                        self.sparse_name: sparse_vectors[i],
                    },
                    payload=payloads[i],
                )
            )
        self.client.upsert(collection_name=self.collection, points=points)
        _log.info("Upserted %d points into '%s'", len(points), self.collection)

    async def get_collection_stats(self) -> Dict[str, Any]:
        info = self.client.get_collection(self.collection)
        count = self.client.count(self.collection).count
        return {"status": getattr(info.status, "value", str(info.status)), "points_count": count}

    def scroll_all_texts(self, batch_size: int = 1000) -> List[str]:
        next_offset = None
        texts: List[str] = []
        while True:
            res = self.client.scroll(collection_name=self.collection, with_payload=True, limit=batch_size, offset=next_offset)
            for p in res[0]:
                payload = p.payload or {}
                if "text" in payload and isinstance(payload["text"], str):
                    texts.append(payload["text"])
            next_offset = res[1]
            if next_offset is None:
                break
        return texts

_global_storage: Optional[QdrantStorage] = None

async def get_qdrant_storage() -> QdrantStorage:
    global _global_storage
    if _global_storage is None:
        _global_storage = QdrantStorage()
    return _global_storage