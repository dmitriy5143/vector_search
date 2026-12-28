"""One Qdrant collection holds both the points and the BM25 corpus statistics."""

from dataclasses import dataclass
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from src.core.config import settings
from src.embeddings.sparse import Vector, encode_document


@dataclass
class SearchResult:
    text: str
    filename: str
    page_number: int
    chunk_id: int
    score: float
    metadata: dict[str, Any]


def _filter(filename: str | None, fields: dict | None) -> models.Filter | None:
    conditions = []
    if filename is not None:
        conditions.append(
            models.FieldCondition(key="filename", match=models.MatchValue(value=filename))
        )
    for key, value in (fields or {}).items():
        if isinstance(value, float):
            conditions.append(
                models.FieldCondition(key=key, range=models.Range(gte=value, lte=value))
            )
        else:
            conditions.append(models.FieldCondition(key=key, match=models.MatchValue(value=value)))
    return models.Filter(must=conditions) if conditions else None


class QdrantStorage:
    def __init__(self) -> None:
        cfg = settings.qdrant
        if cfg.path:
            self.client = AsyncQdrantClient(path=cfg.path)
        elif cfg.url == ":memory:":
            self.client = AsyncQdrantClient(":memory:")
        else:
            self.client = AsyncQdrantClient(url=cfg.url, api_key=cfg.api_key or None)
        self.collection = cfg.collection

    async def initialize_collection(self, recreate: bool = False) -> None:
        exists = await self.client.collection_exists(self.collection)
        if exists and recreate:
            await self.client.delete_collection(self.collection)
            exists = False
        if not exists:
            await self.client.create_collection(
                collection_name=self.collection,
                vectors_config={
                    "dense": models.VectorParams(
                        size=settings.embedding.dense_dimension,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
            return

        params = (await self.client.get_collection(self.collection)).config.params
        dense = params.vectors.get("dense") if isinstance(params.vectors, dict) else None
        sparse = (params.sparse_vectors or {}).get("sparse")
        if (
            not dense
            or dense.size != settings.embedding.dense_dimension
            or dense.distance != models.Distance.COSINE
            or not sparse
            or sparse.modifier != models.Modifier.IDF
        ):
            raise ValueError(
                "Incompatible collection. Use a new QDRANT_COLLECTION and ingest again."
            )

    async def existing_payloads(self, ids: list[str]) -> dict[str, dict]:
        points = await self.client.retrieve(
            collection_name=self.collection,
            ids=ids,
            with_payload=True,
            with_vectors=False,
        )
        return {str(point.id): point.payload or {} for point in points}

    async def upsert_points(self, payloads: dict[str, dict], vectors: list[list[float]]) -> None:
        points = []
        for (pid, payload), vector in zip(payloads.items(), vectors, strict=True):
            indices, values = encode_document(payload["text"])
            points.append(
                models.PointStruct(
                    id=pid,
                    vector={
                        "dense": vector,
                        "sparse": models.SparseVector(indices=indices, values=values),
                    },
                    payload=payload,
                )
            )
        await self.client.upsert(collection_name=self.collection, points=points, wait=True)

    async def hybrid_search(
        self,
        dense_vector: list[float],
        sparse: Vector,
        top_k: int,
        filename_filter: str | None = None,
        payload_filter: dict | None = None,
    ) -> list[SearchResult]:
        flt = _filter(filename_filter, payload_filter)
        cfg = settings.retrieval
        indices, values = sparse
        # Apply the same restriction before each top-k cutoff and after fusion.
        if indices:
            prefetch = [
                models.Prefetch(
                    query=dense_vector, using="dense", filter=flt, limit=max(cfg.dense_top_k, top_k)
                ),
                models.Prefetch(
                    query=models.SparseVector(indices=indices, values=values),
                    using="sparse",
                    filter=flt,
                    limit=max(cfg.sparse_top_k, top_k),
                ),
            ]
            query = models.FusionQuery(fusion=models.Fusion.RRF)
            using = None
        else:
            prefetch, query, using = None, dense_vector, "dense"

        response = await self.client.query_points(
            collection_name=self.collection,
            query=query,
            using=using,
            prefetch=prefetch,
            query_filter=flt,
            limit=max(cfg.fusion_top_k, top_k),
            with_payload=True,
        )
        results = []
        for point in response.points:
            data = dict(point.payload or {})
            results.append(
                SearchResult(
                    text=data.pop("text"),
                    filename=data.pop("filename"),
                    page_number=data.pop("page_number", 0),
                    chunk_id=data.pop("chunk_id", 0),
                    score=point.score,
                    metadata=data,
                )
            )
        return results

    async def get_collection_stats(self) -> dict[str, Any]:
        info = await self.client.get_collection(self.collection)
        count = await self.client.count(self.collection, exact=True)
        return {"status": info.status.value, "points_count": count.count}
