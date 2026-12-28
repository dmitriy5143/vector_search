"""Dense passage and query embeddings, loaded only when requested."""

import asyncio
import math
from threading import Lock

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.core.config import settings


class TemporaryError(Exception):
    pass


class DenseEmbedder:
    def __init__(self):
        self.cfg = settings.embedding
        self._model = None
        self._lock = Lock()

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.cfg.local_model_id)
        return self._model

    async def warmup(self):
        if self.cfg.provider == "local":
            await asyncio.to_thread(self._load)

    def _local(self, texts: list[str], role: str) -> list[list[float]]:
        if self.cfg.e5_prefix:
            texts = [f"{role}: {text}" for text in texts]
        with self._lock:
            return (
                self._load()
                .encode(
                    texts,
                    batch_size=32,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                .tolist()
            )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(min=1, max=8),
        retry=retry_if_exception_type((TemporaryError, httpx.TransportError)),
        reraise=True,
    )
    async def _batch(self, client: httpx.AsyncClient, texts: list[str]) -> list[list[float]]:
        headers = (
            {"Authorization": f"Bearer {self.cfg.dense_api_key}"} if self.cfg.dense_api_key else {}
        )
        response = await client.post(
            self.cfg.dense_base_url.rstrip("/") + "/embeddings",
            headers=headers,
            json={"model": self.cfg.dense_model, "input": texts},
        )
        if response.status_code == 429 or response.status_code >= 500:
            raise TemporaryError(f"Embedding provider returned {response.status_code}")
        response.raise_for_status()
        items = sorted(response.json()["data"], key=lambda item: item["index"])
        if [item["index"] for item in items] != list(range(len(texts))):
            raise ValueError("Missing or repeated embedding indices")
        return [item["embedding"] for item in items]

    async def embed_texts(self, texts: list[str], role: str = "passage") -> list[list[float]]:
        if not texts:
            return []
        if self.cfg.provider == "local":
            vectors = await asyncio.to_thread(self._local, texts, role)
        else:
            vectors = []
            async with httpx.AsyncClient(timeout=120, proxy=settings.proxy_url) as client:
                for start in range(0, len(texts), 128):
                    vectors.extend(await self._batch(client, texts[start : start + 128]))
        if len(vectors) != len(texts) or any(
            len(v) != self.cfg.dense_dimension or not all(map(math.isfinite, v)) for v in vectors
        ):
            raise ValueError("Invalid embedding vectors. Verify DENSE_DIMENSION and the model.")
        return vectors

    async def embed_query(self, query: str) -> list[float]:
        return (await self.embed_texts([query], role="query"))[0]

    def embed_texts_sync(self, texts: list[str]) -> list[list[float]]:
        return asyncio.run(self.embed_texts(texts))

    def embed_query_sync(self, query: str) -> list[float]:
        return asyncio.run(self.embed_query(query))
