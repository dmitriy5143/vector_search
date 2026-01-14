"""
Dense Embeddings provider with two modes:
- provider="local": Hugging Face Sentence-Transformers in-process
- provider="api": OpenRouter/OpenAI-compatible embeddings API
"""
import logging
import asyncio
from typing import List, Optional
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from src.core.config import settings

_log = logging.getLogger(__name__)

class RateLimitError(Exception):
    pass

_global_client: Optional[httpx.AsyncClient] = None
_client_lock = asyncio.Lock()
_global_api_semaphore: Optional[asyncio.Semaphore] = None

async def _get_global_client(timeout: float) -> httpx.AsyncClient:
    global _global_client
    if _global_client is None or _global_client.is_closed:
        async with _client_lock:
            if _global_client is None or _global_client.is_closed:
                _global_client = httpx.AsyncClient(
                    timeout=httpx.Timeout(timeout, connect=30.0),
                    limits=httpx.Limits(max_connections=50, max_keepalive_connections=25, keepalive_expiry=60.0),
                    proxy=settings.proxy_url,
                )
    return _global_client

# Lazy-loaded local model singleton
_local_model = None
_local_model_lock = asyncio.Lock()

async def _get_local_model():
    global _local_model
    if _local_model is None:
        async with _local_model_lock:
            if _local_model is None:
                from sentence_transformers import SentenceTransformer
                model_id = settings.embedding.local_model_id
                _log.info("Loading local SentenceTransformer model: %s", model_id)
                _local_model = SentenceTransformer(model_id)
                _log.info("Local model loaded")
    return _local_model

class DenseEmbedder:
    REQUEST_TIMEOUT = 120.0
    MAX_CONCURRENT_REQUESTS = 30
    MAX_RETRIES = 5
    BATCH_SIZE = 128

    def __init__(self):
        self.provider = settings.embedding.provider  # "local" | "api"
        self.model = settings.embedding.dense_model
        self.api_key = settings.embedding.dense_api_key
        self.base_url = settings.embedding.dense_base_url
        self.dimension = settings.embedding.dense_dimension
        if self.provider == "api" and not self.api_key:
            _log.warning("OPENROUTER_API_KEY not set, embeddings API may fail")

    async def warmup(self) -> None:
        """Download/load local model ahead of time (useful on first start)."""
        if self.provider != "local":
            return
        await _get_local_model()

    @property
    def _semaphore(self) -> asyncio.Semaphore:
        global _global_api_semaphore
        if _global_api_semaphore is None:
            _global_api_semaphore = asyncio.Semaphore(self.MAX_CONCURRENT_REQUESTS)
            _log.debug("Initialized global API semaphore with %d slots", self.MAX_CONCURRENT_REQUESTS)
        return _global_api_semaphore

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        if self.provider == "local":
            return await self._embed_local(texts)
        if self.provider == "api":
            client = await _get_global_client(self.REQUEST_TIMEOUT)
            return await self._embed_api(client, texts)
        raise ValueError(f"Unknown EMBEDDING_PROVIDER: {self.provider}")

    async def _embed_local(self, texts: List[str]) -> List[List[float]]:
        model = await _get_local_model()
        # Run sync encode in a worker thread to avoid blocking event loop
        def _encode_sync(batch: List[str]) -> List[List[float]]:
            vecs = model.encode(batch, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
            return vecs.tolist()

        if len(texts) <= self.BATCH_SIZE:
            return await asyncio.to_thread(_encode_sync, texts)

        results: List[List[float]] = []
        for i in range(0, len(texts), self.BATCH_SIZE):
            batch = texts[i:i + self.BATCH_SIZE]
            vecs = await asyncio.to_thread(_encode_sync, batch)
            results.extend(vecs)
        return results

    async def _embed_api(self, client: httpx.AsyncClient, texts: List[str]) -> List[List[float]]:
        batches = [texts[i: i + self.BATCH_SIZE] for i in range(0, len(texts), self.BATCH_SIZE)]

        async def _embed_batch_with_sem(batch_idx: int, batch: List[str]) -> tuple[int, List[List[float]]]:
            async with self._semaphore:
                embeddings = await self._embed_batch_with_retry(client, batch)
                return batch_idx, embeddings

        tasks = [asyncio.create_task(_embed_batch_with_sem(i, b)) for i, b in enumerate(batches)]
        results = await asyncio.gather(*tasks)
        results_sorted = sorted(results, key=lambda x: x[0])

        all_embeddings: List[List[float]] = []
        for _, embs in results_sorted:
            all_embeddings.extend(embs)
        return all_embeddings

    @retry(
        stop=stop_after_attempt(MAX_RETRIES),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        retry=retry_if_exception_type((httpx.HTTPStatusError, RateLimitError, httpx.TimeoutException, httpx.ReadError, httpx.ConnectError, httpx.RemoteProtocolError)),
    )
    async def _embed_batch_with_retry(self, client: httpx.AsyncClient, texts: List[str]) -> List[List[float]]:
        return await self._embed_batch(client, texts)

    async def _embed_batch(self, client: httpx.AsyncClient, texts: List[str]) -> List[List[float]]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/rag-service",
        }
        payload = {
            "model": self.model,
            "input": texts,
        }
        response = await client.post(f"{self.base_url}/embeddings", headers=headers, json=payload)
        if response.status_code == 429:
            retry_after = int(response.headers.get("Retry-After", 5))
            _log.warning(f"Rate limited, waiting {retry_after}s before retry")
            await asyncio.sleep(retry_after)
            raise RateLimitError(f"Rate limited, retry after {retry_after}s")

        response.raise_for_status()
        data = response.json()
        embeddings = []
        for item in sorted(data["data"], key=lambda x: x["index"]):
            embeddings.append(item["embedding"])
        return embeddings

    async def embed_query(self, query: str) -> List[float]:
        embeddings = await self.embed_texts([query])
        return embeddings[0] if embeddings else []

    # Optional sync wrappers
    def embed_texts_sync(self, texts: List[str]) -> List[List[float]]:
        try:
            asyncio.get_running_loop()
            raise RuntimeError("embed_texts_sync() cannot be called from async context.")
        except RuntimeError as e:
            if "no running event loop" in str(e).lower():
                return asyncio.run(self.embed_texts(texts))
            else:
                raise

    def embed_query_sync(self, query: str) -> List[float]:
        try:
            asyncio.get_running_loop()
            raise RuntimeError("embed_query_sync() cannot be called from async context.")
        except RuntimeError as e:
            if "no running event loop" in str(e).lower():
                return asyncio.run(self.embed_query(query))
            else:
                raise