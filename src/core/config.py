"""Service-only configuration. Process variables take precedence over .env."""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv(".env")
get = os.getenv


def _flag(name: str) -> bool:
    return get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _positive(name: str, default: int) -> int:
    value = int(get(name, default))
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


@dataclass
class RetrievalConfig:
    dense_top_k: int = _positive("DENSE_TOP_K", 30)
    sparse_top_k: int = _positive("SPARSE_TOP_K", 30)
    fusion_top_k: int = _positive("FUSION_TOP_K", 50)


@dataclass
class EmbeddingSettings:
    provider: str = get("EMBEDDING_PROVIDER", "local")
    dense_model: str = get("DENSE_MODEL", "openai/text-embedding-3-small")
    dense_api_key: str | None = get("DENSE_API_KEY") or get("OPENROUTER_API_KEY")
    dense_base_url: str = get("DENSE_BASE_URL", "https://openrouter.ai/api/v1")
    local_model_id: str = get("EMB_MODEL_ID", "intfloat/multilingual-e5-small")
    dense_dimension: int = _positive("DENSE_DIMENSION", 384)
    e5_prefix: bool = get("EMB_E5_PREFIX", "auto").lower() in ("true", "yes", "1") or (
        get("EMB_E5_PREFIX", "auto") == "auto" and "e5" in local_model_id.lower()
    )


@dataclass
class QdrantSettings:
    url: str = get("QDRANT_URL", "http://127.0.0.1:6333")
    path: str | None = get("QDRANT_PATH")
    api_key: str | None = get("QDRANT_API_KEY")
    collection: str = get("QDRANT_COLLECTION", "hybrid_docs_v2")
    recreate_on_start: bool = _flag("RECREATE_COLLECTION_ON_START")


@dataclass
class QueryExpansionSettings:
    provider: str = get("QUERY_EXPANSION_PROVIDER", "none")
    model: str = get("QE_MODEL") or get("QWEN_MODEL", "qwen3.6-27b")
    base_url: str = get("QE_BASE_URL") or get("QWEN_BASE_URL", "http://127.0.0.1:18089/v1")
    api_key: str | None = get("QE_API_KEY")
    temperature: float = float(get("QE_TEMPERATURE", "0"))
    top_p: float = float(get("QE_TOP_P", "1"))
    max_tokens: int = _positive("QE_MAX_TOKENS", 128)
    max_terms: int = _positive("QE_MAX_TERMS", 8)
    original_weight: int = _positive("QE_ORIGINAL_WEIGHT", 2)


@dataclass
class Settings:
    warmup_local_models: bool = _flag("WARMUP_LOCAL_MODELS")
    ingest_id_mode: str = get("INGEST_ID_MODE", "deterministic").lower()
    reranker_path: str | None = get("RERANKER_PATH")
    proxy_url: str | None = get("PROXY_URL") or None
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    embedding: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    qdrant: QdrantSettings = field(default_factory=QdrantSettings)
    query_expansion: QueryExpansionSettings = field(default_factory=QueryExpansionSettings)

    def __post_init__(self):
        if self.ingest_id_mode not in ("deterministic", "uuid"):
            raise ValueError("INGEST_ID_MODE must be deterministic or uuid")
        if self.embedding.provider not in ("local", "api"):
            raise ValueError("EMBEDDING_PROVIDER must be local or api")
        if self.query_expansion.provider not in ("none", "local", "api"):
            raise ValueError("QUERY_EXPANSION_PROVIDER must be none, local or api")


settings = Settings()
