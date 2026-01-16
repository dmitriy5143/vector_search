import os
from dataclasses import dataclass, field
from pathlib import Path

def _get_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")

def _get_int(name: str, default: int) -> int:
    v = os.getenv(name)
    return int(v) if v is not None else default

def _get_float(name: str, default: float) -> float:
    v = os.getenv(name)
    return float(v) if v is not None else default

# High-level mode switches
LOCAL_MODE: bool = _get_bool("LOCAL", False)
WARMUP_LOCAL_MODELS: bool = _get_bool("WARMUP_LOCAL_MODELS", LOCAL_MODE)
INGEST_ID_MODE: str = os.getenv("INGEST_ID_MODE", "deterministic").strip().lower()  # deterministic | uuid

@dataclass
class RetrievalConfig:
    dense_top_k: int = _get_int("DENSE_TOP_K", 30)
    sparse_top_k: int = _get_int("SPARSE_TOP_K", 30)
    fusion_top_k: int = _get_int("FUSION_TOP_K", 50)

@dataclass
class EmbeddingSettings:
    provider: str = os.getenv("EMBEDDING_PROVIDER") or ("local" if LOCAL_MODE else "local")  # "local" or "api"
    dense_model: str = os.getenv("DENSE_MODEL", "text-embedding-3-large")  # for provider=api
    dense_api_key: str | None = os.getenv("OPENROUTER_API_KEY")  # for provider=api
    dense_base_url: str = os.getenv("DENSE_BASE_URL", "https://openrouter.ai/api/v1")  # for provider=api
    local_model_id: str = os.getenv("EMB_MODEL_ID", "sentence-transformers/all-MiniLM-L6-v2")  # for provider=local
    dense_dimension: int = _get_int("DENSE_DIMENSION", 384)

@dataclass
class QdrantSettings:
    url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    api_key: str | None = os.getenv("QDRANT_API_KEY")
    collection: str = os.getenv("QDRANT_COLLECTION", "hybrid_docs")
    recreate_on_start: bool = _get_bool("RECREATE_COLLECTION_ON_START", False)

@dataclass
class QueryExpansionSettings:
    # If LOCAL=true and provider not explicitly set, default to local expansion.
    provider: str = os.getenv("QUERY_EXPANSION_PROVIDER") or ("local" if LOCAL_MODE else "none")  # "none" | "api" | "local"
    model: str = os.getenv("QE_MODEL", "openai/gpt-4o-mini")
    base_url: str = os.getenv("QE_BASE_URL", "https://openrouter.ai/api/v1")
    api_key: str | None = os.getenv("QE_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    temperature: float = _get_float("QE_TEMPERATURE", 0.3)
    top_p: float = _get_float("QE_TOP_P", 0.9)
    max_tokens: int = _get_int("QE_MAX_TOKENS", 400)
    max_terms: int = _get_int("QE_MAX_TERMS", 60)
    original_weight: int = _get_int("QE_ORIGINAL_WEIGHT", 2)

# @dataclass
# class Settings:
#     local_mode: bool = LOCAL_MODE
#     warmup_local_models: bool = WARMUP_LOCAL_MODELS
#     ingest_id_mode: str = INGEST_ID_MODE
#     proxy_url: str | None = os.getenv("PROXY_URL")
#     retrieval: RetrievalConfig = RetrievalConfig()
#     embedding: EmbeddingSettings = EmbeddingSettings()
#     qdrant: QdrantSettings = QdrantSettings()
#     query_expansion: QueryExpansionSettings = QueryExpansionSettings()
#     temp_dir: Path = Path(os.getenv("TEMP_DIR", ".tmp"))

@dataclass
class Settings:
    local_mode: bool = LOCAL_MODE
    warmup_local_models: bool = WARMUP_LOCAL_MODELS
    ingest_id_mode: str = INGEST_ID_MODE
    proxy_url: str | None = os.getenv("PROXY_URL")
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    embedding: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    qdrant: QdrantSettings = field(default_factory=QdrantSettings)
    query_expansion: QueryExpansionSettings = field(default_factory=QueryExpansionSettings)
    temp_dir: Path = field(default_factory=lambda: Path(os.getenv("TEMP_DIR", ".tmp")))

settings = Settings()
settings.temp_dir.mkdir(parents=True, exist_ok=True)
