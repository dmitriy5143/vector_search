from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class HealthResponse(BaseModel):
    status: str
    qdrant: str
    qdrant_info: Optional[Dict[str, Any]] = None

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = 10
    filename_filter: Optional[str] = None
    payload_filter: Optional[Dict[str, Any]] = None

class SearchItem(BaseModel):
    text: str
    filename: str
    page_number: int
    chunk_id: int
    score: float
    combined_score: Optional[float] = None
    source_url: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    results: List[SearchItem]

# Ingestion schemas
class IngestChunk(BaseModel):
    text: str = Field(..., min_length=1)
    filename: str
    page_number: Optional[int] = 0
    chunk_id: Optional[int] = 0
    payload: Optional[Dict[str, Any]] = None

class IngestRequest(BaseModel):
    chunks: List[IngestChunk] = Field(..., min_items=1)

class IngestResponse(BaseModel):
    inserted: int
    ids: List[str]

