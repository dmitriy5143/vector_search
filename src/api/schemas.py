from typing import Annotated, Any

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictBool,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from src.reranker.cross_encoder import DEFAULT_MODEL, MODELS

NonEmpty = Annotated[str, Field(min_length=1, pattern=r"\S")]
FilterValue = StrictStr | StrictInt | StrictBool | FiniteFloat


class HealthResponse(BaseModel):
    status: str
    qdrant: str
    qdrant_info: dict[str, Any] | None = None


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: NonEmpty = Field(max_length=4096)
    top_k: int = Field(default=5, ge=1, le=100)
    use_reranker: bool = False
    reranker_model: str = DEFAULT_MODEL
    reranker_top_k: int | None = Field(default=None, ge=1, le=300)
    filename_filter: NonEmpty | None = None
    payload_filter: dict[NonEmpty, FilterValue] | None = None

    @field_validator("reranker_model")
    @classmethod
    def supported_model(cls, name: str) -> str:
        # Preserve historical MiniLM IDs accepted by the v1 API.
        name = name.replace("ms-marco-MiniLM-L-", "ms-marco-MiniLM-L")
        if name not in MODELS:
            raise ValueError("Select a model from /reranker/models")
        return name

    @model_validator(mode="after")
    def check_cutoff(self):
        if (
            self.use_reranker
            and self.reranker_top_k is not None
            and self.reranker_top_k < self.top_k
        ):
            raise ValueError("reranker_top_k must be at least top_k")
        return self


class AnswerRequest(SearchRequest):
    query: NonEmpty = Field(max_length=1024, validation_alias=AliasChoices("question", "query"))
    top_k: int = Field(default=3, ge=1, le=5)


class SearchItem(BaseModel):
    text: str
    filename: str
    page_number: int
    chunk_id: int
    score: float
    combined_score: float
    source_url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    results: list[SearchItem]


class AnswerResponse(BaseModel):
    answer: str
    source: SearchItem | None = None
    start: int | None = None
    end: int | None = None
    contexts_checked: int


class IngestChunk(BaseModel):
    text: NonEmpty = Field(max_length=100_000)
    filename: NonEmpty = Field(max_length=1024)
    page_number: int | None = Field(default=0, ge=0)
    chunk_id: int | None = Field(default=0, ge=0)
    payload: dict[str, Any] | None = None


class IngestRequest(BaseModel):
    chunks: list[IngestChunk] = Field(min_length=1, max_length=512)


class IngestResponse(BaseModel):
    inserted: int
    updated: int
    ids: list[str]
