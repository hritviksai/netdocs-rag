"""Pydantic schemas defining the FastAPI HTTP contract."""

from typing import Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    qdrant_points: int
    ollama_reachable: bool
    llm_model: str


class IngestRequest(BaseModel):
    docs_dir: str | None = Field(
        default=None,
        description="Optional folder path containing .md files (defaults to configured DOCS_DIR).",
    )


class IngestResponse(BaseModel):
    status: str
    chunks_indexed: int
    collection: str


class UploadResponse(BaseModel):
    status: str
    filename: str
    chunks_indexed: int
    collection: str


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, description="Question to ask your documents")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of chunks to retrieve")
    mode: Literal["dense", "bm25", "hybrid"] = Field(
        default="hybrid", description="Retrieval strategy"
    )
    source: str | None = Field(
        default=None, description="Optional filename filter (e.g. nginx_errors.md)"
    )
    history: list[ChatMessage] = Field(
        default_factory=list,
        description="Optional recent conversation turns for follow-up questions",
    )


class SourceChunk(BaseModel):
    source: str
    section: str
    score: float
    preview: str


class QueryResponse(BaseModel):
    question: str
    search_query: str
    mode: str
    answer: str
    sources: list[SourceChunk]
