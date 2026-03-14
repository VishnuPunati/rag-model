from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


ContentType = Literal["text", "image", "table"]


class BoundingBox(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float


class ChunkMetadata(BaseModel):
    document_id: str
    source_path: str
    page_number: int | None = None
    content_type: ContentType
    snippet: str
    image_path: str | None = None
    bounding_box: BoundingBox | None = None
    associated_text: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    chunk_id: str
    content: str
    metadata: ChunkMetadata


class RetrievedItem(BaseModel):
    chunk_id: str
    score: float
    content: str
    metadata: ChunkMetadata


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)


class SourceResponse(BaseModel):
    document_id: str
    page_number: int | None = None
    content_type: ContentType
    snippet: str
    image_path: str | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]


class IngestRequest(BaseModel):
    paths: list[str] = Field(default_factory=list, min_length=1)


class IngestResult(BaseModel):
    document_id: str
    chunks_indexed: int


class IngestResponse(BaseModel):
    results: list[IngestResult]


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int
    indexed_documents: int
