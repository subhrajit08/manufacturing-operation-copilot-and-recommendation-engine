"""Pydantic schemas for hybrid dense + sparse SOP retrieval."""

from typing import Literal

from pydantic import BaseModel, Field


class RetrievalRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    machine_type: str | None = None
    fault_code: str | None = None


class RetrievedChunk(BaseModel):
    chunk_id: str
    sop_id: str
    title: str
    text: str
    machine_type: str | None = None
    fault_code: str | None = None
    dense_score: float
    bm25_score: float
    fused_score: float


class RetrievalResponse(BaseModel):
    mode: Literal["hybrid", "dense", "bm25"]
    top_score: float
    latency_ms: float
    chunks: list[RetrievedChunk]
