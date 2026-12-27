"""Pydantic schemas for the grounded streaming RAG copilot."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from copilot.retrieval.schemas import RetrievedChunk


class CopilotQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    machine_id: str | None = Field(default=None, max_length=32)
    machine_type: str | None = Field(default=None, max_length=48)
    fault_code: str | None = Field(default=None, max_length=64)
    top_k: int = Field(default=5, ge=1, le=12)
    stream: bool = True
    use_cache: bool = True


class CitationVerification(BaseModel):
    grounded: bool
    verified_citations: list[str]
    unverified_citations: list[str]
    citation_coverage: float


class CopilotResponse(BaseModel):
    answer: str
    abstained: bool
    cache_hit: Literal["l1", "l2", "none"]
    latency_ms: float
    verification: CitationVerification
    retrieved_sops: list[RetrievedChunk] = Field(default_factory=list)
    recommended_actions: list[dict[str, Any]] = Field(default_factory=list)
