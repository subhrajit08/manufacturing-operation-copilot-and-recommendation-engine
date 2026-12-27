"""Pydantic schemas for multi-signal action recommendation ranking."""

from typing import Literal

from pydantic import BaseModel, Field


class RankContext(BaseModel):
    in_stock_only: bool = False
    max_cost: float | None = Field(default=None, ge=0.0)
    prefer_low_mttr: bool = False
    preferred_category: str | None = None


class RankRequest(BaseModel):
    machine_id: str = Field(..., min_length=1, max_length=32)
    machine_type: str = Field(..., min_length=1, max_length=48)
    fault_code: str = Field(..., min_length=1, max_length=64)
    top_k: int = Field(default=10, ge=1, le=50)
    strategy: Literal["optimized", "baseline"] = "optimized"
    use_cache: bool = True
    context: RankContext = Field(default_factory=RankContext)


class RankedCandidate(BaseModel):
    candidate_id: str
    title: str
    category: str
    part_number: str
    urgency: float
    fix_rate: float
    mttr_min: int
    stock: int
    cost: float
    score: float
    rank: int


class RankResponse(BaseModel):
    machine_id: str
    fault_code: str
    strategy: Literal["optimized", "baseline"]
    cache_hit: bool
    latency_ms: float
    items: list[RankedCandidate]
