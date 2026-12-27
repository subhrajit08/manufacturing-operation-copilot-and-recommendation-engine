"""Application configuration powered by Pydantic Settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed environment settings for the Manufacturing Operations Copilot."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application & Security
    app_name: str = "manufacturing-ops-copilot"
    app_env: Literal["development", "staging", "production"] = "production"
    log_level: str = "INFO"
    app_api_key: str = Field(..., min_length=1)

    # Managed MySQL 8+ (asyncmy)
    database_url: str = Field(..., min_length=1)
    mysql_ssl: bool = True
    mysql_pool_size: int = Field(default=20, ge=1, le=200)
    mysql_max_overflow: int = Field(default=20, ge=0, le=200)

    # Managed Redis
    redis_url: str = Field(..., min_length=1)
    redis_max_connections: int = Field(default=20, ge=1, le=500)

    # Managed Qdrant Cloud
    qdrant_url: str = Field(..., min_length=1)
    qdrant_api_key: str = Field(default="")
    qdrant_collection: str = "manufacturing_sops"

    # Google Gemini
    gemini_api_key: str = Field(..., min_length=1)
    gemini_model: str = "gemini-3.5-flash-lite"

    # Hybrid Retrieval & RAG Thresholds
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    dense_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    bm25_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    bm25_saturation_k: float = Field(default=6.0, gt=0.0)
    min_relevance_threshold: float = Field(default=0.45, ge=0.0, le=1.0)

    # Ingestion, Correlation & Caching
    event_batch_size: int = Field(default=50, ge=1, le=5000)
    event_flush_interval_ms: int = Field(default=100, ge=10, le=10000)
    correlation_window_sec: int = Field(default=60, ge=5, le=3600)
    ranker_l1_ttl_sec: int = Field(default=15, ge=1, le=3600)
    rag_l1_ttl_sec: int = Field(default=120, ge=1, le=3600)
    rag_l2_ttl_sec: int = Field(default=900, ge=1, le=86400)
    corpus_version: str = "v1"

    @model_validator(mode="after")
    def _validate_weights(self) -> "Settings":
        total = self.dense_weight + self.bm25_weight
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"dense_weight ({self.dense_weight}) + bm25_weight ({self.bm25_weight}) must sum to 1.0"
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings loaded from environment/.env."""
    return Settings()  # type: ignore[call-arg]
