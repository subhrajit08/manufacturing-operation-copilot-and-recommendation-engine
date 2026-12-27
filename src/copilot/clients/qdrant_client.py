"""Async Qdrant client factory."""

from qdrant_client import AsyncQdrantClient

from copilot.config import Settings


def create_qdrant_client(settings: Settings) -> AsyncQdrantClient:
    """Create an AsyncQdrantClient configured for managed Qdrant Cloud or HTTP endpoint."""
    return AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        timeout=30.0,
        check_compatibility=False,
    )
