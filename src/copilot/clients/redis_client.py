"""Async Redis client factory with bounded blocking connection pooling."""

from redis.asyncio import BlockingConnectionPool, Redis

from copilot.config import Settings


def create_redis_client(settings: Settings) -> Redis:
    """Create a bounded pooled async Redis client supporting redis:// and rediss:// TLS URLs."""
    pool = BlockingConnectionPool.from_url(
        settings.redis_url,
        decode_responses=True,
        max_connections=settings.redis_max_connections,
        timeout=5.0,
        socket_keepalive=True,
        health_check_interval=30,
    )
    return Redis(connection_pool=pool)
