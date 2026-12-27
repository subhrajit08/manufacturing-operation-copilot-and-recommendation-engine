"""Async Redis client factory with connection pooling."""

from redis.asyncio import Redis

from copilot.config import Settings


def create_redis_client(settings: Settings) -> Redis:
    """Create a pooled async Redis client supporting redis:// and rediss:// TLS URLs."""
    return Redis.from_url(
        settings.redis_url,
        decode_responses=True,
        max_connections=128,
        socket_keepalive=True,
        health_check_interval=30,
    )
