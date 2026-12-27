"""Two-tier L1 (in-process TTLCache) + L2 (Redis) RAG response cache."""

import hashlib
import json
import re
from typing import Any, Literal

from cachetools import TTLCache
from redis.asyncio import Redis
from redis.exceptions import RedisError

from copilot.logging_metrics import CACHE_HITS, get_logger

_WHITESPACE_RE = re.compile(r"\s+")
logger = get_logger("rag_cache")


def build_cache_key(
    query: str,
    machine_id: str | None,
    machine_type: str | None,
    fault_code: str | None,
    corpus_version: str = "v1",
    top_k: int = 5,
) -> str:
    """Build deterministic normalized cache key for copilot queries."""
    norm_q = _WHITESPACE_RE.sub(" ", query.strip().lower())
    raw = (
        f"{corpus_version}|{top_k}|{norm_q}|{machine_id or ''}|"
        f"{machine_type or ''}|{fault_code or ''}"
    )
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
    return f"rag:cache:{digest}"


class TwoTierResponseCache:
    """Sub-millisecond L1 TTL cache backed by Redis L2 JSON cache with resilient fallback."""

    def __init__(
        self,
        redis_client: Redis | None,
        l1_ttl_sec: int = 120,
        l2_ttl_sec: int = 900,
        l1_maxsize: int = 1024,
    ) -> None:
        self._redis = redis_client
        self._l1: TTLCache[str, dict[str, Any]] = TTLCache(maxsize=l1_maxsize, ttl=l1_ttl_sec)
        self._l2_ttl_sec = l2_ttl_sec

    async def get(self, key: str) -> tuple[dict[str, Any] | None, Literal["l1", "l2", "none"]]:
        """Look up response in L1 first, then Redis L2 (promoting L2 hits into L1)."""
        if key in self._l1:
            CACHE_HITS.labels(layer="rag_l1", outcome="hit").inc()
            return self._l1[key], "l1"
        CACHE_HITS.labels(layer="rag_l1", outcome="miss").inc()

        if self._redis is not None:
            try:
                raw = await self._redis.get(key)
                if raw:
                    data = json.loads(raw)
                    self._l1[key] = data
                    CACHE_HITS.labels(layer="rag_l2", outcome="hit").inc()
                    return data, "l2"
                CACHE_HITS.labels(layer="rag_l2", outcome="miss").inc()
            except RedisError as exc:
                CACHE_HITS.labels(layer="rag_l2", outcome="error").inc()
                logger.warning("redis_cache_get_failed", error=str(exc))
        return None, "none"

    async def set(self, key: str, payload: dict[str, Any]) -> None:
        """Persist grounded response in L1 and best-effort L2 Redis."""
        self._l1[key] = payload
        if self._redis is not None:
            try:
                await self._redis.setex(key, self._l2_ttl_sec, json.dumps(payload))
            except RedisError as exc:
                logger.warning("redis_cache_set_failed", error=str(exc))
