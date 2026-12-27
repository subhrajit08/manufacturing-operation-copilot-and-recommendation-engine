"""O(K) Redis ZSET/Lua recommendation ranker and O(N) Python baseline."""

import json
import time
from typing import Any

from cachetools import TTLCache
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from copilot.db.models import ActionCandidate
from copilot.logging_metrics import CACHE_HITS, RANKER_LATENCY
from copilot.ranking.lua_scripts import RANK_OK_LUA
from copilot.ranking.schemas import RankContext, RankedCandidate, RankRequest, RankResponse


def score_candidate(cand: dict[str, Any], context: RankContext) -> float | None:
    """Compute multi-signal candidate score or None if filtered out by runtime constraints."""
    stock = int(cand.get("stock", 0))
    cost = float(cand.get("cost", 0.0))
    if context.in_stock_only and stock <= 0:
        return None
    if context.max_cost is not None and cost > context.max_cost:
        return None

    urgency = float(cand.get("urgency", 0.0))
    fix_rate = float(cand.get("fix_rate", 0.0))
    mttr_min = int(cand.get("mttr_min", 180))
    category = str(cand.get("category", ""))

    mttr_eff = max(0.0, 1.0 - (mttr_min / 180.0))
    stock_bonus = 0.05 if stock > 0 else 0.0
    score = 0.45 * urgency + 0.35 * fix_rate + 0.20 * mttr_eff + stock_bonus
    if context.prefer_low_mttr:
        score += 0.10 * mttr_eff
    if context.preferred_category and category == context.preferred_category:
        score += 0.08
    return round(score, 6)


class BaselinePythonRanker:
    """O(N) full-scan Python ranker used as an explicit benchmark baseline."""

    def rank(self, req: RankRequest, candidates: list[dict[str, Any]]) -> RankResponse:
        t0 = time.perf_counter()
        primary = [
            c
            for c in candidates
            if c.get("machine_type") == req.machine_type and c.get("fault_code") == req.fault_code
        ]
        pool = primary or [c for c in candidates if c.get("fault_code") == req.fault_code]

        scored: list[tuple[float, dict[str, Any]]] = []
        for cand in pool:
            s = score_candidate(cand, req.context)
            if s is not None:
                scored.append((s, cand))

        scored.sort(key=lambda pair: (-pair[0], str(pair[1]["candidate_id"])))
        top_items = [
            RankedCandidate(
                candidate_id=str(c["candidate_id"]),
                title=str(c["title"]),
                category=str(c["category"]),
                part_number=str(c["part_number"]),
                urgency=float(c["urgency"]),
                fix_rate=float(c["fix_rate"]),
                mttr_min=int(c["mttr_min"]),
                stock=int(c["stock"]),
                cost=float(c["cost"]),
                score=s,
                rank=idx,
            )
            for idx, (s, c) in enumerate(scored[: req.top_k], start=1)
        ]
        elapsed_s = time.perf_counter() - t0
        RANKER_LATENCY.labels(strategy="baseline", cache_hit="false").observe(elapsed_s)
        return RankResponse(
            machine_id=req.machine_id,
            fault_code=req.fault_code,
            strategy="baseline",
            cache_hit=False,
            latency_ms=round(elapsed_s * 1000.0, 3),
            items=top_items,
        )

    async def rank_from_mysql(
        self,
        req: RankRequest,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> RankResponse:
        """Load all candidates from MySQL and run O(N) scoring in Python."""
        t0 = time.perf_counter()
        async with session_factory() as session:
            rows = (await session.execute(select(ActionCandidate))).scalars().all()
        candidates = [
            {
                "candidate_id": r.candidate_id,
                "title": r.title,
                "category": r.category,
                "part_number": r.part_number,
                "machine_type": r.machine_type,
                "fault_code": r.fault_code,
                "urgency": r.urgency,
                "fix_rate": r.fix_rate,
                "mttr_min": r.mttr_min,
                "stock": r.stock,
                "cost": r.cost,
            }
            for r in rows
        ]
        res = self.rank(req, candidates)
        res.latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return res


class OptimizedRedisRanker:
    """O(log N + M) Redis ZSET + atomic Lua ranker with optional L1 TTL cache."""

    def __init__(self, redis_client: Redis, l1_ttl_sec: int = 15, l1_maxsize: int = 2048) -> None:
        self._redis = redis_client
        self._lua_rank = self._redis.register_script(RANK_OK_LUA)
        self._l1_cache: TTLCache[str, list[RankedCandidate]] = TTLCache(
            maxsize=l1_maxsize, ttl=l1_ttl_sec
        )

    @staticmethod
    def _cache_key(req: RankRequest) -> str:
        ctx = req.context
        return (
            f"{req.machine_type}:{req.fault_code}:{req.top_k}:"
            f"{int(ctx.in_stock_only)}:{ctx.max_cost}:{int(ctx.prefer_low_mttr)}:"
            f"{ctx.preferred_category or ''}"
        )

    async def rank(self, req: RankRequest) -> RankResponse:
        t0 = time.perf_counter()
        ckey = self._cache_key(req)
        if req.use_cache and ckey in self._l1_cache:
            items = self._l1_cache[ckey]
            elapsed_s = time.perf_counter() - t0
            CACHE_HITS.labels(layer="ranker_l1", outcome="hit").inc()
            RANKER_LATENCY.labels(strategy="optimized", cache_hit="true").observe(elapsed_s)
            return RankResponse(
                machine_id=req.machine_id,
                fault_code=req.fault_code,
                strategy="optimized",
                cache_hit=True,
                latency_ms=round(elapsed_s * 1000.0, 3),
                items=items,
            )

        CACHE_HITS.labels(layer="ranker_l1", outcome="miss").inc()
        fetch_m = max(req.top_k * 4, 40)
        mt_fc_key = f"rank:mt:{req.machine_type}:fc:{req.fault_code}"
        fc_key = f"rank:fc:{req.fault_code}"
        max_cost_arg = req.context.max_cost if req.context.max_cost is not None else -1.0

        raw_rows = await self._lua_rank(
            keys=[mt_fc_key, fc_key],
            args=[
                fetch_m,
                req.top_k,
                1 if req.context.in_stock_only else 0,
                max_cost_arg,
                1 if req.context.prefer_low_mttr else 0,
                req.context.preferred_category or "",
            ],
        )

        items: list[RankedCandidate] = []
        for idx, raw in enumerate(raw_rows or [], start=1):
            data = json.loads(raw) if isinstance(raw, str) else raw
            items.append(
                RankedCandidate(
                    candidate_id=str(data["candidate_id"]),
                    title=str(data["title"]),
                    category=str(data["category"]),
                    part_number=str(data["part_number"]),
                    urgency=float(data["urgency"]),
                    fix_rate=float(data["fix_rate"]),
                    mttr_min=int(data["mttr_min"]),
                    stock=int(data["stock"]),
                    cost=float(data["cost"]),
                    score=float(data["score"]),
                    rank=idx,
                )
            )

        if req.use_cache:
            self._l1_cache[ckey] = items

        elapsed_s = time.perf_counter() - t0
        RANKER_LATENCY.labels(strategy="optimized", cache_hit="false").observe(elapsed_s)
        return RankResponse(
            machine_id=req.machine_id,
            fault_code=req.fault_code,
            strategy="optimized",
            cache_hit=False,
            latency_ms=round(elapsed_s * 1000.0, 3),
            items=items,
        )
