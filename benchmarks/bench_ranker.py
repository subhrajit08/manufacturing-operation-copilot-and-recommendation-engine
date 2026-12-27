"""Benchmark O(N) Python baseline vs O(K) Redis ZSET/Lua ranker over 6,200+ candidates."""

import asyncio
import statistics
import time

from sqlalchemy import select

from benchmarks.common import pct, write_report
from copilot.clients.redis_client import create_redis_client
from copilot.config import get_settings
from copilot.db.models import ActionCandidate
from copilot.db.session import create_engine_and_sessionmaker, ensure_windows_selector_event_loop
from copilot.ranking.ranker import BaselinePythonRanker, OptimizedRedisRanker
from copilot.ranking.schemas import RankContext, RankRequest


async def run_benchmark(iterations: int = 100) -> dict:
    cfg = get_settings()
    engine, session_factory = create_engine_and_sessionmaker(cfg)
    redis = create_redis_client(cfg)
    baseline = BaselinePythonRanker()
    optimized = OptimizedRedisRanker(redis_client=redis, l1_ttl_sec=cfg.ranker_l1_ttl_sec)

    try:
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

        req_base = RankRequest(
            machine_id="M-001",
            machine_type="CNC_MILL",
            fault_code="BEARING_THERMAL_ANOMALY",
            top_k=10,
            context=RankContext(in_stock_only=True, prefer_low_mttr=True),
        )
        req_redis = req_base.model_copy(update={"use_cache": False})
        req_l1 = req_base.model_copy(update={"use_cache": True})

        base_lat: list[float] = []
        redis_lat: list[float] = []
        l1_lat: list[float] = []

        base_res = baseline.rank(req_base, candidates)
        for _ in range(iterations):
            t0 = time.perf_counter()
            baseline.rank(req_base, candidates)
            base_lat.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            opt_res = await optimized.rank(req_redis)
            redis_lat.append((time.perf_counter() - t1) * 1000.0)

            t2 = time.perf_counter()
            await optimized.rank(req_l1)
            l1_lat.append((time.perf_counter() - t2) * 1000.0)

        base_ids = {i.candidate_id for i in base_res.items}
        opt_ids = {i.candidate_id for i in opt_res.items}
        recall_at_k = round(len(base_ids & opt_ids) / max(1, len(base_ids)), 4)

        base_p50 = round(statistics.median(base_lat), 3)
        redis_p50 = round(statistics.median(redis_lat), 3)
        l1_p50 = round(statistics.median(l1_lat), 3)

        report = {
            "total_candidates": len(candidates),
            "iterations": iterations,
            "baseline_on_ms": {"p50": base_p50, "p95": pct(base_lat, 95)},
            "redis_lua_ok_ms": {"p50": redis_p50, "p95": pct(redis_lat, 95)},
            "l1_cached_ms": {"p50": l1_p50, "p95": pct(l1_lat, 95)},
            "speedup_redis_vs_baseline": round(base_p50 / max(0.001, redis_p50), 2),
            "speedup_l1_vs_baseline": round(base_p50 / max(0.001, l1_p50), 2),
            "recall_at_10_vs_baseline": recall_at_k,
        }
        write_report("ranker.json", report)
        return report
    finally:
        await redis.aclose()
        await engine.dispose()


if __name__ == "__main__":
    ensure_windows_selector_event_loop()
    asyncio.run(run_benchmark())
