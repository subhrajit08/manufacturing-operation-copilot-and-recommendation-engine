"""Benchmark Gemini streaming RAG TTFT, citation verification rate, and L1/L2 cache speed."""

import asyncio
import statistics
import time

from benchmarks.common import pct, write_report
from copilot.agent.cache import TwoTierResponseCache
from copilot.agent.copilot import CopilotAgent
from copilot.agent.schemas import CopilotQueryRequest
from copilot.clients.gemini_client import GeminiStreamingClient
from copilot.clients.qdrant_client import create_qdrant_client
from copilot.clients.redis_client import create_redis_client
from copilot.config import get_settings
from copilot.db.session import create_engine_and_sessionmaker, ensure_windows_selector_event_loop
from copilot.ranking.ranker import OptimizedRedisRanker
from copilot.retrieval.bm25_index import BM25ChunkIndex
from copilot.retrieval.embedder import AsyncEmbedder
from copilot.retrieval.hybrid import HybridRetriever


async def run_benchmark() -> dict:
    cfg = get_settings()
    engine, session_factory = create_engine_and_sessionmaker(cfg)
    redis = create_redis_client(cfg)
    qdrant = create_qdrant_client(cfg)
    gemini = GeminiStreamingClient(cfg)
    embedder = AsyncEmbedder(model_name=cfg.embedding_model, max_workers=2)
    await embedder.warmup()
    bm25 = await BM25ChunkIndex.hydrate_from_mysql(session_factory)

    retriever = HybridRetriever(
        qdrant_client=qdrant,
        embedder=embedder,
        bm25_index=bm25,
        collection_name=cfg.qdrant_collection,
        dense_weight=cfg.dense_weight,
        bm25_weight=cfg.bm25_weight,
        bm25_sat_k=cfg.bm25_saturation_k,
    )
    ranker = OptimizedRedisRanker(redis_client=redis)
    cache = TwoTierResponseCache(
        redis_client=redis, l1_ttl_sec=cfg.rag_l1_ttl_sec, l2_ttl_sec=cfg.rag_l2_ttl_sec
    )
    agent = CopilotAgent(
        retriever=retriever,
        ranker=ranker,
        correlator=None,
        gemini_stream_fn=gemini.stream_generate,
        cache=cache,
        min_relevance_threshold=cfg.min_relevance_threshold,
        corpus_version=cfg.corpus_version,
    )

    sample_queries = [
        CopilotQueryRequest(
            query="How to fix ERR-402 bearing thermal anomaly on CNC_MILL Primary Drive Assembly?",
            machine_type="CNC_MILL",
            fault_code="BEARING_THERMAL_ANOMALY",
            stream=False,
        ),
        CopilotQueryRequest(
            query="What LOTO safety procedure applies to ALM-108 coolant pressure drop?",
            machine_type="CNC_MILL",
            fault_code="COOLANT_PRESSURE_DROP",
            stream=False,
        ),
        CopilotQueryRequest(
            query="Diagnose ERR-611 servo torque overload on ROBOTIC_WELDER.",
            machine_type="ROBOTIC_WELDER",
            fault_code="SERVO_TORQUE_OVERLOAD",
            stream=False,
        ),
    ]

    try:
        cold_lat: list[float] = []
        grounded_count = 0
        for q in sample_queries:
            t0 = time.perf_counter()
            res = await agent.answer(q.model_copy(update={"use_cache": False}))
            cold_lat.append((time.perf_counter() - t0) * 1000.0)
            if res.verification.grounded:
                grounded_count += 1

        # Warm cache once, then measure 50 L1 hits and 20 L2 Redis hits
        await agent.answer(sample_queries[0])
        l1_lat: list[float] = []
        for _ in range(50):
            t0 = time.perf_counter()
            await agent.answer(sample_queries[0])
            l1_lat.append((time.perf_counter() - t0) * 1000.0)

        # Clear L1 only to measure Redis L2 hit latency
        l2_lat: list[float] = []
        for _ in range(20):
            cache._l1.clear()
            t0 = time.perf_counter()
            await agent.answer(sample_queries[0])
            l2_lat.append((time.perf_counter() - t0) * 1000.0)

        report = {
            "cold_queries": len(sample_queries),
            "grounded_rate": round(grounded_count / len(sample_queries), 4),
            "cold_gemini_ms": {"p50": round(statistics.median(cold_lat), 3), "p95": pct(cold_lat, 95)},
            "l2_redis_cache_ms": {"p50": round(statistics.median(l2_lat), 3), "p95": pct(l2_lat, 95)},
            "l1_memory_cache_ms": {"p50": round(statistics.median(l1_lat), 3), "p95": pct(l1_lat, 95)},
        }
        write_report("rag_cache.json", report)
        return report
    finally:
        embedder.close()
        await gemini.close()
        await qdrant.close()
        await redis.aclose()
        await engine.dispose()


if __name__ == "__main__":
    ensure_windows_selector_event_loop()
    asyncio.run(run_benchmark())
