"""Benchmark sequential vs. concurrent correlated event ingestion latency."""

import asyncio
import statistics
import time
from datetime import UTC, datetime

from benchmarks.common import pct, write_report
from copilot.clients.redis_client import create_redis_client
from copilot.config import get_settings
from copilot.db.session import create_engine_and_sessionmaker, ensure_windows_selector_event_loop
from copilot.ingestion.batch_writer import AsyncEventBatchWriter, mysql_flush_events
from copilot.ingestion.correlator import EventCorrelator
from copilot.ingestion.schemas import EventIn
from copilot.ranking.ranker import OptimizedRedisRanker
from copilot.ranking.schemas import RankRequest


async def run_benchmark(iterations: int = 30) -> dict:
    cfg = get_settings()
    engine, session_factory = create_engine_and_sessionmaker(cfg)
    redis = create_redis_client(cfg)
    ranker = OptimizedRedisRanker(redis_client=redis, l1_ttl_sec=cfg.ranker_l1_ttl_sec)
    writer = AsyncEventBatchWriter(
        flush_fn=lambda batch: mysql_flush_events(session_factory, batch),
        max_batch_size=cfg.event_batch_size,
        flush_interval_s=cfg.event_flush_interval_ms / 1000.0,
    )
    await writer.start()

    async def rank_cb(machine_id: str, machine_type: str, fault_code: str):
        res = await ranker.rank(
            RankRequest(
                machine_id=machine_id,
                machine_type=machine_type,
                fault_code=fault_code,
                top_k=5,
            )
        )
        return [i.model_dump(mode="json") for i in res.items]

    correlator = EventCorrelator(
        redis_client=redis,
        session_factory=session_factory,
        batch_writer=writer,
        window_sec=cfg.correlation_window_sec,
        rank_callback=rank_cb,
    )

    try:
        # Prime sliding window with spindle_temp_c so every vibration event correlates
        await correlator.process_event(
            EventIn(
                machine_id="M-001",
                machine_type="CNC_MILL",
                sensor="spindle_temp_c",
                value=93.2,
                ts=datetime.now(UTC),
            )
        )

        seq_lat: list[float] = []
        conc_lat: list[float] = []
        for _ in range(iterations):
            ev = EventIn(
                machine_id="M-001",
                machine_type="CNC_MILL",
                sensor="vibration_rms",
                value=8.6,
                ts=datetime.now(UTC),
            )
            t0 = time.perf_counter()
            await correlator.process_event(ev, mode="sequential")
            seq_lat.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            await correlator.process_event(ev, mode="concurrent")
            conc_lat.append((time.perf_counter() - t1) * 1000.0)

        seq_p50 = round(statistics.median(seq_lat), 3)
        conc_p50 = round(statistics.median(conc_lat), 3)
        reduction_pct = round(((seq_p50 - conc_p50) / seq_p50) * 100.0, 2) if seq_p50 else 0.0

        report = {
            "iterations": iterations,
            "sequential_ms": {"p50": seq_p50, "p95": pct(seq_lat, 95)},
            "concurrent_ms": {"p50": conc_p50, "p95": pct(conc_lat, 95)},
            "p50_reduction_pct": reduction_pct,
        }
        write_report("event_pipeline.json", report)
        return report
    finally:
        await writer.stop()
        await redis.aclose()
        await engine.dispose()


if __name__ == "__main__":
    ensure_windows_selector_event_loop()
    asyncio.run(run_benchmark())
