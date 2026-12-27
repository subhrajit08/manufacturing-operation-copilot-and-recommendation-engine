"""Async HTTP load-test driver targeting 200+ events/sec against a live FastAPI server."""

import argparse
import asyncio
import statistics
import time

import httpx

from benchmarks.common import pct, write_report
from copilot.config import get_settings


async def run_load_test(
    *,
    base_url: str,
    target_rps: int,
    duration_sec: int,
    concurrency: int,
) -> dict:
    cfg = get_settings()
    headers = {"X-API-Key": cfg.app_api_key}
    latencies: list[float] = []
    errors = 0
    total_sent = 0
    semaphore = asyncio.Semaphore(concurrency)

    sensors = [
        ("spindle_temp_c", 72.0),
        ("vibration_rms", 3.1),
        ("spindle_temp_c", 91.5),
        ("vibration_rms", 7.8),
    ]

    async def send_one(client: httpx.AsyncClient, idx: int) -> None:
        nonlocal errors
        sensor, val = sensors[idx % len(sensors)]
        machine_num = (idx % 50) + 1
        payload = {
            "machine_id": f"M-{machine_num:03d}",
            "machine_type": "CNC_MILL",
            "sensor": sensor,
            "value": val,
        }
        async with semaphore:
            t0 = time.perf_counter()
            try:
                resp = await client.post("/api/v1/events", json=payload, headers=headers)
                if resp.status_code >= 400:
                    errors += 1
            except Exception:  # noqa: BLE001
                errors += 1
            finally:
                latencies.append((time.perf_counter() - t0) * 1000.0)

    limits = httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=base_url, limits=limits, timeout=10.0) as client:
        start = time.perf_counter()
        tasks: list[asyncio.Task[None]] = []
        interval = 1.0 / target_rps
        while (time.perf_counter() - start) < duration_sec:
            tasks.append(asyncio.create_task(send_one(client, total_sent)))
            total_sent += 1
            next_tick = start + total_sent * interval
            sleep_for = next_tick - time.perf_counter()
            if sleep_for > 0:
                await asyncio.sleep(sleep_for)
        await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - start

    report = {
        "base_url": base_url,
        "target_rps": target_rps,
        "duration_sec": round(elapsed, 2),
        "total_requests": total_sent,
        "achieved_rps": round(total_sent / elapsed, 2),
        "errors": errors,
        "error_rate_pct": round((errors / max(1, total_sent)) * 100.0, 3),
        "latency_ms": {
            "p50": round(statistics.median(latencies), 3) if latencies else 0.0,
            "p95": pct(latencies, 95),
            "p99": pct(latencies, 99),
        },
    }
    write_report("load_test.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--rps", type=int, default=200)
    parser.add_argument("--duration", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=64)
    args = parser.parse_args()
    asyncio.run(
        run_load_test(
            base_url=args.base_url,
            target_rps=args.rps,
            duration_sec=args.duration,
            concurrency=args.concurrency,
        )
    )
