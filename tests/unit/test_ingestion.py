import asyncio
from datetime import UTC, datetime

import pytest

from copilot.ingestion.batch_writer import AsyncEventBatchWriter
from copilot.ingestion.correlator import evaluate_correlation_rules
from copilot.ingestion.schemas import EventIn


def test_multi_signal_correlation_triggers_bearing_thermal_anomaly():
    window_events = [
        {"sensor": "spindle_temp_c", "value": 92.5},
        {"sensor": "vibration_rms", "value": 8.4},
    ]
    fault = evaluate_correlation_rules(machine_type="CNC_MILL", window_events=window_events)
    assert fault is not None
    assert fault.fault_code == "BEARING_THERMAL_ANOMALY"
    assert fault.severity == "CRITICAL"


def test_single_normal_sensor_does_not_trigger_fault():
    window_events = [
        {"sensor": "spindle_temp_c", "value": 61.0},
        {"sensor": "vibration_rms", "value": 2.1},
    ]
    fault = evaluate_correlation_rules(machine_type="CNC_MILL", window_events=window_events)
    assert fault is None


@pytest.mark.asyncio
async def test_batch_writer_flushes_on_shutdown_and_survives_db_error():
    batches: list[int] = []
    attempt = 0

    async def flaky_flush(items: list[EventIn]) -> None:
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            raise RuntimeError("transient mysql timeout")
        batches.append(len(items))

    writer = AsyncEventBatchWriter(flush_fn=flaky_flush, max_batch_size=2, flush_interval_s=0.05)
    await writer.start()
    evt = EventIn(
        machine_id="M-001",
        machine_type="CNC_MILL",
        sensor="spindle_temp_c",
        value=90.0,
        ts=datetime.now(UTC),
    )
    await writer.enqueue(evt)
    await writer.enqueue(evt)
    await asyncio.sleep(0.12)
    await writer.enqueue(evt)
    await writer.stop()

    assert sum(batches) >= 1
    assert writer.failed_batches == 1


@pytest.mark.asyncio
async def test_batch_writer_stop_completes_inflight_flush_without_dropping():
    flushed_ids: list[str] = []
    flush_started = asyncio.Event()

    async def slow_flush(items: list[EventIn]) -> None:
        flush_started.set()
        await asyncio.sleep(0.1)
        flushed_ids.extend(e.machine_id for e in items)

    writer = AsyncEventBatchWriter(flush_fn=slow_flush, max_batch_size=2, flush_interval_s=0.02)
    await writer.start()
    await writer.enqueue(
        EventIn(machine_id="M-101", machine_type="CNC_MILL", sensor="spindle_temp_c", value=88.0)
    )
    await writer.enqueue(
        EventIn(machine_id="M-102", machine_type="CNC_MILL", sensor="spindle_temp_c", value=89.0)
    )
    await flush_started.wait()
    await writer.enqueue(
        EventIn(machine_id="M-103", machine_type="CNC_MILL", sensor="spindle_temp_c", value=90.0)
    )
    await writer.stop()

    assert flushed_ids == ["M-101", "M-102", "M-103"]
