"""Async bounded queue and batch flusher for raw telemetry persistence to MySQL."""

import asyncio
import contextlib
from collections.abc import Awaitable, Callable

from sqlalchemy import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from copilot.db.models import TelemetryEvent
from copilot.ingestion.schemas import EventIn
from copilot.logging_metrics import get_logger

logger = get_logger("batch_writer")


async def mysql_flush_events(
    session_factory: async_sessionmaker[AsyncSession],
    events: list[EventIn],
) -> None:
    """Bulk-insert a batch of raw telemetry events into MySQL."""
    if not events:
        return
    rows = [
        {
            "machine_id": e.machine_id,
            "machine_type": e.machine_type,
            "sensor": e.sensor,
            "value": e.value,
            "unit": e.unit,
            "error_code": e.error_code,
            "ts": e.ts,
            "payload": e.payload,
        }
        for e in events
    ]
    async with session_factory() as session:
        await session.execute(insert(TelemetryEvent), rows)
        await session.commit()


class AsyncEventBatchWriter:
    """Buffers raw telemetry events and flushes them in batches without blocking API responses."""

    def __init__(
        self,
        flush_fn: Callable[[list[EventIn]], Awaitable[None]],
        max_batch_size: int = 50,
        flush_interval_s: float = 0.1,
        max_queue_size: int = 10000,
    ) -> None:
        self._flush_fn = flush_fn
        self._max_batch_size = max_batch_size
        self._flush_interval_s = flush_interval_s
        self._queue: asyncio.Queue[EventIn] = asyncio.Queue(maxsize=max_queue_size)
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self.flushed_events = 0
        self.failed_batches = 0

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._run_loop(), name="telemetry-batch-writer")

    async def enqueue(self, event: EventIn) -> None:
        """Enqueue event; drops oldest or applies backpressure if queue is full."""
        if self._queue.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._queue.get_nowait()
        await self._queue.put(event)

    async def _flush_batch(self, batch: list[EventIn]) -> None:
        if not batch:
            return
        try:
            await self._flush_fn(batch)
            self.flushed_events += len(batch)
        except Exception as exc:  # noqa: BLE001
            self.failed_batches += 1
            logger.error("batch_flush_failed", batch_size=len(batch), error=str(exc))

    async def _drain_batch(self) -> list[EventIn]:
        batch: list[EventIn] = []
        while len(batch) < self._max_batch_size:
            try:
                batch.append(self._queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        return batch

    async def _run_loop(self) -> None:
        while self._running:
            try:
                first = await asyncio.wait_for(self._queue.get(), timeout=self._flush_interval_s)
                batch = [first]
                while len(batch) < self._max_batch_size:
                    try:
                        batch.append(self._queue.get_nowait())
                    except asyncio.QueueEmpty:
                        break
                await self._flush_batch(batch)
            except TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    async def stop(self, timeout_s: float = 10.0) -> None:
        """Allow in-flight flush to finish gracefully, then drain all remaining queued events."""
        self._running = False
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=timeout_s)
            except TimeoutError:
                self._task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._task
            self._task = None
        while not self._queue.empty():
            remaining = await self._drain_batch()
            await self._flush_batch(remaining)
