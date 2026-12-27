"""FastAPI endpoints for real-time telemetry ingestion and incident state."""

import asyncio
import time
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request

from copilot.auth import verify_api_key
from copilot.ingestion.correlator import EventCorrelator
from copilot.ingestion.schemas import (
    BatchEventAck,
    BatchEventsIn,
    EventAck,
    EventIn,
    MachineStateOut,
)

router = APIRouter(
    prefix="/api/v1",
    tags=["ingestion"],
    dependencies=[Depends(verify_api_key)],
)


def get_correlator(request: Request) -> EventCorrelator:
    return request.app.state.correlator


@router.post("/events", response_model=EventAck)
async def ingest_event(
    event: EventIn,
    correlator: Annotated[EventCorrelator, Depends(get_correlator)],
    mode: Annotated[Literal["concurrent", "sequential"], Query()] = "concurrent",
) -> EventAck:
    """Ingest a telemetry event, update sliding-window correlation, and trigger recommendations."""
    return await correlator.process_event(event, mode=mode)


@router.post("/events/batch", response_model=BatchEventAck)
async def ingest_events_batch(
    payload: BatchEventsIn,
    correlator: Annotated[EventCorrelator, Depends(get_correlator)],
) -> BatchEventAck:
    """Ingest a batch of telemetry events concurrently."""
    t0 = time.perf_counter()
    acks = await asyncio.gather(*(correlator.process_event(ev) for ev in payload.events))
    incidents = sum(1 for a in acks if a.correlated_fault is not None)
    return BatchEventAck(
        accepted_count=len(acks),
        correlated_incidents=incidents,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


@router.get("/incidents/{machine_id}", response_model=MachineStateOut)
async def get_machine_incidents(
    machine_id: str,
    correlator: Annotated[EventCorrelator, Depends(get_correlator)],
) -> MachineStateOut:
    """Return hot sensor state from Redis and recent correlated incidents from MySQL."""
    return await correlator.get_machine_state(machine_id)
