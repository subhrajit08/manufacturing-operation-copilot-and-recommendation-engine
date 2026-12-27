"""Pydantic schemas for telemetry event ingestion and correlated incidents."""

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class EventIn(BaseModel):
    machine_id: str = Field(..., min_length=1, max_length=32)
    machine_type: str = Field(..., min_length=1, max_length=48)
    sensor: str = Field(..., min_length=1, max_length=48)
    value: float
    unit: str = Field(default="", max_length=16)
    error_code: str | None = Field(default=None, max_length=32)
    ts: datetime = Field(default_factory=lambda: datetime.now(UTC))
    payload: dict[str, Any] = Field(default_factory=dict)


class BatchEventsIn(BaseModel):
    events: list[EventIn] = Field(..., min_length=1, max_length=500)


class DetectedFault(BaseModel):
    fault_code: str
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    trigger_sensors: dict[str, float]


class EventAck(BaseModel):
    status: Literal["accepted"] = "accepted"
    machine_id: str
    correlated_fault: DetectedFault | None = None
    incident_id: str | None = None
    top_recommendations: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float


class BatchEventAck(BaseModel):
    accepted_count: int
    correlated_incidents: int
    latency_ms: float


class IncidentOut(BaseModel):
    incident_id: str
    machine_id: str
    machine_type: str
    fault_code: str
    severity: str
    trigger_sensors: dict[str, Any]
    status: str
    detected_at: datetime


class MachineStateOut(BaseModel):
    machine_id: str
    machine_type: str | None = None
    active_fault: str | None = None
    latest_sensors: dict[str, float] = Field(default_factory=dict)
    recent_incidents: list[IncidentOut] = Field(default_factory=list)
