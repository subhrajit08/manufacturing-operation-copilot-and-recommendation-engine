"""SQLAlchemy 2.0 ORM models tailored for MySQL 8+ InnoDB."""

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base declarative class for all ORM entities."""


class Machine(Base):
    """Registered shop-floor industrial asset."""

    __tablename__ = "machines"

    machine_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    line_id: Mapped[str] = mapped_column(String(32), index=True)
    machine_type: Mapped[str] = mapped_column(String(48), index=True)
    model_name: Mapped[str] = mapped_column(String(64))
    thresholds: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class TelemetryEvent(Base):
    """High-volume shop-floor sensor/alarm event persisted asynchronously in batches."""

    __tablename__ = "telemetry_events"
    __table_args__ = (
        Index("ix_telemetry_machine_ts", "machine_id", "ts"),
        Index("ix_telemetry_type_sensor", "machine_type", "sensor"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    machine_id: Mapped[str] = mapped_column(String(32))
    machine_type: Mapped[str] = mapped_column(String(48))
    sensor: Mapped[str] = mapped_column(String(48))
    value: Mapped[float] = mapped_column(Float)
    unit: Mapped[str] = mapped_column(String(16), default="")
    error_code: Mapped[str | None] = mapped_column(String(32), nullable=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class CorrelatedIncident(Base):
    """Synchronous MySQL record of a multi-signal correlated fault incident."""

    __tablename__ = "correlated_incidents"
    __table_args__ = (
        Index("ix_incidents_machine_detected", "machine_id", "detected_at"),
        Index("ix_incidents_fault_status", "fault_code", "status"),
    )

    incident_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    machine_id: Mapped[str] = mapped_column(String(32))
    machine_type: Mapped[str] = mapped_column(String(48))
    fault_code: Mapped[str] = mapped_column(String(64))
    severity: Mapped[str] = mapped_column(String(16))
    trigger_sensors: Mapped[dict[str, Any]] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(24), default="OPEN")
    detected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ActionCandidate(Base):
    """Corrective action or spare-part candidate (6,000+ records)."""

    __tablename__ = "action_candidates"
    __table_args__ = (
        Index("ix_candidates_mt_fc", "machine_type", "fault_code"),
        Index("ix_candidates_fc", "fault_code"),
    )

    candidate_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    title: Mapped[str] = mapped_column(String(160))
    category: Mapped[str] = mapped_column(String(32))
    machine_type: Mapped[str] = mapped_column(String(48))
    fault_code: Mapped[str] = mapped_column(String(64))
    urgency: Mapped[float] = mapped_column(Float)
    fix_rate: Mapped[float] = mapped_column(Float)
    mttr_min: Mapped[int] = mapped_column(Integer)
    stock: Mapped[int] = mapped_column(Integer)
    cost: Mapped[float] = mapped_column(Float)
    part_number: Mapped[str] = mapped_column(String(48))
    description: Mapped[str] = mapped_column(Text)


class SopDocument(Base):
    """Standard Operating Procedure / OEM Failure Runbook metadata."""

    __tablename__ = "sop_documents"

    sop_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    machine_type: Mapped[str] = mapped_column(String(48), index=True)
    fault_code: Mapped[str] = mapped_column(String(64), index=True)
    version: Mapped[str] = mapped_column(String(16), default="1.0")
    safety_level: Mapped[str] = mapped_column(String(24), default="LOTO_REQUIRED")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    chunks: Mapped[list["SopChunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class SopChunk(Base):
    """Chunked SOP text stored in MySQL for BM25 hydration and Qdrant vector sync."""

    __tablename__ = "sop_chunks"
    __table_args__ = (Index("ix_sop_chunks_mt_fc", "machine_type", "fault_code"),)

    chunk_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    sop_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("sop_documents.sop_id", ondelete="CASCADE"), index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(String(200))
    machine_type: Mapped[str] = mapped_column(String(48))
    fault_code: Mapped[str] = mapped_column(String(64))
    text: Mapped[str] = mapped_column(Text)
    keywords: Mapped[list[str]] = mapped_column(JSON, default=list)

    document: Mapped[SopDocument] = relationship(back_populates="chunks")
