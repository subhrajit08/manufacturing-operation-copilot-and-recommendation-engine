"""Redis sliding-window multi-signal event correlation and state management."""

import asyncio
import json
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from redis.asyncio import Redis
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from copilot.db.models import CorrelatedIncident
from copilot.ingestion.batch_writer import AsyncEventBatchWriter
from copilot.ingestion.schemas import (
    DetectedFault,
    EventAck,
    EventIn,
    IncidentOut,
    MachineStateOut,
)
from copilot.logging_metrics import EVENTS_INGESTED, get_logger

logger = get_logger("correlator")


@dataclass(frozen=True)
class CorrelationRule:
    machine_type: str
    fault_code: str
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    conditions: tuple[tuple[str, str, float], ...]  # (sensor, op '>'|'<', threshold)


CORRELATION_RULES: tuple[CorrelationRule, ...] = (
    CorrelationRule(
        "CNC_MILL",
        "BEARING_THERMAL_ANOMALY",
        "CRITICAL",
        (("spindle_temp_c", ">", 85.0), ("vibration_rms", ">", 6.5)),
    ),
    CorrelationRule(
        "CNC_MILL",
        "SPINDLE_CHATTER_RESONANCE",
        "HIGH",
        (("vibration_rms", ">", 6.5), ("motor_current_a", ">", 24.0)),
    ),
    CorrelationRule(
        "CNC_MILL",
        "COOLANT_PRESSURE_DROP",
        "HIGH",
        (("coolant_pressure_bar", "<", 14.0), ("spindle_temp_c", ">", 80.0)),
    ),
    CorrelationRule(
        "INJECTION_MOLDER",
        "NOZZLE_HEATER_DRIFT",
        "HIGH",
        (("barrel_zone3_temp_c", ">", 255.0), ("heater_current_a", ">", 18.0)),
    ),
    CorrelationRule(
        "INJECTION_MOLDER",
        "CLAMP_HYDRAULIC_LEAK",
        "CRITICAL",
        (("clamp_pressure_bar", "<", 130.0), ("hydraulic_oil_temp_c", ">", 62.0)),
    ),
    CorrelationRule(
        "ROBOTIC_WELDER",
        "SERVO_TORQUE_OVERLOAD",
        "CRITICAL",
        (("axis3_torque_pct", ">", 130.0), ("servo_amp_temp_c", ">", 70.0)),
    ),
    CorrelationRule(
        "ROBOTIC_WELDER",
        "WIRE_FEED_SLIPPAGE",
        "MEDIUM",
        (("wire_feed_speed_mpm", "<", 5.0), ("arc_voltage_v", ">", 29.0)),
    ),
    CorrelationRule(
        "ROBOTIC_WELDER",
        "ARC_SHIELD_GAS_DROP",
        "HIGH",
        (("shield_gas_lpm", "<", 12.0), ("arc_current_a", ">", 180.0)),
    ),
    CorrelationRule(
        "HYDRAULIC_PRESS",
        "VALVE_SPOOL_STICTION",
        "HIGH",
        (("ram_position_err_mm", ">", 2.5), ("hydraulic_pressure_bar", ">", 190.0)),
    ),
    CorrelationRule(
        "HYDRAULIC_PRESS",
        "OIL_CAVITATION_SURGE",
        "CRITICAL",
        (("pump_suction_bar", "<", -0.25), ("vibration_rms", ">", 5.8)),
    ),
    CorrelationRule(
        "PACKAGING_CONVEYOR",
        "BELT_TENSION_MISALIGN",
        "MEDIUM",
        (("belt_tracking_mm", ">", 8.0), ("drive_motor_current_a", ">", 14.0)),
    ),
    CorrelationRule(
        "PACKAGING_CONVEYOR",
        "VFD_INVERTER_OVERTEMP",
        "HIGH",
        (("vfd_heatsink_c", ">", 78.0), ("drive_motor_current_a", ">", 13.5)),
    ),
)


def evaluate_correlation_rules(
    machine_type: str,
    window_events: list[dict[str, Any]],
) -> DetectedFault | None:
    """Evaluate multi-sensor correlation rules over a machine's sliding event window."""
    latest_by_sensor: dict[str, float] = {}
    for ev in window_events:
        sensor = ev.get("sensor")
        val = ev.get("value")
        if isinstance(sensor, str) and isinstance(val, (int, float)):
            latest_by_sensor[sensor] = float(val)

    for rule in CORRELATION_RULES:
        if rule.machine_type != machine_type:
            continue
        matched = True
        trigger_sensors: dict[str, float] = {}
        for sensor, op, threshold in rule.conditions:
            if sensor not in latest_by_sensor:
                matched = False
                break
            val = latest_by_sensor[sensor]
            if op == ">" and not (val > threshold):
                matched = False
                break
            if op == "<" and not (val < threshold):
                matched = False
                break
            trigger_sensors[sensor] = val
        if matched:
            return DetectedFault(
                fault_code=rule.fault_code,
                severity=rule.severity,
                trigger_sensors=trigger_sensors,
            )
    return None


RankCallback = Callable[[str, str, str], Awaitable[list[dict[str, Any]]]]


class EventCorrelator:
    """Processes streaming telemetry events with Redis sliding windows and MySQL incident durability."""

    def __init__(
        self,
        redis_client: Redis,
        session_factory: async_sessionmaker[AsyncSession],
        batch_writer: AsyncEventBatchWriter,
        window_sec: int = 60,
        rank_callback: RankCallback | None = None,
    ) -> None:
        self._redis = redis_client
        self._session_factory = session_factory
        self._batch_writer = batch_writer
        self._window_sec = window_sec
        self._rank_callback = rank_callback

    async def _persist_incident(
        self,
        event: EventIn,
        fault: DetectedFault,
    ) -> str:
        incident_id = f"INC-{uuid.uuid4().hex[:12].upper()}"
        async with self._session_factory() as session:
            session.add(
                CorrelatedIncident(
                    incident_id=incident_id,
                    machine_id=event.machine_id,
                    machine_type=event.machine_type,
                    fault_code=fault.fault_code,
                    severity=fault.severity,
                    trigger_sensors=fault.trigger_sensors,
                    status="OPEN",
                    detected_at=event.ts,
                )
            )
            await session.commit()
        return incident_id

    async def _fetch_recommendations(
        self,
        machine_id: str,
        machine_type: str,
        fault_code: str,
    ) -> list[dict[str, Any]]:
        if self._rank_callback is None:
            return []
        return await self._rank_callback(machine_id, machine_type, fault_code)

    async def process_event(
        self,
        event: EventIn,
        mode: Literal["concurrent", "sequential"] = "concurrent",
    ) -> EventAck:
        t0 = time.perf_counter()
        now_ts = event.ts.timestamp()
        cutoff = now_ts - self._window_sec
        win_key = f"win:{event.machine_id}"
        state_key = f"state:{event.machine_id}"
        member = json.dumps({"sensor": event.sensor, "value": event.value, "ts": now_ts})

        pipe = self._redis.pipeline(transaction=False)
        pipe.zadd(win_key, {member: now_ts})
        pipe.zremrangebyscore(win_key, "-inf", cutoff)
        pipe.zrange(win_key, -30, -1)
        pipe.expire(win_key, self._window_sec * 2)
        pipe.hset(
            state_key,
            mapping={
                "machine_type": event.machine_type,
                f"sensor:{event.sensor}": str(event.value),
            },
        )
        pipe.expire(state_key, self._window_sec * 10)
        results = await pipe.execute()

        raw_window: list[str] = results[2] or []
        window_events = [json.loads(item) for item in raw_window]
        fault = evaluate_correlation_rules(event.machine_type, window_events)

        await self._batch_writer.enqueue(event)

        incident_id: str | None = None
        top_recs: list[dict[str, Any]] = []

        if fault is not None:
            if mode == "concurrent":
                incident_id, top_recs, _ = await asyncio.gather(
                    self._persist_incident(event, fault),
                    self._fetch_recommendations(
                        event.machine_id, event.machine_type, fault.fault_code
                    ),
                    self._redis.hset(state_key, "active_fault", fault.fault_code),
                )
            else:
                incident_id = await self._persist_incident(event, fault)
                top_recs = await self._fetch_recommendations(
                    event.machine_id, event.machine_type, fault.fault_code
                )
                await self._redis.hset(state_key, "active_fault", fault.fault_code)

        EVENTS_INGESTED.labels(
            machine_type=event.machine_type,
            correlated="true" if fault is not None else "false",
        ).inc()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return EventAck(
            machine_id=event.machine_id,
            correlated_fault=fault,
            incident_id=incident_id,
            top_recommendations=top_recs,
            latency_ms=elapsed_ms,
        )

    async def get_machine_state(self, machine_id: str) -> MachineStateOut:
        """Read Redis hot telemetry state and recent MySQL incidents concurrently."""

        async def _read_incidents() -> list[IncidentOut]:
            async with self._session_factory() as session:
                stmt = (
                    select(CorrelatedIncident)
                    .where(CorrelatedIncident.machine_id == machine_id)
                    .order_by(desc(CorrelatedIncident.detected_at))
                    .limit(10)
                )
                rows = (await session.execute(stmt)).scalars().all()
                return [
                    IncidentOut(
                        incident_id=r.incident_id,
                        machine_id=r.machine_id,
                        machine_type=r.machine_type,
                        fault_code=r.fault_code,
                        severity=r.severity,
                        trigger_sensors=r.trigger_sensors,
                        status=r.status,
                        detected_at=r.detected_at,
                    )
                    for r in rows
                ]

        state_dict, incidents = await asyncio.gather(
            self._redis.hgetall(f"state:{machine_id}"),
            _read_incidents(),
        )
        sensors = {
            k.removeprefix("sensor:"): float(v)
            for k, v in state_dict.items()
            if k.startswith("sensor:")
        }
        return MachineStateOut(
            machine_id=machine_id,
            machine_type=state_dict.get("machine_type"),
            active_fault=state_dict.get("active_fault"),
            latest_sensors=sensors,
            recent_incidents=incidents,
        )
