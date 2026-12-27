"""Deterministic synthetic manufacturing dataset generator (50 machines, 6,200+ candidates, 216 SOPs)."""

from dataclasses import dataclass
from random import Random
from typing import Any


@dataclass(frozen=True)
class FaultSpec:
    fault_code: str
    machine_type: str
    oem_error_code: str
    primary_part: str
    sensors: tuple[str, str]
    symptom_summary: str
    remediation_summary: str
    safety_note: str


FAULT_SPECS: tuple[FaultSpec, ...] = (
    FaultSpec(
        fault_code="BEARING_THERMAL_ANOMALY",
        machine_type="CNC_MILL",
        oem_error_code="ERR-402",
        primary_part="SKF-7208-BECBP",
        sensors=("spindle_temp_c", "vibration_rms"),
        symptom_summary="Spindle housing temperature exceeds 85C alongside RMS vibration spike > 6.5 mm/s indicating angular contact bearing preload degradation.",
        remediation_summary="Flush spindle oil-air mist line, verify chiller return delta-T, measure axial play with dial indicator, and replace front bearing pair SKF-7208-BECBP if runout > 4 microns.",
        safety_note="Engage Lockout/Tagout (LOTO-CNC-01), wait for spindle thermal cooldown below 40C, and bleed pneumatic drawbar before housing disassembly.",
    ),
    FaultSpec(
        fault_code="SPINDLE_CHATTER_RESONANCE",
        machine_type="CNC_MILL",
        oem_error_code="ERR-419",
        primary_part="HSK-A63-CLAMP",
        sensors=("vibration_rms", "motor_current_a"),
        symptom_summary="Harmonic chatter oscillation between 1.8 kHz and 2.4 kHz with fluctuating spindle drawbar motor current.",
        remediation_summary="Inspect HSK-A63 taper contact bluing, test drawbar pull force (minimum 18 kN), and adjust spindle RPM override 8% off resonant lobe.",
        safety_note="Verify tool magazine interlock closed and perform dynamic balance check at 10% jog speed before full-RPM test cut.",
    ),
    FaultSpec(
        fault_code="COOLANT_PRESSURE_DROP",
        machine_type="CNC_MILL",
        oem_error_code="ALM-108",
        primary_part="GRUNDFOS-CRK4",
        sensors=("coolant_pressure_bar", "spindle_temp_c"),
        symptom_summary="Through-spindle coolant pressure drops below 14 bar while cutting zone temperature climbs rapidly.",
        remediation_summary="Clean 25-micron duplex bag filter, bleed trapped air at high-pressure manifold, and inspect GRUNDFOS-CRK4 impeller wear ring.",
        safety_note="Depressurize high-pressure coolant accumulator to 0 bar prior to opening filter housing.",
    ),
    FaultSpec(
        fault_code="NOZZLE_HEATER_DRIFT",
        machine_type="INJECTION_MOLDER",
        oem_error_code="ERR-518",
        primary_part="WATLOW-FIREROD-420",
        sensors=("barrel_zone3_temp_c", "heater_current_a"),
        symptom_summary="Nozzle zone PID loop exhibits > 12C overshoot and SSR current asymmetry during plasticizing stroke.",
        remediation_summary="Ohm-check WATLOW-FIREROD-420 cartridge heater (target 38-44 ohms), reseat Type-J thermocouple junction, and run PID autotune cycle.",
        safety_note="Wear aluminized thermal PPE and face shield; purge molten polymer pressure before removing nozzle band.",
    ),
    FaultSpec(
        fault_code="CLAMP_HYDRAULIC_LEAK",
        machine_type="INJECTION_MOLDER",
        oem_error_code="ALM-207",
        primary_part="PARKER-D1VW020",
        sensors=("clamp_pressure_bar", "hydraulic_oil_temp_c"),
        symptom_summary="Mold clamp tonnage decays > 6% during hold phase with rising hydraulic sump oil temperature.",
        remediation_summary="Ultrasonic leak-check tie-bar cylinder seals, inspect PARKER-D1VW020 proportional relief seat, and top up ISO VG 46 oil.",
        safety_note="Insert mechanical safety drop-bar between platens and verify zero accumulator pressure.",
    ),
    FaultSpec(
        fault_code="SERVO_TORQUE_OVERLOAD",
        machine_type="ROBOTIC_WELDER",
        oem_error_code="ERR-611",
        primary_part="FAN-A06B-6114",
        sensors=("axis3_torque_pct", "servo_amp_temp_c"),
        symptom_summary="Axis-3 harmonic drive torque exceeds 135% rated continuous load during rapid indexing.",
        remediation_summary="Inspect dress-pack cable binding, verify zero-point mastering pin alignment, and test FAN-A06B-6114 servo amplifier DC bus ripple.",
        safety_note="Switch teach pendant to T1 slow mode, engage cell safety light-curtain lock, and support wrist payload prior to brake release.",
    ),
    FaultSpec(
        fault_code="WIRE_FEED_SLIPPAGE",
        machine_type="ROBOTIC_WELDER",
        oem_error_code="ALM-314",
        primary_part="BINZEL-DR44-ROLLER",
        sensors=("wire_feed_speed_mpm", "arc_voltage_v"),
        symptom_summary="Intermittent arc voltage spikes caused by wire feed velocity jitter > 15% on ER70S-6 spool.",
        remediation_summary="Replace PTFE liner, set V-groove drive roll tension to 2.5 scale marks, and swap worn BINZEL-DR44-ROLLER contact tip.",
        safety_note="Disable weld power source contactor and purge shielding gas line before opening feeder gearbox.",
    ),
    FaultSpec(
        fault_code="ARC_SHIELD_GAS_DROP",
        machine_type="ROBOTIC_WELDER",
        oem_error_code="ERR-629",
        primary_part="MKS-1179A-MFC",
        sensors=("shield_gas_lpm", "arc_current_a"),
        symptom_summary="Argon-CO2 shielding gas flow drops below 12 L/min triggering weld porosity alarm.",
        remediation_summary="Leak-test quick-disconnect fittings with Snoop solution, clean torch gas diffuser spatter, and recalibrate MKS-1179A-MFC mass flow controller.",
        safety_note="Verify fume extraction hood airflow >= 0.5 m/s and close bulk cylinder manifold valve before line service.",
    ),
    FaultSpec(
        fault_code="VALVE_SPOOL_STICTION",
        machine_type="HYDRAULIC_PRESS",
        oem_error_code="ERR-705",
        primary_part="REX-4WE6D6X",
        sensors=("ram_position_err_mm", "hydraulic_pressure_bar"),
        symptom_summary="Main ram dwell position lags command by > 2.5 mm due to proportional directional valve spool varnish.",
        remediation_summary="Check ISO 4406 particle count (target <= 17/15/12), dither-test solenoid coil, and replace REX-4WE6D6X directional valve.",
        safety_note="Block upper press platen with certified steel die blocks and verify dual-channel safety valve redundancy.",
    ),
    FaultSpec(
        fault_code="OIL_CAVITATION_SURGE",
        machine_type="HYDRAULIC_PRESS",
        oem_error_code="ALM-409",
        primary_part="EATON-PVQ45",
        sensors=("pump_suction_bar", "vibration_rms"),
        symptom_summary="High-frequency pump whine and suction vacuum spikes below -0.25 bar during rapid approach stroke.",
        remediation_summary="Inspect 100-mesh suction strainer for blockage, tighten inlet flange O-ring, and inspect EATON-PVQ45 swashplate bearings.",
        safety_note="Isolate main 480V pump motor breaker under LOTO and contain oil drip tray before loosening suction flange.",
    ),
    FaultSpec(
        fault_code="BELT_TENSION_MISALIGN",
        machine_type="PACKAGING_CONVEYOR",
        oem_error_code="ERR-802",
        primary_part="GATES-8MGT-1440",
        sensors=("belt_tracking_mm", "drive_motor_current_a"),
        symptom_summary="Conveyor belt drifts > 8 mm off crown centerline with rising tail-pulley drag current.",
        remediation_summary="Measure laser pulley parallelism (< 0.5 mm/m), adjust snub roller take-up screws equally, and inspect GATES-8MGT-1440 tooth wear.",
        safety_note="Pull emergency E-stop lanyard and apply LOTO to main conveyor VFD disconnect before reaching near pinch points.",
    ),
    FaultSpec(
        fault_code="VFD_INVERTER_OVERTEMP",
        machine_type="PACKAGING_CONVEYOR",
        oem_error_code="ALM-512",
        primary_part="ABB-ACS580-FAN",
        sensors=("vfd_heatsink_c", "drive_motor_current_a"),
        symptom_summary="VFD IGBT heatsink temperature exceeds 78C under nominal line throughput.",
        remediation_summary="Blow out NEMA-12 cabinet filter mat, verify DC link cooling fan RPM, and replace degraded ABB-ACS580-FAN blower module.",
        safety_note="Wait 10 minutes after disconnecting 480V supply and verify < 50V DC bus voltage with CAT-IV meter.",
    ),
)

SUBSYSTEM_VARIANTS: tuple[str, ...] = (
    "Primary Drive Assembly",
    "Secondary Loop Circuit",
    "High-Speed Stage",
    "Return Manifold & Filtration",
    "Precision Sensor Feedback Loop",
    "Thermal Dissipation Unit",
    "Actuator Seal & Coupling",
    "Power Electronics & Relay Stage",
    "Lubrication Delivery Path",
    "Pneumatic Assist Branch",
    "Infeed Alignment Assembly",
    "Auxiliary Standby Module",
    "Safety Interlock Channel A",
    "Safety Interlock Channel B",
    "PLC Analog Input Conditioning",
    "Closed-Loop PID Tuning Profile",
    "Rapid-Traverse Axis Stage",
    "Heavy-Load Continuous Duty Mode",
)

ACTION_CATEGORIES: tuple[str, ...] = (
    "SPARE_PART",
    "DIAGNOSTIC",
    "PARAMETER_TUNING",
    "LOTO_PROCEDURE",
    "PREVENTIVE_CHECK",
)

NEGATIVE_QUERIES: tuple[str, ...] = (
    "What is the weather forecast in Tokyo tomorrow?",
    "How do I bake sourdough bread at home?",
    "Summarize the company paid time off and vacation policy.",
    "Who won the 2022 FIFA World Cup final?",
    "Write a Python quicksort algorithm tutorial.",
    "What is the current stock price of Apple Inc?",
    "Recommend top tourist restaurants in Paris.",
    "Explain photosynthesis in plant chloroplasts.",
    "How do I renew my driver license online?",
    "Give me a 5-day strength training workout plan.",
)


@dataclass(frozen=True)
class MachineRecord:
    machine_id: str
    line_id: str
    machine_type: str
    model_name: str
    thresholds: dict[str, Any]


@dataclass(frozen=True)
class CandidateRecord:
    candidate_id: str
    title: str
    category: str
    machine_type: str
    fault_code: str
    urgency: float
    fix_rate: float
    mttr_min: int
    stock: int
    cost: float
    part_number: str
    description: str


@dataclass(frozen=True)
class SopRecord:
    sop_id: str
    title: str
    machine_type: str
    fault_code: str
    version: str
    safety_level: str


@dataclass(frozen=True)
class SopChunkRecord:
    chunk_id: str
    sop_id: str
    chunk_index: int
    title: str
    machine_type: str
    fault_code: str
    text: str
    keywords: list[str]


@dataclass(frozen=True)
class EvalQueryRecord:
    query_id: str
    query: str
    machine_type: str | None
    fault_code: str | None
    expected_sop_ids: list[str]
    is_negative: bool


@dataclass(frozen=True)
class SyntheticDataset:
    machines: list[MachineRecord]
    candidates: list[CandidateRecord]
    sops: list[SopRecord]
    sop_chunks: list[SopChunkRecord]
    eval_queries: list[EvalQueryRecord]


def generate_dataset(seed: int = 42, num_candidates: int = 6200) -> SyntheticDataset:
    """Generate a deterministic, production-scale synthetic manufacturing dataset."""
    rng = Random(seed)

    machine_types = sorted({spec.machine_type for spec in FAULT_SPECS})
    lines = ["LINE-A", "LINE-B", "LINE-C", "LINE-D", "LINE-E"]
    machines: list[MachineRecord] = []
    for i in range(1, 51):
        m_type = machine_types[(i - 1) % len(machine_types)]
        line_id = lines[(i - 1) // 10]
        machines.append(
            MachineRecord(
                machine_id=f"M-{i:03d}",
                line_id=line_id,
                machine_type=m_type,
                model_name=f"{m_type}-PRO-{100 + (i % 7) * 10}",
                thresholds={
                    "spindle_temp_c": 85.0,
                    "vibration_rms": 6.5,
                    "coolant_pressure_bar": 14.0,
                    "barrel_zone3_temp_c": 245.0,
                    "clamp_pressure_bar": 135.0,
                    "axis3_torque_pct": 130.0,
                    "shield_gas_lpm": 12.0,
                    "ram_position_err_mm": 2.5,
                    "pump_suction_bar": -0.25,
                    "belt_tracking_mm": 8.0,
                    "vfd_heatsink_c": 78.0,
                },
            )
        )

    candidates: list[CandidateRecord] = []
    for idx in range(1, num_candidates + 1):
        spec = FAULT_SPECS[(idx - 1) % len(FAULT_SPECS)]
        category = ACTION_CATEGORIES[(idx - 1) % len(ACTION_CATEGORIES)]
        variant = SUBSYSTEM_VARIANTS[(idx // len(FAULT_SPECS)) % len(SUBSYSTEM_VARIANTS)]
        urgency = round(rng.uniform(0.35, 0.99), 4)
        fix_rate = round(rng.uniform(0.45, 0.99), 4)
        mttr_min = rng.randint(5, 165)
        stock = 0 if rng.random() < 0.15 else rng.randint(1, 45)
        cost = round(rng.uniform(15.0, 2400.0), 2)
        part_suffix = f"{(idx % 90) + 10}"
        part_no = f"{spec.primary_part}-R{part_suffix}"
        candidates.append(
            CandidateRecord(
                candidate_id=f"CAND-{idx:05d}",
                title=f"{category.replace('_', ' ').title()}: {spec.fault_code.replace('_', ' ').title()} ({variant})",
                category=category,
                machine_type=spec.machine_type,
                fault_code=spec.fault_code,
                urgency=urgency,
                fix_rate=fix_rate,
                mttr_min=mttr_min,
                stock=stock,
                cost=cost,
                part_number=part_no,
                description=(
                    f"Action for {spec.machine_type} {spec.fault_code} ({spec.oem_error_code}) "
                    f"targeting {variant}. Reference part {part_no}."
                ),
            )
        )

    sops: list[SopRecord] = []
    sop_chunks: list[SopChunkRecord] = []
    sop_counter = 1
    for spec in FAULT_SPECS:
        for var_idx, variant in enumerate(SUBSYSTEM_VARIANTS):
            sop_id = f"SOP-{sop_counter:03d}"
            sop_counter += 1
            title = f"{spec.machine_type} {spec.fault_code.replace('_', ' ').title()} — {variant} ({spec.oem_error_code})"
            sops.append(
                SopRecord(
                    sop_id=sop_id,
                    title=title,
                    machine_type=spec.machine_type,
                    fault_code=spec.fault_code,
                    version="2.1",
                    safety_level="LOTO_REQUIRED",
                )
            )
            s1, s2 = spec.sensors
            variant_tag = f"SUB-{var_idx + 1:02d}"
            chunk_texts = [
                (
                    f"[{sop_id}] {title}. Subsystem code {variant_tag}. "
                    f"Correlated telemetry signature: {s1} and {s2} drift outside envelope during {variant} operation. "
                    f"OEM Fault {spec.oem_error_code}. {spec.symptom_summary}"
                ),
                (
                    f"[{sop_id}] Remediation steps for {spec.fault_code} on {variant} ({variant_tag}): "
                    f"{spec.remediation_summary} Primary replacement assembly: {spec.primary_part}. "
                    f"Verify sensor {s1} and {s2} stabilize within +/-3% of nominal baseline for 5 minutes."
                ),
                (
                    f"[{sop_id}] Mandatory Safety & Interlock Verification ({variant_tag}, {spec.oem_error_code}): "
                    f"{spec.safety_note} Log repair completion and part serial {spec.primary_part} in CMMS."
                ),
            ]
            for c_idx, text in enumerate(chunk_texts):
                sop_chunks.append(
                    SopChunkRecord(
                        chunk_id=f"{sop_id}#{c_idx}",
                        sop_id=sop_id,
                        chunk_index=c_idx,
                        title=title,
                        machine_type=spec.machine_type,
                        fault_code=spec.fault_code,
                        text=text,
                        keywords=[
                            spec.machine_type,
                            spec.fault_code,
                            spec.oem_error_code,
                            spec.primary_part,
                            variant_tag,
                            s1,
                            s2,
                        ],
                    )
                )

    eval_queries: list[EvalQueryRecord] = []
    # Build 50 positive domain queries covering all 12 faults + variant combos
    for q_idx in range(50):
        spec = FAULT_SPECS[q_idx % len(FAULT_SPECS)]
        variant_idx = (q_idx // len(FAULT_SPECS)) % len(SUBSYSTEM_VARIANTS)
        variant = SUBSYSTEM_VARIANTS[variant_idx]
        matching_sops = [
            s.sop_id
            for s in sops
            if s.fault_code == spec.fault_code and variant in s.title
        ]
        if q_idx % 2 == 0:
            q_text = (
                f"How to diagnose and fix {spec.oem_error_code} {spec.fault_code.lower().replace('_', ' ')} "
                f"on {spec.machine_type} {variant} using {spec.primary_part}?"
            )
        else:
            q_text = (
                f"{spec.machine_type} showing {spec.sensors[0]} and {spec.sensors[1]} anomaly "
                f"in {variant}; what LOTO safety and repair procedure applies for {spec.oem_error_code}?"
            )
        eval_queries.append(
            EvalQueryRecord(
                query_id=f"EVAL-POS-{q_idx + 1:02d}",
                query=q_text,
                machine_type=spec.machine_type,
                fault_code=spec.fault_code,
                expected_sop_ids=matching_sops,
                is_negative=False,
            )
        )

    for n_idx, neg_q in enumerate(NEGATIVE_QUERIES):
        eval_queries.append(
            EvalQueryRecord(
                query_id=f"EVAL-NEG-{n_idx + 1:02d}",
                query=neg_q,
                machine_type=None,
                fault_code=None,
                expected_sop_ids=[],
                is_negative=True,
            )
        )

    return SyntheticDataset(
        machines=machines,
        candidates=candidates,
        sops=sops,
        sop_chunks=sop_chunks,
        eval_queries=eval_queries,
    )
